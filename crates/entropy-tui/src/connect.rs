//! Endpoint resolution, cloud/local provider presets, named profiles, and fast parallel
//! local server auto-discovery for the standalone Entropy TUI.
//!
//! Startup is non-blocking: [`Connection::pending`] constructs an optimistic initial state in
//! <1ms so the TUI opens immediately and accepts user input before network probes finish.
//! [`resolve_connection_spec`] then runs in the background.

use std::collections::BTreeMap;
use std::time::Duration;

use entropy::{
    CacheWarmingMode, EntropyConfig, ExternalHarnessKind, ExternalHarnessPreset,
    ExternalHarnessSpec, ModelEndpoint, ModelInfo, ModelLoadStatus, ReasoningEffort,
    ReasoningSummary, RequestOverrides, WireProtocol, endpoint_url, find_harness_preset,
    find_provider_by_url, find_provider_preset, infer_context_window, models,
};

pub const DEFAULT_CONTEXT_WINDOW: u64 = 65_536;

/// Target endpoint specification resolved from CLI flags, config/profiles, or `/connect`.
#[derive(Clone, Default, PartialEq)]
pub struct ConnectionSpec {
    pub profile: Option<String>,
    pub provider: Option<String>,
    pub wire: Option<WireProtocol>,
    pub label: Option<String>,
    pub url: Option<String>,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub model: Option<String>,
    pub context_window: Option<u64>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub first_step_effort: Option<ReasoningEffort>,
    pub reasoning_summary: Option<ReasoningSummary>,
    pub cache_warming: Option<CacheWarmingMode>,
    pub stream_idle_timeout_secs: Option<u64>,
    pub request_overrides: RequestOverrides,
    /// Explicit CLI `--header` overrides carried into [`Connection`] so config reloads never wipe them.
    pub cli_headers: BTreeMap<String, String>,
    /// Optional external CLI harness specification (ACP v1, Claude Code CLI, or Codex CLI).
    pub external_harness: Option<ExternalHarnessSpec>,
    /// Active workspace root passed to external CLI harness probes instead of process `cwd`.
    pub workspace_root: Option<std::path::PathBuf>,
}

impl std::fmt::Debug for ConnectionSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cli_header_keys: Vec<&String> = self.cli_headers.keys().collect();
        f.debug_struct("ConnectionSpec")
            .field("profile", &self.profile)
            .field("provider", &self.provider)
            .field("wire", &self.wire)
            .field("label", &self.label)
            .field("url", &self.url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("api_key_env", &self.api_key_env)
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("first_step_effort", &self.first_step_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("cache_warming", &self.cache_warming)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("request_overrides", &self.request_overrides)
            .field("cli_header_keys", &cli_header_keys)
            .field("external_harness", &self.external_harness)
            .field("workspace_root", &self.workspace_root)
            .finish()
    }
}

impl ConnectionSpec {
    /// Sets the workspace root used when probing external CLI harnesses.
    pub fn with_workspace_root(mut self, workspace_root: impl Into<std::path::PathBuf>) -> Self {
        self.workspace_root = Some(workspace_root.into());
        self
    }
    /// Applies an explicit CLI/env `--stream-idle-timeout` override on top of config/profile resolution.
    pub fn with_stream_idle_timeout_override(mut self, secs: Option<u64>) -> Self {
        if let Some(secs) = secs {
            self.stream_idle_timeout_secs = Some(secs);
        }
        self
    }

    /// Applies an explicit CLI/env `--wire` protocol override on top of config/profile resolution.
    pub fn with_wire_override(mut self, wire: Option<WireProtocol>) -> Self {
        if let Some(wire) = wire {
            self.wire = Some(wire);
        }
        self
    }

    pub fn with_reasoning_summary_override(
        mut self,
        summary: Option<ReasoningSummary>,
    ) -> Self {
        if let Some(summary) = summary {
            self.reasoning_summary = Some(summary);
        }
        self
    }

    /// Applies an explicit CLI/env `--api-key-env` override (resolving it when no explicit
    /// `--api-key` was passed).
    pub fn with_api_key_env_override(
        mut self,
        api_key_env: Option<String>,
        has_explicit_api_key: bool,
    ) -> Self {
        if let Some(env_name) = api_key_env
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            self.api_key_env = Some(env_name.clone());
            if !has_explicit_api_key {
                self.api_key = std::env::var(&env_name)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty());
            }
        }
        self
    }

    /// Merges explicit CLI `--header` entries into outgoing request overrides.
    pub fn with_header_overrides(mut self, headers: BTreeMap<String, String>) -> Self {
        for (k, v) in headers {
            self.cli_headers.insert(k.clone(), v.clone());
            self.request_overrides.headers.insert(k, v);
        }
        self
    }

    /// Builds a [`ConnectionSpec`] from CLI overrides, environment variables, and merged config.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cli_and_config(
        config: &EntropyConfig,
        cli_profile: Option<String>,
        cli_provider: Option<String>,
        cli_url: Option<String>,
        cli_api_key: Option<String>,
        cli_model: Option<String>,
        cli_context: Option<u64>,
        cli_think: Option<ReasoningEffort>,
    ) -> Self {
        // Explicit `--url` (or `ENTROPY_BASE_URL` via clap) overrides profile/provider URL.
        if let Some(raw_url) = cli_url.filter(|s| !s.trim().is_empty()) {
            let base_url = normalize_or_keep_query_endpoint(&raw_url);
            let preset = find_provider_by_url(&base_url);
            let same_configured_host = config
                .base_url
                .as_deref()
                .map(models::normalize_base_url)
                .is_some_and(|u| u == models::normalize_base_url(&base_url));
            let configured_api_key_env = same_configured_host
                .then(|| config.api_key_env.clone())
                .flatten()
                .filter(|s| !s.trim().is_empty());
            let preset_env = preset.and_then(|p| p.resolve_api_key_from_env());
            let api_key_env = configured_api_key_env
                .clone()
                .or_else(|| preset_env.as_ref().map(|(env, _)| (*env).to_string()))
                .or_else(|| preset.and_then(|p| p.api_key_env.map(str::to_string)));
            let wire = WireProtocol::explicit_from_endpoint_url(&raw_url)
                .or_else(|| same_configured_host.then_some(config.wire).flatten())
                .or_else(|| preset.map(|p| p.wire));
            let allow_openai_env = configured_api_key_env.is_none()
                && (preset.is_some_and(|p| p.id == "openai")
                    || is_openai_cloud_host(&base_url))
                && !matches!(
                    wire,
                    Some(WireProtocol::AnthropicMessages | WireProtocol::GoogleGenAi)
                );
            let api_key = cli_api_key
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    api_key_env
                        .as_deref()
                        .and_then(|env| std::env::var(env).ok())
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    configured_api_key_env
                        .is_none()
                        .then(|| preset_env.map(|(_, val)| val))
                        .flatten()
                })
                .or_else(|| {
                    same_configured_host
                        .then(|| config.api_key.clone())
                        .flatten()
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    allow_openai_env
                        .then(|| std::env::var("OPENAI_API_KEY").ok())
                        .flatten()
                        .filter(|s| !s.trim().is_empty())
                });
            let model = cli_model
                .filter(|s| !s.trim().is_empty())
                .or_else(|| same_configured_host.then(|| config.model.clone()).flatten());
            return Self {
                profile: None,
                provider: preset.map(|p| p.id.to_string()),
                wire,
                label: preset.map(|p| p.label.to_string()),
                url: Some(base_url),
                api_key,
                api_key_env,
                model,
                context_window: cli_context
                    .or_else(|| same_configured_host.then_some(config.context_window).flatten()),
                reasoning_effort: cli_think.or(config.reasoning_effort),
                first_step_effort: config.first_step_effort,
                reasoning_summary: config.reasoning_summary,
                cache_warming: config.cache_warming,
                stream_idle_timeout_secs: config.stream_idle_timeout_secs,
                request_overrides: if same_configured_host {
                    config.top_level_request_overrides()
                } else {
                    RequestOverrides::default()
                },
                cli_headers: BTreeMap::new(),
                external_harness: None,
                workspace_root: None,
            };
        }

        let resolved = config.resolve_endpoint(cli_profile.as_deref(), cli_provider.as_deref());
        if let Some(ext_spec) = resolved.external_harness {
            let model = cli_model
                .filter(|s| !s.trim().is_empty())
                .or(resolved.model);
            let context_window = cli_context.or(resolved.context_window);
            return Self {
                profile: resolved.profile,
                provider: resolved.provider,
                wire: None,
                label: resolved.label,
                url: None,
                api_key: None,
                api_key_env: None,
                model,
                context_window,
                reasoning_effort: cli_think.or(resolved.reasoning_effort),
                first_step_effort: resolved.first_step_effort,
                reasoning_summary: resolved.reasoning_summary,
                cache_warming: None,
                stream_idle_timeout_secs: resolved.stream_idle_timeout_secs,
                request_overrides: RequestOverrides::default(),
                cli_headers: BTreeMap::new(),
                external_harness: Some(ext_spec),
                workspace_root: None,
            };
        }
        let env_url = if resolved.base_url.is_none() {
            std::env::var("OPENAI_BASE_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
        } else {
            None
        };
        let url = resolved.raw_endpoint_url.or(resolved.base_url).or(env_url);
        let preset_from_url = url.as_deref().and_then(find_provider_by_url);

        let preset_env = preset_from_url.and_then(|p| p.resolve_api_key_from_env());
        let has_resolved_api_key_env = resolved.api_key_env.is_some();
        let api_key_env = resolved
            .api_key_env
            .or_else(|| preset_env.as_ref().map(|(env, _)| (*env).to_string()))
            .or_else(|| preset_from_url.and_then(|p| p.api_key_env.map(str::to_string)));

        let wire = resolved
            .wire
            .or_else(|| preset_from_url.map(|p| p.wire));
        let api_key = cli_api_key
            .filter(|s| !s.trim().is_empty())
            .or(resolved.api_key)
            .or_else(|| {
                api_key_env
                    .as_deref()
                    .and_then(|env| std::env::var(env).ok())
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| {
                (!has_resolved_api_key_env)
                    .then(|| preset_env.map(|(_, val)| val))
                    .flatten()
            })
            .or_else(|| {
                // Only fall back to OPENAI_API_KEY for actual OpenAI cloud hosts so we never
                // leak OPENAI_API_KEY to arbitrary custom URLs, LAN IPs, or local servers.
                let allow_openai_env = (preset_from_url.is_some_and(|p| p.id == "openai")
                    || url.as_deref().is_some_and(is_openai_cloud_host))
                    && api_key_env.is_none()
                    && !matches!(
                        wire,
                        Some(WireProtocol::AnthropicMessages | WireProtocol::GoogleGenAi)
                    );
                if allow_openai_env {
                    std::env::var("OPENAI_API_KEY")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                } else {
                    None
                }
            });

        let model = cli_model
            .filter(|s| !s.trim().is_empty())
            .or(resolved.model);
        let context_window = cli_context.or(resolved.context_window);

        Self {
            profile: resolved.profile,
            provider: resolved
                .provider
                .or_else(|| preset_from_url.map(|p| p.id.to_string())),
            wire,
            label: resolved
                .label
                .or_else(|| preset_from_url.map(|p| p.label.to_string())),
            url,
            api_key,
            api_key_env,
            model,
            context_window,
            reasoning_effort: cli_think.or(resolved.reasoning_effort),
            first_step_effort: resolved.first_step_effort,
            reasoning_summary: resolved.reasoning_summary,
            cache_warming: resolved.cache_warming,
            stream_idle_timeout_secs: resolved.stream_idle_timeout_secs,
            request_overrides: resolved.request_overrides,
            cli_headers: BTreeMap::new(),
            external_harness: None,
            workspace_root: None,
        }
    }

    /// Parses a `/connect <target> [key]` argument: supports `"local"`/`"auto"`, named config
    /// profiles, built-in provider presets (`openai`, `anthropic`, `openrouter`, `gemini`, ...),
    /// or raw URLs (`http://...`, `https://...`).
    /// Resolves a structured [`crate::state::ProviderTarget`] from the `/provider` overlay
    /// without colliding between `[profiles.local]` and the built-in local auto-detector.
    pub fn from_provider_target(
        config: &EntropyConfig,
        target: &crate::state::ProviderTarget,
    ) -> Self {
        match target {
            crate::state::ProviderTarget::Profile(name) => {
                let mut spec = Self::from_cli_and_config(
                    config,
                    Some(name.clone()),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                );
                spec.profile = Some(name.clone());
                spec
            }
            crate::state::ProviderTarget::AutoLocal
            | crate::state::ProviderTarget::AddCustom => Self {
                first_step_effort: config.first_step_effort,
                reasoning_summary: config.reasoning_summary,
                cache_warming: config.cache_warming,
                stream_idle_timeout_secs: config.stream_idle_timeout_secs,
                request_overrides: if config_targets_local_top_level(config) {
                    config.top_level_request_overrides()
                } else {
                    RequestOverrides::default()
                },
                ..Default::default()
            },
            crate::state::ProviderTarget::Preset(id) => {
                if let Some(preset) = find_provider_preset(id) {
                    Self::from_preset(config, preset, None)
                } else {
                    Self::from_connect_target(config, Some(id), None)
                }
            }
            crate::state::ProviderTarget::Harness(id) => {
                if let Some(preset) = find_harness_preset(id) {
                    Self::from_harness_preset(config, preset)
                } else {
                    Self::from_connect_target(config, Some(id), None)
                }
            }
        }
    }

    fn from_harness_preset(config: &EntropyConfig, preset: &ExternalHarnessPreset) -> Self {
        Self {
            profile: None,
            provider: Some(preset.id.to_string()),
            wire: None,
            label: Some(preset.label.to_string()),
            url: None,
            api_key: None,
            api_key_env: None,
            model: preset.default_model.map(str::to_string),
            context_window: None,
            reasoning_effort: config.reasoning_effort,
            first_step_effort: None,
            reasoning_summary: config.reasoning_summary,
            cache_warming: None,
            stream_idle_timeout_secs: config.stream_idle_timeout_secs,
            request_overrides: RequestOverrides::default(),
            cli_headers: BTreeMap::new(),
            external_harness: Some(preset.to_spec()),
            workspace_root: None,
        }
    }

    fn from_preset(
        config: &EntropyConfig,
        preset: &entropy::ProviderPreset,
        key_override: Option<String>,
    ) -> Self {
        let preset_env = preset.resolve_api_key_from_env();
        let api_key_env = preset_env
            .as_ref()
            .map(|(env, _)| (*env).to_string())
            .or_else(|| preset.api_key_env.map(str::to_string));
        let api_key = key_override
            .or_else(|| preset_env.map(|(_, val)| val))
            .or_else(|| {
                (config.provider.as_deref() == Some(preset.id))
                    .then(|| config.api_key.clone())
                    .flatten()
                    .filter(|s| !s.trim().is_empty())
            });
        let inherit_top_overrides = config.provider.as_deref() == Some(preset.id)
            || (preset.is_local && config_targets_local_top_level(config));
        Self {
            profile: None,
            provider: Some(preset.id.to_string()),
            wire: Some(preset.wire),
            label: Some(preset.label.to_string()),
            url: Some(preset.base_url.to_string()),
            api_key,
            api_key_env,
            model: preset.default_model.map(str::to_string),
            context_window: None,
            reasoning_effort: None,
            first_step_effort: config.first_step_effort,
            reasoning_summary: config.reasoning_summary,
            cache_warming: config.cache_warming,
            stream_idle_timeout_secs: config.stream_idle_timeout_secs,
            request_overrides: if inherit_top_overrides {
                config.top_level_request_overrides()
            } else {
                RequestOverrides::default()
            },
            cli_headers: BTreeMap::new(),
            external_harness: None,
            workspace_root: None,
        }
    }

    pub fn from_connect_target(
        config: &EntropyConfig,
        target: Option<&str>,
        explicit_key: Option<&str>,
    ) -> Self {
        let key_override = explicit_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let Some(raw) = target.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self {
                api_key: key_override,
                first_step_effort: config.first_step_effort,
                reasoning_summary: config.reasoning_summary,
                cache_warming: config.cache_warming,
                stream_idle_timeout_secs: config.stream_idle_timeout_secs,
                request_overrides: if config_targets_local_top_level(config) {
                    config.top_level_request_overrides()
                } else {
                    RequestOverrides::default()
                },
                ..Default::default()
            };
        };

        // Check named user profiles BEFORE built-in `"local" | "auto" | "discover"` keywords so
        // `[profiles.local]` in config.toml is always selectable from `/provider` and `/connect`.
        if let Some(_prof) = config.profiles.get(raw) {
            let mut spec = Self::from_cli_and_config(
                config,
                Some(raw.to_string()),
                None,
                None,
                key_override,
                None,
                None,
                None,
            );
            spec.profile = Some(raw.to_string());
            return spec;
        }

        if matches!(raw.to_ascii_lowercase().as_str(), "local" | "auto" | "discover") {
            return Self {
                api_key: key_override,
                first_step_effort: config.first_step_effort,
                reasoning_summary: config.reasoning_summary,
                cache_warming: config.cache_warming,
                stream_idle_timeout_secs: config.stream_idle_timeout_secs,
                request_overrides: if config_targets_local_top_level(config) {
                    config.top_level_request_overrides()
                } else {
                    RequestOverrides::default()
                },
                ..Default::default()
            };
        }

        if let Some(preset) = find_provider_preset(raw) {
            return Self::from_preset(config, preset, key_override);
        }
        if let Some(harness_preset) = find_harness_preset(raw) {
            return Self::from_harness_preset(config, harness_preset);
        }

        let base_url = normalize_or_keep_query_endpoint(raw);
        let preset = find_provider_by_url(&base_url);
        let preset_env = preset.and_then(|p| p.resolve_api_key_from_env());
        let api_key_env = preset_env
            .as_ref()
            .map(|(env, _)| (*env).to_string())
            .or_else(|| preset.and_then(|p| p.api_key_env.map(str::to_string)));
        let api_key = key_override
            .or_else(|| preset_env.map(|(_, val)| val))
            .or_else(|| {
                preset
                    .is_some_and(|p| config.provider.as_deref() == Some(p.id))
                    .then(|| config.api_key.clone())
                    .flatten()
                    .filter(|s| !s.trim().is_empty())
            });
        let wire = WireProtocol::explicit_from_endpoint_url(raw).or_else(|| preset.map(|p| p.wire));
        let same_target = preset
            .is_some_and(|p| config.provider.as_deref() == Some(p.id))
            || config
                .base_url
                .as_deref()
                .is_some_and(|u| normalize_or_keep_query_endpoint(u).eq_ignore_ascii_case(&base_url))
            || (is_local_url(&base_url) && config_targets_local_top_level(config));
        Self {
            profile: None,
            provider: preset.map(|p| p.id.to_string()),
            wire,
            label: preset.map(|p| p.label.to_string()),
            url: Some(base_url),
            api_key,
            api_key_env,
            model: preset.and_then(|p| p.default_model.map(str::to_string)),
            context_window: None,
            reasoning_effort: None,
            first_step_effort: config.first_step_effort,
            reasoning_summary: config.reasoning_summary,
            cache_warming: config.cache_warming,
            stream_idle_timeout_secs: config.stream_idle_timeout_secs,
            request_overrides: if same_target {
                config.top_level_request_overrides()
            } else {
                RequestOverrides::default()
            },
            cli_headers: BTreeMap::new(),
            external_harness: None,
            workspace_root: None,
        }
    }
}

/// Resolved (or optimistically pending) connection configuration for the TUI.
#[derive(Clone)]
pub struct Connection {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    pub available_models: Vec<ModelInfo>,
    /// Human-readable source label, e.g. `"Agent Superviser"`, `"OpenRouter"`, `"claude (Anthropic)"`.
    pub source_label: String,
    /// Active named config profile, if connected via `[profiles.<name>]`.
    pub profile: Option<String>,
    /// Canonical built-in provider preset ID, if recognized (e.g. `"openrouter"`, `"anthropic"`).
    pub provider: Option<String>,
    /// Active wire protocol (`OpenAiCompletions`, `AnthropicMessages`, or `OpenAiResponses`).
    pub wire: WireProtocol,
    /// Reasoning/thinking budget override (`Auto` leaves model/server defaults untouched).
    pub reasoning_effort: ReasoningEffort,
    /// Optional reasoning effort override used only on the first inference request of a turn.
    pub first_step_effort: Option<ReasoningEffort>,
    /// Reasoning summary verbosity for OpenAI Responses API (`Auto`, `Concise`, `Detailed`, `None`).
    pub reasoning_summary: ReasoningSummary,
    /// Optional idle prompt-cache warming mode for cloud profiles (`Off` or `Idle`).
    pub cache_warming: CacheWarmingMode,
    /// Optional SSE idle timeout override in seconds.
    pub stream_idle_timeout_secs: Option<u64>,
    /// Optional per-profile sampling (`temperature`, `top_p`) and `extra_body` overrides.
    pub request_overrides: RequestOverrides,
    /// Explicit CLI `--header` overrides pinned to this connection so config reloads preserve them
    /// without bleeding onto unrelated providers switched to later via `/provider` or `/connect`.
    pub cli_headers: BTreeMap<String, String>,
    /// Environment variable name used for auth (kept so `/config save-project` never writes raw keys).
    pub api_key_env: Option<String>,
    /// Whether the last `/v1/models` probe reached this server.
    pub reachable: bool,
    /// True while initial auto-discovery or `/connect` probe is still in flight.
    pub connecting: bool,
    /// True when this endpoint was chosen via automatic discovery (rather than an explicit
    /// profile, provider preset, CLI flag, or custom URL). Preserved so `/config save`
    /// keeps auto-detection enabled and `/provider` marks Auto-detect as active.
    pub auto_detected: bool,
    /// Optional status note if the server was unreachable, missing an API key, or had no loaded models.
    pub startup_warning: Option<String>,
    /// When set, turns are delegated to this external CLI harness subprocess instead of Entropy's
    /// native HTTP LLM loop.
    pub external_harness: Option<Box<ExternalHarnessSpec>>,
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cli_header_keys: Vec<&String> = self.cli_headers.keys().collect();
        f.debug_struct("Connection")
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() { "" } else { "<redacted>" },
            )
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("available_models_len", &self.available_models.len())
            .field("source_label", &self.source_label)
            .field("profile", &self.profile)
            .field("provider", &self.provider)
            .field("wire", &self.wire)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("first_step_effort", &self.first_step_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("cache_warming", &self.cache_warming)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("request_overrides", &self.request_overrides)
            .field("cli_header_keys", &cli_header_keys)
            .field("api_key_env", &self.api_key_env)
            .field("reachable", &self.reachable)
            .field("connecting", &self.connecting)
            .field("auto_detected", &self.auto_detected)
            .field("startup_warning", &self.startup_warning)
            .field("external_harness", &self.external_harness)
            .finish()
    }
}

impl Connection {
    /// Returns the `ModelInfo` entry for the active model, if present in `available_models`.
    pub fn active_model_info(&self) -> Option<&ModelInfo> {
        self.available_models.iter().find(|m| m.id == self.model)
    }

    /// Returns the backend-detected (or inferred) default context window for the active model.
    pub fn detected_context_window(&self) -> Option<u64> {
        self.active_model_info()
            .and_then(|m| m.context_window)
            .or_else(|| infer_context_window(&self.model))
    }

    /// Returns the maximum context window capability reported for the active model (e.g.
    /// `meta.n_ctx_train` on `llama-server`, `<arch>.context_length` on Ollama `/api/show`, or
    /// cloud model limit), if known.
    pub fn max_context_window_capability(&self) -> Option<u64> {
        self.active_model_info()
            .and_then(|m| m.max_context_window.or(m.context_window))
            .or_else(|| infer_context_window(&self.model))
    }

    /// Returns `true` when the active `context_window` differs from the backend-detected default.
    pub fn is_context_window_overridden(&self) -> bool {
        self.detected_context_window()
            .is_some_and(|det| det != self.context_window)
    }

    /// Returns `true` when connected to an Ollama server (preset or `:11434`).
    pub fn is_ollama(&self) -> bool {
        self.provider.as_deref() == Some("ollama") || models::is_ollama_url(&self.base_url)
    }

    /// Returns `true` when connected to a `llama-server` backend.
    pub fn is_llama_server(&self) -> bool {
        self.provider.as_deref() == Some("llama-server")
            || entropy::wire::cached_local_server_n_ctx(&self.base_url).is_some()
    }

    /// Returns `true` when turns are delegated to an external CLI harness backend.
    pub fn is_external_harness(&self) -> bool {
        self.external_harness.is_some()
    }

    /// Concise header badge label when an external CLI harness is active (e.g. `EXT · CLAUDE CLI`).
    pub fn external_harness_badge(&self) -> Option<String> {
        let spec = self.external_harness.as_ref()?;
        Some(match spec.kind {
            ExternalHarnessKind::Acp => {
                let bin = std::path::Path::new(&spec.command)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&spec.command);
                format!("EXT · ACP ({bin})")
            }
            ExternalHarnessKind::ClaudeCode | ExternalHarnessKind::Codex => {
                format!("EXT · {}", spec.kind.short_tag())
            }
        })
    }

    /// Creates an instant, zero-I/O optimistic connection state so the TUI launches immediately.
    pub fn pending(spec: &ConnectionSpec) -> Self {
        if let Some(ext) = spec.external_harness.clone() {
            let model = spec.model.clone().unwrap_or_else(|| "default".into());
            let context_window = spec
                .context_window
                .or_else(|| infer_context_window(&model))
                .unwrap_or(crate::harness::DEFAULT_EXTERNAL_CONTEXT_WINDOW);
            let source_label = spec
                .label
                .clone()
                .unwrap_or_else(|| ext.kind.protocol_label().to_string());
            return Self {
                base_url: String::new(),
                api_key: String::new(),
                model,
                context_window,
                available_models: Vec::new(),
                source_label,
                profile: spec.profile.clone(),
                provider: spec.provider.clone(),
                wire: WireProtocol::OpenAiCompletions,
                reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
                first_step_effort: None,
                reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
                cache_warming: CacheWarmingMode::Off,
                stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
                request_overrides: RequestOverrides::default(),
                cli_headers: BTreeMap::new(),
                api_key_env: None,
                reachable: false,
                connecting: true,
                auto_detected: false,
                startup_warning: None,
                external_harness: Some(Box::new(ext)),
            };
        }
        let base_url = spec
            .url
            .as_deref()
            .map(normalize_or_keep_query_endpoint)
            .unwrap_or_default();
        let model = spec.model.clone().unwrap_or_default();
        let context_window = spec
            .context_window
            .or_else(|| infer_context_window(&model))
            .unwrap_or(DEFAULT_CONTEXT_WINDOW);
        let source_label = spec
            .label
            .clone()
            .or_else(|| (!base_url.is_empty()).then(|| label_for_url(&base_url)))
            .unwrap_or_else(|| "local".into());
        let auto_detected = base_url.is_empty();
        Self {
            base_url,
            api_key: spec.api_key.clone().unwrap_or_default(),
            model,
            context_window,
            available_models: Vec::new(),
            source_label,
            profile: spec.profile.clone(),
            provider: spec.provider.clone(),
            wire: spec.wire.unwrap_or_default(),
            reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
            first_step_effort: spec.first_step_effort,
            reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
            cache_warming: spec.cache_warming.unwrap_or_default(),
            stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
            request_overrides: spec.request_overrides.clone(),
            cli_headers: spec.cli_headers.clone(),
            api_key_env: spec.api_key_env.clone(),
            reachable: false,
            connecting: true,
            auto_detected,
            startup_warning: None,
            external_harness: None,
        }
    }

    pub fn endpoint(&self) -> ModelEndpoint {
        ModelEndpoint {
            completions_url: endpoint_url(&self.base_url, self.wire),
            api_key: self.api_key.clone(),
            model: self.model.clone(),
            context_window: self.context_window,
            reasoning_effort: self.reasoning_effort,
            first_step_effort: self.first_step_effort,
            reasoning_summary: self.reasoning_summary,
            text_verbosity: entropy::TextVerbosity::Auto,
            wire: Some(self.wire),
            stream_idle_timeout_secs: self.stream_idle_timeout_secs,
            request_overrides: self.request_overrides.clone(),
        }
    }

    /// Effective compaction settings for this connection's profile and model, including any
    /// `[model_compaction]` override and the model's long-context price tier.
    pub fn effective_compaction(&self, config: &EntropyConfig) -> entropy::CompactionConfig {
        let url = if self.external_harness.is_some() {
            String::new()
        } else {
            endpoint_url(&self.base_url, self.wire)
        };
        config.effective_compaction_for(self.profile.as_deref(), &self.model, &url)
    }

    /// Builds a [`ModelEndpoint`] applying per-profile or global `verbosity` from `config`.
    pub fn endpoint_for_config(&self, config: &EntropyConfig) -> ModelEndpoint {
        let verbosity = self
            .profile
            .as_deref()
            .and_then(|p| config.profiles.get(p))
            .and_then(|p| p.verbosity)
            .or(config.verbosity)
            .unwrap_or_default();
        self.endpoint().with_text_verbosity(verbosity)
    }

    pub fn is_ready(&self) -> bool {
        if self.external_harness.is_some() {
            return self.reachable;
        }
        !self.base_url.trim().is_empty()
            && !self.model.trim().is_empty()
            && !self.missing_required_key()
    }

    /// True when the active connection targets a ready native HTTP LLM endpoint (not an external
    /// CLI harness).
    pub fn has_native_endpoint(&self) -> bool {
        self.external_harness.is_none() && self.is_ready()
    }

    /// True if this connection points at a known non-local API endpoint that requires a missing API key.
    pub fn missing_required_key(&self) -> bool {
        if self.external_harness.is_some() {
            return false;
        }
        self.api_key.trim().is_empty()
            && self.api_key_env.is_some()
            && !self.request_overrides.has_auth_header()
    }

    /// Refreshes endpoint override fields (`request_overrides`, `cache_warming`,
    /// `reasoning_summary`, `first_step_effort`, `stream_idle_timeout_secs`, and optionally
    /// `reasoning_effort`) from `config` for this active connection without bleeding an unrelated
    /// default `[profiles.<name>]` or another endpoint's `[headers]`/`[extra_body]` into this
    /// connection.
    pub fn apply_config_overrides(
        &mut self,
        config: &EntropyConfig,
        cli_stream_idle_timeout_secs: Option<u64>,
        update_reasoning_effort: bool,
        merge_only: bool,
    ) {
        let ConfigConnectionFields {
            cache_warming,
            reasoning_summary,
            first_step_effort,
            stream_idle_timeout_secs,
            reasoning_effort,
            request_overrides,
        } = self.config_connection_fields(config);


        let effective_timeout = cli_stream_idle_timeout_secs.or(stream_idle_timeout_secs);
        if merge_only {
            if let Some(cw) = cache_warming {
                self.cache_warming = cw;
            }
            if let Some(rs) = reasoning_summary {
                self.reasoning_summary = rs;
            }
            if let Some(fe) = first_step_effort {
                self.first_step_effort = Some(fe);
            }
            if let Some(secs) = effective_timeout {
                self.stream_idle_timeout_secs = Some(secs);
            }
            if !request_overrides.is_empty() {
                self.request_overrides.merge_from(&request_overrides);
            }
        } else {
            self.cache_warming = cache_warming.unwrap_or_default();
            self.reasoning_summary = reasoning_summary.unwrap_or_default();
            self.first_step_effort = first_step_effort;
            self.stream_idle_timeout_secs = effective_timeout;
            self.request_overrides = request_overrides;
        }
        // Re-apply explicit CLI `--header` overrides pinned to this connection so `/config edit`,
        // `/cd`, `/trust`, and ACP secondary-`cwd` reloads never drop them.
        for (k, v) in &self.cli_headers {
            self.request_overrides.headers.insert(k.clone(), v.clone());
        }
        if update_reasoning_effort && let Some(re) = reasoning_effort {
            self.reasoning_effort = re;
        }
    }

    /// Reasoning effort `config` sets for this connection (active profile first, then the
    /// top-level key), i.e. what [`Self::apply_config_overrides`] would apply.
    pub fn config_reasoning_effort(&self, config: &EntropyConfig) -> Option<ReasoningEffort> {
        self.config_connection_fields(config).reasoning_effort
    }

    /// Resolves the per-connection override fields `config` provides for this connection.
    fn config_connection_fields(&self, config: &EntropyConfig) -> ConfigConnectionFields {
        let (
            cache_warming,
            reasoning_summary,
            first_step_effort,
            stream_idle_timeout_secs,
            reasoning_effort,
            request_overrides,
        ) = if let Some(active_profile) = self.profile.as_deref() {
            if config.profiles.contains_key(active_profile)
                || find_provider_preset(active_profile).is_some()
            {
                let profile_arg = (config.profile.as_deref().map(str::trim)
                    != Some(active_profile.trim()))
                .then_some(active_profile);
                let resolved = config.resolve_endpoint(profile_arg, None);
                (
                    resolved.cache_warming,
                    resolved.reasoning_summary,
                    resolved.first_step_effort,
                    resolved.stream_idle_timeout_secs,
                    resolved.reasoning_effort,
                    resolved.request_overrides,
                )
            } else {
                (
                    config.cache_warming,
                    config.reasoning_summary,
                    config.first_step_effort,
                    config.stream_idle_timeout_secs,
                    config.reasoning_effort,
                    RequestOverrides::default(),
                )
            }
        } else {
            let matches_top_level_endpoint = config.profile.is_none()
                && (config
                    .provider
                    .as_deref()
                    .is_some_and(|p| self.provider.as_deref() == Some(p))
                    || config.base_url.as_deref().is_some_and(|u| {
                        normalize_or_keep_query_endpoint(u).eq_ignore_ascii_case(&self.base_url)
                    })
                    || (is_local_url(&self.base_url) && config_targets_local_top_level(config)));
            (
                config.cache_warming,
                config.reasoning_summary,
                config.first_step_effort,
                config.stream_idle_timeout_secs,
                config.reasoning_effort,
                if matches_top_level_endpoint {
                    config.top_level_request_overrides()
                } else {
                    RequestOverrides::default()
                },
            )
        };
        ConfigConnectionFields {
            cache_warming,
            reasoning_summary,
            first_step_effort,
            stream_idle_timeout_secs,
            reasoning_effort,
            request_overrides,
        }
    }
}

/// Per-connection fields resolved from config by [`Connection::config_connection_fields`].
struct ConfigConnectionFields {
    cache_warming: Option<CacheWarmingMode>,
    reasoning_summary: Option<ReasoningSummary>,
    first_step_effort: Option<ReasoningEffort>,
    stream_idle_timeout_secs: Option<u64>,
    reasoning_effort: Option<ReasoningEffort>,
    request_overrides: RequestOverrides,
}

/// Resolves a [`ConnectionSpec`] asynchronously (external harness probe, explicit URL/provider/profile, or fast local probe).
pub async fn resolve_connection_spec(spec: ConnectionSpec) -> Connection {
    resolve_connection_spec_with_tools(spec).await.0
}

/// Variant of [`resolve_connection_spec`] that also returns any live external-harness tools
/// discovered during the startup/provider probe so the caller can populate `ExternalHarnessRuntime`.
pub async fn resolve_connection_spec_with_tools(
    spec: ConnectionSpec,
) -> (Connection, Vec<crate::harness::ExternalToolInfo>) {
    if let Some(ext) = spec.external_harness.clone() {
        let probe =
            crate::harness::probe_external_harness(&ext, spec.workspace_root.as_deref()).await;
        let model = spec
            .model
            .filter(|s| !s.trim().is_empty())
            .or(probe.default_model)
            .unwrap_or_else(|| "default".to_string());
        let ctx = spec
            .context_window
            .or_else(|| {
                probe
                    .models
                    .iter()
                    .find(|m| m.id == model)
                    .and_then(|m| m.context_window)
            })
            .or_else(|| infer_context_window(&model))
            .unwrap_or(crate::harness::DEFAULT_EXTERNAL_CONTEXT_WINDOW);
        let source_label = spec
            .label
            .unwrap_or_else(|| ext.kind.protocol_label().to_string());
        let conn = Connection {
            base_url: String::new(),
            api_key: String::new(),
            model,
            context_window: ctx,
            available_models: probe.models,
            source_label,
            profile: spec.profile,
            provider: spec.provider,
            wire: WireProtocol::OpenAiCompletions,
            reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
            first_step_effort: None,
            reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
            cache_warming: CacheWarmingMode::Off,
            stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
            request_overrides: RequestOverrides::default(),
            cli_headers: BTreeMap::new(),
            api_key_env: None,
            reachable: probe.installed,
            connecting: false,
            auto_detected: false,
            startup_warning: probe.warning,
            external_harness: Some(Box::new(ext)),
        };
        return (conn, probe.tools);
    }
    (resolve_http_connection_spec(spec).await, Vec::new())
}

async fn resolve_http_connection_spec(spec: ConnectionSpec) -> Connection {

    if let Some(raw_url) = spec.url.filter(|s| !s.trim().is_empty()) {
        let base_url = normalize_or_keep_query_endpoint(&raw_url);
        let preset = spec
            .provider
            .as_deref()
            .and_then(find_provider_preset)
            .or_else(|| find_provider_by_url(&base_url));
        let is_local = preset.map(|p| p.is_local).unwrap_or_else(|| is_local_url(&base_url));

        let api_key = spec
            .api_key
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                if is_local_superviser_url(&base_url) {
                    read_superviser_local_key()
                } else if is_local_unsloth_url(&base_url) {
                    read_unsloth_env_key()
                } else {
                    None
                }
            })
            .unwrap_or_default();

        let label = spec.label.unwrap_or_else(|| label_for_url(&base_url));
        let wire = spec
            .wire
            .or_else(|| preset.map(|p| p.wire))
            .unwrap_or_default();
        let reasoning_effort = spec.reasoning_effort.unwrap_or_default();
        let first_step_effort = spec.first_step_effort;
        let reasoning_summary = spec.reasoning_summary.unwrap_or_default();
        let cache_warming = spec.cache_warming.unwrap_or_default();
        let stream_idle_timeout_secs = spec.stream_idle_timeout_secs;
        let request_overrides = spec.request_overrides;
        let cli_headers = spec.cli_headers;

        // If a cloud provider preset needs an API key and none is set (nor a custom auth header
        // such as `cf-aig-authorization` / `Authorization` / `x-api-key`), return fast with a clear hint.
        if !is_local
            && api_key.trim().is_empty()
            && !request_overrides.has_auth_header()
            && let Some(env_name) = &spec.api_key_env
        {
            let model = spec.model.unwrap_or_default();
            let ctx = spec
                .context_window
                .or_else(|| infer_context_window(&model))
                .unwrap_or(DEFAULT_CONTEXT_WINDOW);
            return Connection {
                base_url,
                api_key,
                model,
                context_window: ctx,
                available_models: Vec::new(),
                source_label: label.clone(),
                profile: spec.profile,
                provider: spec.provider,
                wire,
                reasoning_effort,
                first_step_effort,
                reasoning_summary,
                cache_warming,
                stream_idle_timeout_secs,
                request_overrides,
                cli_headers,
                api_key_env: spec.api_key_env.clone(),
                reachable: false,
                connecting: false,
                auto_detected: false,
                startup_warning: Some(format!(
                    "{label} requires an API key. Export `{env_name}` in your shell, or run `/connect {} <api-key>`.",
                    preset.map(|p| p.id).unwrap_or("openai")
                )),
                external_harness: None,
            };
        }

        let timeout = if is_local {
            Duration::from_millis(1_500)
        } else {
            Duration::from_secs(4)
        };
        return finalize_connection(
            base_url,
            api_key,
            spec.model,
            spec.context_window,
            label,
            spec.profile,
            spec.provider.or_else(|| preset.map(|p| p.id.to_string())),
            wire,
            reasoning_effort,
            first_step_effort,
            reasoning_summary,
            cache_warming,
            stream_idle_timeout_secs,
            request_overrides,
            cli_headers,
            spec.api_key_env,
            timeout,
        )
        .await;
    }

    // Fast priority-aware parallel local server discovery:
    // returns as soon as the highest-priority reachable server with models responds instead of
    // waiting for lower-priority ports to time out.
    let probe_timeout = Duration::from_millis(500);
    let superviser_key = spec
        .api_key
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(read_superviser_local_key)
        .unwrap_or_default();
    let unsloth_fallback_key = spec
        .api_key
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(read_unsloth_env_key)
        .unwrap_or_default();
    let generic_key = spec.api_key.unwrap_or_default();

    let mut candidates: Vec<(&'static str, &'static str, String, &'static str)> = vec![
        ("superviser", "http://127.0.0.1:8787/v1", superviser_key.clone(), "Agent Superviser"),
        ("llama-server", "http://127.0.0.1:8080/v1", generic_key.clone(), "llama-server"),
        ("lmstudio", "http://127.0.0.1:1234/v1", generic_key.clone(), "LM Studio"),
        ("ollama", "http://127.0.0.1:11434/v1", generic_key.clone(), "Ollama"),
        ("omlx", "http://127.0.0.1:8000/v1", generic_key.clone(), "oMLX"),
        // Probe :8888 unauthenticated first so we never send UNSLOTH_API_KEY to unrelated
        // local services (e.g. Jupyter Notebook) on port 8888.
        ("unsloth", "http://127.0.0.1:8888/v1", generic_key, "Unsloth Studio"),
    ];

    let total = candidates.len();
    let probe_headers = spec.request_overrides.headers.clone();
    let mut probes: tokio::task::JoinSet<(usize, anyhow::Result<Vec<ModelInfo>>, Option<String>)> =
        tokio::task::JoinSet::new();
    for (idx, (prov_id, base, key, _)) in candidates.iter().enumerate() {
        let prov_id = *prov_id;
        let base = (*base).to_string();
        let key = key.clone();
        let fallback_key = (prov_id == "unsloth" && key.is_empty() && !unsloth_fallback_key.is_empty())
            .then(|| unsloth_fallback_key.clone());
        let headers = probe_headers.clone();
        probes.spawn(async move {
            let res = models::fetch_models_for_wire_with_headers_and_timeout(
                &base,
                &key,
                Some(WireProtocol::OpenAiCompletions),
                &headers,
                probe_timeout,
            )
            .await;
            if let Err(ref err) = res
                && let Some(ref auth_key) = fallback_key
                && format!("{err:#}").contains("401")
            {
                let retry = models::fetch_models_for_wire_with_headers_and_timeout(
                    &base,
                    auth_key,
                    Some(WireProtocol::OpenAiCompletions),
                    &headers,
                    probe_timeout,
                )
                .await;
                return (idx, retry, Some(auth_key.clone()));
            }
            (idx, res, None)
        });
    }

    let mut settled: Vec<Option<anyhow::Result<Vec<ModelInfo>>>> = (0..total).map(|_| None).collect();

    while let Some(joined) = probes.join_next().await {
        let Ok((idx, res, used_key)) = joined else {
            continue;
        };
        if let Some(auth_key) = used_key {
            candidates[idx].2 = auth_key;
        }
        settled[idx] = Some(res);

        // Check if the highest-priority prefix has a winner with at least one model!
        let mut winner: Option<usize> = None;
        for (i, slot) in settled.iter().enumerate() {
            match slot {
                None => break, // Higher-priority probe still in flight.
                Some(Ok(found)) if !found.is_empty() => {
                    winner = Some(i);
                    break;
                }
                Some(_) => continue,
            }
        }
        if let Some(i) = winner {
            probes.abort_all();
            let (prov_id, base, key, label) = &candidates[i];
            let mut found = settled[i].take().unwrap().unwrap();
            let picked = pick_model(spec.model.as_deref(), &found);
            if *prov_id == "ollama" && !picked.is_empty() {
                enrich_ollama_model_info(base, key, &picked, &mut found).await;
            }
            let ctx = spec
                .context_window
                .or_else(|| {
                    found
                        .iter()
                        .find(|m| m.id == picked)
                        .and_then(|m| m.context_window)
                })
                .or_else(|| infer_context_window(&picked))
                .unwrap_or(DEFAULT_CONTEXT_WINDOW);
            let startup_warning = tool_support_notice(base, &picked);
            return Connection {
                base_url: (*base).to_string(),
                api_key: key.clone(),
                model: picked,
                context_window: ctx,
                available_models: found,
                source_label: (*label).to_string(),
                profile: spec.profile,
                provider: Some((*prov_id).to_string()),
                wire: WireProtocol::OpenAiCompletions,
                reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
                first_step_effort: spec.first_step_effort,
                reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
                cache_warming: spec.cache_warming.unwrap_or_default(),
                stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
                request_overrides: spec.request_overrides,
                cli_headers: spec.cli_headers,
                api_key_env: None,
                reachable: true,
                connecting: false,
                auto_detected: true,
                startup_warning,
                external_harness: None,
            };
        }
    }

    // No server had loaded models — check if any local server was reachable at all.
    for (i, slot) in settled.into_iter().enumerate() {
        if let Some(Ok(_)) = slot {
            let (prov_id, base, key, label) = &candidates[i];
            return Connection {
                base_url: (*base).to_string(),
                api_key: key.clone(),
                model: spec.model.unwrap_or_default(),
                context_window: spec.context_window.unwrap_or(DEFAULT_CONTEXT_WINDOW),
                available_models: Vec::new(),
                source_label: (*label).to_string(),
                profile: spec.profile,
                provider: Some((*prov_id).to_string()),
                wire: WireProtocol::OpenAiCompletions,
                reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
                first_step_effort: spec.first_step_effort,
                reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
                cache_warming: spec.cache_warming.unwrap_or_default(),
                stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
                request_overrides: spec.request_overrides,
                cli_headers: spec.cli_headers,
                api_key_env: None,
                reachable: true,
                connecting: false,
                auto_detected: true,
                startup_warning: Some(format!(
                    "Connected to {label} ({base}), but no model is loaded yet. Load a model and press {} (or `/provider` to switch to an API model).",
                    crate::ui::ALT_M_LABEL,
                )),
                external_harness: None,
            };
        }
    }

    // If no local server is running, check for exported cloud API keys so cloud users connect out
    // of the box instead of landing offline. Prioritize flagship providers first, then remaining
    // dedicated cloud presets (skipping `github-models` so a developer's `GITHUB_TOKEN` for git/gh
    // doesn't unexpectedly auto-connect without explicit selection). Prefer the first reachable
    // provider; if all exported keys fail discovery (e.g. expired key), surface the first failure
    // warning instead of masking it as a successful auto-connect.
    let priority_ids = ["anthropic", "openai", "gemini", "openrouter"];
    let cloud_candidates: Vec<(&'static entropy::ProviderPreset, &'static str, String)> = priority_ids
        .into_iter()
        .filter_map(entropy::find_provider_preset)
        .chain(
            entropy::BUILTIN_PROVIDERS
                .iter()
                .filter(|p| !p.is_local && p.id != "github-models" && !priority_ids.contains(&p.id)),
        )
        .filter_map(|preset| {
            preset
                .resolve_api_key_from_env()
                .map(|(env_var, key)| (preset, env_var, key))
        })
        .collect();
    if !cloud_candidates.is_empty() {
        let mut join_set = tokio::task::JoinSet::new();
        for (idx, (preset, env_var, key)) in cloud_candidates.into_iter().enumerate() {
            let model = spec
                .model
                .clone()
                .or_else(|| preset.default_model.map(str::to_string));
            let context_window = spec.context_window;
            let profile = spec.profile.clone();
            let reasoning_effort = spec.reasoning_effort.unwrap_or_default();
            let first_step_effort = spec.first_step_effort;
            let reasoning_summary = spec.reasoning_summary.unwrap_or_default();
            let cache_warming = spec.cache_warming.unwrap_or_default();
            let stream_idle_timeout_secs = spec.stream_idle_timeout_secs;
            let cli_headers = spec.cli_headers.clone();
            join_set.spawn(async move {
                let request_overrides = RequestOverrides {
                    headers: cli_headers.clone(),
                    ..Default::default()
                };
                let mut conn = finalize_connection(
                    preset.base_url.to_string(),
                    key,
                    model,
                    context_window,
                    preset.label.to_string(),
                    profile,
                    Some(preset.id.to_string()),
                    preset.wire,
                    reasoning_effort,
                    first_step_effort,
                    reasoning_summary,
                    cache_warming,
                    stream_idle_timeout_secs,
                    request_overrides,
                    cli_headers,
                    Some(env_var.to_string()),
                    Duration::from_secs(5),
                )
                .await;
                conn.auto_detected = true;
                if conn.reachable {
                    conn.startup_warning = Some(format!(
                        "No local server found; auto-connected to {} via `{env_var}` (press {} to switch).",
                        preset.label,
                        crate::ui::ALT_P_LABEL,
                    ));
                }
                (idx, conn)
            });
        }
        let total = join_set.len();
        let mut settled: Vec<Option<Connection>> = (0..total).map(|_| None).collect();
        let mut next_priority = 0usize;
        while let Some(res) = join_set.join_next().await {
            if let Ok((idx, conn)) = res {
                settled[idx] = Some(conn);
                while next_priority < total && settled[next_priority].is_some() {
                    if settled[next_priority].as_ref().is_some_and(|c| c.reachable) {
                        join_set.abort_all();
                        return settled[next_priority].take().unwrap();
                    }
                    next_priority += 1;
                }
            }
        }
        if let Some(conn) = settled.into_iter().flatten().next() {
            return conn;
        }
    }

    // Fallback: open cleanly even if no local server is running yet.
    Connection {
        base_url: String::new(),
        api_key: String::new(),
        model: spec.model.unwrap_or_default(),
        context_window: spec.context_window.unwrap_or(DEFAULT_CONTEXT_WINDOW),
        available_models: Vec::new(),
        source_label: "offline".into(),
        profile: spec.profile,
        provider: None,
        wire: WireProtocol::OpenAiCompletions,
        reasoning_effort: spec.reasoning_effort.unwrap_or_default(),
        first_step_effort: spec.first_step_effort,
        reasoning_summary: spec.reasoning_summary.unwrap_or_default(),
        cache_warming: spec.cache_warming.unwrap_or_default(),
        stream_idle_timeout_secs: spec.stream_idle_timeout_secs,
        request_overrides: spec.request_overrides,
        cli_headers: spec.cli_headers,
        api_key_env: None,
        reachable: false,
        connecting: false,
        auto_detected: true,
        startup_warning: Some(format!(
            "No local model server detected (probed :8787, :8080, :1234, :11434, :8000, :8888). Start a local server and run `/connect`, or press {} (`/provider`) to use an API provider.",
            crate::ui::ALT_P_LABEL,
        )),
        external_harness: None,
    }
}

#[allow(clippy::too_many_arguments)]
async fn finalize_connection(
    base_url: String,
    api_key: String,
    model_arg: Option<String>,
    context_arg: Option<u64>,
    source_label: String,
    profile: Option<String>,
    provider: Option<String>,
    wire: WireProtocol,
    reasoning_effort: ReasoningEffort,
    first_step_effort: Option<ReasoningEffort>,
    reasoning_summary: ReasoningSummary,
    cache_warming: CacheWarmingMode,
    stream_idle_timeout_secs: Option<u64>,
    request_overrides: RequestOverrides,
    cli_headers: BTreeMap<String, String>,
    api_key_env: Option<String>,
    timeout: Duration,
) -> Connection {
    match models::fetch_models_for_wire_with_headers_and_timeout(
        &base_url,
        &api_key,
        Some(wire),
        &request_overrides.headers,
        timeout,
    )
    .await
    {
        Ok(mut found) => {
            let picked = pick_model(model_arg.as_deref(), &found);
            let is_ollama =
                provider.as_deref() == Some("ollama") || models::is_ollama_url(&base_url);
            if is_ollama && !picked.is_empty() {
                enrich_ollama_model_info(&base_url, &api_key, &picked, &mut found).await;
            }
            let ctx = context_arg
                .or_else(|| {
                    found
                        .iter()
                        .find(|m| m.id == picked)
                        .and_then(|m| m.context_window)
                })
                .or_else(|| infer_context_window(&picked))
                .unwrap_or(DEFAULT_CONTEXT_WINDOW);
            let warning = if picked.is_empty() {
                Some(format!(
                    "Connected to {base_url}, but `/v1/models` returned no loaded models. Load a model and run `/model`."
                ))
            } else {
                tool_support_notice(&base_url, &picked)
            };
            Connection {
                base_url,
                api_key,
                model: picked,
                context_window: ctx,
                available_models: found,
                source_label,
                profile,
                provider,
                wire,
                reasoning_effort,
                first_step_effort,
                reasoning_summary,
                cache_warming,
                stream_idle_timeout_secs,
                request_overrides,
                cli_headers,
                api_key_env,
                reachable: true,
                connecting: false,
                auto_detected: false,
                startup_warning: warning,
                external_harness: None,
            }
        }
        Err(err) => {
            let model = model_arg.unwrap_or_default();
            let ctx = context_arg
                .or_else(|| infer_context_window(&model))
                .unwrap_or(DEFAULT_CONTEXT_WINDOW);
            let warning = if !model.is_empty() && !is_local_url(&base_url) {
                // Some API proxies disable `/v1/models` while completions still work.
                Some(format!(
                    "Couldn't list models from {base_url} ({err:#}), keeping `{model}`. You can still send prompts or run `/provider`."
                ))
            } else {
                Some(format!(
                    "Server at {base_url} is unreachable ({err:#}). Start it, run `/connect` to scan local servers, or press {} (`/provider`).",
                    crate::ui::ALT_P_LABEL,
                ))
            };
            Connection {
                base_url,
                api_key,
                model,
                context_window: ctx,
                available_models: Vec::new(),
                source_label,
                profile,
                provider,
                wire,
                reasoning_effort,
                first_step_effort,
                reasoning_summary,
                cache_warming,
                stream_idle_timeout_secs,
                request_overrides,
                cli_headers,
                api_key_env,
                reachable: false,
                connecting: false,
                auto_detected: false,
                startup_warning: warning,
                external_harness: None,
            }
        }
    }
}

async fn enrich_ollama_model_info(
    base_url: &str,
    api_key: &str,
    model_id: &str,
    found: &mut [ModelInfo],
) {
    let Some((configured_ctx, max_ctx)) =
        models::probe_ollama_model_context(base_url, api_key, model_id).await
    else {
        return;
    };
    if let Some(entry) = found.iter_mut().find(|m| m.id == model_id) {
        if let Some(max_c) = max_ctx {
            entry.max_context_window = Some(entry.max_context_window.map_or(max_c, |m| m.max(max_c)));
        }
        // Only fill `context_window` from Modelfile `num_ctx` (or model capability) when `/api/ps`
        // didn't already report an active loaded context length, or when Modelfile `num_ctx` is set.
        if entry.context_window.is_none() || entry.context_window == infer_context_window(&entry.id) {
            if let Some(cfg_c) = configured_ctx {
                entry.context_window = Some(cfg_c);
            } else if entry.context_window.is_none() {
                entry.context_window = max_ctx;
            }
        }
    }
}

fn is_local_url(base_url: &str) -> bool {
    entropy::is_local_url(base_url)
}

/// One-time notice when the local server reports that `model`'s chat template lacks native tool
/// calling (read from the `/props` or `/api/show` payloads fetched while connecting).
fn tool_support_notice(base_url: &str, model: &str) -> Option<String> {
    if model.is_empty() {
        return None;
    }
    entropy::wire::take_local_tool_support_notice(base_url, model)
}

/// Extracts the validated authority (`host[:port]`) of an `http`/`https` URL, rejecting
/// control characters, backslash authority confusion, and `@` userinfo credentials.
fn extract_strict_url_authority(base_url: &str, require_https: bool) -> Option<&str> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return None;
    }
    let after_scheme = if require_https {
        trimmed.strip_prefix("https://")?
    } else {
        trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))?
    };
    let authority = after_scheme
        .split(['/', '\\', '?', '#'])
        .next()
        .unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    Some(authority)
}

/// Returns `true` only for HTTPS requests targeting `api.openai.com` without URL userinfo.
pub(crate) fn is_openai_cloud_host(base_url: &str) -> bool {
    let Some(authority) = extract_strict_url_authority(base_url, true) else {
        return false;
    };
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim_end_matches('.');
    host.eq_ignore_ascii_case("api.openai.com")
}

fn label_for_url(base_url: &str) -> String {
    if let Some(preset) = find_provider_by_url(base_url) {
        return preset.label.to_string();
    }
    if base_url.contains(":8787") {
        "Agent Superviser".into()
    } else if base_url.contains(":8080") {
        "llama-server".into()
    } else if base_url.contains(":1234") {
        "LM Studio".into()
    } else if base_url.contains(":11434") {
        "Ollama".into()
    } else if base_url.contains(":8000") {
        "oMLX".into()
    } else if base_url.contains(":8888") {
        "Unsloth Studio".into()
    } else {
        "configured".into()
    }
}

fn is_local_unsloth_url(base_url: &str) -> bool {
    let Some(authority) = extract_strict_url_authority(base_url, false) else {
        return false;
    };
    authority.eq_ignore_ascii_case("127.0.0.1:8888")
        || authority.eq_ignore_ascii_case("localhost:8888")
        || authority.eq_ignore_ascii_case("[::1]:8888")
}

fn read_unsloth_env_key() -> Option<String> {
    if let Some(val) = std::env::var("UNSLOTH_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
    {
        return Some(val);
    }
    // Opportunistically read a local Unsloth Studio session key file when present,
    // refusing symlinks and bounding file size.
    let base = directories::BaseDirs::new()?;
    for candidate in [
        base.home_dir().join(".unsloth").join("api_key"),
        base.config_dir().join("unsloth").join("api_key"),
    ] {
        let Ok(meta) = std::fs::symlink_metadata(&candidate) else {
            continue;
        };
        if !meta.file_type().is_file() || meta.len() > 4096 {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&candidate) else {
            continue;
        };
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let val = trimmed
                .strip_prefix("UNSLOTH_API_KEY=")
                .unwrap_or(trimmed)
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            if !val.is_empty() && !val.chars().any(char::is_control) {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn pick_model(requested: Option<&str>, available: &[ModelInfo]) -> String {
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return req.to_string();
    }
    available
        .iter()
        .find(|m| m.load_status == Some(ModelLoadStatus::Loaded))
        .or_else(|| available.first())
        .map(|m| m.id.clone())
        .unwrap_or_default()
}

/// Returns `true` only when `base_url`'s actual authority (scheme + host + port, with no userinfo,
/// backslash authority confusion, or control characters) points to a local Agent Superviser
/// listener (`127.0.0.1:8787`, `localhost:8787`, or `[::1]:8787`).
fn is_local_superviser_url(base_url: &str) -> bool {
    let Some(authority) = extract_strict_url_authority(base_url, false) else {
        return false;
    };
    authority.eq_ignore_ascii_case("127.0.0.1:8787")
        || authority.eq_ignore_ascii_case("localhost:8787")
        || authority.eq_ignore_ascii_case("[::1]:8787")
}

/// Returns `true` only when top-level `config` targets a local endpoint (no active profile,
/// no non-local provider preset, and no non-local `base_url`) so cloud `[headers]` / `[extra_body]`
/// never leak onto local auto-discovered servers or local presets.
fn config_targets_local_top_level(config: &EntropyConfig) -> bool {
    config.profile.is_none()
        && config
            .provider
            .as_deref()
            .is_none_or(|id| find_provider_preset(id).is_some_and(|p| p.is_local))
        && config.base_url.as_deref().is_none_or(is_local_url)
}

/// Preserves endpoint URLs that include required query parameters (e.g. Azure OpenAI
/// `.../deployments/gpt4?api-version=...` or `.../chat/completions?api-version=...`), while
/// normalizing ordinary base URLs normally.
fn normalize_or_keep_query_endpoint(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some((path, query)) = trimmed.split_once('?') {
        if WireProtocol::explicit_from_endpoint_url(trimmed).is_some() {
            trimmed.to_string()
        } else {
            let norm_path = models::normalize_base_url(path);
            format!("{norm_path}?{query}")
        }
    } else {
        models::normalize_base_url(trimmed)
    }
}

/// Opportunistically reads Agent Superviser's local API key file if present on this machine.
fn read_superviser_local_key() -> Option<String> {
    let dirs = directories::ProjectDirs::from("me", "aagedal", "AgentSuperviser")?;
    let key_path = dirs.data_dir().join("keys").join("local-api-key");
    let raw = std::fs::read_to_string(key_path).ok()?;
    let key = raw.trim();
    (!key.is_empty()).then(|| key.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_local_superviser_url_rejects_userinfo_and_backslash_parser_differentials() {
        assert!(is_local_superviser_url("http://127.0.0.1:8787/v1"));
        assert!(is_local_superviser_url("http://localhost:8787/v1"));
        assert!(is_local_superviser_url("http://[::1]:8787/v1"));
        assert!(!is_local_superviser_url(r"http://attacker.example\@127.0.0.1:8787/v1"));
        assert!(!is_local_superviser_url("http://user@127.0.0.1:8787/v1"));
        assert!(!is_local_superviser_url("https://evil.example/127.0.0.1:8787/v1"));
    }

    #[test]
    fn explicit_chat_completions_url_and_azure_query_params_are_preserved() {
        let spec = ConnectionSpec::from_cli_and_config(
            &EntropyConfig::default(),
            None,
            None,
            Some("https://api.openai.com/v1/chat/completions".into()),
            Some("sk-test".into()),
            None,
            None,
            None,
        );
        assert_eq!(spec.wire, Some(WireProtocol::OpenAiCompletions));
        assert_eq!(
            Connection::pending(&spec).endpoint().completions_url,
            "https://api.openai.com/v1/chat/completions"
        );

        let azure_url = "https://my.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01";
        let cfg = EntropyConfig {
            base_url: Some(azure_url.into()),
            api_key: Some("k".into()),
            model: Some("gpt-4o".into()),
            ..Default::default()
        };
        let azure_spec = ConnectionSpec::from_cli_and_config(
            &cfg, None, None, None, None, None, None, None,
        );
        assert_eq!(azure_spec.wire, Some(WireProtocol::OpenAiCompletions));
        assert_eq!(
            Connection::pending(&azure_spec).endpoint().completions_url,
            azure_url
        );
    }

    #[test]
    fn switching_to_cloud_url_or_preset_does_not_leak_local_context_or_extra_body() {
        let mut cfg = EntropyConfig {
            base_url: Some("http://127.0.0.1:8080/v1".into()),
            context_window: Some(16_384),
            ..Default::default()
        };
        cfg.extra_body
            .insert("min_p".into(), serde_json::json!(0.05));

        let url_spec = ConnectionSpec::from_cli_and_config(
            &cfg,
            None,
            None,
            Some("https://api.openai.com/v1".into()),
            Some("sk-test".into()),
            None,
            None,
            None,
        );
        assert_eq!(url_spec.context_window, None);
        assert!(url_spec.request_overrides.is_empty());

        let preset = entropy::find_provider_preset("anthropic").unwrap();
        let preset_spec = ConnectionSpec::from_preset(&cfg, preset, Some("sk-ant".into()));
        assert!(preset_spec.request_overrides.is_empty());
    }

    #[test]
    fn cloud_headers_do_not_leak_across_endpoints_or_into_local_connections() {
        let mut cloud_cfg = EntropyConfig {
            provider: Some("openrouter".into()),
            ..Default::default()
        };
        cloud_cfg
            .headers
            .insert("cf-aig-authorization".into(), "Bearer corp-secret-123".into());
        cloud_cfg
            .extra_body
            .insert("provider".into(), serde_json::json!({"order": ["Anthropic"]}));

        // 1. Switching to local preset / raw local URL / AutoLocal must NOT inherit cloud headers.
        let ollama = entropy::find_provider_preset("ollama").unwrap();
        assert!(
            ConnectionSpec::from_preset(&cloud_cfg, ollama, None)
                .request_overrides
                .is_empty()
        );
        assert!(
            ConnectionSpec::from_connect_target(&cloud_cfg, Some("http://127.0.0.1:8080"), None)
                .request_overrides
                .is_empty()
        );
        assert!(
            ConnectionSpec::from_connect_target(&cloud_cfg, Some("local"), None)
                .request_overrides
                .is_empty()
        );
        assert!(
            ConnectionSpec::from_provider_target(
                &cloud_cfg,
                &crate::state::ProviderTarget::AutoLocal,
            )
            .request_overrides
            .is_empty()
        );

        // 2. `apply_config_overrides` on an unrelated non-profile endpoint (e.g. Anthropic) must
        //    NOT copy top-level OpenRouter headers onto it.
        let anthropic_spec = ConnectionSpec::from_connect_target(
            &EntropyConfig::default(),
            Some("anthropic"),
            Some("sk-ant-test"),
        );
        let mut anthropic_conn = Connection::pending(&anthropic_spec);
        anthropic_conn.apply_config_overrides(&cloud_cfg, None, false, false);
        assert!(anthropic_conn.request_overrides.headers.is_empty());
        assert!(anthropic_conn.request_overrides.extra_body.is_empty());

        // 3. `apply_config_overrides` on a stale workspace profile absent from `cloud_cfg` must
        //    not fall through to Step 3 top-level headers.
        let mut stale_prof = anthropic_conn.clone();
        stale_prof.profile = Some("deleted_workspace_profile".into());
        stale_prof.apply_config_overrides(&cloud_cfg, None, false, false);
        assert!(stale_prof.request_overrides.headers.is_empty());
    }

    #[test]
    fn azure_base_url_preserves_query_params_and_gateway_auth_header_satisfies_key_check() {
        let azure_base = "https://myres.openai.azure.com/openai/deployments/gpt4?api-version=2024-06-01";
        let normalized = normalize_or_keep_query_endpoint(azure_base);
        assert!(
            normalized.ends_with("?api-version=2024-06-01"),
            "query string must be preserved: {normalized}"
        );
        assert_eq!(
            entropy::endpoint_url(&normalized, WireProtocol::OpenAiCompletions),
            "https://myres.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"
        );

        let mut cfg = EntropyConfig::default();
        let mut prof = entropy::ProfileConfig {
            provider: Some("anthropic".into()),
            base_url: Some("https://gateway.ai.cloudflare.com/v1/acct/gw/anthropic".into()),
            model: Some("claude-sonnet-4-5".into()),
            ..Default::default()
        };
        prof.headers
            .insert("cf-aig-authorization".into(), "Bearer cf-byok-token".into());
        cfg.profiles.insert("cf-claude".into(), prof);

        let spec = ConnectionSpec::from_cli_and_config(
            &cfg,
            Some("cf-claude".into()),
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let mut conn = Connection::pending(&spec);
        conn.api_key.clear();
        conn.api_key_env = Some("ANTHROPIC_API_KEY".into());
        assert!(
            !conn.missing_required_key(),
            "configured auth header must satisfy key requirement for gateway BYOK profiles"
        );
        assert!(conn.is_ready());
    }

    #[test]
    fn apply_config_overrides_preserves_cli_headers_without_leaking_across_providers() {
        let mut cli_hdrs = BTreeMap::new();
        cli_hdrs.insert("X-Gateway-Auth".into(), "secret-cli-token".into());
        let spec = ConnectionSpec::from_cli_and_config(
            &EntropyConfig::default(),
            None,
            None,
            Some("https://gateway.example.com/v1".into()),
            None,
            Some("qwen3".into()),
            None,
            None,
        )
        .with_header_overrides(cli_hdrs);
        let mut conn = Connection::pending(&spec);
        assert_eq!(
            conn.request_overrides
                .headers
                .get("X-Gateway-Auth")
                .map(String::as_str),
            Some("secret-cli-token")
        );

        // Reloading config (e.g. `/config edit`, `/cd`, or ACP secondary cwd) must keep CLI headers.
        let mut reloaded_cfg = EntropyConfig::default();
        reloaded_cfg
            .headers
            .insert("X-Gateway-Auth".into(), "config-token".into());
        conn.apply_config_overrides(&reloaded_cfg, None, false, false);
        assert_eq!(
            conn.request_overrides
                .headers
                .get("X-Gateway-Auth")
                .map(String::as_str),
            Some("secret-cli-token")
        );

        // Debug must redact CLI header values.
        let dbg = format!("{conn:?}");
        assert!(!dbg.contains("secret-cli-token"), "{dbg}");
        assert!(dbg.contains("X-Gateway-Auth"), "{dbg}");

        // Switching to a different provider via `/connect` does not carry the old CLI headers.
        let other = Connection::pending(&ConnectionSpec::from_connect_target(
            &EntropyConfig::default(),
            Some("anthropic"),
            Some("sk-ant"),
        ));
        assert!(other.cli_headers.is_empty());
        assert!(!other.request_overrides.headers.contains_key("X-Gateway-Auth"));
    }

    #[test]
    fn custom_api_key_env_is_not_bypassed_by_preset_default_env_and_same_host_overrides_win() {
        struct EnvGuard {
            key: &'static str,
            prev: Option<String>,
        }
        impl EnvGuard {
            fn set(key: &'static str, val: &str) -> Self {
                let prev = std::env::var(key).ok();
                // SAFETY: `BASETEN_API_KEY` is only touched by this test.
                unsafe {
                    std::env::set_var(key, val);
                }
                Self { key, prev }
            }
        }
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                // SAFETY: restores `BASETEN_API_KEY` to its prior value.
                unsafe {
                    if let Some(ref p) = self.prev {
                        std::env::set_var(self.key, p);
                    } else {
                        std::env::remove_var(self.key);
                    }
                }
            }
        }

        let _guard = EnvGuard::set("BASETEN_API_KEY", "sk-personal-baseten");

        // 1. Non-`--url` profile targeting a built-in provider with a custom `api_key_env` must NOT
        //    silently authenticate with the preset's default env var when the custom var is unset.
        let mut cfg = EntropyConfig::default();
        cfg.profiles.insert(
            "work-baseten".into(),
            entropy::ProfileConfig {
                provider: Some("baseten".into()),
                api_key_env: Some("ENTROPY_UNSET_WORK_BASETEN_KEY".into()),
                ..Default::default()
            },
        );
        let spec = ConnectionSpec::from_cli_and_config(
            &cfg,
            Some("work-baseten".into()),
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            spec.api_key_env.as_deref(),
            Some("ENTROPY_UNSET_WORK_BASETEN_KEY")
        );
        assert!(
            spec.api_key.is_none(),
            "unset custom api_key_env must not fall back to preset default BASETEN_API_KEY: {:?}",
            spec.api_key
        );

        // 2. `--url` matching `config.base_url` on a known provider host must prefer configured
        //    `api_key_env` and `wire` over preset defaults and not fall back to preset env var.
        let same_host_cfg = EntropyConfig {
            base_url: Some("https://inference.baseten.co/v1".into()),
            api_key_env: Some("ENTROPY_UNSET_WORK_BASETEN_KEY".into()),
            wire: Some(WireProtocol::AnthropicMessages),
            ..Default::default()
        };
        let url_spec = ConnectionSpec::from_cli_and_config(
            &same_host_cfg,
            None,
            None,
            Some("https://inference.baseten.co/v1".into()),
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            url_spec.api_key_env.as_deref(),
            Some("ENTROPY_UNSET_WORK_BASETEN_KEY")
        );
        assert_eq!(url_spec.wire, Some(WireProtocol::AnthropicMessages));
        assert!(
            url_spec.api_key.is_none(),
            "same-host custom api_key_env must not fall back to preset default env key"
        );
    }

    #[tokio::test]
    async fn resolve_connection_spec_forwards_workspace_root_to_external_harness_probe() {
        let python = {
            #[cfg(windows)]
            {
                if entropy::find_binary_on_path("python").is_some() {
                    "python".to_string()
                } else {
                    "python3".to_string()
                }
            }
            #[cfg(not(windows))]
            {
                if entropy::find_binary_on_path("python3").is_some() {
                    "python3".to_string()
                } else {
                    "python".to_string()
                }
            }
        };

        let dir = std::env::temp_dir().join(format!(
            "entropy-connect-probe-cwd-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let expected_cwd = std::fs::canonicalize(&dir).unwrap();
        let acp_marker = dir.join("acp-cwd.txt");
        let codex_marker = dir.join("codex-cwd.txt");

        let acp_script = r#"
import json, os, sys
marker = sys.argv[1]
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}), flush=True)
    elif method == "session/new":
        with open(marker, "w", encoding="utf-8") as f:
            f.write(os.getcwd() + "\n" + msg["params"].get("cwd", ""))
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "sessionId": "s1",
                "models": {
                    "currentModelId": "acp-probe-model",
                    "availableModels": [{"modelId": "acp-probe-model", "name": "ACP Probe"}]
                }
            }
        }), flush=True)
        break
"#;

        let acp_spec = ConnectionSpec {
            external_harness: Some(ExternalHarnessSpec {
                kind: ExternalHarnessKind::Acp,
                command: python.clone(),
                args: vec![
                    "-u".into(),
                    "-c".into(),
                    acp_script.into(),
                    acp_marker.to_string_lossy().into_owned(),
                ],
                env: BTreeMap::new(),
            }),
            ..Default::default()
        }
        .with_workspace_root(&dir);

        let acp_conn = resolve_connection_spec(acp_spec).await;
        assert!(acp_conn.reachable, "ACP probe should succeed: {:?}", acp_conn.startup_warning);
        assert_eq!(acp_conn.model, "acp-probe-model");
        let acp_recorded = std::fs::read_to_string(&acp_marker).unwrap();
        let mut acp_lines = acp_recorded.lines();
        let acp_proc_cwd = std::fs::canonicalize(acp_lines.next().unwrap()).unwrap();
        let acp_param_cwd = std::fs::canonicalize(acp_lines.next().unwrap()).unwrap();
        assert_eq!(acp_proc_cwd, expected_cwd);
        assert_eq!(acp_param_cwd, expected_cwd);

        let codex_script = r#"
import json, os, sys
marker = sys.argv[1]
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        with open(marker, "w", encoding="utf-8") as f:
            f.write(os.getcwd())
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"userAgent": "codex-mock"}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "model/list":
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"data": [{"id": "codex-probe-model", "model": "codex-probe-model", "isDefault": True}]}
        }), flush=True)
    elif method == "mcpServerStatus/list":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"data": []}}), flush=True)
        break
"#;

        let codex_spec = ConnectionSpec {
            external_harness: Some(ExternalHarnessSpec {
                kind: ExternalHarnessKind::Codex,
                command: python,
                args: vec![
                    "-u".into(),
                    "-c".into(),
                    codex_script.into(),
                    codex_marker.to_string_lossy().into_owned(),
                ],
                env: BTreeMap::new(),
            }),
            ..Default::default()
        }
        .with_workspace_root(&dir);

        let codex_conn = resolve_connection_spec(codex_spec).await;
        assert!(codex_conn.reachable, "Codex probe should succeed: {:?}", codex_conn.startup_warning);
        assert_eq!(codex_conn.model, "codex-probe-model");
        let codex_proc_cwd =
            std::fs::canonicalize(std::fs::read_to_string(&codex_marker).unwrap().trim()).unwrap();
        assert_eq!(codex_proc_cwd, expected_cwd);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
