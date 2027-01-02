//! OpenAI-compatible model endpoint helpers: built-in provider presets, URL normalization,
//! context-window inference, and `/v1/models` discovery.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Optional per-endpoint/profile sampling parameters, provider-specific extra JSON fields,
/// and custom HTTP headers.
///
/// Leaving fields unset (`None` / empty) preserves the model server's own recommended defaults
/// (e.g. Unsloth Studio / `llama-server` / cloud defaults).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestOverrides {
    /// Sampling temperature override (typically `0.0..=2.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Nucleus sampling `top_p` override (typically `0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Additional top-level JSON request fields merged into outgoing model calls (e.g. `top_k`,
    /// `min_p`, `presence_penalty`, `repeat_penalty`). Structural wire fields (`model`, `messages`,
    /// `input`, `contents`, `system`, `instructions`, `tools`, `stream`) are never overwritten.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, Value>,
    /// Optional custom HTTP headers sent on outgoing model API and `/models` requests (e.g.
    /// `OpenAI-Organization`, `anthropic-beta`, `cf-aig-authorization`, `Helicone-Auth`,
    /// `HTTP-Referer`, `X-Title`). Reserved hop-by-hop transport headers are ignored.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Per-reasoning-effort sampling overrides (`[profiles.<name>.sampling_by_effort.<level>]`),
    /// layered over `temperature` / `top_p` / `extra_body` whenever the effective effort of a
    /// request (including `first_step_effort`) equals that level.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sampling_by_effort: BTreeMap<ReasoningEffort, SamplingOverrides>,
}

/// Sampling parameters applied for one reasoning effort level (see
/// [`RequestOverrides::sampling_by_effort`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Extra top-level request fields (e.g. `top_k`, `min_p`) merged over the base `extra_body`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, Value>,
}

impl SamplingOverrides {
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none() && self.top_p.is_none() && self.extra_body.is_empty()
    }

    fn merge_from(&mut self, other: &Self) {
        if let Some(t) = other.temperature.filter(|v| v.is_finite()) {
            self.temperature = Some(t);
        }
        if let Some(p) = other.top_p.filter(|v| v.is_finite()) {
            self.top_p = Some(p);
        }
        for (k, v) in &other.extra_body {
            self.extra_body.insert(k.clone(), v.clone());
        }
    }
}

impl std::fmt::Debug for RequestOverrides {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_keys: Vec<&String> = self.headers.keys().collect();
        f.debug_struct("RequestOverrides")
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("extra_body", &self.extra_body)
            .field("header_keys", &header_keys)
            .field("sampling_by_effort", &self.sampling_by_effort)
            .finish()
    }
}

impl RequestOverrides {
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.extra_body.is_empty()
            && self.headers.is_empty()
            && self.sampling_by_effort.values().all(SamplingOverrides::is_empty)
    }

    /// Effective `(temperature, top_p, extra_body)` for a request at `effort`: the matching
    /// `sampling_by_effort` level (if any) layered over the base overrides.
    pub fn sampling_for_effort(
        &self,
        effort: ReasoningEffort,
    ) -> (Option<f64>, Option<f64>, std::borrow::Cow<'_, BTreeMap<String, Value>>) {
        let Some(level) = self.sampling_by_effort.get(&effort) else {
            return (
                self.temperature,
                self.top_p,
                std::borrow::Cow::Borrowed(&self.extra_body),
            );
        };
        let extra_body = if level.extra_body.is_empty() {
            std::borrow::Cow::Borrowed(&self.extra_body)
        } else {
            let mut merged = self.extra_body.clone();
            for (k, v) in &level.extra_body {
                merged.insert(k.clone(), v.clone());
            }
            std::borrow::Cow::Owned(merged)
        };
        (
            level.temperature.filter(|t| t.is_finite()).or(self.temperature),
            level.top_p.filter(|p| p.is_finite()).or(self.top_p),
            extra_body,
        )
    }

    /// Returns `true` if any configured custom HTTP header carries a non-empty authentication
    /// value (e.g. `Authorization`, `x-api-key`, `cf-aig-authorization`, `Helicone-Auth`).
    pub fn has_auth_header(&self) -> bool {
        self.headers
            .iter()
            .any(|(k, v)| crate::secrets::is_auth_header_name(k) && !v.trim().is_empty())
    }

    pub fn merge_from(&mut self, other: &Self) {
        if let Some(t) = other.temperature.filter(|v| v.is_finite()) {
            self.temperature = Some(t);
        }
        if let Some(p) = other.top_p.filter(|v| v.is_finite()) {
            self.top_p = Some(p);
        }
        for (k, v) in &other.extra_body {
            self.extra_body.insert(k.clone(), v.clone());
        }
        for (k, v) in &other.headers {
            self.headers.insert(k.clone(), v.clone());
        }
        for (effort, level) in &other.sampling_by_effort {
            self.sampling_by_effort
                .entry(*effort)
                .or_default()
                .merge_from(level);
        }
    }
}

/// Desired reasoning / thinking budget for models that support configurable thinking.
///
/// - [`ReasoningEffort::Auto`] leaves server/model defaults untouched (safest across all gateways).
/// - [`ReasoningEffort::Off`] disables thinking tokens where supported (e.g. `reasoning_effort: "none"`
///   and `chat_template_kwargs.enable_thinking = false` on local Qwen3/Gemma/DeepSeek servers).
/// - [`ReasoningEffort::Low`] / [`ReasoningEffort::Medium`] / [`ReasoningEffort::High`] /
///   [`ReasoningEffort::XHigh`] configure native thinking budgets across OpenAI Completions,
///   Anthropic Messages, Google GenAI, and OpenAI Responses (including `llama.cpp` chat templates).
///
/// Deserialization accepts every spelling [`ReasoningEffort::parse`] does (case-insensitive,
/// e.g. `max`, `none`, `minimal`, `default`), including as map keys (`sampling_by_effort`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningEffort {
    #[default]
    Auto,
    Off,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
}

impl<'de> Deserialize<'de> for ReasoningEffort {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = ReasoningEffort;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a reasoning effort (auto, off, low, medium, high, xhigh)")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                ReasoningEffort::parse(v).ok_or_else(|| {
                    E::invalid_value(
                        serde::de::Unexpected::Str(v),
                        &"one of auto, off, low, medium, high, xhigh",
                    )
                })
            }
        }
        deserializer.deserialize_str(Visitor)
    }
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "off" | "none" | "false" | "0" | "disabled" => Some(Self::Off),
            "low" | "min" | "minimal" => Some(Self::Low),
            "medium" | "med" | "normal" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "x-high" | "extra-high" | "extra_high" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn short_label(self) -> &'static str {
        self.config_value()
    }
}

/// Desired reasoning summary verbosity for OpenAI Responses API (`/v1/responses`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningSummary {
    #[default]
    Auto,
    Concise,
    Detailed,
    #[serde(alias = "off")]
    None,
}

impl ReasoningSummary {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "concise" | "short" | "brief" => Some(Self::Concise),
            "detailed" | "full" | "verbose" => Some(Self::Detailed),
            "none" | "off" | "false" | "0" => Some(Self::None),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
            Self::None => "none",
        }
    }

    pub fn short_label(self) -> &'static str {
        self.config_value()
    }
}

/// Output verbosity preference (maps to OpenAI Responses `text.verbosity` and headless `-p` output).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TextVerbosity {
    #[default]
    Auto,
    Low,
    Medium,
    High,
}

impl TextVerbosity {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Some(Self::Auto),
            "low" | "concise" | "short" | "quiet" => Some(Self::Low),
            "medium" | "normal" | "med" => Some(Self::Medium),
            "high" | "verbose" | "detailed" => Some(Self::High),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Optional idle prompt-cache warming mode for cloud profiles with ephemeral TTL caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CacheWarmingMode {
    #[default]
    Off,
    Idle,
}

impl CacheWarmingMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" | "disabled" => Some(Self::Off),
            "idle" | "on" | "true" | "1" | "enabled" => Some(Self::Idle),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Idle => "idle",
        }
    }
}

/// Load status reported by local model routers (e.g. `llama-server` router mode `/v1/models`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelLoadStatus {
    Loaded,
    Loading,
    Unloaded,
    /// Loaded instance put to sleep by the router (woken transparently by the next request).
    Sleeping,
    /// Model files are still being downloaded by the router.
    Downloading,
    /// The last load attempt failed (`status.failed: true`).
    Failed,
}

impl ModelLoadStatus {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "loaded" | "ready" => Some(Self::Loaded),
            "loading" => Some(Self::Loading),
            "unloaded" | "not_loaded" | "available" => Some(Self::Unloaded),
            "sleeping" => Some(Self::Sleeping),
            "downloading" => Some(Self::Downloading),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    /// Parses a router `status` field: either a bare string or llama-server's
    /// `{"value": "...", "failed": bool}` object (a failed flag overrides the value).
    pub fn from_status_value(status: &Value) -> Option<Self> {
        if status["failed"].as_bool() == Some(true) {
            return Some(Self::Failed);
        }
        status["value"]
            .as_str()
            .or_else(|| status.as_str())
            .and_then(Self::parse)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Loading => "loading",
            Self::Unloaded => "unloaded",
            Self::Sleeping => "sleeping",
            Self::Downloading => "downloading",
            Self::Failed => "failed",
        }
    }

    /// Sort priority: loaded/sleeping first, then loading, then unloaded, then unusable states.
    pub fn sort_rank(self) -> u8 {
        match self {
            Self::Loaded | Self::Sleeping => 0,
            Self::Loading => 1,
            Self::Unloaded => 2,
            Self::Downloading | Self::Failed => 3,
        }
    }

    /// Whether selecting this model should ask a router to load it ahead of the first request
    /// (needed when `llama-server` runs with `--no-models-autoload`).
    pub fn wants_router_load(self) -> bool {
        matches!(self, Self::Unloaded | Self::Failed)
    }
}

/// Wire protocol used to talk to a model server or cloud API.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireProtocol {
    /// Standard OpenAI `/v1/chat/completions` (default for local servers & OpenAI-compat gateways).
    #[default]
    #[serde(rename = "openai-completions", alias = "open-ai-completions")]
    OpenAiCompletions,
    /// Native Anthropic `/v1/messages` API (prompt caching, native tool_use/tool_result, thinking).
    #[serde(rename = "anthropic-messages")]
    AnthropicMessages,
    /// Native OpenAI `/v1/responses` API (Responses streaming, reasoning summaries, function_call).
    #[serde(rename = "openai-responses", alias = "open-ai-responses")]
    OpenAiResponses,
    /// Native Google Gemini `/v1beta/models/{model}:streamGenerateContent` API (native thoughts,
    /// thought signatures, functionCall/functionResponse, inline multimodal, and cache telemetry).
    #[serde(rename = "google-genai", alias = "google-gen-ai")]
    GoogleGenAi,
}

impl WireProtocol {
    /// All supported wire protocols in UI selection order.
    pub const ALL: &'static [Self] = &[
        Self::OpenAiCompletions,
        Self::OpenAiResponses,
        Self::AnthropicMessages,
        Self::GoogleGenAi,
    ];

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-completions" | "completions" | "chat" | "chat-completions" => {
                Some(Self::OpenAiCompletions)
            }
            "anthropic-messages" | "anthropic" | "messages" => Some(Self::AnthropicMessages),
            "openai-responses" | "responses" => Some(Self::OpenAiResponses),
            "google-genai" | "google" | "gemini" | "genai" => Some(Self::GoogleGenAi),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::OpenAiCompletions => "openai-completions",
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenAiResponses => "openai-responses",
            Self::GoogleGenAi => "google-genai",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCompletions => "chat/completions",
            Self::AnthropicMessages => "anthropic/messages",
            Self::OpenAiResponses => "openai/responses",
            Self::GoogleGenAi => "google/genai",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&w| w == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|&w| w == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    /// Returns the wire protocol when `url` explicitly names a protocol-specific endpoint path
    /// (e.g. `/chat/completions`, `/messages`, `/responses`, `:streamGenerateContent`, or a native
    /// Gemini host), or `None` for bare base URLs that should fall back to preset lookup.
    pub fn explicit_from_endpoint_url(url: &str) -> Option<Self> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        let path = lower
            .split('?')
            .next()
            .unwrap_or(&lower)
            .trim_end_matches('/');
        if path.ends_with("/chat/completions") {
            Some(Self::OpenAiCompletions)
        } else if path.ends_with("/messages") {
            Some(Self::AnthropicMessages)
        } else if path.ends_with("/responses") {
            Some(Self::OpenAiResponses)
        } else if path.ends_with(":streamgeneratecontent")
            || path.ends_with(":generatecontent")
            || is_native_gemini_url(trimmed)
        {
            Some(Self::GoogleGenAi)
        } else {
            None
        }
    }

    /// Infers the wire protocol from a full endpoint URL.
    pub fn from_endpoint_url(url: &str) -> Self {
        Self::explicit_from_endpoint_url(url).unwrap_or(Self::OpenAiCompletions)
    }
}

/// A built-in local or cloud provider preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    /// Short canonical identifier used in CLI flags, `/connect <id>`, and `config.toml`.
    pub id: &'static str,
    /// Human-readable display name shown in the TUI header and provider switcher.
    pub label: &'static str,
    /// Normalized API base URL.
    pub base_url: &'static str,
    /// Native wire protocol for this provider.
    pub wire: WireProtocol,
    /// Standard environment variable holding the API key (`None` for local keyless servers).
    pub api_key_env: Option<&'static str>,
    /// Alternate fallback environment variable names accepted for this provider (e.g.
    /// `GOOGLE_API_KEY` for `gemini`, `KIMI_API_KEY` for `moonshot`, `ZHIPU_API_KEY` for `zai`).
    pub alt_api_key_envs: &'static [&'static str],
    /// Suggested fallback model ID when `/v1/models` is empty or the user hasn't picked one yet.
    pub default_model: Option<&'static str>,
    /// Whether this preset targets a local inference server.
    pub is_local: bool,
}

impl ProviderPreset {
    /// Returns the first non-empty API key found in `api_key_env` or `alt_api_key_envs`, along
    /// with the environment variable name that supplied it.
    pub fn resolve_api_key_from_env(&self) -> Option<(&'static str, String)> {
        self.api_key_env
            .into_iter()
            .chain(self.alt_api_key_envs.iter().copied())
            .find_map(|env| {
                std::env::var(env)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(|v| (env, v))
            })
    }

    /// Returns `true` when any of `api_key_env` or `alt_api_key_envs` is exported and non-empty.
    pub fn has_env_api_key(&self) -> bool {
        self.resolve_api_key_from_env().is_some()
    }
}

/// Built-in local and cloud provider presets.
///
/// Local servers are listed first (matching Entropy's local-model-first focus), followed by
/// major cloud API providers. Anthropic uses native Messages API (with prompt caching),
/// OpenAI uses native Responses API, and Google Gemini uses native GenAI by default; all can be
/// overridden via `wire = ...`.
pub const BUILTIN_PROVIDERS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "superviser",
        label: "Agent Superviser",
        base_url: "http://127.0.0.1:8787/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "llama-server",
        label: "llama-server",
        base_url: "http://127.0.0.1:8080/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "lmstudio",
        label: "LM Studio",
        base_url: "http://127.0.0.1:1234/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "ollama",
        label: "Ollama",
        base_url: "http://127.0.0.1:11434/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "omlx",
        label: "oMLX",
        base_url: "http://127.0.0.1:8000/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "unsloth",
        label: "Unsloth Studio",
        base_url: "http://127.0.0.1:8888/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: None,
        alt_api_key_envs: &[],
        default_model: None,
        is_local: true,
    },
    ProviderPreset {
        id: "openai",
        label: "OpenAI",
        base_url: "https://api.openai.com/v1",
        wire: WireProtocol::OpenAiResponses,
        api_key_env: Some("OPENAI_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("gpt-5"),
        is_local: false,
    },
    ProviderPreset {
        id: "anthropic",
        label: "Anthropic",
        base_url: "https://api.anthropic.com/v1",
        wire: WireProtocol::AnthropicMessages,
        api_key_env: Some("ANTHROPIC_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("claude-sonnet-4-5"),
        is_local: false,
    },
    ProviderPreset {
        id: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("OPENROUTER_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("anthropic/claude-sonnet-4.5"),
        is_local: false,
    },
    ProviderPreset {
        id: "gemini",
        label: "Google Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta",
        wire: WireProtocol::GoogleGenAi,
        api_key_env: Some("GEMINI_API_KEY"),
        alt_api_key_envs: &["GOOGLE_API_KEY"],
        default_model: Some("gemini-2.5-pro"),
        is_local: false,
    },
    ProviderPreset {
        id: "deepseek",
        label: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("DEEPSEEK_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("deepseek-chat"),
        is_local: false,
    },
    ProviderPreset {
        id: "groq",
        label: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("GROQ_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("llama-3.3-70b-versatile"),
        is_local: false,
    },
    ProviderPreset {
        id: "cerebras",
        label: "Cerebras",
        base_url: "https://api.cerebras.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("CEREBRAS_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "xai",
        label: "xAI",
        base_url: "https://api.x.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("XAI_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("grok-3"),
        is_local: false,
    },
    ProviderPreset {
        id: "mistral",
        label: "Mistral",
        base_url: "https://api.mistral.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("MISTRAL_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("codestral-latest"),
        is_local: false,
    },
    ProviderPreset {
        id: "moonshot",
        label: "Moonshot AI (Kimi)",
        base_url: "https://api.moonshot.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("MOONSHOT_API_KEY"),
        alt_api_key_envs: &["KIMI_API_KEY"],
        default_model: Some("kimi-k2.5"),
        is_local: false,
    },
    ProviderPreset {
        id: "zai",
        label: "Z.AI (GLM)",
        base_url: "https://api.z.ai/api/paas/v4",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("ZAI_API_KEY"),
        alt_api_key_envs: &["ZHIPU_API_KEY"],
        default_model: Some("glm-4.7"),
        is_local: false,
    },
    ProviderPreset {
        id: "minimax",
        label: "MiniMax",
        base_url: "https://api.minimax.io/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("MINIMAX_API_KEY"),
        alt_api_key_envs: &[],
        default_model: Some("MiniMax-M2.5"),
        is_local: false,
    },
    ProviderPreset {
        id: "dashscope",
        label: "Alibaba DashScope (Qwen)",
        base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("DASHSCOPE_API_KEY"),
        alt_api_key_envs: &["QWEN_API_KEY"],
        default_model: Some("qwen3-coder-plus"),
        is_local: false,
    },
    ProviderPreset {
        id: "together",
        label: "Together",
        base_url: "https://api.together.xyz/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("TOGETHER_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "fireworks",
        label: "Fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("FIREWORKS_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "nvidia",
        label: "NVIDIA NIM",
        base_url: "https://integrate.api.nvidia.com/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("NVIDIA_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "sambanova",
        label: "SambaNova",
        base_url: "https://api.sambanova.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("SAMBANOVA_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "deepinfra",
        label: "DeepInfra",
        base_url: "https://api.deepinfra.com/v1/openai",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("DEEPINFRA_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "nebius",
        label: "Nebius",
        base_url: "https://api.tokenfactory.nebius.com/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("NEBIUS_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "huggingface",
        label: "Hugging Face",
        base_url: "https://router.huggingface.co/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("HF_TOKEN"),
        alt_api_key_envs: &["HUGGINGFACE_HUB_TOKEN"],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "vercel",
        label: "Vercel AI Gateway",
        base_url: "https://ai-gateway.vercel.sh/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("AI_GATEWAY_API_KEY"),
        alt_api_key_envs: &["VERCEL_AI_GATEWAY_API_KEY"],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "github-models",
        label: "GitHub Models",
        base_url: "https://models.github.ai/inference",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("GITHUB_TOKEN"),
        alt_api_key_envs: &[],
        default_model: Some("openai/gpt-4.1"),
        is_local: false,
    },
    ProviderPreset {
        id: "chutes",
        label: "Chutes",
        base_url: "https://llm.chutes.ai/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("CHUTES_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "venice",
        label: "Venice AI",
        base_url: "https://api.venice.ai/api/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("VENICE_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "baseten",
        label: "Baseten",
        base_url: "https://inference.baseten.co/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("BASETEN_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
    ProviderPreset {
        id: "ollama-cloud",
        label: "Ollama Cloud",
        base_url: "https://ollama.com/v1",
        wire: WireProtocol::OpenAiCompletions,
        api_key_env: Some("OLLAMA_API_KEY"),
        alt_api_key_envs: &[],
        default_model: None,
        is_local: false,
    },
];

/// Looks up a built-in provider preset by canonical ID or common alias (case-insensitive).
pub fn find_provider_preset(name: &str) -> Option<&'static ProviderPreset> {
    let key = name.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "claude" => "anthropic",
        "google" | "google-gemini" => "gemini",
        "llama" | "llamacpp" | "llama.cpp" => "llama-server",
        "lm-studio" | "lm_studio" => "lmstudio",
        "agent-superviser" | "agent_superviser" => "superviser",
        "unsloth-studio" | "unsloth_studio" | "unsloth-desktop" => "unsloth",
        "grok" => "xai",
        "cerebras-ai" => "cerebras",
        "kimi" | "moonshot-ai" | "moonshotai" => "moonshot",
        "z.ai" | "z-ai" | "zhipu" | "zhipuai" | "glm" => "zai",
        "mini-max" => "minimax",
        "qwen" | "alibaba" | "alibabacloud" | "modelstudio" => "dashscope",
        "nim" | "nvidia-nim" => "nvidia",
        "samba-nova" => "sambanova",
        "deep-infra" => "deepinfra",
        "nebius-ai" => "nebius",
        "hf" | "hf-inference" | "hugging-face" => "huggingface",
        "vercel-ai-gateway" | "ai-gateway" => "vercel",
        "github" | "gh-models" => "github-models",
        "chutes-ai" => "chutes",
        "venice-ai" => "venice",
        "ollama_cloud" => "ollama-cloud",
        other => other,
    };
    BUILTIN_PROVIDERS.iter().find(|p| p.id == canonical)
}

/// Transport driver used to delegate turns to an external CLI coding harness (so users can
/// leverage CLI subscriptions such as Claude Pro/Max, ChatGPT Plus/Pro, or Gemini CLI while
/// keeping the Entropy TUI frontend).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExternalHarnessKind {
    /// Generic Agent Client Protocol (ACP v1) stdio JSON-RPC 2.0 agent.
    Acp,
    /// Native Claude Code CLI driver (`claude -p --input-format stream-json --output-format stream-json`).
    ClaudeCode,
    /// Native OpenAI Codex CLI driver (`codex app-server --stdio`).
    Codex,
}

impl ExternalHarnessKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "acp" | "acp-v1" => Some(Self::Acp),
            "claude-code" | "claude-cli" | "claude_code" => Some(Self::ClaudeCode),
            "codex" | "codex-cli" | "codex-app-server" | "codex_cli" => Some(Self::Codex),
            _ => None,
        }
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Acp => "acp",
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
        }
    }

    pub fn protocol_label(self) -> &'static str {
        match self {
            Self::Acp => "ACP v1",
            Self::ClaudeCode => "native driver",
            Self::Codex => "app-server",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Acp => "ACP",
            Self::ClaudeCode => "CLAUDE CLI",
            Self::Codex => "CODEX CLI",
        }
    }
}

/// Resolved command and driver specification for spawning an external CLI harness backend.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalHarnessSpec {
    pub kind: ExternalHarnessKind,
    /// Executable name on `PATH` or absolute path (e.g. `"claude"`, `"codex"`, `"opencode"`).
    pub command: String,
    /// Additional CLI arguments passed to the harness subprocess.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Optional extra environment variables passed to the harness subprocess.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl std::fmt::Debug for ExternalHarnessSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let env_keys: Vec<&String> = self.env.keys().collect();
        f.debug_struct("ExternalHarnessSpec")
            .field("kind", &self.kind)
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env_keys", &env_keys)
            .finish()
    }
}

impl ExternalHarnessSpec {
    /// Formats a human-readable command preview (`command arg1 arg2`).
    pub fn command_display(&self) -> String {
        if self.args.is_empty() {
            self.command.clone()
        } else {
            format!("{} {}", self.command, self.args.join(" "))
        }
    }
}

/// Built-in external CLI harness preset selectable in `/provider`, `--provider`, or `config.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalHarnessPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: ExternalHarnessKind,
    pub command: &'static str,
    pub args: &'static [&'static str],
    pub auth_hint: &'static str,
    pub default_model: Option<&'static str>,
}

impl ExternalHarnessPreset {
    pub fn to_spec(self) -> ExternalHarnessSpec {
        ExternalHarnessSpec {
            kind: self.kind,
            command: self.command.to_string(),
            args: self.args.iter().map(|s| (*s).to_string()).collect(),
            env: BTreeMap::new(),
        }
    }

    pub fn is_installed(&self) -> bool {
        find_binary_on_path(self.command).is_some()
    }
}

/// Built-in external CLI harnesses (native drivers & first-party ACP v1 servers).
pub const BUILTIN_HARNESS_PRESETS: &[ExternalHarnessPreset] = &[
    ExternalHarnessPreset {
        id: "claude-code",
        label: "Claude Code CLI",
        kind: ExternalHarnessKind::ClaudeCode,
        command: "claude",
        args: &[],
        auth_hint: "Claude subscription (`claude login`)",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "codex",
        label: "Codex CLI",
        kind: ExternalHarnessKind::Codex,
        command: "codex",
        args: &["app-server", "--stdio"],
        auth_hint: "ChatGPT subscription (`codex login`)",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "antigravity",
        label: "Antigravity (agy)",
        kind: ExternalHarnessKind::Acp,
        command: "agy",
        args: &["acp"],
        auth_hint: "Google / Antigravity plan (`agy login`)",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "opencode",
        label: "OpenCode (ACP)",
        kind: ExternalHarnessKind::Acp,
        command: "opencode",
        args: &["acp"],
        auth_hint: "OpenCode providers / subscriptions",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "gemini-cli",
        label: "Gemini CLI (ACP)",
        kind: ExternalHarnessKind::Acp,
        command: "gemini",
        args: &["--experimental-acp"],
        auth_hint: "Google account (`gemini`)",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "claude-acp",
        label: "Claude Code (ACP)",
        kind: ExternalHarnessKind::Acp,
        command: "claude-code-acp",
        args: &[],
        auth_hint: "Claude subscription via ACP bridge",
        default_model: None,
    },
    ExternalHarnessPreset {
        id: "codex-acp",
        label: "Codex (ACP)",
        kind: ExternalHarnessKind::Acp,
        command: "codex-acp",
        args: &[],
        auth_hint: "ChatGPT subscription via ACP bridge",
        default_model: None,
    },
];

/// Looks up a built-in external CLI harness preset by canonical ID or alias (case-insensitive).
pub fn find_harness_preset(name: &str) -> Option<&'static ExternalHarnessPreset> {
    let key = name.trim().to_ascii_lowercase();
    let canonical = match key.as_str() {
        "claude-cli" | "claude_code" | "cc" => "claude-code",
        "codex-cli" | "codex_cli" => "codex",
        "agy" | "agy-acp" | "antigravity-acp" => "antigravity",
        "opencode-acp" => "opencode",
        "gemini-acp" | "gemini_cli" => "gemini-cli",
        "claude-code-acp" => "claude-acp",
        "codex-code-acp" => "codex-acp",
        other => other,
    };
    BUILTIN_HARNESS_PRESETS.iter().find(|p| p.id == canonical)
}

/// Resolves an executable command name or explicit path on the current `PATH`.
pub fn find_binary_on_path(command: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH");
    find_binary_in_path_env_for_platform(command, path_var.as_deref(), cfg!(windows))
}

fn find_binary_in_path_env_for_platform(
    command: &str,
    path_var: Option<&std::ffi::OsStr>,
    windows: bool,
) -> Option<std::path::PathBuf> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = std::path::Path::new(trimmed);
    let is_executable = |p: &std::path::Path| -> bool {
        let Ok(meta) = std::fs::metadata(p) else {
            return false;
        };
        if windows {
            return meta.is_file();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            meta.is_file() && (meta.permissions().mode() & 0o111) != 0
        }
        #[cfg(not(unix))]
        {
            meta.is_file()
        }
    };
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return is_executable(candidate).then(|| candidate.to_path_buf());
    }
    let path_var = path_var?;
    for dir in std::env::split_paths(path_var) {
        if !dir.is_absolute() {
            continue;
        }
        if windows {
            // On Windows, `npm install -g` creates both an extensionless POSIX `#!/bin/sh` shim
            // (e.g. `claude`) and a `.cmd` wrapper. Prefer explicit extensions when `trimmed` has
            // one; otherwise probe standard Windows executable extensions first so we don't return
            // an un-executable POSIX shell shim.
            if candidate.extension().is_some() {
                let full = dir.join(trimmed);
                if is_executable(&full) {
                    return Some(full);
                }
            } else {
                for ext in ["exe", "cmd", "bat", "com"] {
                    let with_ext = dir.join(format!("{trimmed}.{ext}"));
                    if is_executable(&with_ext) {
                        return Some(with_ext);
                    }
                }
            }
        } else {
            let full = dir.join(trimmed);
            if is_executable(&full) {
                return Some(full);
            }
        }
    }
    None
}

/// Finds a built-in provider preset matching a normalized base URL, if any.
pub fn find_provider_by_url(base_url: &str) -> Option<&'static ProviderPreset> {
    let norm = normalize_base_url(base_url).to_ascii_lowercase();
    BUILTIN_PROVIDERS.iter().find(|p| {
        let p_norm = p.base_url.to_ascii_lowercase();
        norm == p_norm || (p.is_local && norm.replace("localhost", "127.0.0.1") == p_norm)
    })
}

/// Best-effort context window hint for well-known cloud models when `/v1/models` omits it.
pub fn infer_context_window(model_id: &str) -> Option<u64> {
    let m = model_id.trim().to_ascii_lowercase();
    if m.is_empty() {
        return None;
    }
    if m.contains("gemini-2") || m.contains("gemini-1.5") || m.contains("gemini-3") || m.contains("gemini-4") {
        return Some(1_048_576);
    }
    if m.contains("claude-") {
        if m.contains("1m") || m.contains("1000k") {
            return Some(1_000_000);
        }
        return Some(200_000);
    }
    if m.contains("gpt-6") {
        return Some(500_000);
    }
    if m.contains("gpt-5") {
        return Some(400_000);
    }
    if m.contains("gpt-4.1") {
        return Some(1_047_576);
    }
    if m.contains("inkling2") || m.contains("inkling-2") || m.contains("inkling_2") {
        return Some(1_048_576);
    }
    if m.contains("nemochonk") {
        return Some(262_144);
    }
    let bare = m.rsplit('/').next().unwrap_or(&m);
    if bare == "o1"
        || bare.starts_with("o1-")
        || bare == "o3"
        || bare.starts_with("o3-")
        || bare == "o4"
        || bare.starts_with("o4-")
    {
        return Some(200_000);
    }
    if bare.contains("gpt-4o") {
        return Some(128_000);
    }
    if m.contains("deepseek") {
        return Some(128_000);
    }
    if m.contains("grok-3") || m.contains("grok-4") {
        return Some(131_072);
    }
    if m.contains("kimi-k2") {
        return Some(262_144);
    }
    if m.contains("glm-5") || m.contains("glm-4.7") {
        return Some(200_000);
    }
    if m.contains("glm-4.5") || m.contains("glm-4.6") {
        return Some(131_072);
    }
    if m.contains("minimax-m2") {
        return Some(204_800);
    }
    if m.contains("codestral") || m.contains("devstral") || m.contains("mistral-large") {
        return Some(128_000);
    }
    if m.contains("qwen4") || m.contains("qwen-4") {
        return Some(1_048_576);
    }
    if m.contains("qwen3-coder") || m.contains("qwen3.5") || m.contains("qwen-3.5") {
        return Some(262_144);
    }
    if m.contains("llama-4") {
        return Some(131_072);
    }
    if m.contains("llama-3.3") || m.contains("llama-3.1") || m.contains("qwen3") {
        return Some(128_000);
    }
    None
}

/// A model reported by an OpenAI-compatible `/v1/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    /// Active/configured context window reported by the server (e.g. `meta.n_ctx`, `llama-server`
    /// `/props` `default_generation_settings.n_ctx`, Ollama `/api/ps`, or model metadata).
    pub context_window: Option<u64>,
    /// Maximum context window capability supported by the model (e.g. `meta.n_ctx_train` on
    /// `llama-server`, `<arch>.context_length` on Ollama `/api/show`, or `inputTokenLimit`).
    pub max_context_window: Option<u64>,
    /// Optional router-mode load status (`loaded`, `loading`, `unloaded`) reported by `llama-server`.
    pub load_status: Option<ModelLoadStatus>,
    /// Optional human-readable origin/role label (e.g. `"preset"`, `"hf cache"`, `"draft for <preset>"`).
    pub label: Option<String>,
    /// Optional sort rank (lower sorts earlier in `/model` pickers and `--list-models`).
    pub rank: Option<u32>,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>, context_window: Option<u64>) -> Self {
        Self {
            id: id.into(),
            context_window,
            max_context_window: None,
            load_status: None,
            label: None,
            rank: None,
        }
    }

    pub fn with_max_context_window(mut self, max_context_window: Option<u64>) -> Self {
        self.max_context_window = max_context_window;
        self
    }

    /// Computes effective display rank for sorting `/model` lists:
    /// explicit `rank` > `loaded` > `loading` > `preset` > default > `hf cache` > `draft`.
    pub fn effective_rank(&self) -> (u8, u32) {
        if let Some(explicit) = self.rank {
            let load_tier = self.load_status.map_or(1, ModelLoadStatus::sort_rank);
            return (load_tier, explicit);
        }
        let load_tier = match self.load_status {
            Some(status) => status.sort_rank(),
            None => 2,
        };
        let label_lower = self
            .label
            .as_deref()
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let kind_tier = if label_lower.starts_with("draft") {
            50
        } else if label_lower.contains("cache") {
            40
        } else if label_lower == "preset" {
            10
        } else {
            25
        };
        (load_tier, kind_tier)
    }
}

/// Normalizes a base URL (`http://host:port`, `http://host:port/v1`, `.../v1beta`, `.../v1beta/openai`,
/// or a full `/chat/completions`, `/messages`, `/responses`, or `:streamGenerateContent` URL) into
/// its API root (without trailing slash).
///
/// Root-mounted explicit endpoints (e.g. `https://proxy.example.com/chat/completions`, where
/// stripping the suffix would leave an origin-only URL) are kept verbatim so double normalization
/// remains idempotent and does not inject a spurious `/v1` segment.
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    let without_query = trimmed.split('?').next().unwrap_or(trimmed).trim_end_matches('/');
    for suffix in ["/chat/completions", "/messages", "/responses"] {
        if let Some(root) = without_query.strip_suffix(suffix) {
            return if has_non_root_path(root) {
                root.to_string()
            } else {
                without_query.to_string()
            };
        }
    }
    let lower = without_query.to_ascii_lowercase();
    if (lower.ends_with(":streamgeneratecontent") || lower.ends_with(":generatecontent"))
        && let Some((root, _)) = without_query.rsplit_once("/models/")
    {
        return if has_non_root_path(root) {
            root.to_string()
        } else {
            without_query.to_string()
        };
    }
    if has_non_root_path(without_query) {
        without_query.to_string()
    } else if is_native_gemini_url(without_query) {
        format!("{without_query}/v1beta")
    } else {
        format!("{without_query}/v1")
    }
}

/// Strips any explicit endpoint suffix (`/chat/completions`, `/messages`, `/responses`, or Gemini
/// `/models/...:generateContent`) down to its API root — including origin-only roots for
/// root-mounted proxies — so `models_url` and cross-protocol `endpoint_url` never double-append.
fn strip_explicit_endpoint_root(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    let without_query = trimmed.split('?').next().unwrap_or(trimmed).trim_end_matches('/');
    for suffix in ["/chat/completions", "/messages", "/responses"] {
        if let Some(root) = without_query.strip_suffix(suffix) {
            return root.to_string();
        }
    }
    let lower = without_query.to_ascii_lowercase();
    if (lower.ends_with(":streamgeneratecontent") || lower.ends_with(":generatecontent"))
        && let Some((root, _)) = without_query.rsplit_once("/models/")
    {
        return root.to_string();
    }
    normalize_base_url(without_query)
}

fn has_non_root_path(url: &str) -> bool {
    if let Ok(parsed) = reqwest::Url::parse(url) {
        let path = parsed.path();
        return !path.is_empty() && path != "/";
    }
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    after_scheme
        .split_once('/')
        .is_some_and(|(_, path)| !path.is_empty())
}

/// Returns the `/chat/completions` endpoint URL for `base_url`.
pub fn completions_url(base_url: &str) -> String {
    endpoint_url(base_url, WireProtocol::OpenAiCompletions)
}

/// Returns the full request endpoint URL for `base_url` and `wire`.
///
/// For [`WireProtocol::GoogleGenAi`], Google embeds the model name in the request path
/// (`{root}/models/{model}:streamGenerateContent?alt=sse`), so this returns the normalized API
/// root (or preserves an explicit `:streamGenerateContent`/`:generateContent` URL verbatim).
pub fn endpoint_url(base_url: &str, wire: WireProtocol) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let (raw_path, raw_query) = match trimmed.split_once('?') {
        Some((p, q)) => (p.trim_end_matches('/'), (!q.is_empty()).then_some(q)),
        None => (trimmed, None),
    };
    let append_query = |url: String| match raw_query {
        Some(q) => format!("{url}?{q}"),
        None => url,
    };
    match wire {
        WireProtocol::OpenAiCompletions => {
            if raw_path.ends_with("/chat/completions") {
                trimmed.to_string()
            } else {
                append_query(format!(
                    "{}/chat/completions",
                    strip_explicit_endpoint_root(trimmed)
                ))
            }
        }
        WireProtocol::AnthropicMessages => {
            if raw_path.ends_with("/messages") {
                trimmed.to_string()
            } else {
                append_query(format!(
                    "{}/messages",
                    strip_explicit_endpoint_root(trimmed)
                ))
            }
        }
        WireProtocol::OpenAiResponses => {
            if raw_path.ends_with("/responses") {
                trimmed.to_string()
            } else {
                append_query(format!(
                    "{}/responses",
                    strip_explicit_endpoint_root(trimmed)
                ))
            }
        }
        WireProtocol::GoogleGenAi => {
            let lower = raw_path.to_ascii_lowercase();
            if lower.ends_with(":streamgeneratecontent") || lower.ends_with(":generatecontent") {
                trimmed.to_string()
            } else {
                append_query(strip_explicit_endpoint_root(trimmed))
            }
        }
    }
}

/// Returns the `/models` endpoint URL for `base_url`.
/// Preserves Azure `?api-version=...` query parameters, maps GitHub Models (`models.github.ai`)
/// to its `/catalog/models` endpoint, and appends `pageSize=1000` for native Google Gemini
/// `/v1beta/models` listings so newer models aren't truncated at the 50-item default.
pub fn models_url(base_url: &str) -> String {
    let trimmed = base_url.trim();
    let query = trimmed.split_once('?').map(|(_, q)| q).unwrap_or("");
    let root = strip_explicit_endpoint_root(trimmed);
    if is_github_models_url(&root)
        && let Ok(parsed) = reqwest::Url::parse(&root)
        && let Some(host) = parsed.host_str()
    {
        let scheme = parsed.scheme();
        let base = match parsed.port() {
            Some(port) => format!("{scheme}://{host}:{port}/catalog/models"),
            None => format!("{scheme}://{host}/catalog/models"),
        };
        return if query.is_empty() {
            base
        } else {
            format!("{base}?{query}")
        };
    }
    let base = format!("{root}/models");
    if is_azure_openai_url(trimmed) && !query.is_empty() {
        format!("{base}?{query}")
    } else if is_native_gemini_url(&base) {
        let filtered_pairs: Vec<&str> = query
            .split('&')
            .filter(|pair| {
                !pair.is_empty()
                    && !pair.split_once('=').is_some_and(|(k, v)| {
                        k.eq_ignore_ascii_case("alt") && v.eq_ignore_ascii_case("sse")
                    })
            })
            .collect();
        let filtered_query = filtered_pairs.join("&");
        if filtered_query.is_empty() {
            format!("{base}?pageSize=1000")
        } else if filtered_pairs.iter().any(|pair| {
            pair.split_once('=')
                .is_some_and(|(k, _)| k.eq_ignore_ascii_case("pagesize"))
        }) {
            format!("{base}?{filtered_query}")
        } else {
            format!("{base}?{filtered_query}&pageSize=1000")
        }
    } else {
        base
    }
}

/// Queries `GET /models` on an OpenAI-compatible server with a short timeout.
pub async fn fetch_models(base_url: &str, api_key: &str) -> anyhow::Result<Vec<ModelInfo>> {
    fetch_models_with_timeout(base_url, api_key, Duration::from_secs(5)).await
}

/// Queries `GET /models` with a custom request timeout (useful for fast local probing).
pub async fn fetch_models_with_timeout(
    base_url: &str,
    api_key: &str,
    timeout: Duration,
) -> anyhow::Result<Vec<ModelInfo>> {
    fetch_models_for_wire_with_timeout(base_url, api_key, None, timeout).await
}

/// Queries `GET /models` using auth headers matching `wire` (falling back to URL heuristics when
/// `wire` is `None`), so proxied Anthropic, Gemini, and Azure OpenAI gateways authenticate cleanly.
pub async fn fetch_models_for_wire_with_timeout(
    base_url: &str,
    api_key: &str,
    wire: Option<WireProtocol>,
    timeout: Duration,
) -> anyhow::Result<Vec<ModelInfo>> {
    let empty_headers = BTreeMap::new();
    fetch_models_for_wire_with_headers_and_timeout(
        base_url,
        api_key,
        wire,
        &empty_headers,
        timeout,
    )
    .await
}

/// Queries `GET /models` using auth headers matching `wire` plus optional custom HTTP headers
/// (for gateways such as Cloudflare AI Gateway, Portkey, Helicone, or corporate proxies).
pub async fn fetch_models_for_wire_with_headers_and_timeout(
    base_url: &str,
    api_key: &str,
    wire: Option<WireProtocol>,
    custom_headers: &BTreeMap<String, String>,
    timeout: Duration,
) -> anyhow::Result<Vec<ModelInfo>> {
    let mut url = models_url(base_url);
    if wire == Some(WireProtocol::GoogleGenAi) && !url.to_ascii_lowercase().contains("pagesize=") {
        if url.contains('?') {
            url.push_str("&pageSize=1000");
        } else {
            url.push_str("?pageSize=1000");
        }
    }
    let client = crate::wire::http_client();
    let req = client.get(&url).timeout(timeout);
    let req = crate::wire::apply_request_auth_and_headers(
        req,
        &url,
        api_key,
        wire,
        custom_headers,
    );
    let key = api_key.trim();
    let safe_url = crate::wire::redact_url_for_dump(&url);
    let resp = req
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("couldn't reach {safe_url}"))?;
    const MAX_MODELS_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
    let status = resp.status();
    let raw_bytes = read_bounded_response_bytes(resp, MAX_MODELS_RESPONSE_BYTES).await?;
    if !status.is_success() {
        let text = String::from_utf8_lossy(&raw_bytes);
        bail!(
            "GET {safe_url} returned {status}: {}",
            crate::tools::clip(&text, 500)
        );
    }
    let body: Value =
        serde_json::from_slice(&raw_bytes).context("invalid JSON from /v1/models")?;
    if !is_models_list_payload(&body) {
        bail!("GET {safe_url} returned JSON without a `data` or `models` model list");
    }
    if is_local_url(&url) && !crate::wire::is_local_props_probed(base_url) {
        let _ = crate::wire::probe_local_total_slots(base_url, key).await;
    }
    let mut parsed = parse_models_response_with_flags(&body);
    if is_local_url(&url) {
        let first_model = parsed
            .first()
            .map(|(m, _)| m.id.as_str())
            .unwrap_or("");
        let _ = crate::wire::probe_local_telemetry(base_url, key, first_model).await;
        if let Some(server_n_ctx) = crate::wire::cached_local_server_n_ctx(base_url) {
            for (model, has_runtime_ctx) in &mut parsed {
                if !*has_runtime_ctx {
                    model.context_window = Some(server_n_ctx);
                    model.max_context_window = Some(
                        model
                            .max_context_window
                            .map_or(server_n_ctx, |m| m.max(server_n_ctx)),
                    );
                }
            }
        } else if is_ollama_models_response(&url, &body) {
            let ps_map = probe_ollama_ps_contexts(base_url, key).await;
            if !ps_map.is_empty() {
                for (model, has_runtime_ctx) in &mut parsed {
                    if let Some(&ctx) = ps_map.get(&model.id) {
                        model.context_window = Some(ctx);
                        model.max_context_window = Some(
                            model.max_context_window.map_or(ctx, |m| m.max(ctx)),
                        );
                        *has_runtime_ctx = true;
                    }
                }
            }
        }
    }
    Ok(parsed.into_iter().map(|(m, _)| m).collect())
}

/// Returns the `llama-server` router `POST /models/load` URL for an OpenAI-compatible base URL
/// (router management endpoints live beside `/v1`, not under it).
pub fn router_load_url(base_url: &str) -> String {
    let root = strip_explicit_endpoint_root(base_url);
    let root = root.trim_end_matches('/');
    let server_root = root.strip_suffix("/v1").unwrap_or(root);
    format!("{server_root}/models/load")
}

/// Asks a `llama-server` router to load `model` (`POST /models/load`), so selecting an unloaded
/// model works even when the router runs with `--no-models-autoload`. Best-effort: callers
/// should ignore errors (single-model servers return 404).
pub async fn request_router_model_load(
    base_url: &str,
    api_key: &str,
    custom_headers: &BTreeMap<String, String>,
    model: &str,
) -> anyhow::Result<()> {
    let url = router_load_url(base_url);
    let client = crate::wire::http_client();
    let req = client
        .post(&url)
        .timeout(Duration::from_secs(10))
        .json(&serde_json::json!({ "model": model }));
    let req = crate::wire::apply_request_auth_and_headers(
        req,
        &url,
        api_key,
        Some(WireProtocol::OpenAiCompletions),
        custom_headers,
    );
    let safe_url = crate::wire::redact_url_for_dump(&url);
    let resp = req
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("couldn't reach {safe_url}"))?;
    let status = resp.status();
    if !status.is_success() {
        bail!("POST {safe_url} returned {status}");
    }
    Ok(())
}

/// Parses Ollama's `GET /api/ps` payload (`{"models": [{"model": "...", "context_length": N}]}`)
/// into a map of model ID -> active loaded context length.
pub fn parse_ollama_ps_contexts(body: &Value) -> std::collections::HashMap<String, u64> {
    let mut map = std::collections::HashMap::new();
    let Some(models) = body.get("models").and_then(Value::as_array) else {
        return map;
    };
    for item in models {
        let Some(ctx) = item
            .get("context_length")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
        else {
            continue;
        };
        for key in ["model", "name"] {
            if let Some(id) = item
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                map.insert(id.to_string(), ctx);
            }
        }
    }
    map
}

/// Parses Ollama's `POST /api/show` payload into `(configured_num_ctx, max_context_length)`.
///
/// - `configured_num_ctx`: explicit `num_ctx <N>` from the model's `parameters` block, if set.
/// - `max_context_length`: model architecture training context limit from `model_info["*.context_length"]`.
pub fn parse_ollama_show_context(body: &Value) -> (Option<u64>, Option<u64>) {
    let mut configured = None;
    if let Some(params) = body.get("parameters").and_then(Value::as_str) {
        for line in params.lines() {
            let mut parts = line.split_whitespace();
            if parts.next().is_some_and(|k| k.eq_ignore_ascii_case("num_ctx"))
                && let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok())
                && val > 0
            {
                configured = Some(val);
            }
        }
    }
    let mut max_ctx: Option<u64> = None;
    if let Some(info) = body.get("model_info").and_then(Value::as_object) {
        for (k, v) in info {
            if k.ends_with(".context_length")
                && let Some(n) = v.as_u64().filter(|&n| n > 0)
            {
                max_ctx = Some(max_ctx.map_or(n, |cur| cur.max(n)));
            }
        }
    }
    (configured, max_ctx)
}

/// Returns `true` when `url` targets Ollama's default port (`:11434`).
pub fn is_ollama_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return false;
    }
    reqwest::Url::parse(trimmed)
        .or_else(|_| reqwest::Url::parse(&format!("http://{trimmed}")))
        .is_ok_and(|parsed| parsed.port() == Some(11434))
}

fn is_ollama_models_response(url: &str, body: &Value) -> bool {
    if is_ollama_url(url) {
        return true;
    }
    body.get("data")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                item.get("owned_by")
                    .and_then(Value::as_str)
                    .is_some_and(|o| o.eq_ignore_ascii_case("library") || o.eq_ignore_ascii_case("ollama"))
            })
        })
}

fn ollama_origin(base_url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(base_url.trim())
        .or_else(|_| reqwest::Url::parse(&format!("http://{}", base_url.trim())))
        .ok()?;
    let host = parsed.host_str()?;
    let scheme = parsed.scheme();
    Some(match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    })
}

async fn probe_ollama_ps_contexts(
    base_url: &str,
    api_key: &str,
) -> std::collections::HashMap<String, u64> {
    if !is_local_url(base_url) {
        return std::collections::HashMap::new();
    }
    let Some(origin) = ollama_origin(base_url) else {
        return std::collections::HashMap::new();
    };
    let ps_url = format!("{origin}/api/ps");
    let mut req = crate::wire::http_client()
        .get(&ps_url)
        .timeout(Duration::from_millis(350));
    let key = api_key.trim();
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let Ok(resp) = req.send().await else {
        return std::collections::HashMap::new();
    };
    if !resp.status().is_success() {
        return std::collections::HashMap::new();
    }
    let Ok(raw_bytes) = read_bounded_response_bytes(resp, 1024 * 1024).await else {
        return std::collections::HashMap::new();
    };
    let Ok(body) = serde_json::from_slice::<Value>(&raw_bytes) else {
        return std::collections::HashMap::new();
    };
    parse_ollama_ps_contexts(&body)
}

/// Best-effort probe of Ollama's `POST /api/show` to learn a model's configured Modelfile
/// `num_ctx` and its maximum supported context length (`<arch>.context_length`). Also caches the
/// reported `capabilities` (tools, vision, thinking) for the model.
pub async fn probe_ollama_model_context(
    base_url: &str,
    api_key: &str,
    model: &str,
) -> Option<(Option<u64>, Option<u64>)> {
    if !is_local_url(base_url) || model.trim().is_empty() {
        return None;
    }
    let origin = ollama_origin(base_url)?;
    let show_url = format!("{origin}/api/show");
    let mut req = crate::wire::http_client()
        .post(&show_url)
        .json(&serde_json::json!({ "model": model.trim() }))
        .timeout(Duration::from_millis(500));
    let key = api_key.trim();
    if !key.is_empty() {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let raw_bytes = read_bounded_response_bytes(resp, 1024 * 1024).await.ok()?;
    let body: Value = serde_json::from_slice(&raw_bytes).ok()?;
    crate::wire::record_local_model_capabilities(
        base_url,
        Some(model.trim()),
        crate::wire::parse_ollama_show_capabilities(&body),
    );
    let parsed = parse_ollama_show_context(&body);
    if parsed.0.is_none() && parsed.1.is_none() {
        None
    } else {
        Some(parsed)
    }
}

/// Returns `true` when `body` matches a supported model-list envelope (`{"data": [...]}`,
/// `{"models": [...]}`, OpenAI/Ollama's empty `{"object": "list", "data": null}`, or a
/// non-empty catalog JSON array of model objects such as GitHub Models `/catalog/models`).
///
/// Rejects arbitrary JSON objects and empty arrays returned by unrelated local HTTP servers on
/// common ports (e.g. `:8080` or `:8000`) so local auto-discovery never misidentifies them.
pub(crate) fn is_models_list_payload(body: &Value) -> bool {
    if let Some(arr) = body.as_array() {
        return arr.first().and_then(Value::as_object).is_some_and(|obj| {
            obj.get("id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        });
    }
    let Some(obj) = body.as_object() else {
        return false;
    };
    obj.get("data").is_some_and(Value::is_array)
        || obj.get("models").is_some_and(Value::is_array)
        || (obj.get("object").and_then(Value::as_str) == Some("list")
            && obj.get("data").is_some_and(Value::is_null))
}

/// Parses OpenAI `/v1/models` (`{"data": [...]}`), llama.cpp (`{"models": [...]}`),
/// Google Gemini `/v1beta/models` (`{"models": [{"name": "models/...", "inputTokenLimit": ...}]}`),
/// and GitHub Models `/catalog/models` (`[{"id": "...", "limits": {"max_input_tokens": ...}}]`).
pub fn parse_models_response(body: &Value) -> Vec<ModelInfo> {
    parse_models_response_with_flags(body)
        .into_iter()
        .map(|(m, _)| m)
        .collect()
}

fn parse_models_response_with_flags(body: &Value) -> Vec<(ModelInfo, bool)> {
    let items = body["data"]
        .as_array()
        .or_else(|| body["models"].as_array())
        .or_else(|| body.as_array());
    let Some(items) = items else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        // Skip non-generative Google models (e.g. embedding/aqa) when capabilities are declared.
        if let Some(methods) = item["supportedGenerationMethods"].as_array()
            && !methods
                .iter()
                .any(|m| m.as_str() == Some("generateContent"))
        {
            continue;
        }
        let Some(raw_id) = item["id"]
            .as_str()
            .or_else(|| item["model"].as_str())
            .or_else(|| item["name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let id = raw_id.strip_prefix("models/").unwrap_or(raw_id);
        // Router entries for paused/interrupted downloads (`incomplete`) can't serve requests.
        let raw_status = item["status"]["value"]
            .as_str()
            .or_else(|| item["status"].as_str());
        if raw_status.is_some_and(|s| s.trim().eq_ignore_ascii_case("incomplete")) {
            continue;
        }
        let load_status = ModelLoadStatus::from_status_value(&item["status"]);
        // Filter out non-chat auxiliary GGUFs/models (multimodal projectors, embeddings,
        // rerankers, Whisper/TTS audio models) unless the user explicitly has one loaded.
        if load_status != Some(ModelLoadStatus::Loaded) && is_non_chat_model_id(id) {
            continue;
        }
        let positive = |v: &Value| v.as_u64().filter(|&n| n > 0);
        let runtime_ctx = positive(&item["context_window"])
            .or_else(|| positive(&item["context_length"]))
            .or_else(|| positive(&item["meta"]["n_ctx"]));
        let train_max = positive(&item["meta"]["n_ctx_train"])
            .or_else(|| positive(&item["max_context_length"]))
            .or_else(|| positive(&item["inputTokenLimit"]))
            .or_else(|| positive(&item["limits"]["max_input_tokens"]));
        let inferred = infer_context_window(id);
        let context_window = runtime_ctx.or(train_max).or(inferred);
        let max_context_window = train_max
            .or(runtime_ctx)
            .or(inferred)
            .map(|m| context_window.map_or(m, |c| m.max(c)));
        let label = infer_model_label(item);
        let rank = item["rank"]
            .as_u64()
            .or_else(|| item["meta"]["rank"].as_u64())
            .and_then(|v| u32::try_from(v).ok());
        out.push((
            ModelInfo {
                id: id.to_string(),
                context_window,
                max_context_window,
                load_status,
                label,
                rank,
            },
            runtime_ctx.is_some(),
        ));
    }
    if out
        .iter()
        .any(|(m, _)| m.load_status.is_some() || m.label.is_some() || m.rank.is_some())
    {
        // Stable sort so loaded models and presets surface above cache copies and drafts while
        // preserving server order within each tier.
        out.sort_by_key(|(m, _)| m.effective_rank());
    }
    out
}

/// Returns `true` for non-chat auxiliary model IDs (multimodal projectors, embeddings,
/// rerankers, speech/TTS/image-gen models) that should not clutter `/model` pickers.
pub fn is_non_chat_model_id(id: &str) -> bool {
    let lower = id.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    lower.contains("mmproj")
        || lower.contains("embed")
        || lower.contains("rerank")
        || lower.contains("bge-m3")
        || lower.contains("bge-large")
        || lower.contains("bge-small")
        || lower.contains("whisper")
        || lower.contains("kokoro")
        || lower.contains("parakeet")
        || lower.contains("tts-")
        || lower.ends_with("-tts")
        || lower.contains("dall-e")
        || lower.contains("imagen-")
}

/// Extracts or infers a concise origin/role badge for `/model` pickers (`preset`, `hf cache`,
/// `draft for <preset>`, etc.) from `llama-server` router metadata or custom provider fields.
fn infer_model_label(item: &Value) -> Option<String> {
    if let Some(explicit) = item["label"]
        .as_str()
        .or_else(|| item["meta"]["label"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(explicit.to_string());
    }
    if let Some(draft_for) = item["draft_for"]
        .as_str()
        .or_else(|| item["meta"]["draft_for"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(format!("draft for {draft_for}"));
    }
    if item["is_draft"].as_bool() == Some(true)
        || item["meta"]["is_draft"].as_bool() == Some(true)
    {
        return Some("draft".to_string());
    }
    if item["is_preset"].as_bool() == Some(true)
        || item["preset"].as_bool() == Some(true)
        || item["source"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("preset"))
    {
        return Some("preset".to_string());
    }
    if item["in_cache"].as_bool() == Some(true)
        || item["source"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("hf_cache") || s.eq_ignore_ascii_case("hf-cache") || s.eq_ignore_ascii_case("cache"))
        || item["path"]
            .as_str()
            .or_else(|| item["status"]["args"].as_array().and_then(|a| a.iter().filter_map(Value::as_str).find(|s| s.contains("huggingface") || s.contains("llama.cpp"))))
            .is_some_and(|p| p.contains("huggingface") || p.contains("/.cache/"))
    {
        return Some("hf cache".to_string());
    }
    None
}

/// Estimated cloud API pricing in USD per 1,000,000 tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricing {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
    pub cache_read_per_mtok: f64,
    pub cache_write_per_mtok: f64,
    /// Optional higher rate applied to a whole request once its prompt grows past a size
    /// threshold (e.g. Gemini Pro above 200k input tokens).
    pub long_context: Option<LongContextPricing>,
}

/// Long-context price tier: every token of a request whose prompt (total input, cached reads and
/// cache writes included) exceeds `above_tokens` is billed at these rates instead of the base ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongContextPricing {
    pub above_tokens: u64,
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
    pub cache_read_per_mtok: f64,
    pub cache_write_per_mtok: f64,
}

/// Token counts of one or more requests, used for split (base vs long-context) cost estimates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageTokens {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
}

impl From<crate::TokenUsage> for UsageTokens {
    fn from(u: crate::TokenUsage) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            cached_tokens: u.cached_tokens,
            cache_write_tokens: u.cache_write_tokens,
        }
    }
}

impl UsageTokens {
    pub fn saturating_sub(self, other: Self) -> Self {
        Self {
            prompt_tokens: self.prompt_tokens.saturating_sub(other.prompt_tokens),
            completion_tokens: self.completion_tokens.saturating_sub(other.completion_tokens),
            cached_tokens: self.cached_tokens.saturating_sub(other.cached_tokens),
            cache_write_tokens: self.cache_write_tokens.saturating_sub(other.cache_write_tokens),
        }
    }

    pub fn saturating_add(self, other: Self) -> Self {
        Self {
            prompt_tokens: self.prompt_tokens.saturating_add(other.prompt_tokens),
            completion_tokens: self.completion_tokens.saturating_add(other.completion_tokens),
            cached_tokens: self.cached_tokens.saturating_add(other.cached_tokens),
            cache_write_tokens: self.cache_write_tokens.saturating_add(other.cache_write_tokens),
        }
    }

    pub fn is_zero(&self) -> bool {
        *self == Self::default()
    }
}

impl ModelPricing {
    /// Flat pricing with no long-context tier.
    pub const fn flat(input: f64, output: f64, cache_read: f64, cache_write: f64) -> Self {
        Self {
            input_per_mtok: input,
            output_per_mtok: output,
            cache_read_per_mtok: cache_read,
            cache_write_per_mtok: cache_write,
            long_context: None,
        }
    }

    /// Adds a long-context tier above `above_tokens` prompt tokens. Cache rates scale with the
    /// input rate (a model whose cached reads cost 10% of input keeps that ratio in the tier).
    pub fn with_long_context(mut self, above_tokens: u64, input: f64, output: f64) -> Self {
        let scale = |base: f64| {
            if self.input_per_mtok > 0.0 {
                base * input / self.input_per_mtok
            } else {
                input
            }
        };
        self.long_context = Some(LongContextPricing {
            above_tokens,
            input_per_mtok: input,
            output_per_mtok: output,
            cache_read_per_mtok: scale(self.cache_read_per_mtok),
            cache_write_per_mtok: scale(self.cache_write_per_mtok),
        });
        self
    }

    /// Prompt size above which requests are billed at the long-context tier, if any.
    pub fn long_context_threshold(&self) -> Option<u64> {
        self.long_context.map(|t| t.above_tokens)
    }

    /// `true` when a request with `prompt_tokens` of input is billed at the long-context tier.
    pub fn is_long_context_request(&self, prompt_tokens: u64) -> bool {
        self.long_context_threshold()
            .is_some_and(|above| prompt_tokens > above)
    }

    /// The flat rates that apply to a request with `prompt_tokens` of input.
    pub fn rates_for_prompt(self, prompt_tokens: u64) -> Self {
        match self.long_context {
            Some(t) if prompt_tokens > t.above_tokens => Self::flat(
                t.input_per_mtok,
                t.output_per_mtok,
                t.cache_read_per_mtok,
                t.cache_write_per_mtok,
            ),
            _ => Self {
                long_context: None,
                ..self
            },
        }
    }

    fn flat_cost(self, u: UsageTokens) -> f64 {
        let uncached_input = u
            .prompt_tokens
            .saturating_sub(u.cached_tokens)
            .saturating_sub(u.cache_write_tokens);
        (uncached_input as f64 * self.input_per_mtok
            + u.cached_tokens as f64 * self.cache_read_per_mtok
            + u.cache_write_tokens as f64 * self.cache_write_per_mtok
            + u.completion_tokens as f64 * self.output_per_mtok)
            / 1_000_000.0
    }

    /// Computes the estimated USD cost of **one request**.
    ///
    /// `prompt_tokens` is treated as total input tokens (including `cached_tokens` and
    /// `cache_write_tokens` when reported). Uncached input tokens are billed at
    /// `input_per_mtok`, cached reads at `cache_read_per_mtok`, cache writes at
    /// `cache_write_per_mtok`, and `completion_tokens` at `output_per_mtok`. When the prompt
    /// exceeds the long-context threshold, the whole request uses the tier's rates.
    ///
    /// Summed usage from several requests must go through [`Self::cost_usd_split`] instead, so
    /// many small requests never add up to a false long-context charge.
    pub fn cost_usd(
        self,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
        cache_write_tokens: u64,
    ) -> f64 {
        self.rates_for_prompt(prompt_tokens).flat_cost(UsageTokens {
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            cache_write_tokens,
        })
    }

    /// Computes the estimated USD cost of summed usage, where `long_context` is the part of
    /// `total` that came from requests billed at the long-context tier.
    pub fn cost_usd_split(self, total: UsageTokens, long_context: UsageTokens) -> f64 {
        let base = Self {
            long_context: None,
            ..self
        };
        let normal = total.saturating_sub(long_context);
        match self.long_context {
            Some(t) => {
                base.flat_cost(normal)
                    + Self::flat(
                        t.input_per_mtok,
                        t.output_per_mtok,
                        t.cache_read_per_mtok,
                        t.cache_write_per_mtok,
                    )
                    .flat_cost(long_context)
            }
            None => base.flat_cost(total),
        }
    }
}

/// Validates and normalizes a user-entered custom API endpoint URL (local, LAN, or remote).
///
/// Supports full `http://` / `https://` URLs as well as convenient shorthands:
/// - `:8001` or `:8001/v1` → `http://127.0.0.1:8001/v1`
/// - `localhost:8001`, `127.0.0.1:8080`, `192.168.1.50:8080`, `mybox.local:11434` → `http://.../v1`
/// - `api.example.com/v1` → `https://api.example.com/v1`
///
/// Explicit query strings (e.g. Azure `?api-version=...`) and explicit protocol endpoint suffixes
/// (`/chat/completions`, `/messages`, `/responses`, `:streamGenerateContent`) are preserved
/// verbatim; otherwise `/v1` is appended when the path is empty.
pub fn validate_and_normalize_endpoint_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Endpoint URL cannot be empty.".into());
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("Endpoint URL must not contain whitespace or control characters.".into());
    }

    let expanded = if let Some(rest) = trimmed.strip_prefix(':') {
        let port_str = rest.split(['/', '?']).next().unwrap_or("");
        if port_str.parse::<u16>().ok().is_none_or(|p| p == 0) {
            return Err(format!("Invalid local port shorthand `{trimmed}` (expected e.g. `:8001`)."));
        }
        format!("http://127.0.0.1{trimmed}")
    } else if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        let authority = trimmed.split(['/', '?']).next().unwrap_or("");
        let host_only = strip_port_from_authority(authority);
        if host_only.is_empty() {
            return Err("Endpoint URL is missing a hostname.".into());
        }
        let lower = host_only.trim_matches(['[', ']']).to_ascii_lowercase();
        let is_ip = lower.parse::<std::net::IpAddr>().is_ok();
        let is_local_name = matches!(lower.as_str(), "localhost" | "host.docker.internal")
            || lower.ends_with(".local");
        if is_ip || is_local_name {
            format!("http://{trimmed}")
        } else if lower.contains('.') {
            format!("https://{trimmed}")
        } else {
            return Err(
                "Include `http://` or `https://` (or use `localhost:PORT`, `:PORT`, or a domain)."
                    .into(),
            );
        }
    };

    let parsed = reqwest::Url::parse(&expanded)
        .map_err(|e| format!("Invalid endpoint URL `{trimmed}`: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "Unsupported URL scheme `{}` (expected `http://` or `https://`).",
            parsed.scheme()
        ));
    }
    if parsed.host_str().is_none_or(|h| h.is_empty()) {
        return Err("Endpoint URL is missing a host.".into());
    }

    let cleaned = expanded.trim_end_matches('/');
    if is_native_gemini_url(cleaned) && !has_non_root_path(cleaned) {
        if let Some(split_idx) = cleaned.find(['?', '#']) {
            let (prefix, suffix) = cleaned.split_at(split_idx);
            Ok(format!("{}/v1beta{suffix}", prefix.trim_end_matches('/')))
        } else {
            Ok(format!("{cleaned}/v1beta"))
        }
    } else if cleaned.contains('?') || WireProtocol::explicit_from_endpoint_url(cleaned).is_some() {
        Ok(cleaned.to_string())
    } else {
        Ok(normalize_base_url(cleaned))
    }
}

fn strip_port_from_authority(authority: &str) -> &str {
    if let Some(after_bracket) = authority.strip_prefix('[') {
        if let Some(end) = after_bracket.find(']') {
            return &authority[..=end + 1];
        }
        return authority;
    }
    match authority.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => host,
        _ => authority,
    }
}

/// Suggests a clean, unique profile name derived from an endpoint URL (e.g. `local-8001`,
/// `lan-50-8080`, `litellm`, `my-mac`).
pub fn suggest_profile_name_from_url<S: AsRef<str>>(
    raw_url: &str,
    existing: impl IntoIterator<Item = S>,
) -> String {
    let existing_lower: std::collections::HashSet<String> = existing
        .into_iter()
        .map(|s| s.as_ref().trim().to_ascii_lowercase())
        .collect();

    let base = derive_base_profile_name(raw_url);
    if !existing_lower.contains(&base) {
        return base;
    }
    for n in 2..=999 {
        let candidate = format!("{base}-{n}");
        if !existing_lower.contains(&candidate) {
            return candidate;
        }
    }
    format!("{base}-custom")
}

fn derive_base_profile_name(raw_url: &str) -> String {
    let normalized = validate_and_normalize_endpoint_url(raw_url)
        .unwrap_or_else(|_| raw_url.trim().to_string());
    let Ok(parsed) = reqwest::Url::parse(&normalized) else {
        return "custom-api".to_string();
    };
    let Some(host) = parsed.host_str() else {
        return "custom-api".to_string();
    };
    let lower = host
        .trim_matches(['[', ']'])
        .trim_end_matches('.')
        .to_ascii_lowercase();

    let candidate = if let Some(preset) = find_provider_by_url(&normalized) {
        format!("{}-custom", preset.id)
    } else if is_local_url(&normalized) {
        if lower.ends_with(".local") {
            let stem = lower.trim_end_matches(".local");
            match parsed.port() {
                Some(p) => format!("{stem}-{p}"),
                None => stem.to_string(),
            }
        } else {
            match parsed.port() {
                Some(p) => format!("local-{p}"),
                None => "local-api".to_string(),
            }
        }
    } else if let Ok(ip) = lower.parse::<std::net::IpAddr>() {
        match (ip, parsed.port()) {
            (std::net::IpAddr::V4(v4), Some(p)) => format!("lan-{}-{p}", v4.octets()[3]),
            (std::net::IpAddr::V4(v4), None) => format!("lan-{}", v4.octets()[3]),
            (_, Some(p)) => format!("lan-{p}"),
            (_, None) => "lan-api".to_string(),
        }
    } else {
        let stripped = lower
            .strip_prefix("api.")
            .or_else(|| lower.strip_prefix("llm."))
            .or_else(|| lower.strip_prefix("ai."))
            .or_else(|| lower.strip_prefix("inference."))
            .unwrap_or(&lower);
        let parts: Vec<&str> = stripped.split('.').filter(|s| !s.is_empty()).collect();
        let core = match parts.as_slice() {
            [first, last]
                if matches!(
                    *last,
                    "com" | "ai" | "io" | "dev" | "org" | "net" | "co" | "sh" | "xyz" | "app"
                ) =>
            {
                (*first).to_string()
            }
            [first, second, last]
                if matches!(
                    *last,
                    "com" | "ai" | "io" | "dev" | "org" | "net" | "co" | "sh" | "xyz" | "app"
                ) =>
            {
                format!("{first}-{second}")
            }
            [first, ..] => (*first).to_string(),
            [] => "custom-api".to_string(),
        };
        if let Some(p) = parsed.port() {
            format!("{core}-{p}")
        } else {
            core
        }
    };

    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in candidate.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if matches!(ch, '-' | '_' | '.') && !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty()
        || matches!(
            slug.as_str(),
            "add" | "new" | "edit" | "delete" | "remove" | "rm"
        )
    {
        "custom-api".to_string()
    } else if slug.len() > 48 {
        slug[..48].trim_end_matches('-').to_string()
    } else {
        slug
    }
}

/// Returns `true` when `url` targets a local / loopback inference server (`localhost`,
/// `127.0.0.1`, `[::1]`, `0.0.0.0`, `host.docker.internal`, or `*.local`).
pub fn is_local_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return true;
    }
    let parsed = reqwest::Url::parse(trimmed)
        .or_else(|_| reqwest::Url::parse(&format!("http://{trimmed}")));
    let Ok(parsed) = parsed else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let lower = host.trim_matches(['[', ']']).trim_end_matches('.').to_ascii_lowercase();
    if let Ok(ip) = lower.parse::<std::net::IpAddr>() {
        let is_loopback = match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback() || v4.is_unspecified(),
            std::net::IpAddr::V6(v6) => {
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
        };
        return is_loopback;
    }
    matches!(lower.as_str(), "localhost" | "host.docker.internal") || lower.ends_with(".local")
}

fn parsed_url_host(url: &str) -> Option<(String, String)> {
    let parsed = reqwest::Url::parse(url.trim())
        .or_else(|_| reqwest::Url::parse(&format!("https://{}", url.trim())))
        .ok()?;
    let host = parsed
        .host_str()?
        .trim_matches(['[', ']'])
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let path = parsed.path().to_ascii_lowercase();
    Some((host, path))
}

pub(crate) fn is_native_gemini_url(url: &str) -> bool {
    let Some((host, path)) = parsed_url_host(url) else {
        return false;
    };
    host == "generativelanguage.googleapis.com"
        && !(path.contains("/openai/") || path.ends_with("/openai"))
}

pub(crate) fn is_anthropic_api_url(url: &str) -> bool {
    parsed_url_host(url).is_some_and(|(host, _)| host == "api.anthropic.com")
}

pub(crate) fn is_openrouter_url(url: &str) -> bool {
    parsed_url_host(url).is_some_and(|(host, _)| host == "openrouter.ai" || host.ends_with(".openrouter.ai"))
}

pub(crate) fn is_github_models_url(url: &str) -> bool {
    parsed_url_host(url).is_some_and(|(host, _)| host == "models.github.ai")
}

/// Returns `true` for Azure OpenAI endpoints (`*.openai.azure.com` or `*.cognitiveservices.azure.com`)
/// that authenticate static API keys via the `api-key` header instead of `Authorization: Bearer`.
pub(crate) fn is_azure_openai_url(url: &str) -> bool {
    parsed_url_host(url).is_some_and(|(host, _)| {
        host.ends_with(".openai.azure.com")
            || host == "openai.azure.com"
            || host.ends_with(".cognitiveservices.azure.com")
    })
}

async fn read_bounded_response_bytes(
    resp: reqwest::Response,
    max_bytes: usize,
) -> anyhow::Result<Vec<u8>> {
    use futures_util::StreamExt;
    if let Some(len) = resp.content_length()
        && len > max_bytes as u64
    {
        bail!("HTTP response body exceeded {max_bytes} byte limit ({len} bytes)");
    }
    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading HTTP response body")?;
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            bail!("HTTP response body exceeded {max_bytes} byte limit");
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Best-effort USD pricing lookup for common cloud API models.
///
/// Returns `None` for local endpoints (`is_local == true`) or unrecognized models so Entropy
/// never displays fabricated dollar amounts for local hardware or unknown gateways.
pub fn estimate_model_pricing(model: &str, is_local: bool) -> Option<ModelPricing> {
    if is_local {
        return None;
    }
    let normalized = model.trim().to_ascii_lowercase();
    // Strip optional gateway prefix (e.g. `anthropic/claude-sonnet-4.5` -> `claude-sonnet-4.5`).
    let m = normalized.rsplit('/').next().unwrap_or(&normalized);

    if let Some(tiered) = long_context_tiered_pricing(m) {
        return Some(tiered);
    }

    let pricing = if m.contains("claude") {
        if m.contains("opus-4-5") || m.contains("opus-4.5") || m.contains("opus-4-6") || m.contains("opus-4.6") {
            ModelPricing::flat(5.0, 25.0, 0.50, 6.25)
        } else if m.contains("opus") {
            ModelPricing::flat(15.0, 75.0, 1.50, 18.75)
        } else if m.contains("haiku-4") || m.contains("haiku-4.5") || m.contains("haiku-4-5") {
            ModelPricing::flat(1.0, 5.0, 0.10, 1.25)
        } else if m.contains("haiku") {
            ModelPricing::flat(0.80, 4.0, 0.08, 1.0)
        } else {
            // Sonnet 3.5 / 3.7 / 4 / 4.5 / 4.6
            ModelPricing::flat(3.0, 15.0, 0.30, 3.75)
        }
    } else if m.starts_with("gpt-6") || m.contains("gpt-6") {
        if m.contains("nano") {
            ModelPricing::flat(0.10, 0.60, 0.01, 0.10)
        } else if m.contains("mini") || m.contains("luna") {
            ModelPricing::flat(0.30, 2.40, 0.03, 0.30)
        } else {
            ModelPricing::flat(1.50, 12.0, 0.15, 1.50)
        }
    } else if m.starts_with("gpt-5") || m.contains("gpt-5") {
        if m.contains("nano") {
            ModelPricing::flat(0.05, 0.40, 0.005, 0.05)
        } else if m.contains("mini") {
            ModelPricing::flat(0.25, 2.0, 0.025, 0.25)
        } else {
            ModelPricing::flat(1.25, 10.0, 0.125, 1.25)
        }
    } else if m.contains("gpt-4.1") {
        if m.contains("nano") {
            ModelPricing::flat(0.10, 0.40, 0.025, 0.10)
        } else if m.contains("mini") {
            ModelPricing::flat(0.40, 1.60, 0.10, 0.40)
        } else {
            ModelPricing::flat(2.0, 8.0, 0.50, 2.0)
        }
    } else if m.contains("gpt-4o") {
        if m.contains("mini") {
            ModelPricing::flat(0.15, 0.60, 0.075, 0.15)
        } else {
            ModelPricing::flat(2.50, 10.0, 1.25, 2.50)
        }
    } else if m.starts_with("o4-mini") {
        ModelPricing::flat(1.10, 4.40, 0.275, 1.10)
    } else if m.starts_with("o3") {
        ModelPricing::flat(2.0, 8.0, 0.50, 2.0)
    } else if m.contains("gemini-3") || m.contains("gemini-4") {
        if m.contains("flash") {
            ModelPricing::flat(0.30, 2.50, 0.075, 0.30)
        } else {
            ModelPricing::flat(1.25, 10.0, 0.3125, 1.25)
        }
    } else if m.contains("gemini-2.5-pro") {
        ModelPricing::flat(1.25, 10.0, 0.3125, 1.25)
    } else if m.contains("gemini-2.5-flash") {
        ModelPricing::flat(0.30, 2.50, 0.075, 0.30)
    } else if m.contains("gemini-2.0-flash") {
        ModelPricing::flat(0.10, 0.40, 0.025, 0.10)
    } else if m.contains("deepseek-v4-pro") {
        ModelPricing::flat(0.55, 2.19, 0.055, 0.55)
    } else if m.contains("deepseek-v4-flash") || m.contains("deepseek-v4") {
        ModelPricing::flat(0.27, 1.10, 0.027, 0.27)
    } else if m.contains("deepseek-reasoner") || m.contains("deepseek-r1") {
        ModelPricing::flat(0.55, 2.19, 0.14, 0.55)
    } else if m.contains("deepseek") {
        ModelPricing::flat(0.27, 1.10, 0.07, 0.27)
    } else if m.contains("grok-4") {
        if m.contains("fast") || m.contains("mini") {
            ModelPricing::flat(0.20, 0.50, 0.05, 0.20)
        } else {
            ModelPricing::flat(3.0, 15.0, 0.75, 3.0)
        }
    } else if m.contains("grok-3") {
        if m.contains("mini") {
            ModelPricing::flat(0.30, 0.50, 0.075, 0.30)
        } else {
            ModelPricing::flat(3.0, 15.0, 0.75, 3.0)
        }
    } else if m.contains("grok-code") {
        ModelPricing::flat(0.20, 1.50, 0.02, 0.20)
    } else if m.contains("codestral") {
        ModelPricing::flat(0.30, 0.90, 0.30, 0.30)
    } else if m.contains("devstral") {
        ModelPricing::flat(0.10, 0.30, 0.10, 0.10)
    } else if m.contains("mistral-large") {
        ModelPricing::flat(2.0, 6.0, 2.0, 2.0)
    } else if m.contains("kimi-k2.5") || m.contains("kimi-k2") {
        ModelPricing::flat(0.60, 2.50, 0.15, 0.60)
    } else if m.contains("glm-5") {
        ModelPricing::flat(1.0, 3.20, 0.20, 1.0)
    } else if m.contains("glm-4.7") || m.contains("glm-4.6") || m.contains("glm-4.5") {
        ModelPricing::flat(0.60, 2.20, 0.11, 0.60)
    } else if m.contains("minimax-m2") {
        ModelPricing::flat(0.30, 1.20, 0.03, 0.30)
    } else if m.contains("qwen3-coder") {
        ModelPricing::flat(1.0, 5.0, 0.20, 1.0)
    } else {
        return None;
    };
    Some(pricing)
}

/// `true` when `m` is `name` itself or a dated snapshot of it (`name-2026-…`, `name-20261201`).
fn is_model_or_snapshot(m: &str, name: &str) -> bool {
    m == name
        || m.strip_prefix(name)
            .and_then(|rest| rest.strip_prefix('-'))
            .is_some_and(|rest| rest.starts_with("20"))
}

/// Built-in rates for models whose providers bill a whole request at a higher rate once its
/// prompt passes a size threshold (provider pricing pages, checked 2026-12-30).
///
/// - OpenAI: above 272k input tokens (cached input included), input and cached input cost 2x and
///   output 1.5x.
/// - Gemini 3.1 Pro: above 200k prompt tokens.
/// - Claude Haiku 5.5: above 100k prompt tokens (cache reads and writes count toward it).
/// - Grok 4.3 / 4.5+ / 4.20: above 200k prompt tokens.
fn long_context_tiered_pricing(m: &str) -> Option<ModelPricing> {
    const OPENAI_LONG_ABOVE: u64 = 272_000;
    let openai = |input: f64, cached: f64, output: f64| {
        ModelPricing::flat(input, output, cached, input).with_long_context(
            OPENAI_LONG_ABOVE,
            input * 2.0,
            output * 1.5,
        )
    };
    let any = |names: &[&str]| names.iter().any(|n| is_model_or_snapshot(m, n));
    let pricing = if any(&["gpt-6.3-astra", "gpt-6.2-astra"]) {
        openai(8.0, 0.40, 40.0)
    } else if any(&["gpt-6-astra"]) {
        openai(10.0, 1.0, 50.0)
    } else if any(&["gpt-6.2-sol", "gpt-6.1-sol"]) {
        openai(2.0, 0.10, 10.0)
    } else if any(&["gpt-6-sol"]) {
        openai(2.0, 0.20, 10.0)
    } else if any(&["gpt-6.1-terra"]) {
        openai(1.0, 0.05, 5.0)
    } else if any(&["gpt-6-luna"]) {
        openai(0.10, 0.01, 0.50)
    } else if any(&["gpt-5.6-sol", "gpt-5.5"]) {
        openai(5.0, 0.50, 30.0)
    } else if any(&["gpt-5.6-terra"]) {
        openai(2.0, 0.20, 12.0)
    } else if any(&["gpt-5.6-luna"]) {
        openai(0.20, 0.02, 1.20)
    } else if any(&["gpt-5.4"]) {
        openai(2.50, 0.25, 15.0)
    } else if any(&["gpt-5.5-pro", "gpt-5.4-pro"]) {
        // No cached-input discount on the pro models.
        openai(30.0, 30.0, 180.0)
    } else if m.starts_with("gemini-3.1-pro") {
        ModelPricing::flat(2.0, 12.0, 0.20, 2.0).with_long_context(200_000, 4.0, 18.0)
    } else if any(&["claude-haiku-5-5", "claude-haiku-5.5"]) {
        ModelPricing::flat(0.10, 0.50, 0.01, 0.125).with_long_context(100_000, 0.50, 2.50)
    } else if ["grok-4.7", "grok-4.6", "grok-4.5"]
        .iter()
        .any(|n| m.starts_with(n))
    {
        ModelPricing::flat(2.0, 6.0, 0.50, 2.0).with_long_context(200_000, 4.0, 12.0)
    } else if ["grok-4.3", "grok-4.20"].iter().any(|n| m.starts_with(n)) {
        ModelPricing::flat(1.25, 2.50, 0.3125, 1.25).with_long_context(200_000, 2.50, 5.0)
    } else {
        return None;
    };
    Some(pricing)
}

/// Returns a provider/model-aware default SSE idle timeout.
///
/// DeepSeek, Google Gemini, and Moonshot Kimi cloud thinking endpoints frequently spend >3 minutes
/// reasoning or prefilling before emitting the first chunk, so they default to 10 minutes (matching
/// OpenCode v2.4+); all other endpoints default to `crate::wire::DEFAULT_STREAM_IDLE_TIMEOUT` (300s).
pub fn default_stream_idle_timeout(endpoint_url: &str, model: &str) -> Duration {
    if !is_local_url(endpoint_url) {
        let u = endpoint_url.to_ascii_lowercase();
        let m = model.to_ascii_lowercase();
        if u.contains("deepseek.com")
            || u.contains("generativelanguage.googleapis.com")
            || u.contains("moonshot.ai")
            || m.contains("deepseek")
            || m.contains("gemini")
            || m.contains("kimi-k2.5")
            || m.contains("kimi-k2-thinking")
        {
            return Duration::from_secs(600);
        }
    }
    crate::wire::DEFAULT_STREAM_IDLE_TIMEOUT
}

/// Estimates USD cost for one usage sample on `(model, completions_url)`.
pub fn estimate_cost_usd(
    model: &str,
    endpoint_url: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
) -> Option<f64> {
    if prompt_tokens == 0 && completion_tokens == 0 {
        return None;
    }
    let pricing = estimate_model_pricing(model, is_local_url(endpoint_url))?;
    Some(pricing.cost_usd(prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens))
}

/// Formats a USD cost cleanly for terminal display (e.g. `$0.0042`, `$0.123`, `$1.25`).
pub fn format_usd(usd: f64) -> String {
    if usd < 0.01 {
        format!("${usd:.4}")
    } else if usd < 1.0 {
        format!("${usd:.3}")
    } else {
        format!("${usd:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_base_and_completions_urls() {
        assert_eq!(normalize_base_url("http://127.0.0.1:8787"), "http://127.0.0.1:8787/v1");
        assert_eq!(normalize_base_url("http://127.0.0.1:8787/v1/"), "http://127.0.0.1:8787/v1");
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com/v1beta/openai/"),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(
            completions_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            completions_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(models_url("http://127.0.0.1:8787/v1"), "http://127.0.0.1:8787/v1/models");
        // Non-`/v1` explicit API root paths must remain idempotent across double normalization.
        let api_root = normalize_base_url("https://proxy.example.com/api/chat/completions");
        assert_eq!(api_root, "https://proxy.example.com/api");
        assert_eq!(normalize_base_url(&api_root), api_root);
        assert_eq!(
            endpoint_url(&api_root, WireProtocol::OpenAiCompletions),
            "https://proxy.example.com/api/chat/completions"
        );
        let anth_root = normalize_base_url("https://proxy.example.com/anthropic/messages");
        assert_eq!(anth_root, "https://proxy.example.com/anthropic");
        assert_eq!(
            endpoint_url(&anth_root, WireProtocol::AnthropicMessages),
            "https://proxy.example.com/anthropic/messages"
        );
        // Root-mounted explicit endpoints must stay idempotent and not inject `/v1`.
        let root_mounted = normalize_base_url("https://proxy.example.com/chat/completions");
        assert_eq!(root_mounted, "https://proxy.example.com/chat/completions");
        assert_eq!(normalize_base_url(&root_mounted), root_mounted);
        assert_eq!(
            endpoint_url(&root_mounted, WireProtocol::OpenAiCompletions),
            "https://proxy.example.com/chat/completions"
        );
        assert_eq!(
            models_url(&root_mounted),
            "https://proxy.example.com/models"
        );
        // Explicit `/chat/completions` URLs must report `Some(OpenAiCompletions)` so provider
        // preset lookups do not rewrite them to `/responses` or `/messages`.
        assert_eq!(
            WireProtocol::explicit_from_endpoint_url("https://api.openai.com/v1/chat/completions"),
            Some(WireProtocol::OpenAiCompletions)
        );
        assert_eq!(
            WireProtocol::explicit_from_endpoint_url("https://api.openai.com/v1"),
            None
        );
    }

    #[test]
    fn finds_provider_presets_and_aliases() {
        assert_eq!(find_provider_preset("claude").unwrap().id, "anthropic");
        assert_eq!(find_provider_preset("OpenRouter").unwrap().api_key_env, Some("OPENROUTER_API_KEY"));
        assert_eq!(find_provider_preset("google").unwrap().id, "gemini");
        assert_eq!(find_provider_preset("llama.cpp").unwrap().id, "llama-server");
        assert_eq!(
            find_provider_by_url("http://localhost:11434").unwrap().id,
            "ollama"
        );
    }

    #[test]
    fn parses_openai_and_llamacpp_models() {
        let payload = json!({
            "data": [
                { "id": "qwen3-coder", "meta": { "n_ctx": 65536, "n_ctx_train": 262144 } },
                { "id": "gemma-4", "context_length": 32768 },
                { "id": "claude-sonnet-4-5" }
            ]
        });
        let models = parse_models_response(&payload);
        assert_eq!(models.len(), 3);
        assert_eq!(
            models[0],
            ModelInfo::new("qwen3-coder", Some(65536)).with_max_context_window(Some(262144))
        );
        assert_eq!(
            models[1],
            ModelInfo::new("gemma-4", Some(32768)).with_max_context_window(Some(32768))
        );
        assert_eq!(
            models[2],
            ModelInfo::new("claude-sonnet-4-5", Some(200_000)).with_max_context_window(Some(200_000))
        );

        // llama-server router mode reports `status.value` (`loaded` / `unloaded` / `loading`)
        // and surfaces loaded models ahead of unloaded ones.
        let router_payload = json!({
            "data": [
                { "id": "qwen3-32b", "status": { "value": "unloaded" } },
                { "id": "gemma-4-12b", "status": { "value": "loaded" }, "meta": { "n_ctx": 65536 } },
                { "id": "deepseek-v4-flash", "status": "loading" }
            ]
        });
        let router_models = parse_models_response(&router_payload);
        assert_eq!(router_models.len(), 3);
        assert_eq!(router_models[0].id, "gemma-4-12b");
        assert_eq!(router_models[0].load_status, Some(ModelLoadStatus::Loaded));
        assert_eq!(router_models[1].id, "deepseek-v4-flash");
        assert_eq!(router_models[1].load_status, Some(ModelLoadStatus::Loading));
        assert_eq!(router_models[2].id, "qwen3-32b");
        assert_eq!(router_models[2].load_status, Some(ModelLoadStatus::Unloaded));

        // Newer router states: sleeping ranks with loaded, failed loads (`failed: true` with
        // `value: unloaded`) and downloads sink to the bottom, incomplete downloads are hidden.
        let router_payload = json!({
            "data": [
                { "id": "broken", "status": { "value": "unloaded", "failed": true, "exit_code": 1 } },
                { "id": "fetching", "status": { "value": "downloading", "progress": {} } },
                { "id": "partial", "status": { "value": "incomplete", "args": [] } },
                { "id": "cold", "status": { "value": "unloaded" }, "context_length": 32768 },
                { "id": "napping", "status": { "value": "sleeping" } }
            ]
        });
        let router_models = parse_models_response(&router_payload);
        let summary: Vec<(&str, Option<ModelLoadStatus>)> = router_models
            .iter()
            .map(|m| (m.id.as_str(), m.load_status))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("napping", Some(ModelLoadStatus::Sleeping)),
                ("cold", Some(ModelLoadStatus::Unloaded)),
                ("broken", Some(ModelLoadStatus::Failed)),
                ("fetching", Some(ModelLoadStatus::Downloading)),
            ]
        );
        assert_eq!(router_models[1].context_window, Some(32768));
        assert!(ModelLoadStatus::Unloaded.wants_router_load());
        assert!(ModelLoadStatus::Failed.wants_router_load());
        assert!(!ModelLoadStatus::Loaded.wants_router_load());
        assert!(!ModelLoadStatus::Sleeping.wants_router_load());
        assert!(!ModelLoadStatus::Downloading.wants_router_load());
        assert_eq!(
            router_load_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/models/load"
        );
        assert_eq!(
            router_load_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/models/load"
        );
        assert_eq!(
            router_load_url("http://gpu-box:8080/llama/v1/"),
            "http://gpu-box:8080/llama/models/load"
        );

        // Native Google Gemini `/v1beta/models` format strips `models/`, reads `inputTokenLimit`,
        // and filters out embedding-only models.
        let gemini_payload = json!({
            "models": [
                {
                    "name": "models/gemini-2.5-pro",
                    "inputTokenLimit": 1048576,
                    "supportedGenerationMethods": ["generateContent", "countTokens"]
                },
                {
                    "name": "models/text-embedding-004",
                    "inputTokenLimit": 2048,
                    "supportedGenerationMethods": ["embedContent"]
                }
            ]
        });
        let gemini_models = parse_models_response(&gemini_payload);
        assert_eq!(
            gemini_models,
            vec![ModelInfo::new("gemini-2.5-pro", Some(1_048_576))
                .with_max_context_window(Some(1_048_576))]
        );
        assert_eq!(
            WireProtocol::from_endpoint_url("https://generativelanguage.googleapis.com/v1beta"),
            WireProtocol::GoogleGenAi
        );
        assert_eq!(
            WireProtocol::from_endpoint_url(
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            ),
            WireProtocol::OpenAiCompletions
        );

        // Zero-valued `context_window` / `meta.n_ctx` fields must be ignored so fallbacks apply.
        let zero_ctx_payload = json!({
            "data": [
                { "id": "qwen3-coder", "meta": { "n_ctx": 0, "n_ctx_train": 131072 } },
                { "id": "claude-sonnet-4-5", "context_window": 0 },
                { "id": "unknown-model", "context_length": 0 }
            ]
        });
        let zero_ctx_models = parse_models_response(&zero_ctx_payload);
        assert_eq!(zero_ctx_models[0].context_window, Some(131_072));
        assert_eq!(zero_ctx_models[1].context_window, Some(200_000));
        assert_eq!(zero_ctx_models[2].context_window, None);
    }

    #[test]
    fn estimates_cloud_pricing_with_cache_discount_and_skips_local_servers() {
        assert!(is_local_url("http://127.0.0.1:8787/v1/chat/completions"));
        assert!(is_local_url("http://localhost:8080/v1"));
        assert!(!is_local_url("https://api.anthropic.com/v1/messages"));

        // Local endpoints never produce fake API dollars.
        assert_eq!(
            estimate_cost_usd("claude-sonnet-4-5", "http://127.0.0.1:8080/v1", 10_000, 1_000, 0, 0),
            None
        );

        // Cloud Sonnet with 80% prompt cache hit:
        // 2,000 uncached @ $3/M ($0.006) + 8,000 cached @ $0.30/M ($0.0024) + 1,000 out @ $15/M ($0.015) = $0.0234
        let cost = estimate_cost_usd(
            "anthropic/claude-sonnet-4.5",
            "https://openrouter.ai/api/v1/chat/completions",
            10_000,
            1_000,
            8_000,
            0,
        )
        .unwrap();
        assert!((cost - 0.0234).abs() < 1e-6, "unexpected cost: {cost}");
        assert_eq!(format_usd(0.00421), "$0.0042");
        assert_eq!(format_usd(0.0234), "$0.023");
        assert_eq!(format_usd(1.5), "$1.50");

        // Updated context windows & newly covered provider pricing (Grok, Mistral).
        assert_eq!(infer_context_window("o3"), Some(200_000));
        assert_eq!(infer_context_window("o4-mini"), Some(200_000));
        assert_eq!(infer_context_window("gpt-5"), Some(400_000));
        assert_eq!(infer_context_window("claude-sonnet-4-1m"), Some(1_000_000));
        assert!(estimate_model_pricing("grok-4", false).is_some());
        assert!(estimate_model_pricing("codestral-latest", false).is_some());
        assert!(estimate_model_pricing("devstral-small", false).is_some());
    }

    #[test]
    fn rejects_unrelated_json_payloads_during_model_list_probing() {
        assert!(is_models_list_payload(&json!({ "data": [] })));
        assert!(is_models_list_payload(&json!({ "models": [] })));
        assert!(is_models_list_payload(&json!({ "object": "list", "data": null })));

        assert!(!is_models_list_payload(&json!({})));
        assert!(!is_models_list_payload(&json!({ "status": "ok" })));
        assert!(!is_models_list_payload(&json!({ "error": "not found" })));
        assert!(!is_models_list_payload(&json!({ "data": "not-an-array" })));
        assert!(!is_models_list_payload(&json!([])));
    }

    #[test]
    fn ranks_and_labels_models_and_parses_llama_props_thinking_levels() {
        assert_eq!(ReasoningEffort::parse("xhigh"), Some(ReasoningEffort::XHigh));
        assert_eq!(ReasoningEffort::parse("x-high"), Some(ReasoningEffort::XHigh));
        assert_eq!(ReasoningEffort::XHigh.config_value(), "xhigh");
        assert_eq!(
            serde_json::to_string(&ReasoningEffort::XHigh).unwrap(),
            "\"xhigh\""
        );
        for raw in ["\"xhigh\"", "\"x-high\"", "\"extra-high\"", "\"extra_high\""] {
            assert_eq!(
                serde_json::from_str::<ReasoningEffort>(raw).unwrap(),
                ReasoningEffort::XHigh,
                "failed to deserialize {raw}"
            );
        }

        let payload = json!({
            "data": [
                { "id": "qwen-draft", "status": { "value": "unloaded" }, "draft_for": "qwen4-35b" },
                { "id": "hf-cached-model", "status": { "value": "unloaded" }, "in_cache": true },
                { "id": "qwen4-preset", "status": { "value": "unloaded" }, "is_preset": true },
                { "id": "qwen4-live", "status": { "value": "loaded" }, "is_preset": true }
            ]
        });
        let models = parse_models_response(&payload);
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["qwen4-live", "qwen4-preset", "hf-cached-model", "qwen-draft"]);
        assert_eq!(models[1].label.as_deref(), Some("preset"));
        assert_eq!(models[2].label.as_deref(), Some("hf cache"));
        assert_eq!(models[3].label.as_deref(), Some("draft for qwen4-35b"));

        // llama.cpp `/props` chat template effort detection (e.g. Qwen3.8 low/medium/xhigh).
        let qwen_props = json!({
            "total_slots": 2,
            "chat_template": "{% if reasoning_effort == 'low' %}...{% elif reasoning_effort == 'medium' %}...{% elif reasoning_effort == 'xhigh' %}...{% endif %}"
        });
        assert_eq!(
            crate::wire::parse_llama_props_thinking_levels(&qwen_props),
            Some(vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::XHigh,
            ])
        );
        let enable_thinking_props = json!({
            "chat_template": "{% if enable_thinking %}<think>{% endif %}"
        });
        assert_eq!(
            crate::wire::parse_llama_props_thinking_levels(&enable_thinking_props),
            Some(vec![
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ])
        );

        // llama-server `/props` active per-slot `n_ctx` detection.
        assert_eq!(
            crate::wire::parse_llama_props_n_ctx(&json!({
                "total_slots": 2,
                "default_generation_settings": { "n_ctx": 131_072 }
            })),
            Some(131_072)
        );
        assert_eq!(
            crate::wire::parse_llama_props_n_ctx(&json!({
                "default_generation_settings": { "n_ctx": 0 }
            })),
            None
        );

        // Ollama `/api/ps` running context length + `/api/show` Modelfile `num_ctx` & model max capability.
        let ps = parse_ollama_ps_contexts(&json!({
            "models": [
                { "name": "qwen3:32b", "model": "qwen3:32b", "context_length": 65_536 },
                { "name": "zero:latest", "context_length": 0 }
            ]
        }));
        assert_eq!(ps.get("qwen3:32b"), Some(&65_536));
        assert!(!ps.contains_key("zero:latest"));

        let (cfg_ctx, max_ctx) = parse_ollama_show_context(&json!({
            "parameters": "temperature 0.7\nnum_ctx 65536\n",
            "model_info": {
                "general.architecture": "qwen3",
                "qwen3.context_length": 262_144
            }
        }));
        assert_eq!(cfg_ctx, Some(65_536));
        assert_eq!(max_ctx, Some(262_144));
    }

    #[test]
    fn models_url_preserves_azure_api_version_and_adds_gemini_page_size() {
        assert!(is_azure_openai_url(
            "https://res.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"
        ));
        assert_eq!(
            models_url("https://res.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"),
            "https://res.openai.azure.com/openai/deployments/gpt4/models?api-version=2024-06-01"
        );
        assert_eq!(
            models_url("https://generativelanguage.googleapis.com/v1beta"),
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
        );
        assert_eq!(
            endpoint_url(
                "https://res.openai.azure.com/openai/deployments/gpt4?api-version=2024-06-01",
                WireProtocol::OpenAiCompletions
            ),
            "https://res.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"
        );
    }

    #[test]
    fn parse_models_filters_non_chat_ggufs_unless_loaded() {
        let body = serde_json::json!({
            "data": [
                { "id": "qwen4-35b-a3b-q4_k_m" },
                { "id": "mmproj-model-f16.gguf" },
                { "id": "nomic-embed-text-v1.5" },
                { "id": "bge-reranker-v2-m3" },
                { "id": "whisper-large-v3", "status": "loaded" }
            ]
        });
        let parsed = parse_models_response(&body);
        let ids: Vec<&str> = parsed.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"qwen4-35b-a3b-q4_k_m"), "{ids:?}");
        assert!(!ids.contains(&"mmproj-model-f16.gguf"), "{ids:?}");
        assert!(!ids.contains(&"nomic-embed-text-v1.5"), "{ids:?}");
        assert!(!ids.contains(&"bge-reranker-v2-m3"), "{ids:?}");
        assert!(ids.contains(&"whisper-large-v3"), "explicitly loaded model stays visible: {ids:?}");
    }

    #[test]
    fn wire_protocol_serde_matches_documented_names_and_legacy_aliases() {
        for (expected, wire) in [
            ("openai-completions", WireProtocol::OpenAiCompletions),
            ("anthropic-messages", WireProtocol::AnthropicMessages),
            ("openai-responses", WireProtocol::OpenAiResponses),
            ("google-genai", WireProtocol::GoogleGenAi),
        ] {
            let serialized = serde_json::to_string(&wire).unwrap();
            assert_eq!(serialized, format!("\"{expected}\""));
            let parsed: WireProtocol = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, wire);
            assert_eq!(WireProtocol::parse(expected), Some(wire));
        }
        // Legacy kebab-case aliases remain accepted for backwards compatibility.
        assert_eq!(
            serde_json::from_str::<WireProtocol>("\"open-ai-completions\"").unwrap(),
            WireProtocol::OpenAiCompletions
        );
        assert_eq!(
            serde_json::from_str::<WireProtocol>("\"open-ai-responses\"").unwrap(),
            WireProtocol::OpenAiResponses
        );
        assert_eq!(
            serde_json::from_str::<WireProtocol>("\"google-gen-ai\"").unwrap(),
            WireProtocol::GoogleGenAi
        );
    }

    #[test]
    fn expanded_cloud_providers_have_unique_ids_aliases_pricing_and_github_catalog() {
        let mut seen = std::collections::BTreeSet::new();
        for preset in BUILTIN_PROVIDERS {
            assert!(
                seen.insert(preset.id),
                "duplicate provider preset id: {}",
                preset.id
            );
            assert!(
                reqwest::Url::parse(preset.base_url).is_ok(),
                "invalid base_url for {}: {}",
                preset.id,
                preset.base_url
            );
        }

        // Verify new cloud presets and aliases resolve cleanly.
        for (alias, expected_id, expected_env) in [
            ("cerebras", "cerebras", "CEREBRAS_API_KEY"),
            ("kimi", "moonshot", "MOONSHOT_API_KEY"),
            ("glm", "zai", "ZAI_API_KEY"),
            ("zhipu", "zai", "ZAI_API_KEY"),
            ("z.ai", "zai", "ZAI_API_KEY"),
            ("minimax", "minimax", "MINIMAX_API_KEY"),
            ("qwen", "dashscope", "DASHSCOPE_API_KEY"),
            ("alibaba", "dashscope", "DASHSCOPE_API_KEY"),
            ("nim", "nvidia", "NVIDIA_API_KEY"),
            ("sambanova", "sambanova", "SAMBANOVA_API_KEY"),
            ("deepinfra", "deepinfra", "DEEPINFRA_API_KEY"),
            ("nebius", "nebius", "NEBIUS_API_KEY"),
            ("hf", "huggingface", "HF_TOKEN"),
            ("ai-gateway", "vercel", "AI_GATEWAY_API_KEY"),
            ("github", "github-models", "GITHUB_TOKEN"),
            ("chutes", "chutes", "CHUTES_API_KEY"),
            ("venice", "venice", "VENICE_API_KEY"),
            ("baseten", "baseten", "BASETEN_API_KEY"),
            ("ollama-cloud", "ollama-cloud", "OLLAMA_API_KEY"),
        ] {
            let preset = find_provider_preset(alias)
                .unwrap_or_else(|| panic!("expected preset for alias `{alias}`"));
            assert_eq!(preset.id, expected_id);
            assert_eq!(preset.api_key_env, Some(expected_env));
            assert!(!preset.is_local);
        }

        // Alternate env vars are declared for providers with multiple common env conventions.
        assert!(find_provider_preset("gemini").unwrap().alt_api_key_envs.contains(&"GOOGLE_API_KEY"));
        assert!(find_provider_preset("moonshot").unwrap().alt_api_key_envs.contains(&"KIMI_API_KEY"));
        assert!(find_provider_preset("zai").unwrap().alt_api_key_envs.contains(&"ZHIPU_API_KEY"));
        assert!(find_provider_preset("huggingface").unwrap().alt_api_key_envs.contains(&"HUGGINGFACE_HUB_TOKEN"));

        // GitHub Models maps `/inference` to `/catalog/models` and parses catalog arrays.
        assert_eq!(
            models_url("https://models.github.ai/inference"),
            "https://models.github.ai/catalog/models"
        );
        let gh_catalog = json!([
            {
                "id": "openai/gpt-4.1",
                "name": "OpenAI GPT-4.1",
                "limits": { "max_input_tokens": 1_048_576 }
            },
            {
                "id": "openai/text-embedding-3-large",
                "limits": { "max_input_tokens": 8192 }
            }
        ]);
        assert!(is_models_list_payload(&gh_catalog));
        let parsed = parse_models_response(&gh_catalog);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].id, "openai/gpt-4.1");
        assert_eq!(parsed[0].context_window, Some(1_048_576));

        // Context windows, pricing, and idle timeouts for newly supported model families.
        assert_eq!(infer_context_window("kimi-k2.5"), Some(262_144));
        assert_eq!(infer_context_window("glm-4.7"), Some(200_000));
        assert_eq!(infer_context_window("glm-5"), Some(200_000));
        assert_eq!(infer_context_window("MiniMax-M2.5"), Some(204_800));
        assert_eq!(infer_context_window("qwen3-coder-plus"), Some(262_144));
        assert!(estimate_model_pricing("kimi-k2.5", false).is_some());
        assert!(estimate_model_pricing("glm-4.7", false).is_some());
        assert!(estimate_model_pricing("MiniMax-M2.5", false).is_some());
        assert!(estimate_model_pricing("qwen3-coder-plus", false).is_some());
        assert_eq!(
            default_stream_idle_timeout("https://api.moonshot.ai/v1/chat/completions", "kimi-k2.5"),
            Duration::from_secs(600)
        );

        // RequestOverrides Debug must redact custom header values while retaining keys.
        let mut ov = RequestOverrides::default();
        ov.headers
            .insert("cf-aig-authorization".into(), "Bearer super-secret-gateway-token".into());
        let dbg = format!("{ov:?}");
        assert!(dbg.contains("cf-aig-authorization"), "{dbg}");
        assert!(!dbg.contains("super-secret-gateway-token"), "{dbg}");

        // Native Gemini `/v1beta/models` URLs must strip `alt=sse` from explicit streaming URLs
        // while preserving other query parameters like `key=...` or `pageSize=...`.
        assert_eq!(
            models_url("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"),
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
        );
        assert_eq!(
            models_url("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=AIzaTest&alt=sse"),
            "https://generativelanguage.googleapis.com/v1beta/models?key=AIzaTest&pageSize=1000"
        );
        assert_eq!(
            models_url("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&pageSize=200"),
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
        );
    }

    #[test]
    fn custom_endpoint_url_validation_normalization_and_name_suggestion() {
        // Local shorthands
        assert_eq!(
            validate_and_normalize_endpoint_url(":8001").unwrap(),
            "http://127.0.0.1:8001/v1"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url(":8001/v1/").unwrap(),
            "http://127.0.0.1:8001/v1"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url("localhost:11434").unwrap(),
            "http://localhost:11434/v1"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url("192.168.1.50:8080").unwrap(),
            "http://192.168.1.50:8080/v1"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url("mybox.local:8080").unwrap(),
            "http://mybox.local:8080/v1"
        );

        // Remote domains & explicit protocol / query URLs
        assert_eq!(
            validate_and_normalize_endpoint_url("api.example.com/v1").unwrap(),
            "https://api.example.com/v1"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url("https://proxy.example.com/v1/messages").unwrap(),
            "https://proxy.example.com/v1/messages"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url(
                "https://my-azure.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"
            )
            .unwrap(),
            "https://my-azure.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version=2024-06-01"
        );
        // Bare native Gemini host must normalize to `/v1beta` rather than dropping the version path,
        // and must insert `/v1beta` before any query string or fragment.
        assert_eq!(
            validate_and_normalize_endpoint_url("https://generativelanguage.googleapis.com")
                .unwrap(),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url("generativelanguage.googleapis.com").unwrap(),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url(
                "https://generativelanguage.googleapis.com?key=AIzaTest123"
            )
            .unwrap(),
            "https://generativelanguage.googleapis.com/v1beta?key=AIzaTest123"
        );
        assert_eq!(
            validate_and_normalize_endpoint_url(
                "https://generativelanguage.googleapis.com/?key=AIzaTest123"
            )
            .unwrap(),
            "https://generativelanguage.googleapis.com/v1beta?key=AIzaTest123"
        );
        assert_eq!(
            normalize_base_url("https://generativelanguage.googleapis.com"),
            "https://generativelanguage.googleapis.com/v1beta"
        );

        // Invalid inputs
        assert!(validate_and_normalize_endpoint_url("").is_err());
        assert!(validate_and_normalize_endpoint_url("http://host with space/v1").is_err());
        assert!(validate_and_normalize_endpoint_url("ftp://example.com/v1").is_err());
        assert!(validate_and_normalize_endpoint_url(":0").is_err());
        assert!(validate_and_normalize_endpoint_url("not-a-url").is_err());

        // Name suggestions + deduplication
        assert_eq!(
            suggest_profile_name_from_url("http://127.0.0.1:8001/v1", Vec::<String>::new()),
            "local-8001"
        );
        assert_eq!(
            suggest_profile_name_from_url("http://127.0.0.1:8001/v1", ["local-8001"]),
            "local-8001-2"
        );
        assert_eq!(
            suggest_profile_name_from_url("http://192.168.1.50:8080/v1", Vec::<String>::new()),
            "lan-50-8080"
        );
        assert_eq!(
            suggest_profile_name_from_url("http://studio.local:8000/v1", Vec::<String>::new()),
            "studio-8000"
        );
        assert_eq!(
            suggest_profile_name_from_url("https://litellm.acme.dev/v1", Vec::<String>::new()),
            "litellm-acme"
        );

        // WireProtocol cycling & config values
        assert_eq!(WireProtocol::ALL.len(), 4);
        assert_eq!(
            WireProtocol::OpenAiCompletions.next().prev(),
            WireProtocol::OpenAiCompletions
        );
        for &w in WireProtocol::ALL {
            assert_eq!(WireProtocol::parse(w.config_value()), Some(w));
        }
    }

    #[tokio::test]
    async fn fetch_models_errors_redact_url_userinfo_and_query_credentials() {
        let err = fetch_models_for_wire_with_headers_and_timeout(
            "http://alice:supersecret_pass@127.0.0.1:1/v1?key=AIzaLeakMe",
            "",
            Some(WireProtocol::GoogleGenAi),
            &std::collections::BTreeMap::new(),
            Duration::from_millis(250),
        )
        .await
        .expect_err("unreachable endpoint should fail");
        let full = format!("{err:#}");
        assert!(
            !full.contains("supersecret_pass") && !full.contains("AIzaLeakMe"),
            "models fetch error leaked URL credentials/query: {full}"
        );
    }

    #[test]
    fn find_binary_in_path_skips_relative_entries_and_prefers_windows_extensions() {
        let base = std::env::temp_dir().join(format!(
            "entropy-find-bin-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let bin_dir = base.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        // Simulate npm global install: extensionless POSIX shim + `.cmd` wrapper.
        std::fs::write(bin_dir.join("claude"), "#!/bin/sh\n").unwrap();
        std::fs::write(bin_dir.join("claude.cmd"), "@echo off\n").unwrap();

        let path_env = std::env::join_paths([std::path::Path::new("."), bin_dir.as_path()]).unwrap();
        let win_found = find_binary_in_path_env_for_platform("claude", Some(&path_env), true);
        assert_eq!(
            win_found,
            Some(bin_dir.join("claude.cmd")),
            "Windows lookup must skip extensionless POSIX shim and find .cmd"
        );

        // Relative-only PATH must not resolve files from CWD.
        let rel_only = std::ffi::OsString::from(".");
        assert_eq!(
            find_binary_in_path_env_for_platform("Cargo.toml", Some(&rel_only), true),
            None
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn request_router_model_load_posts_model_to_router() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            while !String::from_utf8_lossy(&raw).contains("qwen3-32b") {
                let n = sock.read(&mut buf).await.unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
            }
            sock.write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 16\r\n\r\n{\"success\":true}",
            )
            .await
            .unwrap();
            String::from_utf8_lossy(&raw).into_owned()
        });
        request_router_model_load(
            &format!("http://{addr}/v1"),
            "",
            &BTreeMap::new(),
            "qwen3-32b",
        )
        .await
        .unwrap();
        let request = server.await.unwrap();
        assert!(request.starts_with("POST /models/load HTTP/1.1"), "{request}");
        assert!(request.contains(r#"{"model":"qwen3-32b"}"#), "{request}");
    }

    #[test]
    fn long_context_tier_applies_per_request_and_split() {
        let p = estimate_model_pricing("gemini-3.1-pro-preview", false).unwrap();
        assert_eq!(p.long_context_threshold(), Some(200_000));
        // 100k in / 10k out at base: 100k*2 + 10k*12 = $0.32.
        assert!((p.cost_usd(100_000, 10_000, 0, 0) - 0.32).abs() < 1e-9);
        // 250k in crosses the tier: the whole request is billed at 4 / 18.
        assert!((p.cost_usd(250_000, 10_000, 0, 0) - (1.0 + 0.18)).abs() < 1e-9);
        // Exactly at the threshold stays on base rates.
        assert!(!p.is_long_context_request(200_000));
        assert!(p.is_long_context_request(200_001));
        // Summed usage of three 100k requests must not look like a long-context request.
        let total = UsageTokens { prompt_tokens: 300_000, completion_tokens: 30_000, ..Default::default() };
        assert!((p.cost_usd_split(total, UsageTokens::default()) - 0.96).abs() < 1e-9);
        // ...while the long-context share of a mixed total is billed at the tier.
        let long = UsageTokens { prompt_tokens: 250_000, completion_tokens: 10_000, ..Default::default() };
        let mixed = total.saturating_add(long);
        assert!((p.cost_usd_split(mixed, long) - (0.96 + 1.18)).abs() < 1e-9);
    }

    #[test]
    fn builtin_long_context_tiers_match_provider_pricing() {
        let openai = estimate_model_pricing("gpt-5.4", false).unwrap();
        let tier = openai.long_context.unwrap();
        assert_eq!(tier.above_tokens, 272_000);
        assert_eq!((tier.input_per_mtok, tier.output_per_mtok), (5.0, 22.5));
        assert!((tier.cache_read_per_mtok - 0.50).abs() < 1e-9, "cached input doubles too");
        // Dated snapshots and gateway prefixes resolve; a different model does not.
        assert!(estimate_model_pricing("openai/gpt-5.4-2026-03-05", false).unwrap().long_context.is_some());
        let pro = estimate_model_pricing("gpt-5.5-pro", false).unwrap();
        assert_eq!(pro.input_per_mtok, 30.0, "gpt-5.5-pro is not gpt-5.5");
        let haiku = estimate_model_pricing("claude-haiku-5-5", false).unwrap();
        assert_eq!(haiku.long_context_threshold(), Some(100_000));
        // Flat-priced current models have no tier; local endpoints are never priced.
        assert!(estimate_model_pricing("claude-sonnet-4-6", false).unwrap().long_context.is_none());
        assert!(estimate_model_pricing("gemini-3.1-pro-preview", true).is_none());
    }
}
