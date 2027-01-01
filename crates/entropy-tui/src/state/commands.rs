//! Slash-command dispatch, project config pinning, and local `/context` token breakdown.

use std::path::Path;
use std::sync::Arc;

use entropy::{
    ApprovalPolicy, ContextBudget, EntropyConfig, ImportSource, LspManager, MAX_MEMORY_CHARS,
    ModelInfo, PROJECT_MEMORY_FILE, ReasoningEffort, ReasoningSummary, SandboxMode,
    SandboxedShellRunner, WireProtocol, WorkspaceTrustStatus, WorkspaceTrustStore,
    append_project_memory, apply_imports_to_config, clear_project_memory, config_sha256_hex,
    context, discover_imports, format_usd, load_project_memory, project_memory_path, skills,
};
use serde_json::json;

use super::{AppState, CommandAction, Overlay, approval_label, fmt_duration_ms};
use crate::connect::ConnectionSpec;

/// Applies `conn`'s provider/profile/endpoint/model fields onto `to_save`, preserving auto-detect
/// mode (by clearing any previously pinned endpoint) and never carrying old credentials across
/// endpoint changes.
pub(crate) fn apply_connection_to_config(
    conn: &crate::connect::Connection,
    to_save: &mut EntropyConfig,
) {
    if conn.auto_detected {
        // Preserve auto-detect mode instead of pinning whichever local server
        // happened to respond (or an offline fallback) into global config.toml.
        if to_save.profile.is_some()
            || to_save.provider.is_some()
            || to_save.base_url.is_some()
        {
            to_save.api_key = None;
            to_save.api_key_env = None;
            to_save.headers.clear();
            to_save.extra_body.clear();
        }
        to_save.profile = None;
        to_save.provider = None;
        to_save.base_url = None;
        to_save.wire = None;
        to_save.model = None;
        to_save.context_window = None;
    } else {
        let endpoint_changed = if conn.profile.is_some() {
            to_save.profile != conn.profile
        } else if conn.provider.is_some() {
            to_save.profile.is_some() || to_save.provider != conn.provider
        } else {
            to_save.profile.is_some()
                || to_save.provider.is_some()
                || to_save.base_url.as_deref() != Some(conn.base_url.as_str())
        };
        to_save.profile = None;
        to_save.provider = None;
        to_save.base_url = None;
        to_save.wire = None;
        if endpoint_changed {
            // Never carry an old provider's secret key, env var, custom headers, or extra_body over to a different endpoint.
            to_save.api_key = None;
            to_save.api_key_env = None;
            to_save.headers.clear();
            to_save.extra_body.clear();
        }
        if let Some(profile) = &conn.profile {
            to_save.profile = Some(profile.clone());
            // Only record top-level `model`/`context_window` overrides when they diverge from the
            // named profile's own settings, so editing `[profiles.<name>]` later isn't shadowed.
            let prof_cfg = to_save.profiles.get(profile);
            let prof_model = prof_cfg.and_then(|p| p.model.as_deref());
            if !conn.model.is_empty() && prof_model != Some(conn.model.as_str()) {
                to_save.model = Some(conn.model.clone());
            } else {
                to_save.model = None;
            }
            let prof_ctx = prof_cfg
                .and_then(|p| p.context_window)
                .or_else(|| entropy::infer_context_window(&conn.model))
                .unwrap_or(crate::connect::DEFAULT_CONTEXT_WINDOW);
            to_save.context_window = (conn.context_window != prof_ctx).then_some(conn.context_window);
        } else {
            if let Some(provider) = &conn.provider {
                to_save.provider = Some(provider.clone());
                if !conn.is_external_harness() {
                    to_save.wire = entropy::ProfileConfig::wire_override_for_target(
                        conn.wire,
                        Some(provider.as_str()),
                        None,
                    );
                    if let Some(env) = &conn.api_key_env {
                        to_save.api_key_env = Some(env.clone());
                    }
                }
            } else if !conn.base_url.is_empty() && !conn.is_external_harness() {
                to_save.base_url = Some(conn.base_url.clone());
                to_save.wire = entropy::ProfileConfig::wire_override_for_target(
                    conn.wire,
                    None,
                    Some(conn.base_url.as_str()),
                );
                if let Some(env) = &conn.api_key_env {
                    to_save.api_key_env = Some(env.clone());
                }
            }
            if !conn.model.is_empty() {
                to_save.model = Some(conn.model.clone());
            } else {
                to_save.model = None;
            }
            to_save.context_window = (conn.context_window
                != crate::connect::DEFAULT_CONTEXT_WINDOW)
                .then_some(conn.context_window);
        }
    }
}

/// Returns `true` when `global` already targets the same endpoint as `conn` (so model switches
/// can update `model`/`context_window` without clobbering a different global provider or key).
pub(crate) fn connection_matches_global_endpoint(
    conn: &crate::connect::Connection,
    global: &EntropyConfig,
) -> bool {
    if conn.auto_detected {
        return false;
    }
    if conn.profile.is_some() {
        return global.profile == conn.profile;
    }
    if conn.provider.is_some() {
        return global.profile.is_none() && global.provider == conn.provider;
    }
    global.profile.is_none()
        && global.provider.is_none()
        && global.base_url.as_deref() == Some(conn.base_url.as_str())
}

/// Applies `conn`'s reasoning preferences onto `to_save`.
pub(crate) fn apply_reasoning_to_config(
    conn: &crate::connect::Connection,
    to_save: &mut EntropyConfig,
) {
    to_save.reasoning_effort = (conn.reasoning_effort != ReasoningEffort::Auto)
        .then_some(conn.reasoning_effort);
    to_save.first_step_effort = conn.first_step_effort;
    to_save.reasoning_summary = (conn.reasoning_summary != ReasoningSummary::Auto)
        .then_some(conn.reasoning_summary);
}

impl AppState {
    /// Saves current TUI defaults to the given global config path (e.g. `~/.config/entropy/config.toml`).
    /// Preserves auto-detect mode when `self.connection.auto_detected` is true instead of pinning
    /// whichever local server happened to respond.
    pub fn save_global_config_to(&mut self, path: &Path) {
        let mut to_save = if path.exists() {
            match EntropyConfig::load_file(path) {
                Ok(cfg) => cfg,
                Err(e) => {
                    self.push_notice(
                        format!(
                            "Existing config {} couldn't be parsed ({e:#}); fix it before running `/config save`.",
                            path.display()
                        ),
                        true,
                    );
                    return;
                }
            }
        } else {
            EntropyConfig::default()
        };
        let is_project_only_profile = self.connection.profile.as_deref().is_some_and(|p| {
            !to_save.profiles.contains_key(p) && entropy::find_provider_preset(p).is_none()
        });
        if !is_project_only_profile {
            apply_connection_to_config(&self.connection, &mut to_save);
        }
        // Never persist minimal mode's temporary `ApprovalPolicy::Never` override as the user's
        // permanent global approval policy.
        let base_approvals = if self.minimal_context {
            self.saved_approvals_before_minimal
                .unwrap_or(self.approvals)
        } else {
            self.approvals
        };
        to_save.approvals = Some(
            match base_approvals {
                ApprovalPolicy::Commands => "commands",
                ApprovalPolicy::Everything => "everything",
                ApprovalPolicy::Never => "never",
            }
            .to_string(),
        );
        to_save.sandbox = Some(self.sandbox.config_value().to_string());
        apply_reasoning_to_config(&self.connection, &mut to_save);
        to_save.show_thinking = Some(self.show_thinking);
        to_save.expand_tools = Some(self.expand_tools);
        to_save.transcript_verbosity = Some(self.transcript_verbosity().as_str().to_string());
        if self.config.theme.is_some() {
            to_save.theme = self.config.theme.clone();
        }
        if self.config.welcome_animation_loop.is_some() {
            to_save.welcome_animation_loop = self.config.welcome_animation_loop;
        }
        if !self.config.model_pricing.is_empty() {
            to_save.model_pricing = self.config.model_pricing.clone();
        }
        if !self.config.toolset.is_empty() {
            to_save.toolset = self.config.toolset.clone();
        }
        if !self.config.model_tools.is_empty() {
            to_save.model_tools = self.config.model_tools.clone();
        }
        if self.config.macos_option_shortcuts.is_some() {
            to_save.macos_option_shortcuts = self.config.macos_option_shortcuts;
        }
        to_save.post_edit_check = self.post_edit_check.clone();
        to_save.web_fetch = self.config.web_fetch;
        to_save.web_search = self.config.web_search.clone();
        to_save.persistent_shell = Some(self.persistent_shell);
        if self.config.auto_load_skills.is_some() {
            to_save.auto_load_skills = self.config.auto_load_skills;
        }
        match to_save.save_file(path) {
            Ok(()) => self.push_notice(format!("Saved defaults to {}.", path.display()), false),
            Err(e) => self.push_notice(format!("Couldn't save config: {e:#}"), true),
        }
    }

    /// Hot-reloads `~/.config/entropy/config.toml` (e.g. after `/config edit` or `[e]` in `/status`),
    /// re-merging with any already-trusted project config while preserving active CLI overrides.
    pub fn reload_global_config_from(
        &mut self,
        path: &Path,
        trust_store_path: Option<&Path>,
    ) -> Result<String, String> {
        // Validate the edited global config strictly first so syntax errors never silently drop settings.
        EntropyConfig::load_file(path).map_err(|e| format!("{e:#}"))?;

        let keep_session_trust = self.cli_trust_workspace
            || match &self.workspace_trust {
                WorkspaceTrustStatus::Trusted {
                    config_path,
                    config_sha256,
                } => std::fs::read(config_path)
                    .ok()
                    .map(|b| config_sha256_hex(&b))
                    .is_some_and(|sha| sha == *config_sha256),
                _ => false,
            };

        let loaded = EntropyConfig::load_from_paths(
            Some(path),
            Some(&self.workspace_root),
            trust_store_path,
            keep_session_trust,
        );
        let mut merged = loaded.config;
        self.cli_overrides.apply(&mut merged);

        let prev_sandbox_paths = self.config.sandbox_writable_paths.clone();
        let had_config_approvals = self.config.approval_policy().is_some();
        let had_config_sandbox = self.config.sandbox_mode().is_some();
        // Like approvals/sandbox: a key removed from config restores the built-in default
        // instead of leaving the previous config value live for the rest of the session.
        let had_config_show_thinking = self.config.show_thinking.is_some();
        let prev_config_effort = self.connection.config_reasoning_effort(&self.config);
        let prev_base_approvals = if self.minimal_context {
            self.saved_approvals_before_minimal
                .unwrap_or(self.approvals)
        } else {
            self.approvals
        };
        let next_approvals = self
            .cli_overrides
            .approvals
            .or_else(|| merged.approval_policy())
            .unwrap_or(if had_config_approvals {
                ApprovalPolicy::Commands
            } else {
                prev_base_approvals
            });
        let next_sandbox = self
            .cli_overrides
            .sandbox
            .or_else(|| merged.sandbox_mode())
            .unwrap_or(if had_config_sandbox {
                SandboxMode::Off
            } else {
                self.sandbox
            });
        let mut sandbox_warning: Option<String> = None;
        let sandbox_applied = if next_sandbox.is_enabled() {
            match SandboxedShellRunner::check_available_for_mode(next_sandbox) {
                Ok(()) => next_sandbox,
                Err(err) => {
                    sandbox_warning = Some(format!(
                        "Warning: requested sandbox `{}` is unavailable ({err}); keeping `{}`.",
                        next_sandbox.config_value(),
                        self.sandbox.config_value()
                    ));
                    self.sandbox
                }
            }
        } else {
            next_sandbox
        };
        if self.cli_overrides.sandbox.is_some() {
            merged.sandbox = Some(sandbox_applied.config_value().to_string());
        }

        match merged.show_thinking {
            Some(show) => self.show_thinking = show,
            None if had_config_show_thinking => self.show_thinking = false,
            None => {}
        }
        if merged.transcript_verbosity.is_some() || merged.expand_tools.is_some() {
            let verbosity = super::TranscriptVerbosity::from_config(
                merged.transcript_verbosity.as_deref(),
                merged.expand_tools,
            );
            self.expand_tools = verbosity == super::TranscriptVerbosity::Verbose;
            self.group_tool_activity = verbosity == super::TranscriptVerbosity::Grouped;
        }
        if !cfg!(test) {
            crate::ui::reload_custom_themes();
            if std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()) {
                if let Ok(env_theme) = std::env::var("ENTROPY_THEME")
                    && !env_theme.trim().is_empty()
                {
                    let _ = crate::ui::set_theme_by_name(&env_theme);
                } else {
                    let target = merged.theme.as_deref().unwrap_or("auto");
                    let _ = crate::ui::set_theme_by_name(target);
                }
            }
        }

        let next_post_edit = merged
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());
        let lsp_auto = entropy::is_lsp_post_edit_mode(next_post_edit.as_deref());
        let trusted_after_reload =
            keep_session_trust || matches!(loaded.trust, WorkspaceTrustStatus::Trusted { .. });
        let stripped_env = entropy::collect_config_secret_env_vars(&merged);
        entropy::register_process_stripped_env_vars(&stripped_env);
        self.lsp_manager = if trusted_after_reload && (lsp_auto || !merged.lsp.is_empty()) {
            let mgr = LspManager::new(&self.workspace_root, merged.lsp.clone(), lsp_auto)
                .with_stripped_env(stripped_env);
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        };
        self.post_edit_check = next_post_edit;

        self.connection.apply_config_overrides(
            &merged,
            self.cli_overrides.stream_idle_timeout_secs,
            self.cli_overrides.think.is_none(),
            false,
        );
        if self.cli_overrides.think.is_none()
            && prev_config_effort.is_some()
            && self.connection.config_reasoning_effort(&merged).is_none()
        {
            self.connection.reasoning_effort = ReasoningEffort::default();
        }

        let active_model =
            (!self.connection.model.trim().is_empty()).then_some(self.connection.model.as_str());
        let prev_config_minimal = self
            .config
            .effective_toolset(self.connection.profile.as_deref(), active_model)
            .is_bash_only();
        let next_toolset = if let Some(cli_ts) = self.cli_overrides.toolset {
            cli_ts
        } else {
            merged.effective_toolset(self.connection.profile.as_deref(), active_model)
        };
        let new_config_minimal = next_toolset.is_bash_only();
        if new_config_minimal != prev_config_minimal {
            self.minimal_context_user_override = None;
            self.was_minimal_before_plan = false;
        }
        let wants_minimal = match self.minimal_context_user_override {
            Some(flag) => flag,
            None => self.cli_overrides.minimal_context || new_config_minimal,
        };
        let next_minimal_context =
            wants_minimal && self.capabilities.bash && self.capabilities.edits && !self.plan_mode;
        let approvals_specified =
            self.cli_overrides.approvals.is_some() || merged.approval_policy().is_some();
        if next_minimal_context {
            self.saved_approvals_before_minimal = Some(next_approvals);
            self.minimal_context = true;
            self.approvals = if self.cli_overrides.approvals.is_some() {
                next_approvals
            } else {
                ApprovalPolicy::Never
            };
        } else {
            self.minimal_context = false;
            self.saved_approvals_before_minimal = None;
            self.approvals = next_approvals;
            if next_approvals != ApprovalPolicy::Never || approvals_specified {
                self.sessions.set_auto_allow_session(false);
            }
        }
        let next_persistent_shell = merged.persistent_shell.unwrap_or(false);
        let sandbox_changed = self.sandbox != sandbox_applied
            || prev_sandbox_paths != merged.sandbox_writable_paths
            || self.persistent_shell != next_persistent_shell
            || self.config.permissions != merged.permissions;
        self.sandbox = sandbox_applied;
        self.persistent_shell = next_persistent_shell;
        if sandbox_changed {
            self.clear_all_persistent_runners();
        }
        if !self.toolset_user_override {
            self.toolset = next_toolset;
        }
        self.vim_composer_enabled = merged.vim_composer_enabled();
        if !self.vim_composer_enabled {
            self.composer_vim_normal = false;
            self.composer_vim_pending_d = false;
        }
        self.accessible_mode = self.cli_overrides.accessible || merged.screen_reader_enabled();
        if self.accessible_mode {
            self.welcome_anim_remaining = 0;
        }
        self.files_sidebar_enabled = merged.show_files_sidebar_enabled();
        self.config = merged;
        self.sync_budget_from_config();
        let keymap_reloaded = self.sync_keymap();
        self.slash_suggest_cache.borrow_mut().valid = false;
        let was_trusted = self.is_workspace_trusted();
        self.pending_trust = match (&loaded.trust, loaded.project) {
            (
                WorkspaceTrustStatus::Untrusted {
                    config_path,
                    config_sha256,
                    sensitive_items,
                    changed_since_trusted,
                },
                Some(project_config),
            ) => Some(Box::new(super::PendingWorkspaceTrust {
                config_path: config_path.clone(),
                config_sha256: config_sha256.clone(),
                sensitive_items: sensitive_items.clone(),
                changed_since_trusted: *changed_since_trusted,
                global_config: loaded.global,
                project_config,
                cli_overrides: self.cli_overrides.clone(),
            })),
            _ => None,
        };
        self.workspace_trust = loaded.trust;
        if was_trusted != self.is_workspace_trusted() {
            self.refresh_skills();
        }

        let mut msg = format!(
            "Reloaded {} (changes active immediately; run `/provider` or `/mcp reconnect` if you changed endpoints or MCP servers).",
            path.display()
        );
        if keymap_reloaded {
            msg.push_str("\nKeybindings reloaded from `[keybindings]`.");
        }
        if let Some(warn) = sandbox_warning {
            msg.push('\n');
            msg.push_str(&warn);
        }
        Ok(msg)
    }

    /// Saves the active provider/profile/model choice to `<workspace>/.entropy/config.toml`
    /// without ever writing raw API keys to disk.
    pub fn save_project_config(&mut self) {
        let trust_path = WorkspaceTrustStore::default_path();
        self.save_project_config_with_store(trust_path.as_deref());
    }

    /// Lower-level variant of [`Self::save_project_config`] accepting an explicit trust store path (for tests).
    pub fn save_project_config_with_store(&mut self, trust_store_path: Option<&Path>) {
        let conn = self.connection.clone();
        self.save_project_config_for(&conn, trust_store_path);
    }

    pub(crate) fn save_project_config_for(
        &mut self,
        conn: &crate::Connection,
        trust_store_path: Option<&Path>,
    ) {
        let path = EntropyConfig::project_path(&self.workspace_root);
        // Never silently auto-trust an untrusted `.entropy/config.toml` that contains withheld
        // sensitive settings (hooks, MCP, tools, approvals, sandbox, etc.).
        if self.pending_trust.is_some()
            || matches!(self.workspace_trust, WorkspaceTrustStatus::Untrusted { .. })
        {
            self.push_notice(
                "Workspace has untrusted settings in `.entropy/config.toml`; run `/trust` to review and approve (or edit the file) before pinning project config.",
                true,
            );
            return;
        }
        let mut prior_sensitive_was_persisted = false;
        let mut prior_had_sensitive = false;
        let mut proj = if path.exists() {
            let loaded = EntropyConfig::load_from_paths(
                None,
                Some(&self.workspace_root),
                trust_store_path,
                false,
            );
            let Some(existing) = loaded.project else {
                self.push_notice(
                    format!(
                        "Couldn't read or parse existing {}; refusing to overwrite.",
                        path.display()
                    ),
                    true,
                );
                return;
            };
            prior_had_sensitive = existing.split_safe_and_sensitive().has_sensitive();
            if let WorkspaceTrustStatus::Untrusted { config_sha256, .. } = &loaded.trust {
                let matches_session_trust = matches!(
                    &self.workspace_trust,
                    WorkspaceTrustStatus::Trusted { config_sha256: trusted_sha, .. }
                        if trusted_sha == config_sha256
                );
                if !matches_session_trust {
                    self.push_notice(
                        "Workspace `.entropy/config.toml` has untrusted or modified sensitive settings on disk; run `/trust` or review the file before pinning project config.",
                        true,
                    );
                    return;
                }
            } else if prior_had_sensitive {
                prior_sensitive_was_persisted = true;
            }
            existing
        } else {
            EntropyConfig::default()
        };
        if !conn.reachable
            && conn.profile.is_none()
            && conn.provider.is_none()
            && conn.base_url.trim().is_empty()
        {
            self.push_notice(
                "No endpoint connected to pin. Connect to a server or pick a preset in `/provider` first.",
                true,
            );
            return;
        }
        let endpoint_changed = if conn.profile.is_some() {
            proj.profile != conn.profile
        } else if conn.provider.is_some() {
            proj.profile.is_some() || proj.provider != conn.provider
        } else {
            proj.profile.is_some()
                || proj.provider.is_some()
                || proj.base_url.as_deref() != Some(conn.base_url.as_str())
        };
        // Clear previous endpoint overrides so the newly pinned target is unambiguous.
        proj.profile = None;
        proj.provider = None;
        proj.wire = None;
        proj.base_url = None;
        proj.api_key = None;
        proj.api_key_env = None;
        if endpoint_changed {
            proj.headers.clear();
            proj.extra_body.clear();
        }

        if let Some(profile) = &conn.profile {
            proj.profile = Some(profile.clone());
        } else if let Some(provider) = &conn.provider {
            proj.provider = Some(provider.clone());
            proj.wire = entropy::ProfileConfig::wire_override_for_target(
                conn.wire,
                Some(provider.as_str()),
                None,
            );
            if let Some(env) = &conn.api_key_env {
                proj.api_key_env = Some(env.clone());
            }
        } else if !conn.base_url.is_empty() {
            proj.base_url = Some(conn.base_url.clone());
            proj.wire = entropy::ProfileConfig::wire_override_for_target(
                conn.wire,
                None,
                Some(conn.base_url.as_str()),
            );
            if let Some(env) = &conn.api_key_env {
                proj.api_key_env = Some(env.clone());
            }
        }
        if !conn.model.is_empty() {
            proj.model = Some(conn.model.clone());
        } else {
            proj.model = None;
        }
        if !conn.connecting {
            proj.context_window = Some(conn.context_window);
        }
        if conn.reasoning_effort != ReasoningEffort::Auto {
            proj.reasoning_effort = Some(conn.reasoning_effort);
        } else {
            proj.reasoning_effort = None;
        }
        if conn.reasoning_summary != ReasoningSummary::Auto {
            proj.reasoning_summary = Some(conn.reasoning_summary);
        } else {
            proj.reasoning_summary = None;
        }

        match proj.save_file(&path) {
            Ok(()) => {
                let mut stayed_session_scoped = false;
                if proj.split_safe_and_sensitive().has_sensitive()
                    && let Ok(bytes) = std::fs::read(&path)
                {
                    let sha = config_sha256_hex(&bytes);
                    // Only persist trust on disk when prior sensitive settings were already
                    // persisted-trusted (or none existed before this pin). If the user chose
                    // session-only trust (`[o]` / `--trust-workspace`), keep trust ephemeral.
                    if !prior_had_sensitive || prior_sensitive_was_persisted {
                        if let Some(trust_path) = trust_store_path {
                            let _ = WorkspaceTrustStore::trust_and_save(
                                trust_path,
                                &self.workspace_root,
                                &sha,
                            );
                        }
                    } else {
                        stayed_session_scoped = true;
                    }
                    self.workspace_trust = WorkspaceTrustStatus::Trusted {
                        config_path: path.clone(),
                        config_sha256: sha,
                    };
                    self.pending_trust = None;
                }
                let suffix = if stayed_session_scoped {
                    " (workspace trust remains session-only; run `/trust` to persist)"
                } else {
                    ""
                };
                self.push_notice(
                    format!(
                        "Pinned project config to {} (no raw API keys written){suffix}.",
                        path.display()
                    ),
                    false,
                );
            }
            Err(e) => self.push_notice(format!("Couldn't save project config: {e:#}"), true),
        }
    }
}

/// Accurate component-level context window breakdown for `/context` and `/status`.
#[derive(Debug, Clone)]
pub struct ContextBreakdown {
    pub context_window: u64,
    pub compact_threshold: u64,
    pub compact_ratio: f32,
    pub prune_threshold: u64,
    pub prune_ratio: f32,
    pub prune_target_ratio: f32,
    pub bg_compact_threshold: Option<u64>,
    /// Core system prompt (+ trusted SYSTEM/APPEND_SYSTEM + active `/goal` directive).
    pub system_prompt_tokens: u64,
    /// Project instructions (`AGENTS.md`/`CLAUDE.md`) + user/project `MEMORY.md`.
    pub memory_and_rules_tokens: u64,
    /// Token estimate of `.entropy/MEMORY.md` alone (for legacy text notes/tests).
    pub project_memory_tokens: u64,
    /// Serialized token estimate of all exposed tool JSON schemas.
    pub tool_definitions_tokens: u64,
    pub tool_count: usize,
    pub mcp_tool_count: usize,
    /// Progressive-disclosure `<available_skills>` section in the system prompt.
    pub skills_tokens: u64,
    pub skills_count: usize,
    /// Active user + assistant messages (including compaction summary, excluding `role: "tool"`).
    pub conversation_tokens: u64,
    pub conversation_messages: usize,
    /// Active `role: "tool"` messages (reflecting any pruned stubs).
    pub tool_outputs_tokens: u64,
    pub tool_output_messages: usize,
    /// Effective used tokens (`max(usage_used, estimated_total_tokens)`).
    pub used_tokens: u64,
    /// True when `used_tokens` reflects server-reported `usage.prompt_tokens`.
    pub used_is_reported: bool,
    /// True when an external CLI harness owns the prompt: system prompt, tools and compaction
    /// are opaque, so `system_prompt_tokens` holds the harness overhead (reported − transcript).
    pub external: bool,
    /// Remaining headroom before `compact_threshold`.
    pub free_space_tokens: u64,
    /// Reserved compaction buffer (`context_window - compact_threshold`, or remaining window if past threshold).
    pub compaction_buffer_tokens: u64,
}

fn estimate_str_tokens(s: &str) -> u64 {
    if s.is_empty() {
        0
    } else {
        context::estimate_value_tokens(&serde_json::Value::String(s.to_string()))
    }
}

impl AppState {
    /// Returns a cached [`ContextBreakdown`] for `/status` Tab 1 so 12.5 Hz redraw ticks never
    /// repeat synchronous disk I/O or full transcript scans when nothing relevant changed.
    pub fn cached_context_breakdown(&self) -> ContextBreakdown {
        let eff_comp = self.connection.effective_compaction(&self.config);
        let key = super::StatusBreakdownKey {
            chat_id: self.chat.id.clone(),
            message_count: self.chat.messages.len(),
            compaction_before: self.chat.compaction.as_ref().map(|c| c.before_index),
            prune_epoch: self.chat.prune_state.epoch,
            usage_used: self.usage_used,
            usage_size: self.usage_size,
            external_harness: self.connection.external_harness.is_some(),
            context_window: self.connection.context_window,
            model: self.connection.model.clone(),
            wire: self.connection.wire,
            minimal_context: self.minimal_context,
            toolset: self.effective_toolset(),
            capabilities_bash: self.capabilities.bash,
            capabilities_edits: self.capabilities.edits,
            capabilities_subagents: self.capabilities.subagents,
            plan_mode: self.plan_mode,
            sandbox: self.sandbox,
            goal: self.chat.goal.clone(),
            mcp_tools: self
                .mcp_manager
                .as_ref()
                .map_or(0, |m| m.tool_count()),
            skills_len: self.skills.len(),
            web_fetch: self.config.web_fetch,
            web_search_enabled: self.config.web_search.is_enabled(),
            custom_tools_len: self.config.tools.len(),
            edit_mode: self.config.edit_mode,
            workspace_trusted: self.is_workspace_trusted(),
            compaction_buffer: eff_comp.buffer.clone(),
            compaction_auto_compact_at: eff_comp.auto_compact_at.clone(),
            compaction_max_tokens: eff_comp.max_tokens,
            compaction_background: eff_comp.background_enabled(),
            clear_before: self.chat.clear_before_index,
            auto_load_skills: self.config.auto_load_skills_enabled(),
        };
        if let Some((cached_key, cached_bd)) = self.status_breakdown_cache.borrow().as_ref()
            && *cached_key == key
        {
            return cached_bd.clone();
        }
        let bd = self.compute_context_breakdown();
        *self.status_breakdown_cache.borrow_mut() = Some((key, bd.clone()));
        bd
    }

    /// Computes an accurate, zero-LLM-call component breakdown of the active context window.
    pub fn compute_context_breakdown(&self) -> ContextBreakdown {
        if self.connection.external_harness.is_some() {
            return self.compute_external_context_breakdown();
        }
        let eff_comp = self.connection.effective_compaction(&self.config);
        let budget = ContextBudget::for_window_and_wire(
            self.connection.context_window,
            self.connection.wire,
        )
        .with_compaction_config(&eff_comp);

        let effective_ts = self.effective_toolset();
        let minimal =
            effective_ts.is_bash_only() && self.capabilities.bash && self.capabilities.edits;
        let prompt_cfg = self.build_prompt_config_for_toolset(effective_ts);

        let pb = entropy::prompt::build_breakdown(&prompt_cfg);
        let mut system_prompt_tokens = context::estimate_value_tokens(
            &json!({ "role": "system", "content": pb.system_prompt }),
        )
        .saturating_add(estimate_str_tokens(&pb.goal));
        let mut memory_and_rules_tokens =
            estimate_str_tokens(&pb.project_instructions).saturating_add(estimate_str_tokens(&pb.memory));
        let project_memory_tokens = load_project_memory(&self.workspace_root)
            .map_or(0, |m| context::estimate_value_tokens(&serde_json::Value::String(m)));
        let mut skills_tokens = estimate_str_tokens(&pb.skills);

        // Compute actual exposed tool definitions (built-in + subagent + web + custom + MCP).
        let assembled = self.assemble_tool_definitions_for_toolset(effective_ts);
        let tool_defs = assembled.definitions;
        let mcp_tool_count = assembled.mcp_tool_count;
        let tool_count = tool_defs.len();
        let mut tool_definitions_tokens: u64 = tool_defs
            .iter()
            .map(context::estimate_value_tokens)
            .sum();

        // Split active conversation into user/assistant messages vs `role: "tool"` outputs,
        // applying any active Stage-1 pruning stubs so `/context` matches the real wire payload.
        let mut active = context::active_messages(&self.chat);
        context::reapply_existing_pruning_stubs(&mut active, &budget, &self.chat.prune_state);
        let mut conversation_tokens = 0u64;
        let mut conversation_messages = 0usize;
        let mut tool_outputs_tokens = 0u64;
        let mut tool_output_messages = 0usize;
        for msg in &active {
            let toks = context::estimate_value_tokens(msg);
            if msg.get("role").and_then(serde_json::Value::as_str) == Some("tool") {
                tool_outputs_tokens = tool_outputs_tokens.saturating_add(toks);
                tool_output_messages += 1;
            } else {
                conversation_tokens = conversation_tokens.saturating_add(toks);
                conversation_messages += 1;
            }
        }

        let estimated_total_tokens = system_prompt_tokens
            .saturating_add(memory_and_rules_tokens)
            .saturating_add(tool_definitions_tokens)
            .saturating_add(skills_tokens)
            .saturating_add(conversation_tokens)
            .saturating_add(tool_outputs_tokens);
        let used_is_reported = self.usage_used > estimated_total_tokens;
        let used_tokens = self.usage_used.max(estimated_total_tokens);

        // When the server reported more prompt tokens than our local heuristic (e.g. non-ASCII
        // tokenization or image patches), scale non-zero categories proportionally so every row
        // and the bar sum coherently to `used_tokens`.
        if used_is_reported && estimated_total_tokens > 0 {
            let scale = used_tokens as f64 / estimated_total_tokens as f64;
            let mut vals = [
                system_prompt_tokens,
                memory_and_rules_tokens,
                tool_definitions_tokens,
                skills_tokens,
                conversation_tokens,
                tool_outputs_tokens,
            ];
            let mut scaled_sum = 0u64;
            let mut largest_idx = 0usize;
            let mut largest_val = 0u64;
            for (i, v) in vals.iter_mut().enumerate() {
                if *v > 0 {
                    *v = ((*v as f64) * scale).round().max(1.0) as u64;
                    scaled_sum = scaled_sum.saturating_add(*v);
                    if *v > largest_val {
                        largest_val = *v;
                        largest_idx = i;
                    }
                }
            }
            if scaled_sum < used_tokens {
                vals[largest_idx] = vals[largest_idx].saturating_add(used_tokens - scaled_sum);
            } else if scaled_sum > used_tokens {
                vals[largest_idx] = vals[largest_idx].saturating_sub(scaled_sum - used_tokens);
            }
            system_prompt_tokens = vals[0];
            memory_and_rules_tokens = vals[1];
            tool_definitions_tokens = vals[2];
            skills_tokens = vals[3];
            conversation_tokens = vals[4];
            tool_outputs_tokens = vals[5];
        }

        let compact_threshold = budget.compact_threshold();
        let free_space_tokens = compact_threshold.saturating_sub(used_tokens);
        let compaction_buffer_tokens = budget
            .context_window
            .saturating_sub(used_tokens.max(compact_threshold));

        ContextBreakdown {
            context_window: budget.context_window,
            compact_threshold,
            compact_ratio: budget.compact_ratio,
            prune_threshold: budget.prune_threshold(),
            prune_ratio: budget.prune_ratio,
            prune_target_ratio: budget.prune_target_ratio,
            bg_compact_threshold: eff_comp
                .background_enabled()
                .then_some(budget.background_compact_threshold()),
            system_prompt_tokens,
            memory_and_rules_tokens,
            project_memory_tokens,
            tool_definitions_tokens,
            tool_count,
            mcp_tool_count,
            skills_tokens,
            skills_count: if minimal || !self.config.auto_load_skills_enabled() {
                0
            } else {
                self.skills.len()
            },
            conversation_tokens,
            conversation_messages,
            tool_outputs_tokens,
            tool_output_messages,
            used_tokens,
            used_is_reported,
            external: false,
            free_space_tokens,
            compaction_buffer_tokens,
        }
    }

    /// Breakdown for an external CLI harness (Claude Code, Codex, ACP). Entropy's own system
    /// prompt, tool schemas, skills and prune/compact thresholds do not apply: the harness reports
    /// its occupancy (`usage_used`) and window (`usage_size`), and the transcript we mirror gives
    /// the conversation share. The remainder is the harness's opaque system prompt + tools.
    fn compute_external_context_breakdown(&self) -> ContextBreakdown {
        let context_window = if self.usage_size > 0 {
            self.usage_size
        } else {
            self.connection.context_window
        }
        .max(1);
        let active = context::active_messages(&self.chat);
        let mut conversation_tokens = 0u64;
        let mut conversation_messages = 0usize;
        let mut tool_outputs_tokens = 0u64;
        let mut tool_output_messages = 0usize;
        for msg in &active {
            let toks = context::estimate_value_tokens(msg);
            if msg.get("role").and_then(serde_json::Value::as_str) == Some("tool") {
                tool_outputs_tokens = tool_outputs_tokens.saturating_add(toks);
                tool_output_messages += 1;
            } else {
                conversation_tokens = conversation_tokens.saturating_add(toks);
                conversation_messages += 1;
            }
        }
        let transcript = conversation_tokens.saturating_add(tool_outputs_tokens);
        let used_is_reported = self.usage_used > 0;
        let (used_tokens, harness_tokens) = if !used_is_reported {
            (transcript, 0)
        } else if transcript <= self.usage_used {
            (self.usage_used, self.usage_used - transcript)
        } else {
            // The harness compacted (or our heuristic over-counts): scale the transcript share
            // down so the rows still sum to the reported occupancy.
            let scale = self.usage_used as f64 / transcript as f64;
            conversation_tokens = (conversation_tokens as f64 * scale).round() as u64;
            tool_outputs_tokens = self.usage_used.saturating_sub(conversation_tokens);
            (self.usage_used, 0)
        };
        ContextBreakdown {
            context_window,
            compact_threshold: context_window,
            compact_ratio: 1.0,
            prune_threshold: context_window,
            prune_ratio: 1.0,
            prune_target_ratio: 1.0,
            bg_compact_threshold: None,
            system_prompt_tokens: harness_tokens,
            memory_and_rules_tokens: 0,
            project_memory_tokens: 0,
            tool_definitions_tokens: 0,
            tool_count: 0,
            mcp_tool_count: 0,
            skills_tokens: 0,
            skills_count: 0,
            conversation_tokens,
            conversation_messages,
            tool_outputs_tokens,
            tool_output_messages,
            used_tokens,
            used_is_reported,
            external: true,
            free_space_tokens: context_window.saturating_sub(used_tokens),
            compaction_buffer_tokens: 0,
        }
    }

    /// Computes a local, zero-LLM-call text context token breakdown (for `/context text` and tests).
    pub fn context_breakdown(&self) -> String {
        let bd = self.compute_context_breakdown();
        let sys_toks = bd.system_prompt_tokens + bd.memory_and_rules_tokens + bd.skills_tokens;
        let mem_note = if bd.project_memory_tokens > 0 {
            format!(" (incl. memory ~{})", bd.project_memory_tokens)
        } else {
            String::new()
        };
        let msg_toks = bd.conversation_tokens + bd.tool_outputs_tokens;
        let active_msgs = bd.conversation_messages + bd.tool_output_messages;
        let tool_toks = bd.tool_definitions_tokens;
        let used = bd.used_tokens;
        let pct = ((used as f64 / bd.context_window as f64) * 100.0).round() as u64;
        let mode = if self.plan_mode {
            "Plan (read-only)"
        } else if self.minimal_context {
            "Minimal (bash-only)"
        } else {
            "Build"
        };
        let compacted = self
            .chat
            .compaction
            .as_ref()
            .map_or("none".to_string(), |c| {
                let mut note = format!("compacted first {} msgs", c.before_index);
                if !c.modified_files.is_empty() || !c.read_files.is_empty() {
                    note.push_str(&format!(
                        " ({} modified, {} read files tracked)",
                        c.modified_files.len(),
                        c.read_files.len()
                    ));
                }
                note
            });
        let profile_note = self
            .connection
            .profile
            .as_deref()
            .map(|p| format!(" · profile `{p}`"))
            .unwrap_or_default();
        let prune_note = if self.chat.prune_state.pruned_count() > 0 {
            format!(
                " · pruned: {} tool outputs (epoch {})",
                self.chat.prune_state.pruned_count(),
                self.chat.prune_state.epoch
            )
        } else {
            String::new()
        };
        let cache_line = if self.usage_cached > 0 || self.usage_cache_write > 0 {
            let hit_note = if self.usage_used > 0 && self.usage_cached > 0 {
                let pct_hit = ((self.usage_cached.min(self.usage_used) as f64
                    / self.usage_used as f64)
                    * 100.0)
                    .round() as u64;
                format!("{pct_hit}% hit ({} cached)", self.usage_cached)
            } else {
                format!("{} cached", self.usage_cached)
            };
            let write_note = if self.usage_cache_write > 0 {
                format!(" · {} written", self.usage_cache_write)
            } else {
                String::new()
            };
            format!("\nCache: {hit_note}{write_note}")
        } else {
            String::new()
        };
        let runtime_profile = entropy::RuntimeProfile::detect(&self.connection.endpoint());
        let profile_line = format!("\nProfile: {}", runtime_profile.summary());
        let subagent_line = self
            .config
            .resolve_subagent_endpoint(&self.connection.endpoint())
            .map(|sub| {
                let sub_profile = entropy::RuntimeProfile::detect(&sub);
                let sub_budget = entropy::SubagentBudget::for_profile(
                    &sub_profile,
                    entropy::SubagentMode::ReadOnly,
                )
                .with_overrides(
                    self.config.subagent.max_steps,
                    self.config.subagent.max_tokens,
                    self.config.subagent.max_duration_secs,
                );
                let tok_note = sub_budget
                    .max_tokens
                    .map(|t| format!(" · max_tok: {}k", t.div_ceil(1_000)))
                    .unwrap_or_default();
                let dur_note = sub_budget
                    .max_duration
                    .map(|d| format!(" · max_time: {}s", d.as_secs()))
                    .unwrap_or_default();
                format!(
                    "\nSubagent: {} ({} · think: {} · max_steps: {}{tok_note}{dur_note})",
                    sub.model,
                    sub.wire_protocol().label(),
                    sub.reasoning_effort.config_value(),
                    sub_budget.max_steps,
                )
            })
            .unwrap_or_default();
        let telemetry_line = if let Some(last) = &self.last_turn_metrics {
            let mut parts = vec![
                format!("LLM {}", fmt_duration_ms(last.llm_ms)),
                format!("tools {}", fmt_duration_ms(last.tool_ms)),
                format!(
                    "{} step{}",
                    last.steps,
                    if last.steps == 1 { "" } else { "s" }
                ),
            ];
            if let Some(tps) = last.tokens_per_sec() {
                parts.push(format!("{tps:.0} tok/s"));
            }
            if let Some(usd) = last.estimated_cost_usd {
                parts.push(format!("~{}", format_usd(usd)));
            }
            let mut line = format!(
                "\nLast turn: {} ({})",
                fmt_duration_ms(last.elapsed_ms),
                parts.join(" · ")
            );
            if self.session_turns > 1 || self.subagent_usage.total_tokens > 0 {
                let mut sess_parts = vec![
                    format!("{} turn{}", self.session_turns, if self.session_turns == 1 { "" } else { "s" }),
                    format!("LLM {}", fmt_duration_ms(self.session_metrics.llm_ms)),
                    format!("tools {}", fmt_duration_ms(self.session_metrics.tool_ms)),
                ];
                if let Some(hit) = self.session_metrics.cache_hit_percent() {
                    sess_parts.push(format!("{hit}% cached"));
                }
                if self.subagent_usage.total_tokens > 0 {
                    let sub_cost = self
                        .subagent_cost_usd
                        .map(|u| format!(" / ~{}", format_usd(u)))
                        .unwrap_or_default();
                    sess_parts.push(format!(
                        "subagents {} tok{sub_cost}",
                        self.subagent_usage.total_tokens
                    ));
                }
                if let Some(usd) = self.total_session_cost_usd() {
                    sess_parts.push(format!("total ~{}", format_usd(usd)));
                }
                line.push_str(&format!(
                    "\nSession: {} ({})",
                    fmt_duration_ms(self.session_metrics.elapsed_ms),
                    sess_parts.join(" · ")
                ));
            }
            line
        } else if self.subagent_usage.total_tokens > 0 {
            let sub_cost = self
                .subagent_cost_usd
                .map(|u| format!(" · ~{}", format_usd(u)))
                .unwrap_or_default();
            format!(
                "\nSubagent usage: {} tok{sub_cost}",
                self.subagent_usage.total_tokens
            )
        } else {
            String::new()
        };
        let bg_compact_note = bd
            .bg_compact_threshold
            .map(|t| format!(" · bg @ {t}"))
            .unwrap_or_default();
        format!(
            "Context: ~{used}/{} tok ({pct}%) · mode: {mode} · think: {} · sandbox: {}{profile_note}\n\
             Endpoint: {} ({} · {}) · model: {}{profile_line}{subagent_line}\n\
             Breakdown: system ~{sys_toks}{mem_note} · tools ({}) ~{tool_toks} · skills ({}) ~{} · msgs ({active_msgs}) ~{msg_toks} (conv ~{} · tool out ~{}) · free ~{} · compact buf ~{}{cache_line}{telemetry_line}\n\
             Thresholds: prune @ {} ({:.0}% → {:.0}%) · auto-compact @ {} ({:.0}%){bg_compact_note} · history: {compacted}{prune_note}",
            bd.context_window,
            self.connection.reasoning_effort.config_value(),
            self.sandbox.config_value(),
            self.connection.source_label,
            self.connection.base_url,
            self.connection.wire.label(),
            if self.connection.model.is_empty() { "(none)" } else { &self.connection.model },
            bd.tool_count,
            bd.skills_count,
            bd.skills_tokens,
            bd.conversation_tokens,
            bd.tool_outputs_tokens,
            bd.free_space_tokens,
            bd.compaction_buffer_tokens,
            bd.prune_threshold,
            bd.prune_ratio * 100.0,
            bd.prune_target_ratio * 100.0,
            bd.compact_threshold,
            bd.compact_ratio * 100.0,
        )
    }

    /// Processes a submitted input line starting with `/`.
    pub fn handle_slash_command(&mut self, input: &str) -> CommandAction {
        let trimmed = input.trim();
        let without_slash = trimmed.strip_prefix('/').unwrap_or(trimmed);
        let (cmd_raw, rest) = match without_slash.split_once(char::is_whitespace) {
            Some((c, r)) => (c.trim(), r.trim()),
            None => (without_slash.trim(), ""),
        };
        let cmd_lower = cmd_raw.to_ascii_lowercase();
        let cmd = cmd_lower.as_str();

        match cmd {
            "help" => {
                self.overlay = Some(Overlay::Help);
                CommandAction::None
            }
            "entropy" => {
                let mut parts = rest.split_whitespace();
                let first = parts.next().unwrap_or("").to_ascii_lowercase();
                let second = parts.next().map(|s| s.to_ascii_lowercase());
                if matches!(first.as_str(), "stop" | "pause" | "off") {
                    self.pause_entropy_animation();
                    self.set_info_toast("Entropy animation paused.");
                } else if first == "loop" {
                    let next_loop = match second.as_deref() {
                        None => !self.config.welcome_animation_loop_enabled(),
                        Some("on" | "true" | "1" | "enable" | "yes") => true,
                        Some("off" | "false" | "0" | "disable" | "no") => false,
                        Some(_) => {
                            self.push_notice(
                                "Usage: `/entropy loop [on|off]` to toggle continuous welcome animation looping.",
                                true,
                            );
                            return CommandAction::None;
                        }
                    };
                    self.config.welcome_animation_loop = Some(next_loop);
                    if !cfg!(test)
                        && let Some(path) = EntropyConfig::global_path()
                    {
                        let _ = super::mutate_global_config_file(&path, |global| {
                            global.welcome_animation_loop = Some(next_loop);
                        });
                    }
                    if next_loop {
                        self.welcome_anim_paused = false;
                        self.set_toast(
                            "Welcome animation loop: ON (loops while visible & focused).",
                        );
                    } else {
                        self.welcome_anim_remaining = 0;
                        self.welcome_anim_paused = false;
                        if !self.busy && self.chat.messages.is_empty() {
                            self.tick = 0;
                        }
                        self.set_toast(
                            "Welcome animation loop: OFF (plays once on launch; `/entropy` to replay).",
                        );
                    }
                } else if matches!(
                    first.as_str(),
                    "full" | "fullscreen" | "hd" | "hires" | "hi-res"
                ) {
                    self.open_entropy_fullscreen();
                } else if first.is_empty()
                    || matches!(first.as_str(), "play" | "run" | "replay" | "start")
                {
                    self.replay_entropy_animation();
                } else {
                    self.push_notice(
                        "Usage: `/entropy` (replay once), `/entropy full` (hi-res fullscreen), `/entropy loop [on|off]`, or `/entropy stop`.",
                        true,
                    );
                }
                CommandAction::None
            }
            "status" => {
                self.status_breakdown_cache.borrow_mut().take();
                self.overlay = Some(Overlay::Status { tab: 0, scroll: 0 });
                CommandAction::None
            }
            "stats" => {
                let trimmed = rest.trim();
                if trimmed.is_empty() {
                    return if self.open_stats_overlay() {
                        CommandAction::LoadStats
                    } else {
                        CommandAction::None
                    };
                }
                let mut parts = trimmed.split_whitespace();
                let first = parts.next().unwrap_or("").to_ascii_lowercase();
                if first == "export" {
                    let fmt_raw = parts.next().unwrap_or("");
                    let path_arg = parts.collect::<Vec<_>>().join(" ");
                    if let Some(fmt) = entropy::StatsExportFormat::parse(fmt_raw) {
                        let summary = self.build_usage_stats_summary();
                        let explicit = (!path_arg.is_empty()).then_some(path_arg.as_str());
                        match self.export_usage_stats(&summary, fmt, explicit) {
                            Ok(dest) => {
                                self.push_notice(
                                    format!(
                                        "Exported token stats ({}) to {}.",
                                        fmt.label(),
                                        dest.display()
                                    ),
                                    false,
                                );
                            }
                            Err(err) => {
                                self.push_notice(format!("Couldn't export stats: {err}"), true);
                            }
                        }
                    } else {
                        self.push_notice("Usage: `/stats csv [path]` or `/stats json [path]`.", true);
                    }
                } else if let Some(fmt) = entropy::StatsExportFormat::parse(&first) {
                    let path_arg = parts.collect::<Vec<_>>().join(" ");
                    let summary = self.build_usage_stats_summary();
                    let explicit = (!path_arg.is_empty()).then_some(path_arg.as_str());
                    match self.export_usage_stats(&summary, fmt, explicit) {
                        Ok(dest) => {
                            self.push_notice(
                                format!(
                                    "Exported token stats ({}) to {}.",
                                    fmt.label(),
                                    dest.display()
                                ),
                                false,
                            );
                        }
                        Err(err) => {
                            self.push_notice(format!("Couldn't export stats: {err}"), true);
                        }
                    }
                } else if first == "cost" || first == "price" || first == "rate" {
                    let Some(model_name) = parts.next() else {
                        self.push_notice(
                            "Usage: `/stats cost <model> <$/1M>` (or `<in> <out>`, or `clear`); `0.05` and `0,05` both work.",
                            true,
                        );
                        return CommandAction::None;
                    };
                    let rate_raw = parts.collect::<Vec<_>>().join(" ");
                    match entropy::parse_custom_pricing_input(&rate_raw) {
                        Ok(Some(rate)) => {
                            self.set_custom_model_pricing(model_name, Some(rate));
                            self.push_notice(
                                format!(
                                    "Saved custom token cost for `{model_name}`: ${:.4} in / ${:.4} out per 1M tokens.",
                                    rate.input_per_mtok, rate.output_per_mtok
                                ),
                                false,
                            );
                        }
                        Ok(None) => {
                            self.set_custom_model_pricing(model_name, None);
                            self.push_notice(
                                format!("Cleared custom token cost for `{model_name}`."),
                                false,
                            );
                        }
                        Err(err) => {
                            self.push_notice(err, true);
                        }
                    }
                } else {
                    self.push_notice(
                        "Usage: `/stats`, `/stats csv [path]`, `/stats json [path]`, or `/stats cost <model> <$/1M>`.",
                        true,
                    );
                }
                CommandAction::None
            }
            "theme" => {
                let trimmed = rest.trim();
                if trimmed.is_empty() {
                    self.open_themes_overlay();
                } else {
                    let mut parts = trimmed.split_whitespace();
                    let first = parts.next().unwrap_or("");
                    let arg = parts.next();
                    if first.eq_ignore_ascii_case("new") || first.eq_ignore_ascii_case("create") {
                        if let Err(err) = self.open_theme_editor(arg, true, false) {
                            self.push_notice(err, true);
                        }
                    } else if first.eq_ignore_ascii_case("edit") {
                        if let Err(err) = self.open_theme_editor(arg, false, false) {
                            self.push_notice(err, true);
                        }
                    } else {
                        match self.commit_theme_selection(trimmed) {
                            Ok(applied) => {
                                self.set_toast(format!("Theme switched to `{applied}`."));
                            }
                            Err(err) => {
                                self.push_notice(err, true);
                            }
                        }
                    }
                }
                CommandAction::None
            }
            "width" => {
                let arg = rest.trim().to_ascii_lowercase();
                let default_w = entropy::DEFAULT_MAX_CONVERSATION_WIDTH;
                if arg.is_empty() {
                    match self.config.max_conversation_width {
                        Some(0) => self.push_notice(
                            format!(
                                "Max conversation width: `full` (unbounded). Use `/width <cols>` (min 40) or `/width auto` (default {default_w})."
                            ),
                            false,
                        ),
                        Some(w) => {
                            let eff = w.max(40);
                            self.push_notice(
                                format!(
                                    "Max conversation width: `{eff}` cols. Use `/width <cols>` (min 40), `/width auto` ({default_w}), or `/width off` (full)."
                                ),
                                false,
                            )
                        }
                        None => self.push_notice(
                            format!(
                                "Max conversation width: `{default_w}` cols (default). Use `/width <cols>` (min 40) or `/width off` (full width)."
                            ),
                            false,
                        ),
                    }
                } else if matches!(arg.as_str(), "off" | "none" | "full" | "0") {
                    self.config.max_conversation_width = Some(0);
                    self.transcript_selection = None;
                    if !cfg!(test)
                        && let Some(path) = EntropyConfig::global_path()
                    {
                        let _ = super::mutate_global_config_file(&path, |global| {
                            global.max_conversation_width = Some(0);
                        });
                    }
                    self.set_toast("Conversation width set to full terminal width.");
                } else if matches!(arg.as_str(), "auto" | "default" | "reset") {
                    self.config.max_conversation_width = None;
                    self.transcript_selection = None;
                    if !cfg!(test)
                        && let Some(path) = EntropyConfig::global_path()
                    {
                        let _ = super::mutate_global_config_file(&path, |global| {
                            global.max_conversation_width = None;
                        });
                    }
                    self.set_toast(format!(
                        "Max conversation width reset to default ({default_w} cols)."
                    ));
                } else if let Ok(cols) = arg.parse::<u16>() {
                    let clamped = cols.max(40);
                    self.config.max_conversation_width = Some(clamped);
                    self.transcript_selection = None;
                    if !cfg!(test)
                        && let Some(path) = EntropyConfig::global_path()
                    {
                        let _ = super::mutate_global_config_file(&path, |global| {
                            global.max_conversation_width = Some(clamped);
                        });
                    }
                    self.set_toast(format!("Max conversation width set to {clamped} cols."));
                } else {
                    self.push_notice(
                        format!(
                            "Invalid width `{rest}`. Use a column count (e.g. `/width 100`), `/width auto`, or `/width off`."
                        ),
                        true,
                    );
                }
                CommandAction::None
            }
            "import" => {
                // Support `/import skills ...` alongside MCP server import (`/import [claude|...]`).
                let (first_tok, rest_after_first) = match rest.split_once(char::is_whitespace) {
                    Some((a, b)) => (a.trim(), b.trim()),
                    None => (rest.trim(), ""),
                };
                if matches!(first_tok.to_ascii_lowercase().as_str(), "skills" | "skill") {
                    return self.handle_import_skills(rest_after_first);
                }

                let tokens: Vec<&str> = rest.split_whitespace().collect();
                let mut source = ImportSource::All;
                let mut apply = false;
                let mut overwrite = false;
                let mut include_project = false;
                for tok in &tokens {
                    match tok.to_ascii_lowercase().as_str() {
                        "--apply" | "apply" => apply = true,
                        "--overwrite" | "overwrite" => {
                            apply = true;
                            overwrite = true;
                        }
                        "--project" | "project" => include_project = true,
                        other => {
                            if let Some(parsed) = ImportSource::parse(other) {
                                source = parsed;
                            } else {
                                self.push_notice(
                                    format!("Unknown `/import` option `{tok}`. Usage: `/import [claude|codex|pi|opencode] [--project] [--apply] [--overwrite]` or `/import skills ...`."),
                                    true,
                                );
                                return CommandAction::None;
                            }
                        }
                    }
                }
                if include_project && self.workspace_trust.is_untrusted() {
                    self.push_notice(
                        "Refusing to import workspace-local MCP files while workspace trust is pending. Run `/trust` first, or omit `--project` to import only your user-global harness configs.",
                        true,
                    );
                    return CommandAction::None;
                }
                let home_dir = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
                // By default, scan user-home harness configs only (never untrusted repo files).
                // Workspace-local files (`.mcp.json`, `.codex/config.toml`, `.pi/mcp.json`,
                // `opencode.json`) require explicit `--project` and write to `.entropy/config.toml`
                // rather than global `~/.config/entropy/config.toml`.
                let mut report = if include_project {
                    discover_imports(Some(&self.workspace_root), None, source)
                } else {
                    let mut r = discover_imports(
                        Some(&self.workspace_root),
                        home_dir.as_deref(),
                        source,
                    );
                    let skipped_ws = r.servers.iter().filter(|s| s.workspace_scoped).count();
                    r.servers.retain(|s| !s.workspace_scoped);
                    if skipped_ws > 0 {
                        r.warnings.push(format!(
                            "Skipped {skipped_ws} workspace-local MCP server(s) for safety; run `/import --project` to inspect and import into .entropy/config.toml."
                        ));
                    }
                    r
                };
                if include_project {
                    report.servers.retain(|s| s.workspace_scoped);
                }
                if report.servers.is_empty() {
                    let mut msg = format!(
                        "No importable {}MCP servers found from {} ({} config file{} scanned).",
                        if include_project { "workspace-local " } else { "" },
                        source.label(),
                        report.scanned_files.len(),
                        if report.scanned_files.len() == 1 { "" } else { "s" }
                    );
                    for w in &report.warnings {
                        msg.push_str(&format!("\n  Warning: {w}"));
                    }
                    self.push_notice(msg, false);
                    return CommandAction::None;
                }
                let target_path = if include_project {
                    EntropyConfig::project_path(&self.workspace_root)
                } else {
                    let Some(global_path) = EntropyConfig::global_path() else {
                        self.push_notice("Could not locate ~/.config/entropy/config.toml.", true);
                        return CommandAction::None;
                    };
                    global_path
                };
                let mut target_cfg = if target_path.exists() {
                    match EntropyConfig::load_file(&target_path) {
                        Ok(c) => c,
                        Err(e) => {
                            self.push_notice(
                                format!("Could not read {}: {e:#}", target_path.display()),
                                true,
                            );
                            return CommandAction::None;
                        }
                    }
                } else {
                    EntropyConfig::default()
                };
                if !apply {
                    let mut apply_cmd = String::from("/import");
                    if let Some(arg) = source.cli_arg() {
                        apply_cmd.push(' ');
                        apply_cmd.push_str(arg);
                    }
                    if include_project {
                        apply_cmd.push_str(" --project");
                    }
                    apply_cmd.push_str(" --apply");
                    let dest_label = if include_project {
                        ".entropy/config.toml"
                    } else {
                        "global config.toml"
                    };
                    let mut lines = vec![format!(
                        "Found {} MCP server(s) from {} (dry run — run `{apply_cmd}` to save to {dest_label}):",
                        report.servers.len(),
                        source.label(),
                    )];
                    for srv in &report.servers {
                        let exists = if target_cfg.mcp.contains_key(&srv.name) {
                            " [already configured]"
                        } else {
                            ""
                        };
                        let secret_note = if srv.contains_inline_secret {
                            " [contains inline secret]"
                        } else {
                            ""
                        };
                        let proto_note = srv
                            .config
                            .protocol
                            .as_deref()
                            .map(|p| format!(" · proto {p}"))
                            .unwrap_or_default();
                        let target_detail = if srv.config.is_http() {
                            srv.config.target_display()
                        } else if srv.config.args.is_empty() {
                            srv.config.command.clone()
                        } else {
                            format!("{} {}", srv.config.command, srv.config.args.join(" "))
                        };
                        lines.push(format!(
                            "  • {} ({}{proto_note}) — {target_detail}{exists}{secret_note} [from {}]",
                            srv.name,
                            srv.source,
                            srv.origin_path.display(),
                        ));
                    }
                    for w in &report.warnings {
                        lines.push(format!("  Warning: {w}"));
                    }
                    self.push_notice(lines.join("\n"), false);
                    return CommandAction::None;
                }
                let res = apply_imports_to_config(&mut target_cfg, &report, overwrite);
                if res.added.is_empty() && res.updated.is_empty() {
                    self.push_notice(
                        format!(
                            "All {} discovered MCP server(s) already exist in {} ({}). Pass `--overwrite` to replace.",
                            res.skipped.len(),
                            target_path.display(),
                            res.skipped.join(", ")
                        ),
                        false,
                    );
                    return CommandAction::None;
                }
                if let Err(e) = target_cfg.save_file(&target_path) {
                    self.push_notice(
                        format!("Failed saving {}: {e:#}", target_path.display()),
                        true,
                    );
                    return CommandAction::None;
                }
                let mut summary = Vec::new();
                if !res.added.is_empty() {
                    summary.push(format!("added {}", res.added.join(", ")));
                }
                if !res.updated.is_empty() {
                    summary.push(format!("updated {}", res.updated.join(", ")));
                }
                if !res.skipped.is_empty() {
                    summary.push(format!("skipped {}", res.skipped.join(", ")));
                }
                if include_project {
                    // Project `.entropy/config.toml` changed: refresh pending trust state instead of
                    // spawning newly written workspace MCP commands before the user trusts them.
                    let split = target_cfg.split_safe_and_sensitive();
                    let sha = std::fs::read(&target_path)
                        .map(|b| entropy::config_sha256_hex(&b))
                        .unwrap_or_default();
                    let changed_since_trusted = matches!(
                        self.workspace_trust,
                        entropy::WorkspaceTrustStatus::Trusted { .. }
                    );
                    let global_cfg = EntropyConfig::global_path()
                        .and_then(|p| EntropyConfig::load_file(&p).ok())
                        .unwrap_or_default();
                    let cli_overrides = self
                        .pending_trust
                        .as_ref()
                        .map(|p| p.cli_overrides.clone())
                        .unwrap_or_else(|| self.cli_overrides.clone());
                    self.pending_trust = Some(Box::new(super::PendingWorkspaceTrust {
                        config_path: target_path.clone(),
                        config_sha256: sha.clone(),
                        sensitive_items: split.sensitive_items.clone(),
                        changed_since_trusted,
                        global_config: global_cfg,
                        project_config: target_cfg,
                        cli_overrides,
                    }));
                    self.workspace_trust = entropy::WorkspaceTrustStatus::Untrusted {
                        config_path: target_path.clone(),
                        config_sha256: sha,
                        sensitive_items: split.sensitive_items,
                        changed_since_trusted,
                    };
                    self.push_notice(
                        format!(
                            "Imported workspace MCP servers into {}: {}. Run `/trust` to review and enable them.",
                            target_path.display(),
                            summary.join(" · ")
                        ),
                        false,
                    );
                    return CommandAction::None;
                }
                for (name, cfg) in &target_cfg.mcp {
                    if res.added.contains(name) || res.updated.contains(name) {
                        self.config.mcp.insert(name.clone(), cfg.clone());
                    }
                }
                self.push_notice(
                    format!(
                        "Imported MCP servers into {}: {}. Reconnecting MCP…",
                        target_path.display(),
                        summary.join(" · ")
                    ),
                    false,
                );
                CommandAction::McpReconnect
            }
            "keys" | "shortcuts" | "keybindings" | "?" => {
                self.open_shortcuts_overlay();
                CommandAction::None
            }
            "palette" | "command-palette" => {
                self.open_command_palette();
                CommandAction::None
            }
            "plan" => {
                let arg = rest.trim().to_ascii_lowercase();
                match arg.as_str() {
                    "" | "toggle" => self.toggle_plan_mode(),
                    "on" | "true" | "enable" => {
                        if self.plan_mode {
                            self.push_notice("Already in Plan mode.", false);
                            CommandAction::None
                        } else {
                            self.toggle_plan_mode()
                        }
                    }
                    "off" | "false" | "disable" => {
                        if !self.plan_mode {
                            self.push_notice("Already in Build mode.", false);
                            CommandAction::None
                        } else {
                            self.toggle_plan_mode()
                        }
                    }
                    _ => {
                        self.push_notice("Usage: /plan [on|off]", true);
                        CommandAction::None
                    }
                }
            }
            "minimal" | "minimal-context" => {
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/minimal` is unavailable while using external CLI harness `{}` (tools are managed by the external CLI). Switch to a native Entropy provider via `/provider`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                let arg = rest.trim().to_ascii_lowercase();
                let was_minimal = self.minimal_context;
                match arg.as_str() {
                    "off" | "false" | "disable" => {
                        self.disable_minimal_context();
                    }
                    "status" => {
                        if self.minimal_context {
                            let approvals_label = match self.effective_approvals() {
                                ApprovalPolicy::Never => "never",
                                ApprovalPolicy::Commands => "commands",
                                ApprovalPolicy::Everything => "everything",
                            };
                            self.push_notice(
                                format!(
                                    "Minimal context mode: ON (bash-only, approvals: {approvals_label}, OS sandbox: {}). Catastrophic commands & non-/tmp `rm -rf` remain guarded. Use `/minimal off` to exit.",
                                    self.sandbox.config_value()
                                ),
                                false,
                            );
                        } else {
                            self.push_notice(
                                "Minimal context mode: OFF (standard structured toolset). Run `/minimal on` to enable bash-only mode.",
                                false,
                            );
                        }
                    }
                    "" if self.minimal_context => {
                        self.disable_minimal_context();
                    }
                    "" | "on" | "true" | "enable" => {
                        if self.minimal_context {
                            self.push_notice(
                                "Minimal context mode is already active (use `/minimal off` to disable).",
                                false,
                            );
                        } else if !self.build_capabilities.bash || !self.build_capabilities.edits {
                            self.push_notice(
                                "Cannot enable minimal context mode when shell execution or file editing is disabled (`--no-bash` / `--no-edits`).",
                                true,
                            );
                        } else {
                            self.pending_minimal_save = None;
                            self.overlay_scroll = 0;
                            self.overlay = Some(Overlay::MinimalConfirm);
                        }
                    }
                    _ => {
                        self.push_notice(
                            "Usage: `/minimal [on|off|status]` — bash-only mode with automatic approvals (catastrophic commands & non-/tmp `rm -rf` guarded).",
                            true,
                        );
                    }
                }
                if was_minimal && !self.minimal_context && !self.config.mcp.is_empty() {
                    CommandAction::McpReconnect
                } else {
                    CommandAction::None
                }
            }
            "build" => {
                if self.plan_mode {
                    self.toggle_plan_mode()
                } else {
                    self.push_notice("Already in Build mode.", false);
                    CommandAction::None
                }
            }
            "context" | "ctx" => {
                let arg = rest.trim();
                let arg_lower = arg.to_ascii_lowercase();
                if arg.is_empty() {
                    self.overlay = Some(Overlay::Context {
                        breakdown: Box::new(self.compute_context_breakdown()),
                        scroll: 0,
                    });
                } else if arg_lower == "text" || arg_lower == "--text" {
                    let report = self.context_breakdown();
                    self.push_notice(report, false);
                } else if matches!(arg_lower.as_str(), "auto" | "reset" | "default") {
                    let (_, msg) = self.apply_context_window_override(None);
                    self.push_notice(msg, false);
                } else {
                    let size_token = arg_lower
                        .strip_prefix("set ")
                        .map(str::trim)
                        .unwrap_or(arg_lower.as_str());
                    if let Some(tokens) = super::parse_context_window_arg(size_token) {
                        let (_, msg) = self.apply_context_window_override(Some(tokens));
                        self.push_notice(msg, false);
                    } else {
                        self.push_notice(
                            format!(
                                "Invalid `/context` argument `{arg}`. Usage: `/context`, `/context text`, `/context <size>` (e.g. `32k`, `128k`, `65536`), or `/context auto`."
                            ),
                            true,
                        );
                    }
                }
                CommandAction::None
            }
            "goal" => {
                let arg = rest.trim();
                if arg.is_empty() || arg.eq_ignore_ascii_case("status") {
                    if let Some(goal) = self.chat.goal.as_deref() {
                        let done = self
                            .chat
                            .tasks
                            .iter()
                            .filter(|t| t.status == entropy::TaskStatus::Done)
                            .count();
                        let task_note = if self.chat.tasks.is_empty() {
                            String::new()
                        } else {
                            format!(" · tasks {done}/{} done", self.chat.tasks.len())
                        };
                        self.push_notice(
                            format!(
                                "Active goal: {goal}{task_note}\nStep budget: up to {} steps · run `/goal clear` to exit Goal mode.",
                                self.max_steps.max(entropy::GOAL_MAX_STEPS),
                            ),
                            false,
                        );
                    } else {
                        self.push_notice(
                            "No active goal. Start autonomous Goal mode with `/goal <objective>` (keeps working & verifying until complete).",
                            false,
                        );
                    }
                    CommandAction::None
                } else if matches!(
                    arg.to_ascii_lowercase().as_str(),
                    "clear" | "stop" | "off" | "cancel" | "done"
                ) {
                    if self.busy {
                        self.push_notice(
                            "Stop the running turn (`Esc`) or wait for it to finish before clearing the goal.",
                            true,
                        );
                        return CommandAction::None;
                    }
                    if self.chat.goal.take().is_some() {
                        if !self.chat.messages.is_empty() {
                            let _ = self.store.save(&mut self.chat);
                        }
                        self.push_notice("Cleared active goal (returned to normal mode).", false);
                    } else {
                        self.push_notice("No active goal to clear.", false);
                    }
                    CommandAction::None
                } else {
                    if self.busy {
                        self.push_notice(
                            "Stop the running turn (`Esc`) or wait for it to finish before starting a new `/goal`.",
                            true,
                        );
                        return CommandAction::None;
                    }
                    self.chat.goal = Some(arg.to_string());
                    if !self.chat.messages.is_empty() {
                        let _ = self.store.save(&mut self.chat);
                    }
                    self.push_notice(
                        format!(
                            "Goal mode active (up to {} steps; verifies completion before stopping): {arg}",
                            self.max_steps.max(entropy::GOAL_MAX_STEPS),
                        ),
                        false,
                    );
                    CommandAction::SendPrompt(arg.to_string())
                }
            }
            "budget" => {
                self.handle_budget_command(rest);
                CommandAction::None
            }
            "persistent" => {
                let arg = rest.trim().to_ascii_lowercase();
                let next = match arg.as_str() {
                    "" | "toggle" => !self.persistent_mode,
                    "on" | "true" | "1" | "enable" => true,
                    "off" | "false" | "0" | "disable" => false,
                    _ => {
                        self.push_notice(
                            "Usage: /persistent [on|off] — verifies file edits before stopping a turn.",
                            true,
                        );
                        return CommandAction::None;
                    }
                };
                self.persistent_mode = next;
                self.push_notice(
                    if next {
                        "Persistent mode ON: edited turns will verify builds/tests before stopping."
                    } else {
                        "Persistent mode OFF."
                    },
                    false,
                );
                CommandAction::None
            }
            "automations" | "automation" => {
                let arg = rest.trim();
                let mut parts = arg.split_whitespace();
                let sub = parts.next().unwrap_or("");
                let name = parts.collect::<Vec<_>>().join(" ");
                if sub.eq_ignore_ascii_case("run") && !name.trim().is_empty() {
                    let name = name.trim();
                    if let Some(auto) = self
                        .config
                        .automations
                        .iter()
                        .find(|a| a.name.eq_ignore_ascii_case(name))
                        .cloned()
                    {
                        if !auto.enabled {
                            self.push_notice(
                                format!(
                                    "Automation `{}` is disabled (`enabled = false`).",
                                    auto.name
                                ),
                                true,
                            );
                            return CommandAction::None;
                        }
                        if let Err(err) = auto.validate() {
                            self.push_notice(format!("Cannot run automation: {err}"), true);
                            return CommandAction::None;
                        }
                        // Fail closed when the automation specifies a stricter sandbox or
                        // approval policy than the active TUI session.
                        if let Some(req_sb) = auto
                            .sandbox
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            let current_sb = self.sandbox.config_value();
                            if !req_sb.eq_ignore_ascii_case("off")
                                && !req_sb.eq_ignore_ascii_case(current_sb)
                            {
                                self.push_notice(
                                    format!(
                                        "Automation `{}` requires `sandbox = \"{req_sb}\"` (current session: `{current_sb}`). Run `entropy --automation {}` or switch sandbox first.",
                                        auto.name, auto.name
                                    ),
                                    true,
                                );
                                return CommandAction::None;
                            }
                        }
                        let mut override_notes = Vec::new();
                        if let Some(p) = auto
                            .profile
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            && self.connection.profile.as_deref() != Some(p)
                        {
                            override_notes.push(format!("profile={p}"));
                        }
                        if let Some(a) = auto
                            .approvals
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            let cur_app = match self.approvals {
                                ApprovalPolicy::Commands => "commands",
                                ApprovalPolicy::Everything => "everything",
                                ApprovalPolicy::Never => "never",
                            };
                            if !a.eq_ignore_ascii_case(cur_app) {
                                override_notes.push(format!("approvals={a}"));
                            }
                        }
                        if let Some(ms) = auto.max_steps
                            && ms != self.max_steps
                        {
                            override_notes.push(format!("max_steps={ms}"));
                        }
                        let suffix = if override_notes.is_empty() {
                            String::new()
                        } else {
                            format!(
                                " (using current session settings; run `entropy --automation {}` to apply {})",
                                auto.name,
                                override_notes.join(", ")
                            )
                        };
                        self.push_notice(
                            format!("Running automation `{}` ({}){suffix}…", auto.name, auto.schedule),
                            false,
                        );
                        return CommandAction::SendPrompt(auto.prompt);
                    }
                    self.push_notice(
                        format!(
                            "No configured automation named `{name}`. Define [[automations]] in config.toml."
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if self.config.automations.is_empty() {
                    self.push_notice(
                        "No [[automations]] configured. Add [[automations]] entries in config.toml (name, schedule, prompt) and run with `/automations run <name>` or `entropy --automation <name>`.",
                        false,
                    );
                } else {
                    let mut lines = vec!["Configured [[automations]]:".to_string()];
                    for a in &self.config.automations {
                        let status = if !a.enabled {
                            "disabled"
                        } else if a.validate().is_ok() {
                            "ready"
                        } else {
                            "invalid schedule"
                        };
                        lines.push(format!(
                            "  • {} [{}] ({}) — {}",
                            a.name,
                            status,
                            a.schedule,
                            entropy::tools::clip(a.prompt.trim(), 60)
                        ));
                    }
                    lines.push(
                        "Run one now via `/automations run <name>` or `entropy --automation <name>`."
                            .into(),
                    );
                    self.push_notice(lines.join("\n"), false);
                }
                CommandAction::None
            }
            "provider" | "providers" | "profile" | "profiles" => {
                if rest.is_empty() {
                    self.open_providers_overlay();
                    CommandAction::None
                } else {
                    let mut parts = rest.split_whitespace();
                    let first = parts.next().unwrap_or("");
                    match first.to_ascii_lowercase().as_str() {
                        "add" | "new" => {
                            let tail = rest[first.len()..].trim();
                            self.handle_provider_add_command(tail)
                        }
                        "edit" => {
                            let target = parts.next();
                            self.open_edit_endpoint_overlay(target, false);
                            CommandAction::None
                        }
                        "delete" | "remove" | "rm" => {
                            let Some(name) = parts.next() else {
                                self.push_notice(
                                    "Usage: `/provider delete <profile-name>` (or press `Ctrl+D` twice inside `/provider`).",
                                    true,
                                );
                                return CommandAction::None;
                            };
                            match self.delete_custom_endpoint_profile(name) {
                                Ok(true) => {
                                    self.push_notice(
                                        format!("Deleted endpoint profile `{name}` from global config."),
                                        false,
                                    );
                                }
                                Ok(false) => {
                                    if self.config.profiles.contains_key(name) {
                                        self.push_notice(
                                            format!(
                                                "Profile `{name}` is defined in `.entropy/config.toml` rather than global config; edit that file to remove it."
                                            ),
                                            true,
                                        );
                                    } else {
                                        self.push_notice(
                                            format!("No saved endpoint profile named `{name}`."),
                                            true,
                                        );
                                    }
                                }
                                Err(err) => {
                                    self.push_notice(
                                        format!("Couldn't delete profile `{name}`: {err}"),
                                        true,
                                    );
                                }
                            }
                            CommandAction::None
                        }
                        _ => {
                            let target = Some(first);
                            let api_key = parts.next();
                            let spec = ConnectionSpec::from_connect_target(&self.config, target, api_key)
                                .with_stream_idle_timeout_override(self.cli_overrides.stream_idle_timeout_secs)
                                .with_workspace_root(self.workspace_root.clone());
                            self.connection.connecting = true;
                            self.pin_after_connect = false;
                            self.persist_after_connect = true;
                            self.persist_api_key_after_connect = false;
                            let label = spec
                                .label
                                .clone()
                                .or_else(|| target.map(str::to_string))
                                .unwrap_or_else(|| "local servers".into());
                            self.push_notice(format!("Switching to {label}…"), false);
                            CommandAction::Connect(spec)
                        }
                    }
                }
            }
            "agents" | "subagents" => {
                self.open_agents_overlay();
                CommandAction::None
            }
            "commands" | "bash" | "bg" => {
                self.open_commands_overlay();
                CommandAction::None
            }
            "diff" => {
                let args: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
                if let Some(first) = args.first().map(|s| s.to_ascii_lowercase())
                    && matches!(first.as_str(), "turn" | "last")
                {
                    if self.checkpoints.is_empty() {
                        self.push_notice(
                            "No turn checkpoints recorded in this session yet.",
                            false,
                        );
                        return CommandAction::None;
                    }
                    let idx = if first == "last" || args.len() == 1 {
                        self.checkpoints.len() - 1
                    } else if let Ok(n) = args[1].parse::<usize>()
                        && n >= 1
                        && n <= self.checkpoints.len()
                    {
                        n - 1
                    } else {
                        self.push_notice(
                            format!(
                                "Usage: `/diff turn [1..={}]` or `/diff last`.",
                                self.checkpoints.len()
                            ),
                            true,
                        );
                        return CommandAction::None;
                    };
                    return CommandAction::TurnDiff { index: idx };
                }
                CommandAction::GitDiff { args }
            }
            "doctor" | "audit" => {
                let conn = &self.connection;
                let server = (!conn.is_external_harness())
                    .then(|| {
                        entropy::local_server_snapshot(
                            &conn.base_url,
                            &conn.model,
                            conn.reachable,
                            conn.startup_warning.as_deref(),
                            &conn.available_models,
                        )
                    })
                    .flatten();
                let report = entropy::audit_workspace(
                    &self.project_name,
                    &self.workspace_root,
                    self.connection.context_window,
                    &self.config,
                    &self.workspace_trust,
                )
                .with_local_server(server.as_ref());
                self.push_notice(report.to_markdown(), false);
                if !self.keymap.warnings.is_empty() {
                    let mut keys_report = String::from("Keybindings (`[keybindings]`):");
                    for warn in &self.keymap.warnings {
                        keys_report.push_str("\n- ");
                        keys_report.push_str(warn);
                    }
                    self.push_notice(keys_report, true);
                }
                CommandAction::None
            }
            "btw" | "side" => {
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/btw` side-chat uses Entropy's native LLM client and is unavailable with external CLI harness `{}`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` or `/provider` first.", true);
                    return CommandAction::None;
                }
                let question = rest.trim().to_string();
                if question.is_empty() {
                    self.push_notice(
                        "Usage: `/btw <question>` — ask a quick tool-free side question without adding to chat history.",
                        true,
                    );
                    return CommandAction::None;
                }
                self.push_notice(format!("[btw] Asking: {question}…"), false);
                CommandAction::SideChat { question }
            }
            "review" => {
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/review` isolated sub-agent uses Entropy's native harness and is unavailable with external CLI harness `{}`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` or `/provider` first.", true);
                    return CommandAction::None;
                }
                self.push_notice("Starting isolated read-only code review…", false);
                CommandAction::Review {
                    args: rest.to_string(),
                }
            }
            "oracle" => {
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/oracle` uses Entropy's native sub-agent engine and is unavailable with external CLI harness `{}`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` or `/provider` first.", true);
                    return CommandAction::None;
                }
                let question = rest.trim().to_string();
                if question.is_empty() {
                    self.push_notice(
                        "Usage: `/oracle <question>` — consult `[oracle]` profile (or active model at high reasoning) in an isolated read-only advisor run.",
                        true,
                    );
                    return CommandAction::None;
                }
                let target_label = self
                    .config
                    .oracle
                    .profile
                    .as_deref()
                    .or(self.config.oracle.model.as_deref())
                    .unwrap_or(&self.connection.model);
                self.push_notice(
                    format!("Consulting Oracle (`{target_label}`) in isolated read-only context…"),
                    false,
                );
                CommandAction::Oracle { question }
            }
            "agent" => {
                let trusted = self.is_workspace_trusted();
                let agents = entropy::discover_agents(Some(&self.workspace_root), trusted);
                let trimmed = rest.trim();
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
                    if agents.is_empty() {
                        self.push_notice(
                            "No custom agents found. Add Markdown role files to `.entropy/agents/<name>.md` or `~/.config/entropy/agents/<name>.md`.",
                            false,
                        );
                    } else {
                        let mut lines = vec![format!("Custom agents ({}):", agents.len())];
                        for a in &agents {
                            let prof = a
                                .profile
                                .as_deref()
                                .map(|p| format!(", profile={p}"))
                                .unwrap_or_default();
                            lines.push(format!(
                                "  /agent {} <task>  [{} · {}{}] — {}",
                                a.name,
                                a.scope.label(),
                                a.mode.label(),
                                prof,
                                a.description
                            ));
                        }
                        self.push_notice(lines.join("\n"), false);
                    }
                    return CommandAction::None;
                }
                let mut parts = trimmed.splitn(2, char::is_whitespace);
                let raw_name = parts.next().unwrap_or("").trim();
                let task = parts.next().unwrap_or("").trim().to_string();
                let slug = entropy::skills::slugify(raw_name);
                let Some(agent) = agents.into_iter().find(|a| a.name == slug) else {
                    self.push_notice(
                        format!(
                            "Unknown custom agent `{raw_name}`. Run `/agent` to list available roles in `.entropy/agents/` or `~/.config/entropy/agents/`."
                        ),
                        true,
                    );
                    return CommandAction::None;
                };
                if task.is_empty() {
                    self.push_notice(
                        format!("Usage: `/agent {} <task>` — {}", agent.name, agent.description),
                        true,
                    );
                    return CommandAction::None;
                }
                if agent.profile.is_none() && self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/agent {}` uses Entropy's native sub-agent engine and is unavailable with external CLI harness `{}` (set `profile:` in the agent definition or switch to a native model).",
                            agent.name, self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` or `/provider` first.", true);
                    return CommandAction::None;
                }
                self.push_notice(
                    format!(
                        "Starting custom agent `{}` ({})…",
                        agent.name,
                        agent.mode.label()
                    ),
                    false,
                );
                CommandAction::RunCustomAgent { agent, task }
            }
            "undo" => {
                if self.undo_last_checkpoint() {
                    CommandAction::RefreshGit
                } else {
                    CommandAction::None
                }
            }
            "redo" => {
                if self.redo_last_checkpoint() {
                    CommandAction::RefreshGit
                } else {
                    CommandAction::None
                }
            }
            "learn" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before running `/learn`.", true);
                    return CommandAction::None;
                }
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/learn` uses Entropy's native LLM client and is unavailable with external CLI harness `{}`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` or `/provider` first.", true);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Nothing in this session to learn from yet.", false);
                    return CommandAction::None;
                }
                let focus = (!rest.trim().is_empty()).then(|| rest.trim().to_string());
                self.push_notice("Distilling durable project lessons into `.entropy/MEMORY.md`…", false);
                CommandAction::LearnMemory { focus }
            }
            "init" => self.handle_init_command(rest),
            "rename" | "title" => self.handle_rename_command(rest),
            "rewind" => {
                self.open_rewind_overlay();
                CommandAction::None
            }
            "select" => {
                self.enter_transcript_copy_mode();
                CommandAction::None
            }
            "copy" => {
                let arg = rest.trim().to_ascii_lowercase();
                match arg.as_str() {
                    "" => {
                        self.open_copy_overlay(None);
                        CommandAction::None
                    }
                    "last" | "response" | "reply" | "msg" => CommandAction::CopyLastResponse,
                    "bash" | "sh" | "shell" | "cmd" | "cmds" | "commands" => {
                        self.open_copy_overlay(Some(super::CopyFilterTab::Bash));
                        CommandAction::None
                    }
                    "out" | "output" | "outputs" => {
                        self.open_copy_overlay(Some(super::CopyFilterTab::Outputs));
                        CommandAction::None
                    }
                    "code" | "blocks" | "snippets" => {
                        self.open_copy_overlay(Some(super::CopyFilterTab::Code));
                        CommandAction::None
                    }
                    "all" => {
                        self.open_copy_overlay(Some(super::CopyFilterTab::All));
                        CommandAction::None
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>()
                            && n >= 1
                        {
                            let items = self.collect_copy_items();
                            let tab = super::default_copy_tab(&items);
                            let visible = super::filtered_copy_items(&items, tab, "");
                            if let Some(chosen) = visible.get(n - 1) {
                                let label = chosen.kind.toast_label(&chosen.badge);
                                CommandAction::CopyText {
                                    label,
                                    text: chosen.content.clone(),
                                }
                            } else {
                                self.push_notice(
                                    format!(
                                        "No copy item #{n} in {} view ({} available).",
                                        tab.label(),
                                        visible.len()
                                    ),
                                    true,
                                );
                                CommandAction::None
                            }
                        } else {
                            self.push_notice(
                                "Usage: `/copy [bash | outputs | code | all | last | <number>]`.",
                                true,
                            );
                            CommandAction::None
                        }
                    }
                }
            }
            "check" => {
                if rest.is_empty() {
                    match &self.post_edit_check {
                        Some(c) => self.push_notice(
                            format!("Post-edit checker: `{c}` (run `/check off` to disable, `/check lsp` for LSP diagnostics, or `/check auto` to auto-detect)."),
                            false,
                        ),
                        None => self.push_notice(
                            "Post-edit checker: off (use `/check lsp`, `/check auto`, or `/check cargo check --message-format=short`).",
                            false,
                        ),
                    }
                } else if matches!(rest.to_ascii_lowercase().as_str(), "off" | "none" | "disable") {
                    self.post_edit_check = None;
                    self.rebuild_lsp_manager();
                    self.push_notice("Post-edit checker disabled.", false);
                } else if rest.eq_ignore_ascii_case("lsp") {
                    self.post_edit_check = Some("lsp".to_string());
                    let stripped_env = entropy::collect_config_secret_env_vars(&self.config);
                    entropy::register_process_stripped_env_vars(&stripped_env);
                    let mgr = LspManager::new(&self.workspace_root, self.config.lsp.clone(), true)
                        .with_stripped_env(stripped_env);
                    if mgr.is_active() {
                        self.lsp_manager = Some(Arc::new(mgr));
                        self.push_notice(
                            "Post-edit checker set to lightweight LSP diagnostics (lazy-starts installed language servers on edit).",
                            false,
                        );
                    } else {
                        self.lsp_manager = None;
                        self.push_notice(
                            "Post-edit checker set to `lsp`, but no installed or configured language servers were found in PATH.",
                            true,
                        );
                    }
                } else if rest.eq_ignore_ascii_case("auto") {
                    match entropy::detect_post_edit_check(&self.workspace_root) {
                        Some(detected) => {
                            self.post_edit_check = Some(detected.clone());
                            self.rebuild_lsp_manager();
                            self.push_notice(
                                format!("Post-edit checker auto-detected: `{detected}`."),
                                false,
                            );
                        }
                        None => {
                            self.push_notice(
                                "No project checker auto-detected (pass a custom command like `/check pytest`).",
                                true,
                            );
                        }
                    }
                } else {
                    self.post_edit_check = Some(rest.to_string());
                    self.rebuild_lsp_manager();
                    self.push_notice(format!("Post-edit checker set to `{rest}`."), false);
                }
                CommandAction::None
            }
            "quit" | "exit" | "q" => CommandAction::Quit,
            "new" => {
                self.start_new_chat();
                CommandAction::None
            }
            "sessions" | "history" | "resume" => {
                self.open_sessions_overlay();
                CommandAction::LoadWorktrees
            }
            "threads" | "thread" => {
                self.open_threads_overlay();
                CommandAction::None
            }
            "search" | "find" => self.open_search_overlay(rest),
            "tasks" | "todo" => {
                if matches!(rest.trim().to_ascii_lowercase().as_str(), "clear" | "reset") {
                    if self.busy {
                        self.push_notice(
                            "Wait for the current turn to finish before clearing tasks.",
                            true,
                        );
                    } else if self.chat.tasks.is_empty() {
                        self.push_notice("Session task list is already empty.", false);
                    } else {
                        self.chat.tasks.clear();
                        if !self.chat.messages.is_empty() {
                            let _ = self.store.save(&mut self.chat);
                        }
                        self.push_notice("Cleared session task list.", false);
                    }
                } else {
                    self.push_notice(entropy::format_task_list(&self.chat.tasks), false);
                }
                CommandAction::None
            }
            "web-search" | "websearch" | "web" => {
                let arg = rest.trim().to_ascii_lowercase();
                let (action, explicit_provider) = match arg.split_once(char::is_whitespace) {
                    Some((a, b)) => (a, Some(b.trim())),
                    None => (arg.as_str(), None),
                };
                match action {
                    "on" | "enable" => {
                        if !self.sandbox.allows_network() {
                            self.push_notice(
                                "Cannot enable web search while offline sandbox (`--sandbox workspace`) is active. Switch to `--sandbox workspace-net` or `off` first.",
                                true,
                            );
                            return CommandAction::None;
                        }
                        if let Some(prov_name) = explicit_provider.filter(|s| !s.is_empty()) {
                            let Some(kind) = entropy::WebSearchProviderKind::parse(prov_name) else {
                                self.push_notice(
                                    format!(
                                        "Unknown web_search provider `{prov_name}` (supported: duckduckgo, searxng, firecrawl, kagi, brave, tavily, exa)."
                                    ),
                                    true,
                                );
                                return CommandAction::None;
                            };
                            // Route through `merge` so switching providers always clears stale
                            // `api_key`, `api_key_env`, and `url` from the previous provider.
                            self.config.web_search.merge(entropy::WebSearchConfig {
                                enabled: Some(true),
                                provider: Some(kind),
                                ..Default::default()
                            });
                        } else {
                            self.config.web_search.enabled = Some(true);
                        }
                        self.toolset.web_search = true;
                        self.toolset_user_override = true;
                        let prov = self.config.web_search.effective_provider();
                        // Plan mode keeps `web_search` listed (it is read-only); it is only
                        // suppressed when the Plan toolset narrows (bash-only or read-only caps).
                        let suppressed_note = if self.effective_toolset().web_search {
                            ""
                        } else if self.plan_mode {
                            " Note: currently suppressed while `/plan` mode is active (run `/plan off` to expose `web_search`)."
                        } else if self.minimal_context {
                            " Note: currently suppressed while `/minimal` mode is active (run `/minimal off` to expose `web_search`)."
                        } else {
                            ""
                        };
                        if prov == entropy::WebSearchProviderKind::DuckDuckGo {
                            self.push_notice(
                                format!(
                                    "Web search enabled (provider: duckduckgo, zero-key default).{suppressed_note} Note: you can configure other providers (`searxng`, `firecrawl`, `kagi`, `brave`, `tavily`, `exa`) under `[web_search]` in `~/.config/entropy/config.toml`."
                                ),
                                !suppressed_note.is_empty(),
                            );
                        } else {
                            self.push_notice(
                                format!(
                                    "Web search enabled (provider: {}).{suppressed_note} You can adjust provider URLs/keys under `[web_search]` in `~/.config/entropy/config.toml`.",
                                    prov.as_str()
                                ),
                                !suppressed_note.is_empty(),
                            );
                        }
                    }
                    "off" | "disable" => {
                        self.config.web_search.enabled = Some(false);
                        self.toolset.web_search = false;
                        self.toolset_user_override = true;
                        self.push_notice(
                            "Web search disabled (0 tool schema tokens).",
                            false,
                        );
                    }
                    "" | "status" | "show" => {
                        let effective_enabled = self.effective_toolset().web_search;
                        let configured_enabled =
                            self.toolset.web_search || self.config.web_search.is_enabled();
                        let prov = self.config.web_search.effective_provider();
                        let state_str = if !effective_enabled {
                            if configured_enabled && self.plan_mode {
                                format!(
                                    "suppressed by `/plan` mode (configured provider: {}; run `/plan off` to expose)",
                                    prov.as_str()
                                )
                            } else if configured_enabled && self.minimal_context {
                                format!(
                                    "suppressed by `/minimal` mode (configured provider: {}; run `/minimal off` to expose)",
                                    prov.as_str()
                                )
                            } else {
                                "off (run `/web-search on` to enable)".to_string()
                            }
                        } else if !self.sandbox.allows_network() {
                            format!(
                                "blocked by offline sandbox (`--sandbox workspace`; configured provider: {})",
                                prov.as_str()
                            )
                        } else {
                            let target = self
                                .config
                                .web_search
                                .resolved_url()
                                .map(|u| format!(" @ {u}"))
                                .unwrap_or_default();
                            format!("on ({}{target})", prov.as_str())
                        };
                        self.push_notice(
                            format!(
                                "Web search: {state_str}. Configure providers (`duckduckgo`, `searxng`, `firecrawl`, `kagi`, `brave`, `tavily`, `exa`) under `[web_search]` in `~/.config/entropy/config.toml`."
                            ),
                            false,
                        );
                    }
                    _ => {
                        self.push_notice(
                            "Usage: `/web-search [on [provider] | off | status]` (providers: duckduckgo, searxng, firecrawl, kagi, brave, tavily, exa).",
                            true,
                        );
                    }
                }
                CommandAction::None
            }
            "memory" | "mem" => {
                let (sub, arg) = match rest.split_once(char::is_whitespace) {
                    Some((s, a)) => (s.trim().to_ascii_lowercase(), a.trim()),
                    None => (rest.trim().to_ascii_lowercase(), ""),
                };
                match sub.as_str() {
                    "review" => {
                        let mut parts = arg.split_whitespace();
                        let action = parts.next().unwrap_or("").to_ascii_lowercase();
                        let id_arg = parts.next().and_then(|s| s.parse::<u64>().ok());
                        let append_flag = parts
                            .next()
                            .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "append" | "--append"));
                        match action.as_str() {
                            "approve" | "apply" | "accept" => {
                                let Some(id) = id_arg else {
                                    self.push_notice("Usage: /memory review approve <id> [append]", true);
                                    return CommandAction::None;
                                };
                                if !self.capabilities.edits {
                                    self.push_notice(
                                        "Cannot approve memory/skill suggestions while file edits are disabled (Plan mode or `--no-edits`).",
                                        true,
                                    );
                                    return CommandAction::None;
                                }
                                let target_check = self
                                    .pending_reviews
                                    .items()
                                    .iter()
                                    .find(|i| i.id == id)
                                    .map(|i| i.target.clone());
                                if let Some(target) = target_check {
                                    let rules = self.config.permissions.path_boundary_rules();
                                    let rel = match &target {
                                        entropy::SuggestionTarget::ProjectMemory => {
                                            std::path::PathBuf::from(".entropy/MEMORY.md")
                                        }
                                        entropy::SuggestionTarget::Skill { name, .. } => {
                                            std::path::PathBuf::from(format!(
                                                ".entropy/skills/{}/SKILL.md",
                                                skills::slugify(name)
                                            ))
                                        }
                                    };
                                    let abs = self.workspace_root.join(&rel);
                                    let roots = [self.workspace_root.clone()];
                                    if let Some(pat) = rules.matching_hidden_rule(&abs, &roots) {
                                        self.push_notice(
                                            format!(
                                                "Blocked: `{}` matches permissions.hidden_paths (`{pat}`).",
                                                rel.display()
                                            ),
                                            true,
                                        );
                                        return CommandAction::None;
                                    }
                                    if let Some(pat) = rules.matching_write_protected_rule(&abs, &roots) {
                                        self.push_notice(
                                            format!(
                                                "Blocked: `{}` matches permissions.write_protected_paths (`{pat}`).",
                                                rel.display()
                                            ),
                                            true,
                                        );
                                        return CommandAction::None;
                                    }
                                    let is_skill = matches!(
                                        target,
                                        entropy::SuggestionTarget::Skill { .. }
                                    );
                                    let mode = if append_flag {
                                        entropy::ApproveMode::Append
                                    } else {
                                        entropy::ApproveMode::Suggested
                                    };
                                    match self.pending_reviews.approve_with(id, &self.workspace_root, mode) {
                                        Ok(msg) => {
                                            if is_skill {
                                                self.refresh_skills();
                                            }
                                            self.push_notice(msg, false);
                                        }
                                        Err(e) => self.push_notice(format!("{e:#}"), true),
                                    }
                                } else {
                                    self.push_notice(format!("No pending review item #{id}."), true);
                                }
                            }
                            "dismiss" | "reject" | "drop" => {
                                let Some(id) = id_arg else {
                                    self.push_notice("Usage: /memory review dismiss <id>", true);
                                    return CommandAction::None;
                                };
                                if self.pending_reviews.dismiss(id) {
                                    self.push_notice(format!("Dismissed pending suggestion #{id}."), false);
                                } else {
                                    self.push_notice(format!("No pending suggestion #{id}."), true);
                                }
                            }
                            "clear" => {
                                self.pending_reviews.clear();
                                self.push_notice("Cleared pending memory/skill suggestions.", false);
                            }
                            _ => {
                                if self.pending_reviews.is_empty() {
                                    self.push_notice(
                                        "No pending memory/skill suggestions. Notes from `/learn` or `/memory add` that would replace an existing MEMORY.md line are queued here for approval.",
                                        false,
                                    );
                                } else {
                                    self.pending_reviews.refresh_replacements(&self.workspace_root);
                                    let mut lines = vec![format!(
                                        "Pending memory/skill review ({}):",
                                        self.pending_reviews.len()
                                    )];
                                    for item in self.pending_reviews.items() {
                                        let kind = match &item.target {
                                            entropy::SuggestionTarget::ProjectMemory => ".entropy/MEMORY.md".to_string(),
                                            entropy::SuggestionTarget::Skill { name, .. } => format!(".entropy/skills/{name}/SKILL.md"),
                                        };
                                        lines.push(format!(
                                            "  #{} [{}] {} ({})",
                                            item.id,
                                            kind,
                                            entropy::tools::clip(&item.content, 72),
                                            item.reason
                                        ));
                                        if let Some(r) = &item.replaces {
                                            lines.push(format!(
                                                "      ↳ replaces line {}: {}",
                                                r.line,
                                                entropy::tools::clip(&r.old, 72)
                                            ));
                                        }
                                    }
                                    lines.push("Run `/memory review approve <id>` or `/memory review dismiss <id>`.".into());
                                    if self.pending_reviews.items().iter().any(|i| i.replaces.is_some()) {
                                        lines.push("Notes marked ↳ replace that line on approval; add `append` (`/memory review approve <id> append`) to keep both.".into());
                                    }
                                    self.push_notice(lines.join("\n"), false);
                                }
                            }
                        }
                        CommandAction::None
                    }
                    "" | "show" => {
                        if let Some(mem) = load_project_memory(&self.workspace_root) {
                            let raw_len = {
                                use std::io::Read;
                                const MAX_MEM_READ_BYTES: u64 = 256 * 1024;
                                std::fs::File::open(project_memory_path(&self.workspace_root))
                                    .ok()
                                    .and_then(|f| {
                                        let mut buf = Vec::new();
                                        f.take(MAX_MEM_READ_BYTES).read_to_end(&mut buf).ok()?;
                                        Some(
                                            String::from_utf8_lossy(&buf)
                                                .trim()
                                                .chars()
                                                .count(),
                                        )
                                    })
                                    .unwrap_or_else(|| mem.chars().count())
                            };
                            let toks = context::estimate_value_tokens(&serde_json::Value::String(mem.clone()));
                            let cap_note = if raw_len > MAX_MEMORY_CHARS {
                                format!(" (capped at {MAX_MEMORY_CHARS} chars)")
                            } else {
                                format!(" / {MAX_MEMORY_CHARS} chars")
                            };
                            self.push_notice(
                                format!(
                                    "Project memory ({PROJECT_MEMORY_FILE} · {raw_len}{cap_note}, ~{toks} tok):\n{mem}"
                                ),
                                false,
                            );
                        } else {
                            self.push_notice(
                                format!(
                                    "No project memory yet ({PROJECT_MEMORY_FILE} absent — 0 prompt tokens).\n\
                                     Use `/memory add <note>` to save a compact project fact or `/memory edit` to open in $EDITOR."
                                ),
                                false,
                            );
                        }
                        CommandAction::None
                    }
                    "add" => {
                        if arg.is_empty() {
                            self.push_notice("Usage: `/memory add <note>`.", true);
                            return CommandAction::None;
                        }
                        // A note that updates an existing bullet is staged as "replace line N"
                        // instead of appended next to the contradicted line.
                        if let Ok(Some(r)) =
                            entropy::project_memory_replacement(&self.workspace_root, arg)
                        {
                            let line = r.line;
                            let old = entropy::tools::clip(&r.old, 72);
                            let queued =
                                self.queue_memory_update(arg.to_string(), "/memory add".into(), r);
                            self.push_notice(
                                format!(
                                    "This note looks like an update to line {line} of {PROJECT_MEMORY_FILE} (\"{old}\"). {queued}"
                                ),
                                false,
                            );
                            return CommandAction::None;
                        }
                        match append_project_memory(&self.workspace_root, arg) {
                            Ok((path, true)) => {
                                let toks = load_project_memory(&self.workspace_root)
                                    .map(|m| context::estimate_value_tokens(&serde_json::Value::String(m)))
                                    .unwrap_or(0);
                                self.push_notice(
                                    format!(
                                        "Saved note to {} (~{toks} tok injected into system prompt).",
                                        path.display()
                                    ),
                                    false,
                                );
                            }
                            Ok((_, false)) => {
                                self.push_notice(
                                    format!("Note already exists in {PROJECT_MEMORY_FILE}."),
                                    false,
                                );
                            }
                            Err(e) => {
                                self.push_notice(format!("Couldn't update memory: {e:#}"), true);
                            }
                        }
                        CommandAction::None
                    }
                    "edit" => CommandAction::EditMemory,
                    "clear" | "reset" => {
                        match clear_project_memory(&self.workspace_root) {
                            Ok(true) => self.push_notice(
                                format!("Cleared {PROJECT_MEMORY_FILE} (0 prompt tokens)."),
                                false,
                            ),
                            Ok(false) => self.push_notice(
                                format!("{PROJECT_MEMORY_FILE} is already empty."),
                                false,
                            ),
                            Err(e) => self.push_notice(format!("Couldn't clear memory: {e:#}"), true),
                        }
                        CommandAction::None
                    }
                    _ => {
                        self.push_notice(
                            "Usage: `/memory [show | add <note> | edit | clear]`.",
                            true,
                        );
                        CommandAction::None
                    }
                }
            }
            "continue" => {
                if self.busy {
                    self.push_notice("A turn is already running.", false);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Nothing to continue yet.", false);
                    return CommandAction::None;
                }
                CommandAction::ContinueTurn
            }
            "clear" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before clearing context.", true);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Context is already empty.", false);
                    return CommandAction::None;
                }
                self.chat.clear_context();
                if self.chat.external_session.take().is_some() {
                    let cid = self.chat.id.clone();
                    self.invalidate_external_harness_for_chat(&cid);
                }
                self.transcript_selection = None;
                self.queued_compact = None;
                self.sessions.clear_file_tracker_for_chat(&self.chat.id);
                self.usage_used = 0;
                self.usage_cached = 0;
                self.usage_cache_write = 0;
                let _ = self.store.save(&mut self.chat);
                self.set_toast("Model context cleared (scrollback preserved).");
                CommandAction::None
            }
            "fork" | "branch" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before forking.", true);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() {
                    self.push_notice("Nothing to fork yet.", false);
                    return CommandAction::None;
                }
                let count = self.chat.messages.len();
                let mut forked = self.chat.fork(count);
                match self.store.save(&mut forked) {
                    Ok(()) => {
                        let old_id = self.chat.id.clone();
                        self.clear_chat_runtime_state(&old_id);
                        self.thread_connect_seq.remove(&old_id);
                        self.thread_models_seq.remove(&old_id);
                        self.chat = forked;
                        self.sync_active_thread_registration();
                        self.reset_transient_session_state(true, true);
                        self.emitted_message_count = 0;
                        self.push_notice(
                            format!("Forked into new branch \"{}\" ({count} messages).", self.chat.title),
                            false,
                        );
                    }
                    Err(e) => self.push_notice(format!("Fork failed: {e:#}"), true),
                }
                CommandAction::None
            }
            "compact" => {
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` first.", true);
                    return CommandAction::None;
                }
                let trimmed = rest.trim();
                if trimmed.eq_ignore_ascii_case("cancel") {
                    if self.queued_compact.take().is_some() {
                        self.push_notice("Cancelled queued `/compact`.", false);
                    } else {
                        self.push_notice("No queued `/compact` to cancel.", false);
                    }
                    return CommandAction::None;
                }
                // `/compact before <N> [focus]`: summarize only turns before turn #N (as numbered
                // in the `Esc Esc` rewind picker), keeping turn #N onward verbatim.
                let mut words = trimmed.splitn(3, char::is_whitespace);
                if words
                    .next()
                    .is_some_and(|w| w.eq_ignore_ascii_case("before"))
                    && let Some(turn_number) = words.next().and_then(|n| n.parse::<usize>().ok())
                {
                    let focus = words
                        .next()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let turns = self.collect_rewind_turns();
                    let Some(turn) = turns.iter().find(|t| t.turn_number == turn_number) else {
                        self.push_notice(
                            format!(
                                "Usage: `/compact before <N> [focus]` with N in 1..={} (turn numbers as shown in `/rewind`).",
                                turns.len().max(1)
                            ),
                            true,
                        );
                        return CommandAction::None;
                    };
                    return self
                        .prepare_compact_before_turn(turn.message_index, focus)
                        .unwrap_or(CommandAction::None);
                }
                let focus = (!trimmed.is_empty()).then(|| trimmed.to_string());
                if self.busy {
                    if self.busy_label.as_deref() == Some("compacting…") {
                        self.push_notice("Compaction is already running.", false);
                        return CommandAction::None;
                    }
                    self.queued_compact = Some(focus.clone());
                    if focus.is_some() {
                        self.push_notice(
                            "Queued `/compact` (with custom focus) — will run right after the current turn finishes (`/compact cancel` to clear).",
                            false,
                        );
                    } else {
                        self.push_notice(
                            "Queued `/compact` — will run right after the current turn finishes (`/compact cancel` to clear).",
                            false,
                        );
                    }
                    return CommandAction::None;
                }
                if focus.is_some() {
                    self.push_notice("Compacting earlier turns with custom focus…", false);
                } else {
                    self.push_notice("Compacting earlier turns…", false);
                }
                CommandAction::Compact {
                    focus,
                    before_index: None,
                }
            }
            "export" => {
                if self.chat.messages.is_empty() && self.chat.compaction.is_none() {
                    self.push_notice(
                        "Nothing to export yet — start a conversation first.",
                        true,
                    );
                    return CommandAction::None;
                }
                let trimmed = rest.trim();
                let (format, explicit_path): (entropy::ExportFormat, Option<&str>) =
                    if trimmed.is_empty() {
                        (entropy::ExportFormat::Markdown, None)
                    } else {
                        let (first, tail) = match trimmed.split_once(char::is_whitespace) {
                            Some((a, b)) => (a.trim(), Some(b.trim()).filter(|s| !s.is_empty())),
                            None => (trimmed, None),
                        };
                        if let Some(fmt) = entropy::ExportFormat::parse(first) {
                            (fmt, tail)
                        } else if tail.is_none() {
                            // Infer format from file extension when user passes `/export out.json`.
                            let inferred = if first.to_ascii_lowercase().ends_with(".json") {
                                entropy::ExportFormat::Json
                            } else {
                                entropy::ExportFormat::Markdown
                            };
                            (inferred, Some(first))
                        } else {
                            self.push_notice(
                                "Usage: `/export [md|json] [path]` (e.g. `/export md`, `/export json session.json`).",
                                true,
                            );
                            return CommandAction::None;
                        }
                    };

                let dest = match explicit_path {
                    Some(raw_path) => {
                        let expanded = raw_path
                            .strip_prefix("~/")
                            .or_else(|| raw_path.strip_prefix("~\\"))
                            .and_then(|sub| {
                                directories::BaseDirs::new().map(|b| b.home_dir().join(sub))
                            })
                            .unwrap_or_else(|| std::path::PathBuf::from(raw_path));
                        if expanded.is_absolute() {
                            expanded
                        } else {
                            self.workspace_root.join(expanded)
                        }
                    }
                    None => self
                        .workspace_root
                        .join(self.chat.default_export_filename(format)),
                };

                let extra_env = entropy::collect_config_secret_env_vars(&self.config);
                let config_direct = entropy::collect_config_direct_secrets(&self.config);
                let endpoint_direct =
                    entropy::collect_endpoint_direct_secrets(&self.connection.endpoint());
                let mut direct_refs: Vec<(&str, &str)> = config_direct
                    .iter()
                    .map(|s| ("CONFIG_SECRET", s.as_str()))
                    .collect();
                for s in &endpoint_direct {
                    direct_refs.push(("ENDPOINT_SECRET", s.as_str()));
                }
                let masker = entropy::SecretMasker::from_provider_env(&extra_env, &direct_refs);

                match self.chat.export_to_file(&dest, format, Some(&masker)) {
                    Ok(bytes) => {
                        let display_dest = dest
                            .strip_prefix(&self.workspace_root)
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|_| dest.display().to_string());
                        self.push_notice(
                            format!(
                                "Exported {} ({} message(s), {:.1} KiB) → `{display_dest}`",
                                format.label(),
                                self.chat.messages.len(),
                                (bytes as f64) / 1024.0
                            ),
                            false,
                        );
                    }
                    Err(e) => {
                        self.push_notice(format!("Export failed: {e:#}"), true);
                    }
                }
                CommandAction::None
            }
            "handoff" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before handing off.", true);
                    return CommandAction::None;
                }
                if self.connection.is_external_harness() {
                    self.push_notice(
                        format!(
                            "`/handoff` uses Entropy's native LLM client and is unavailable with external CLI harness `{}`.",
                            self.connection.source_label
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                if !self.connection.is_ready() {
                    self.push_notice("No model selected. Run `/model` first.", true);
                    return CommandAction::None;
                }
                if self.chat.messages.is_empty() && self.chat.compaction.is_none() {
                    self.push_notice("Nothing to hand off yet — start a conversation first.", true);
                    return CommandAction::None;
                }
                let goal = rest.trim().to_string();
                self.push_notice("Distilling handoff brief into a clean session…", false);
                CommandAction::Handoff { goal }
            }
            "git" => {
                self.push_notice("Checking Git status…", false);
                CommandAction::GitStatus
            }
            "commit" | "git-commit" => {
                if self.busy {
                    self.push_notice("Wait for the current turn to finish before committing.", true);
                    return CommandAction::None;
                }
                if let Some(focus) = parse_commit_split_args(rest) {
                    return self.handle_commit_split_command(focus);
                }
                let (stage_all, msg_raw) = if let Some(after) = rest
                    .strip_prefix("--all")
                    .or_else(|| rest.strip_prefix("-a"))
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    (Some(true), after.trim())
                } else if let Some(after) = rest
                    .strip_prefix("--staged")
                    .or_else(|| rest.strip_prefix("-s"))
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    (Some(false), after.trim())
                } else {
                    (None, rest.trim())
                };
                let message = (!msg_raw.is_empty()).then(|| msg_raw.to_string());
                if message.is_some() {
                    self.push_notice("Committing changes…", false);
                } else {
                    self.push_notice(
                        "Drafting commit message (will preview in composer before committing)…",
                        false,
                    );
                }
                CommandAction::GitCommit { message, stage_all }
            }
            "push" | "git-push" => {
                self.push_notice("Pushing current branch…", false);
                CommandAction::GitPush
            }
            "pr" | "git-pr" => {
                let (draft, title_raw) = if let Some(after) = rest
                    .strip_prefix("--draft")
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    (true, after.trim())
                } else if let Some(after) = rest
                    .strip_prefix("-d")
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    (true, after.trim())
                } else {
                    (false, rest.trim())
                };
                let title = (!title_raw.is_empty()).then(|| title_raw.to_string());
                self.push_notice(
                    if draft {
                        "Preparing draft pull request…"
                    } else {
                        "Preparing pull request…"
                    },
                    false,
                );
                CommandAction::GitPr { title, draft }
            }
            "connect" => {
                let mut parts = rest.split_whitespace();
                let target = parts.next();
                let api_key = parts.next();
                let spec = ConnectionSpec::from_connect_target(&self.config, target, api_key)
                    .with_stream_idle_timeout_override(self.cli_overrides.stream_idle_timeout_secs)
                    .with_workspace_root(self.workspace_root.clone());
                self.connection.connecting = true;
                self.pin_after_connect = false;
                self.persist_after_connect = true;
                self.persist_api_key_after_connect = false;
                if let Some(t) = target {
                    self.push_notice(format!("Connecting to {t}…"), false);
                } else {
                    self.push_notice("Scanning local model servers…", false);
                }
                CommandAction::Connect(spec)
            }
            "model" | "models" => {
                if !rest.is_empty() {
                    let info = self
                        .connection
                        .available_models
                        .iter()
                        .find(|m| m.id == rest)
                        .cloned()
                        .unwrap_or_else(|| ModelInfo::new(rest, None));
                    self.select_model(info);
                    CommandAction::None
                } else {
                    self.open_models_overlay()
                }
            }
            "sandbox" => {
                if rest.is_empty() {
                    self.push_notice(
                        format!(
                            "OS shell sandbox: {} (use `/sandbox workspace|workspace-net|off`).",
                            self.sandbox.config_value()
                        ),
                        false,
                    );
                } else if let Some(mode) = SandboxMode::parse(rest) {
                    if mode.is_enabled()
                        && let Err(err) = SandboxedShellRunner::check_available_for_mode(mode)
                    {
                        self.push_notice(err, true);
                    } else {
                        let changed = self.sandbox != mode;
                        self.sandbox = mode;
                        let desc = match mode {
                            SandboxMode::Off => "off (host shell)",
                            SandboxMode::Workspace => "workspace (writes confined to workspace+temp, credentials hidden, network blocked)",
                            SandboxMode::WorkspaceNet => "workspace-net (writes confined to workspace+temp, credentials hidden, network allowed)",
                        };
                        self.push_notice(format!("OS shell sandbox set to `{desc}`."), false);
                        if changed && !self.config.mcp.is_empty() {
                            return CommandAction::McpReconnect;
                        }
                    }
                } else {
                    self.push_notice(
                        format!("Unknown sandbox mode `{rest}`. Use `workspace`, `workspace-net`, or `off`."),
                        true,
                    );
                }
                CommandAction::None
            }
            "approvals" | "approve" => {
                match rest.to_ascii_lowercase().as_str() {
                    "" | "show" => {
                        let prefixes = self
                            .sessions
                            .session_allowed_prefixes_for_chat(&self.chat.id);
                        let tools = self.sessions.session_allowed_tools_for_chat(&self.chat.id);
                        let mut parts = Vec::new();
                        if self.sessions.is_auto_allow_session_for_chat(&self.chat.id) {
                            parts.push("auto-allow-session=on".to_string());
                        }
                        if !prefixes.is_empty() {
                            parts.push(format!("prefixes=[{}]", prefixes.join(", ")));
                        }
                        if !tools.is_empty() {
                            parts.push(format!("tools=[{}]", tools.join(", ")));
                        }
                        let sess_note = if parts.is_empty() {
                            "none".to_string()
                        } else {
                            parts.join(", ")
                        };
                        self.push_notice(
                            format!(
                                "Approvals: {} · safe-read auto={} · danger-deny={} · config allow={} deny={} · session: {sess_note}\nUse `/approvals commands|everything|never|reset`.",
                                approval_label(self.effective_approvals()),
                                if self.config.permissions.default_allow_safe { "on" } else { "off" },
                                if self.config.permissions.default_deny_dangerous { "on" } else { "off" },
                                self.config.permissions.allow_commands.len(),
                                self.config.permissions.deny_commands.len(),
                            ),
                            false,
                        );
                    }
                    "commands" | "cmd" => {
                        self.approvals = ApprovalPolicy::Commands;
                        self.sessions.set_auto_allow_session(false);
                        self.push_notice(
                            "Approval policy set to `commands` (safe read/test commands auto-allowed; other shell commands ask).",
                            false,
                        );
                    }
                    "everything" | "all" => {
                        self.approvals = ApprovalPolicy::Everything;
                        self.sessions.set_auto_allow_session(false);
                        self.push_notice(
                            "Approval policy set to `everything` (ask before edits and commands).",
                            false,
                        );
                    }
                    "never" | "auto" | "yolo" => {
                        self.approvals = ApprovalPolicy::Never;
                        self.push_notice(
                            "Approval policy set to `never` (auto-run tools; destructive safety rules remain active).",
                            false,
                        );
                    }
                    "reset" | "clear" => {
                        self.sessions
                            .clear_session_approvals_for_chat(&self.chat.id);
                        if self.background_threads.is_empty() {
                            self.sessions.clear_session_approvals();
                        }
                        self.push_notice(
                            "Cleared session-allowed command prefixes and tool overrides.",
                            false,
                        );
                    }
                    other => {
                        self.push_notice(
                            format!("Unknown approval policy `{other}`. Use `commands`, `everything`, `never`, `show`, or `reset`."),
                            true,
                        );
                    }
                }
                CommandAction::None
            }
            "think" | "effort" => {
                if rest.is_empty() {
                    let first_note = self
                        .connection
                        .first_step_effort
                        .map(|e| format!(" · first-step: `{}`", e.config_value()))
                        .unwrap_or_default();
                    let template_levels = entropy::cached_local_thinking_levels(&self.connection.base_url);
                    let options = match template_levels.as_deref() {
                        Some(levels) if !levels.is_empty() => {
                            let names: Vec<&str> = levels
                                .iter()
                                .map(|e| e.config_value())
                                .collect();
                            format!("auto|off|{} (from llama.cpp template)", names.join("|"))
                        }
                        _ => "auto|off|low|medium|high|xhigh".to_string(),
                    };
                    self.push_notice(
                        format!(
                            "Reasoning budget: `{}`{first_note} · Responses summary: `{}`. Use `/think {options}`, `/think first <effort|clear>`, or `/think summary auto|concise|detailed|none`.",
                            self.connection.reasoning_effort.config_value(),
                            self.connection.reasoning_summary.config_value()
                        ),
                        false,
                    );
                } else if let Some(first_arg) = rest
                    .strip_prefix("first")
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                    .map(str::trim)
                {
                    if first_arg.is_empty() {
                        let cur = self
                            .connection
                            .first_step_effort
                            .map(|e| e.config_value())
                            .unwrap_or("unset");
                        self.push_notice(
                            format!(
                                "First-step reasoning budget: `{cur}`. Use `/think first auto|off|low|medium|high|clear`."
                            ),
                            false,
                        );
                    } else if matches!(
                        first_arg.to_ascii_lowercase().as_str(),
                        "clear" | "unset" | "reset"
                    ) {
                        self.connection.first_step_effort = None;
                        self.persist_reasoning_settings();
                        self.push_notice(
                            "Cleared first-step reasoning override (all steps use the main reasoning budget).",
                            false,
                        );
                    } else if let Some(effort) = ReasoningEffort::parse(first_arg) {
                        self.connection.first_step_effort = Some(effort);
                        self.persist_reasoning_settings();
                        self.push_notice(
                            format!(
                                "First-step reasoning budget set to `{}` (follow-up tool steps use `{}`).",
                                effort.config_value(),
                                self.connection.reasoning_effort.config_value()
                            ),
                            false,
                        );
                    } else {
                        self.push_notice(
                            "Usage: `/think first auto|off|low|medium|high|xhigh|clear`.",
                            true,
                        );
                    }
                } else if let Some(sum_arg) = rest
                    .strip_prefix("summary")
                    .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                    .map(str::trim)
                {
                    if sum_arg.is_empty() {
                        self.push_notice(
                            format!(
                                "Responses reasoning summary: `{}`. Use `/think summary auto|concise|detailed|none`.",
                                self.connection.reasoning_summary.config_value()
                            ),
                            false,
                        );
                    } else if let Some(summary) = ReasoningSummary::parse(sum_arg) {
                        self.connection.reasoning_summary = summary;
                        self.persist_reasoning_settings();
                        self.push_notice(
                            format!("Responses reasoning summary set to `{}`.", summary.config_value()),
                            false,
                        );
                    } else {
                        self.push_notice(
                            "Usage: `/think summary auto|concise|detailed|none`.",
                            true,
                        );
                    }
                } else if let Some(effort) = ReasoningEffort::parse(rest) {
                    self.connection.reasoning_effort = effort;
                    self.persist_reasoning_settings();
                    self.push_notice(
                        format!("Reasoning budget set to `{}`.", effort.config_value()),
                        false,
                    );
                } else {
                    self.push_notice(
                        "Usage: `/think auto|off|low|medium|high|xhigh`, `/think first <effort|clear>`, or `/think summary auto|concise|detailed|none`.",
                        true,
                    );
                }
                CommandAction::None
            }
            "thinking" | "reasoning" => {
                self.show_thinking = !self.show_thinking;
                self.exit_transcript_copy_mode();
                self.push_notice(
                    if self.show_thinking {
                        "Reasoning blocks: visible."
                    } else {
                        "Reasoning blocks: collapsed."
                    },
                    false,
                );
                CommandAction::None
            }
            "tools" => {
                let arg = rest.trim();
                if arg.is_empty() {
                    self.open_tools_overlay();
                    if let Some(ext) = self.connection.external_harness.as_deref()
                        && !self.external_harness.has_live_tools(ext)
                    {
                        return CommandAction::RefreshExternalTools;
                    }
                    return CommandAction::None;
                }
                if let Some(vis) = super::ToolVisibility::parse(arg) {
                    self.tool_visibility = vis;
                    self.transcript_selection = None;
                    self.set_toast(format!("Tool visibility: {}", vis.label()));
                    return CommandAction::None;
                }
                if let Some(verbosity) = match arg.to_ascii_lowercase().as_str() {
                    "grouped" | "group" => Some(super::TranscriptVerbosity::Grouped),
                    "normal" | "cards" => Some(super::TranscriptVerbosity::Normal),
                    "verbose" => Some(super::TranscriptVerbosity::Verbose),
                    _ => None,
                } {
                    self.set_transcript_verbosity(verbosity);
                    self.set_toast(match verbosity {
                        super::TranscriptVerbosity::Grouped => {
                            "Tool activity: grouped (click a row or Ctrl+E to expand)"
                        }
                        super::TranscriptVerbosity::Normal => "Tool activity: one card per call",
                        super::TranscriptVerbosity::Verbose => {
                            "Tool activity: fully expanded cards"
                        }
                    });
                    return CommandAction::None;
                }
                if arg.eq_ignore_ascii_case("compact") || arg.eq_ignore_ascii_case("expand") {
                    self.expand_tools = arg.eq_ignore_ascii_case("expand");
                    self.transcript_selection = None;
                    self.set_toast(if self.expand_tools {
                        "Tool output cards: expanded"
                    } else {
                        "Tool output cards: compact"
                    });
                    return CommandAction::None;
                }
                if let Some(call_id) = arg
                    .strip_prefix("expand ")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let expanded = self.toggle_tool_call_expanded(call_id);
                    self.set_toast(if expanded {
                        format!("Expanded tool `{call_id}`.")
                    } else {
                        format!("Collapsed tool `{call_id}`.")
                    });
                    return CommandAction::None;
                }
                let preset_arg = arg.strip_prefix("preset ").map(str::trim).unwrap_or(arg);
                if let Some(preset) = entropy::ToolPreset::parse(preset_arg) {
                    if self.connection.is_external_harness() {
                        self.push_notice(
                            format!(
                                "Tool presets do not apply to external CLI harness `{}` (run `/tools` to inspect harness tools in read-only mode).",
                                self.connection.source_label
                            ),
                            false,
                        );
                        return CommandAction::None;
                    }
                    let reconnect = self.apply_toolset_with_confirm(
                        entropy::ToolSet::from_preset(preset),
                        super::ToolSaveTarget::SessionOnly,
                    );
                    return if reconnect {
                        CommandAction::McpReconnect
                    } else {
                        CommandAction::None
                    };
                }
                self.push_notice(
                    "Usage: `/tools` (open tools & presets overlay), `/tools <default|lean|minimal|read-only|chat-only|all-tools>`, or `/tools <grouped|normal|verbose|all|errors|none|zen|compact|expand [id]>`.",
                    true,
                );
                CommandAction::None
            }
            "fold" => {
                let arg = rest.trim().to_ascii_lowercase();
                match arg.as_str() {
                    "" => {
                        let (folded, count) = self.toggle_all_turns_folded(None);
                        if folded && count == 0 {
                            self.set_info_toast("No completed multi-step turns to fold yet.");
                        } else if folded {
                            self.set_toast(format!(
                                "Folded {count} completed multi-step turn{} (click banner or `/fold` to expand).",
                                if count == 1 { "" } else { "s" }
                            ));
                        } else {
                            self.set_toast("Expanded all folded turns.");
                        }
                    }
                    "all" | "on" => {
                        let (_, count) = self.toggle_all_turns_folded(Some(true));
                        if count == 0 {
                            self.set_info_toast("No completed multi-step turns to fold yet.");
                        } else {
                            self.set_toast(format!(
                                "Folded {count} completed multi-step turn{}.",
                                if count == 1 { "" } else { "s" }
                            ));
                        }
                    }
                    "none" | "off" | "expand" => {
                        self.toggle_all_turns_folded(Some(false));
                        self.set_toast("Expanded all folded turns.");
                    }
                    num => {
                        let spans = self.foldable_turn_spans();
                        if let Ok(n) = num.parse::<usize>()
                            && n >= 1
                            && let Some(&(turn_idx, _, _, _)) = spans.get(n - 1)
                        {
                            let folded = self.toggle_turn_fold(turn_idx);
                            self.set_toast(if folded {
                                format!("Folded turn #{n}.")
                            } else {
                                format!("Expanded turn #{n}.")
                            });
                        } else {
                            self.push_notice(
                                format!(
                                    "Usage: `/fold [all | none | 1..={}]`.",
                                    spans.len().max(1)
                                ),
                                true,
                            );
                        }
                    }
                }
                CommandAction::None
            }
            "stash" => {
                let arg = rest.trim();
                let lower = arg.to_ascii_lowercase();
                if matches!(lower.as_str(), "pop" | "apply" | "restore") {
                    self.stash_or_pop_composer(true);
                } else if !arg.is_empty() {
                    self.stash_text(arg);
                } else {
                    self.stash_or_pop_composer(false);
                }
                CommandAction::None
            }
            "sidebar" => {
                match rest.trim().to_ascii_lowercase().as_str() {
                    "show" | "on" => self.sidebar_hidden = false,
                    "hide" | "off" => self.sidebar_hidden = true,
                    "files" => {
                        self.files_sidebar_enabled = !self.files_sidebar_enabled;
                        if self.files_sidebar_enabled {
                            self.sidebar_hidden = false;
                        }
                        self.transcript_selection = None;
                        self.set_toast(if self.files_sidebar_enabled {
                            "Changed-Files sidebar ON (/sidebar files to toggle)."
                        } else {
                            "Changed-Files sidebar OFF."
                        });
                        return if self.files_sidebar_enabled {
                            CommandAction::RefreshGit
                        } else {
                            CommandAction::None
                        };
                    }
                    "" | "toggle" => self.sidebar_hidden = !self.sidebar_hidden,
                    _ => {
                        self.push_notice(
                            "Usage: `/sidebar [show | hide | toggle | files]` (or press `F7`).",
                            true,
                        );
                        return CommandAction::None;
                    }
                }
                self.transcript_selection = None;
                self.set_toast(if self.sidebar_hidden {
                    "Docked right-hand sidebars hidden (F7 to restore)."
                } else {
                    "Docked right-hand sidebars visible."
                });
                CommandAction::None
            }
            "vim" => {
                if rest.trim().eq_ignore_ascii_case("copy") {
                    self.enter_transcript_copy_mode();
                    return CommandAction::None;
                }
                let next = match rest.trim().to_ascii_lowercase().as_str() {
                    "" | "toggle" => !self.vim_composer_enabled,
                    "on" | "true" | "1" | "enable" => true,
                    "off" | "false" | "0" | "disable" => false,
                    _ => {
                        self.push_notice(
                            "Usage: `/vim [on | off | copy]` — modal Vim editing in the prompt composer (`copy` opens Vim transcript copy mode).",
                            true,
                        );
                        return CommandAction::None;
                    }
                };
                self.vim_composer_enabled = next;
                self.composer_vim_normal = false;
                self.composer_vim_pending_d = false;
                self.push_notice(
                    if next {
                        "Vim composer mode ON (`Esc` enters Normal mode: hjkl/wb/0$/x/dd/u/Ctrl+R/i/a)."
                    } else {
                        "Vim composer mode OFF."
                    },
                    false,
                );
                CommandAction::None
            }
            "attach" => {
                self.attach_image(rest);
                CommandAction::None
            }
            "detach" => {
                let n = self.pending_images.len();
                self.pending_images.clear();
                self.push_notice(
                    if n == 0 {
                        "No pending image attachments.".into()
                    } else {
                        format!("Cleared {n} pending image attachment(s).")
                    },
                    false,
                );
                CommandAction::None
            }
            "mcp" => {
                if rest.is_empty() {
                    self.open_mcp_overlay();
                    CommandAction::None
                } else {
                    let (sub, arg) = match rest.split_once(char::is_whitespace) {
                        Some((s, a)) => (s.trim().to_ascii_lowercase(), a.trim()),
                        None => (rest.trim().to_ascii_lowercase(), ""),
                    };
                    match sub.as_str() {
                        "auth" | "login" => {
                            if arg.is_empty() {
                                let http_servers: Vec<&str> = self
                                    .config
                                    .mcp
                                    .iter()
                                    .filter(|(_, s)| s.is_http())
                                    .map(|(k, _)| k.as_str())
                                    .collect();
                                let hint = if http_servers.is_empty() {
                                    "No Streamable HTTP MCP servers configured.".to_string()
                                } else {
                                    format!("HTTP MCP servers: {}", http_servers.join(", "))
                                };
                                self.push_notice(format!("Usage: `/mcp auth <server>`. {hint}"), true);
                                CommandAction::None
                            } else if !self.config.mcp.contains_key(arg) {
                                self.push_notice(
                                    format!("Unknown MCP server `{arg}`. Run `/mcp` to inspect configured servers."),
                                    true,
                                );
                                CommandAction::None
                            } else {
                                self.push_notice(
                                    format!("Starting OAuth 2.0 PKCE login for MCP server `{arg}`…"),
                                    false,
                                );
                                CommandAction::McpAuth {
                                    server: arg.to_string(),
                                }
                            }
                        }
                        "reconnect" | "reload" => {
                            self.push_notice("Reconnecting configured MCP servers…", false);
                            CommandAction::McpReconnect
                        }
                        _ => {
                            self.push_notice(
                                "Usage: `/mcp [auth <server> | reconnect]`.",
                                true,
                            );
                            CommandAction::None
                        }
                    }
                }
            }
            "config" => {
                let path = EntropyConfig::global_path();
                if rest.eq_ignore_ascii_case("show") {
                    let loc = path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "(unknown)".into());
                    let prof = self
                        .connection
                        .profile
                        .as_deref()
                        .unwrap_or(if self.connection.auto_detected { "(auto-detect)" } else { "(none)" });
                    let url_display = if self.connection.base_url.is_empty() {
                        "(none)"
                    } else {
                        self.connection.base_url.as_str()
                    };
                    self.push_notice(
                        format!(
                            "Config: {loc} · profile={prof} · url={url_display} · model={} · approvals={} · profiles={} · mcp={} · custom_tools={} · hooks={}",
                            if self.connection.model.is_empty() { "(none)" } else { &self.connection.model },
                            approval_label(self.approvals),
                            self.config.profiles.len(),
                            self.config.mcp.len(),
                            self.config.tools.len(),
                            self.config.hooks.len(),
                        ),
                        false,
                    );
                } else if matches!(rest.to_ascii_lowercase().as_str(), "edit" | "open") {
                    return CommandAction::EditConfig;
                } else if matches!(rest.to_ascii_lowercase().as_str(), "project" | "save-project") {
                    self.save_project_config();
                } else if rest.is_empty() || rest.eq_ignore_ascii_case("settings") {
                    self.open_settings_overlay();
                } else if !rest.eq_ignore_ascii_case("save") {
                    self.push_notice(
                        "Usage: `/config [show | save | edit | project]` (bare `/config` opens `/settings`).",
                        true,
                    );
                } else if let Some(path) = path {
                    self.save_global_config_to(&path);
                } else {
                    self.push_notice("Couldn't determine home directory for config.toml.", true);
                }
                CommandAction::None
            }
            "settings" | "preferences" | "prefs" => {
                self.open_settings_overlay();
                if let Some(Overlay::Settings(st)) = self.overlay.as_mut() {
                    st.filter = rest.trim().to_string();
                }
                CommandAction::None
            }
            "trust" => {
                let sub = rest.trim().to_ascii_lowercase();
                match sub.as_str() {
                    "revoke" | "reset" | "untrust" => {
                        self.revoke_workspace_trust();
                    }
                    "" | "allow" | "yes" => {
                        if self.pending_trust.is_some() {
                            self.overlay = Some(Overlay::TrustWorkspace);
                        } else {
                            match &self.workspace_trust {
                                WorkspaceTrustStatus::NoProjectConfig
                                | WorkspaceTrustStatus::SafeOnly => {
                                    let proj_path = EntropyConfig::project_path(&self.workspace_root);
                                    let persisted = WorkspaceTrustStore::default_path()
                                        .map(|p| {
                                            WorkspaceTrustStore::trust_and_save(
                                                &p,
                                                &self.workspace_root,
                                                entropy::WORKSPACE_GENERAL_TRUST_DIGEST,
                                            )
                                        });
                                    self.workspace_trust = WorkspaceTrustStatus::Trusted {
                                        config_path: proj_path,
                                        config_sha256: entropy::WORKSPACE_GENERAL_TRUST_DIGEST
                                            .to_string(),
                                    };
                                    self.rebuild_lsp_manager();
                                    self.refresh_skills();
                                    let note = match persisted {
                                        Some(Ok(())) => "saved to trusted-workspaces.json",
                                        Some(Err(_)) | None => "session only",
                                    };
                                    self.push_notice(
                                        format!(
                                            "Trusted workspace ({note}): enabled auto post-edit checks, `.entropy/SYSTEM.md`, project skill overrides, and build/test verify prefixes. Run `/trust revoke` to undo."
                                        ),
                                        false,
                                    );
                                }
                                WorkspaceTrustStatus::Trusted { config_sha256, .. } => {
                                    let short = &config_sha256[..config_sha256.len().min(12)];
                                    self.push_notice(
                                        format!(
                                            "Workspace trust: already trusted ({short}…). Run `/trust revoke` to remove from allowlist."
                                        ),
                                        false,
                                    );
                                }
                                WorkspaceTrustStatus::Untrusted { sensitive_items, .. } => {
                                    self.push_notice(
                                        format!(
                                            "Workspace trust: untrusted ({} sensitive setting(s) withheld).",
                                            sensitive_items.len()
                                        ),
                                        false,
                                    );
                                }
                            }
                        }
                    }
                    "status" | "show" => {
                        let summary = match &self.workspace_trust {
                            WorkspaceTrustStatus::NoProjectConfig => {
                                "Workspace trust: not trusted (no `.entropy/config.toml`). Run `/trust` to enable auto post-edit checks & build/test prefixes."
                                    .to_string()
                            }
                            WorkspaceTrustStatus::SafeOnly => {
                                "Workspace trust: safe-only `.entropy/config.toml` (not explicitly trusted). Run `/trust` to trust this workspace."
                                    .to_string()
                            }
                            WorkspaceTrustStatus::Trusted { config_sha256, .. } => {
                                let short = &config_sha256[..config_sha256.len().min(12)];
                                format!(
                                    "Workspace trust: trusted ({short}…). Run `/trust revoke` to remove from allowlist."
                                )
                            }
                            WorkspaceTrustStatus::Untrusted { sensitive_items, .. } => {
                                format!(
                                    "Workspace trust: untrusted ({} sensitive setting(s) withheld). Run `/trust` to review.",
                                    sensitive_items.len()
                                )
                            }
                        };
                        self.push_notice(summary, false);
                    }
                    _ => {
                        self.push_notice("Usage: `/trust [allow | status | revoke]`.", true);
                    }
                }
                CommandAction::None
            }
            "skills" => {
                let (sub, sub_rest) = match rest.split_once(char::is_whitespace) {
                    Some((a, b)) => (a.trim(), b.trim()),
                    None => (rest.trim(), ""),
                };
                if sub.eq_ignore_ascii_case("auto") {
                    let arg = sub_rest.trim().to_ascii_lowercase();
                    match arg.as_str() {
                        "" | "status" => {
                            let state_lbl = if self.config.auto_load_skills_enabled() {
                                "on (discovered skills are listed in the system prompt so the agent can use them proactively)"
                            } else {
                                "off (on-demand via `/<skill>` slash command only — 0 base prompt tokens)"
                            };
                            self.push_notice(
                                format!(
                                    "Skills auto-load: {state_lbl}. Use `/skills auto on` or `/skills auto off` to toggle."
                                ),
                                false,
                            );
                        }
                        "on" | "true" | "enable" => {
                            self.config.auto_load_skills = Some(true);
                            if !cfg!(test)
                                && let Some(path) = EntropyConfig::global_path()
                            {
                                let _ = super::mutate_global_config_file(&path, |global| {
                                    global.auto_load_skills = Some(true);
                                });
                            }
                            self.set_toast("Skills auto-load enabled (agent can discover skills in context).");
                        }
                        "off" | "false" | "disable" => {
                            self.config.auto_load_skills = Some(false);
                            if !cfg!(test)
                                && let Some(path) = EntropyConfig::global_path()
                            {
                                let _ = super::mutate_global_config_file(&path, |global| {
                                    global.auto_load_skills = Some(false);
                                });
                            }
                            self.set_toast("Skills auto-load disabled (on-demand `/<skill>` only, 0 base tokens).");
                        }
                        _ => {
                            self.push_notice("Usage: `/skills auto [on | off | status]`.", true);
                        }
                    }
                    return CommandAction::None;
                }
                if sub.eq_ignore_ascii_case("import") {
                    return self.handle_import_skills(sub_rest);
                }
                if matches!(sub.to_ascii_lowercase().as_str(), "show" | "read" | "view") {
                    self.open_skill_reader(sub_rest);
                } else if !sub.is_empty() {
                    self.open_skill_reader(rest);
                } else {
                    self.open_skills_overlay();
                }
                CommandAction::None
            }
            "cd" => self.change_workspace(rest),
            "update" => {
                if self.update_in_progress {
                    self.push_notice("An update check/install is already in progress.", false);
                    return CommandAction::None;
                }
                let tokens: Vec<&str> = rest.split_whitespace().collect();
                if tokens.len() == 1
                    && (tokens[0].eq_ignore_ascii_case("check")
                        || tokens[0].eq_ignore_ascii_case("--check"))
                {
                    self.update_in_progress = true;
                    self.update_progress = Some(crate::state::UpdateProgressState::new(
                        entropy::UpdateProgress::FetchingMetadata { target: None },
                    ));
                    self.push_notice(
                        format!(
                            "Checking GitHub Releases for updates (current: v{})…",
                            entropy::CURRENT_VERSION
                        ),
                        false,
                    );
                    return CommandAction::CheckUpdate;
                }
                let mut opts = entropy::UpdateOptions::default();
                for tok in &tokens {
                    if tok.eq_ignore_ascii_case("--force") || tok.eq_ignore_ascii_case("-f") {
                        opts.force = true;
                    } else if tok.eq_ignore_ascii_case("check")
                        || tok.eq_ignore_ascii_case("--check")
                    {
                        self.push_notice(
                            "Usage: `/update [check | <version> | --force]`.",
                            true,
                        );
                        return CommandAction::None;
                    } else if tok.starts_with('-') {
                        self.push_notice(
                            format!("Unknown `/update` flag `{tok}`. Usage: `/update [check | <version> | --force]`."),
                            true,
                        );
                        return CommandAction::None;
                    } else if opts.target_version.is_none() {
                        if let Err(err) = entropy::normalize_release_tag(tok) {
                            self.push_notice(
                                format!("Invalid version `{tok}`: {err}. Usage: `/update [check | vX.Y.Z | --force]`."),
                                true,
                            );
                            return CommandAction::None;
                        }
                        opts.target_version = Some((*tok).to_string());
                    } else {
                        self.push_notice(
                            "Usage: `/update [check | <version> | --force]`.",
                            true,
                        );
                        return CommandAction::None;
                    }
                }
                self.update_in_progress = true;
                self.update_progress = Some(crate::state::UpdateProgressState::new(
                    entropy::UpdateProgress::FetchingMetadata {
                        target: opts.target_version.clone(),
                    },
                ));
                let target_desc = opts
                    .target_version
                    .as_deref()
                    .unwrap_or("latest release");
                self.push_notice(
                    format!("Updating Entropy to {target_desc} (verifying SHA-256)…"),
                    false,
                );
                CommandAction::PerformUpdate(opts)
            }
            other => {
                // Check connected MCP prompts (`/<server>:<prompt> [args]` or `/mcp:<server>:<prompt> [args]`) before skills.
                let mcp_target = other
                    .strip_prefix("mcp:")
                    .filter(|r| r.contains(':'))
                    .unwrap_or(other);
                if let Some((srv_raw, prompt_raw)) = mcp_target.split_once(':')
                    && let Some((server, name)) = self.mcp_manager.as_ref().and_then(|mcp| {
                        mcp.live_prompts()
                            .into_iter()
                            .find(|p| {
                                p.server.eq_ignore_ascii_case(srv_raw)
                                    && p.name.eq_ignore_ascii_case(prompt_raw)
                            })
                            .map(|p| (p.server, p.name))
                    })
                {
                    let allowed_mcp = if self.minimal_context {
                        std::collections::BTreeMap::new()
                    } else {
                        crate::filter_allowed_mcp_servers(
                            &self.config.mcp,
                            self.turn_capabilities(),
                            self.sandbox,
                        )
                    };
                    if !allowed_mcp.contains_key(&server) {
                        self.push_notice(
                            format!(
                                "MCP prompt `/{server}:{name}` is disabled in the current mode/sandbox."
                            ),
                            true,
                        );
                        return CommandAction::None;
                    }
                    self.push_notice(
                        format!("Fetching MCP prompt `/{server}:{name}`…"),
                        false,
                    );
                    return CommandAction::RunMcpPrompt {
                        server,
                        name,
                        raw_args: rest.trim().to_string(),
                    };
                }
                self.refresh_skills();
                let slug = skills::slugify(other);
                if let Some(skill) = self.skills.iter().find(|s| s.name == slug).cloned() {
                    if let Ok(handle) = tokio::runtime::Handle::try_current() {
                        let used_slug = skill.name.clone();
                        handle.spawn_blocking(move || {
                            skills::SkillUsageStore::record_default_use(&used_slug);
                        });
                    }
                    let prompt = skills::format_skill_prompt(&skill, rest);
                    CommandAction::SendPrompt(prompt)
                } else {
                    self.push_notice(
                        format!("Unknown command `/{other}`. Type `/help` for commands or `/skills` for skills."),
                        true,
                    );
                    CommandAction::None
                }
            }
        }
    }

    /// Stages a project-memory note that supersedes an existing `MEMORY.md` bullet in the
    /// pending review queue and returns a short user-facing sentence describing the outcome.
    pub(crate) fn queue_memory_update(
        &mut self,
        content: String,
        reason: String,
        replaces: entropy::MemoryReplacement,
    ) -> String {
        match self
            .pending_reviews
            .push_memory_update(content, reason, replaces)
        {
            Some(id) => format!(
                "Memory update queued as #{id} — `/memory review` (approve to replace, or `/memory review approve {id} append` to keep both)."
            ),
            None => "That update is already queued — `/memory review`.".to_string(),
        }
    }

    /// Whether the active mode/toolset can write files (refuses Plan mode, `--no-edits`, and
    /// read-only/chat-only tool presets; minimal bash-only mode can still write via `bash`).
    fn can_write_files(&self) -> bool {
        if self.plan_mode || !self.capabilities.edits {
            return false;
        }
        if self.connection.is_external_harness() {
            return true;
        }
        let ts = self.effective_toolset();
        ts.write || ts.edit || ts.apply_patch || (ts.bash && ts.is_bash_only())
    }

    /// `/init [focus]`: runs a normal agent turn that writes or improves `AGENTS.md`.
    fn handle_init_command(&mut self, rest: &str) -> CommandAction {
        if self.busy {
            self.push_notice(
                "Wait for the current turn to finish before running `/init`.",
                true,
            );
            return CommandAction::None;
        }
        if !self.can_write_files() {
            let why = if self.plan_mode {
                "Plan mode is read-only — run `/build` (Shift+Tab) first"
            } else {
                "file edits are disabled in the current mode/toolset — enable `write`/`edit` via `/tools` first"
            };
            self.push_notice(
                format!("`/init` needs to write `AGENTS.md`, but {why}."),
                true,
            );
            return CommandAction::None;
        }
        let existing = entropy::workflows::existing_instruction_files(&self.workspace_root);
        let focus = (!rest.trim().is_empty()).then(|| rest.trim());
        let note = match existing.as_slice() {
            [] => "Generating a starter `AGENTS.md` for this workspace…".to_string(),
            files => format!(
                "Found {} — the agent will improve it in place rather than overwrite.",
                files
                    .iter()
                    .map(|f| format!("`{f}`"))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ),
        };
        self.push_notice(note, false);
        CommandAction::SendPrompt(entropy::workflows::init_agents_md_prompt(&existing, focus))
    }

    /// `/rename [title]`: renames the current session, or drafts an AI title suggestion.
    fn handle_rename_command(&mut self, rest: &str) -> CommandAction {
        if self.busy {
            self.push_notice(
                "Wait for the current turn to finish before renaming this session.",
                true,
            );
            return CommandAction::None;
        }
        let raw = rest.trim();
        if raw.is_empty() {
            let can_suggest = !self.connection.is_external_harness()
                && self.connection.has_native_endpoint()
                && self.connection.is_ready()
                && !self.chat.messages.is_empty();
            if !can_suggest {
                self.push_notice(
                    format!(
                        "Current title: \"{}\". Usage: `/rename <title>` (run it without a title after chatting to get an AI suggestion).",
                        self.chat.title
                    ),
                    false,
                );
                return CommandAction::None;
            }
            self.push_notice("Suggesting a session title…", false);
            return CommandAction::SuggestChatTitle;
        }
        let Some(title) = entropy::workflows::sanitize_chat_title(raw) else {
            self.push_notice(
                "Usage: `/rename <title>` — the title cannot be empty.",
                true,
            );
            return CommandAction::None;
        };
        self.chat.title = title.clone();
        // Brand-new chats are persisted (with this title) on their first turn.
        if !self.chat.messages.is_empty()
            && let Err(e) = self.store.save(&mut self.chat)
        {
            self.push_notice(format!("Renamed in memory, but saving failed: {e:#}"), true);
            return CommandAction::None;
        }
        self.push_notice(format!("Renamed session to \"{title}\"."), false);
        CommandAction::None
    }

    /// `/commit split` / `/commit --split [guidance]`: validates the mode, then hands off to the
    /// dispatcher, which snapshots the working tree and launches the split turn.
    fn handle_commit_split_command(&mut self, focus: Option<String>) -> CommandAction {
        if self.plan_mode {
            self.push_notice(
                "`/commit split` creates commits, but Plan mode is read-only — run `/build` (Shift+Tab) first.",
                true,
            );
            return CommandAction::None;
        }
        if !self.connection.is_external_harness()
            && (!self.capabilities.bash || !self.effective_toolset().bash)
        {
            self.push_notice(
                "`/commit split` needs the `bash` tool to run git, but it is disabled in the current mode/toolset.",
                true,
            );
            return CommandAction::None;
        }
        if self.connection.connecting || !self.connection.is_ready() {
            self.push_notice(
                "No model ready yet. Wait for the connection or run `/model` first.",
                true,
            );
            return CommandAction::None;
        }
        CommandAction::CommitSplit { focus }
    }

    fn handle_import_skills(&mut self, args: &str) -> CommandAction {
        let opts = match entropy::parse_skill_import_args(args) {
            Ok(o) => o,
            Err(msg) => {
                self.push_notice(msg, true);
                return CommandAction::None;
            }
        };
        if opts.include_project && self.workspace_trust.is_untrusted() {
            self.push_notice(
                "Refusing to import workspace-local skills while workspace trust is pending. Run `/trust` first, or omit `--project` to import into your user-global ~/.config/entropy/skills/.",
                true,
            );
            return CommandAction::None;
        }
        if let entropy::SkillImportSource::GitRepo(ref url) = opts.source
            && let Err(err) = entropy::normalize_and_validate_git_url(url)
        {
            self.push_notice(format!("{err:#}"), true);
            return CommandAction::None;
        }
        if opts.adapt && !self.connection.is_ready() {
            self.push_notice(
                "No model selected for `--adapt`. Run `/model` or `/provider` first, or use `--apply` for a deterministic import.",
                true,
            );
            return CommandAction::None;
        }
        if matches!(opts.source, entropy::SkillImportSource::GitRepo(_)) {
            self.push_notice(
                format!(
                    "Cloning {} to scan skills{}…",
                    opts.source.label(),
                    if opts.adapt { " and adapt for Entropy" } else { "" }
                ),
                false,
            );
        } else if opts.adapt {
            self.push_notice("Scanning and adapting skills for Entropy…", false);
        }
        CommandAction::ImportSkills { options: opts }
    }

    /// Handles `/provider add [name] [url] [model] [--wire ...] [--key-env ...] [--api-key ...] [--context ...] [--header ...]`.
    ///
    /// - No args -> opens the interactive Add Custom Endpoint modal.
    /// - Single URL arg -> opens the modal prefilled with the URL and an auto-suggested name.
    /// - `<name> <url> [...]` -> validates, saves `[profiles.<name>]` to global config, and connects.
    fn handle_provider_add_command(&mut self, tail: &str) -> CommandAction {
        let trimmed = tail.trim();
        if trimmed.is_empty() {
            self.open_add_endpoint_overlay(None, false);
            return CommandAction::None;
        }
        let tokens = match split_quoted_args(trimmed) {
            Ok(t) => t,
            Err(err) => {
                self.push_notice(err, true);
                return CommandAction::None;
            }
        };
        if tokens.len() == 1 && !tokens[0].starts_with('-') {
            let single = &tokens[0];
            if single.contains("://")
                || single.starts_with(':')
                || single.contains(':')
                || single.contains('.')
            {
                self.open_add_endpoint_overlay(Some(single), false);
            } else {
                // Single non-URL token -> open form with name prefilled so user can enter Base URL.
                self.open_add_endpoint_overlay(None, false);
                if let Some(Overlay::Providers {
                    endpoint_editor: Some(ed),
                    ..
                }) = &mut self.overlay
                {
                    ed.name = single.clone();
                    ed.active_field = crate::ui::EndpointField::BaseUrl;
                }
            }
            return CommandAction::None;
        }

        let mut positionals: Vec<String> = Vec::new();
        let mut wire: Option<WireProtocol> = None;
        let mut api_key_env: Option<String> = None;
        let mut api_key: Option<String> = None;
        let mut model: Option<String> = None;
        let mut context_window: Option<u64> = None;
        let mut headers = std::collections::BTreeMap::new();

        let mut i = 0usize;
        while i < tokens.len() {
            let tok = &tokens[i];
            let (flag, inline_val) = match tok.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
                _ => (tok.as_str(), None),
            };
            let take_val = |idx: &mut usize, inline: Option<String>, flag_name: &str| -> Result<String, String> {
                if let Some(v) = inline {
                    return Ok(v);
                }
                if *idx + 1 >= tokens.len() {
                    return Err(format!("Missing value after `{flag_name}`."));
                }
                *idx += 1;
                Ok(tokens[*idx].clone())
            };
            match flag {
                "--wire" => {
                    let val = match take_val(&mut i, inline_val, "--wire") {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    let Some(parsed) = WireProtocol::parse(&val) else {
                        self.push_notice(
                            format!(
                                "Unknown `--wire` value `{val}` (expected `openai-completions`, `openai-responses`, `anthropic-messages`, or `google-genai`)."
                            ),
                            true,
                        );
                        return CommandAction::None;
                    };
                    wire = Some(parsed);
                }
                "--key-env" | "--api-key-env" => {
                    let val = match take_val(&mut i, inline_val, flag) {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    let env_trimmed = val.trim();
                    if env_trimmed.is_empty()
                        || !env_trimmed
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                        || env_trimmed.as_bytes()[0].is_ascii_digit()
                    {
                        self.push_notice(
                            format!("Invalid environment variable name `{env_trimmed}`."),
                            true,
                        );
                        return CommandAction::None;
                    }
                    api_key_env = Some(env_trimmed.to_string());
                    api_key = None;
                }
                "--key" | "--api-key" => {
                    let val = match take_val(&mut i, inline_val, flag) {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    let key_trimmed = val.trim();
                    if key_trimmed.is_empty() {
                        self.push_notice("API key value cannot be empty.", true);
                        return CommandAction::None;
                    }
                    api_key = Some(key_trimmed.to_string());
                    api_key_env = None;
                }
                "--model" | "-m" => {
                    let val = match take_val(&mut i, inline_val, flag) {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    if !val.trim().is_empty() {
                        model = Some(val.trim().to_string());
                    }
                }
                "--context" => {
                    let val = match take_val(&mut i, inline_val, "--context") {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    let Some(parsed) = super::parse_context_window_arg(&val) else {
                        self.push_notice(
                            format!("Invalid `--context` value `{val}` (examples: `32k`, `128k`, `1m`, `65536`)."),
                            true,
                        );
                        return CommandAction::None;
                    };
                    context_window = Some(parsed);
                }
                "--header" | "-H" => {
                    let val = match take_val(&mut i, inline_val, flag) {
                        Ok(v) => v,
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    };
                    match entropy::parse_header_entry(&val) {
                        Ok((k, v)) => {
                            headers.insert(k, v);
                        }
                        Err(e) => {
                            self.push_notice(e, true);
                            return CommandAction::None;
                        }
                    }
                }
                other if other.starts_with('-') => {
                    self.push_notice(
                        format!(
                            "Unknown option `{other}`. Usage: `/provider add <name> <url> [model] [--wire ...] [--key-env VAR] [--context 128k] [--header \"K: V\"]`"
                        ),
                        true,
                    );
                    return CommandAction::None;
                }
                _ => positionals.push(tok.clone()),
            }
            i += 1;
        }

        if positionals.len() < 2 {
            self.push_notice(
                "Usage: `/provider add` (interactive form) or `/provider add <name> <url> [model] [--wire ...] [--key-env VAR] [--context 128k]`.",
                true,
            );
            return CommandAction::None;
        }
        let name = match entropy::validate_profile_name(&positionals[0]) {
            Ok(n) => n,
            Err(e) => {
                self.push_notice(e, true);
                return CommandAction::None;
            }
        };
        if self.config.profiles.contains_key(&name) {
            self.push_notice(
                format!("Profile `{name}` already exists. Run `/provider edit {name}` to update it."),
                true,
            );
            return CommandAction::None;
        }
        let base_url = match entropy::validate_and_normalize_endpoint_url(&positionals[1]) {
            Ok(u) => u,
            Err(e) => {
                self.push_notice(e, true);
                return CommandAction::None;
            }
        };
        if model.is_none()
            && let Some(m) = positionals.get(2).map(|s| s.trim()).filter(|s| !s.is_empty())
        {
            model = Some(m.to_string());
        }
        let effective_wire = wire.and_then(|w| {
            entropy::ProfileConfig::wire_override_for_target(w, None, Some(&base_url))
        });
        let prof = entropy::ProfileConfig {
            base_url: Some(base_url.clone()),
            wire: effective_wire,
            api_key,
            api_key_env,
            model,
            context_window,
            headers,
            ..Default::default()
        };
        if let Err(err) = self.save_custom_endpoint_profile(None, name.clone(), prof) {
            self.push_notice(format!("Couldn't save profile `{name}`: {err}"), true);
            return CommandAction::None;
        }
        let spec = ConnectionSpec::from_provider_target(
            &self.config,
            &super::ProviderTarget::Profile(name.clone()),
        )
        .with_stream_idle_timeout_override(self.cli_overrides.stream_idle_timeout_secs)
        .with_workspace_root(self.workspace_root.clone());
        self.connection.connecting = true;
        self.pin_after_connect = false;
        self.persist_after_connect = true;
        self.persist_api_key_after_connect = false;
        self.push_notice(
            format!("Saved custom endpoint `{name}` ({base_url}) — connecting…"),
            false,
        );
        CommandAction::Connect(spec)
    }
}

fn split_quoted_args(raw: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if ch == '\\' && q == '"' {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                } else {
                    cur.push(ch);
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(ch),
            },
        }
    }
    if quote.is_some() {
        return Err("Unterminated quote in `/provider add` arguments.".into());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Parses `/commit` arguments for split mode. Only the exact argument `split` or a leading
/// `--split` flag (optionally followed by guidance) selects it, so `/commit split the parser`
/// still commits with that literal message. Returns `Some(guidance)` for split mode.
pub(super) fn parse_commit_split_args(rest: &str) -> Option<Option<String>> {
    let rest = rest.trim();
    if rest == "split" || rest == "--split" {
        return Some(None);
    }
    let after = rest.strip_prefix("--split")?;
    after
        .starts_with(char::is_whitespace)
        .then(|| Some(after.trim().to_string()).filter(|g| !g.is_empty()))
}
