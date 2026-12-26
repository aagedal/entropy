//! Unified tool-definition assembly and `/tools` per-tool model-payload inspection.
//!
//! Shares one single source of truth between `/context` token accounting and the `/tools`
//! payload inspector so every schema, wire-protocol transformation, token estimate, and
//! tool-gated system-prompt hint matches what is actually sent to the model.

use std::collections::BTreeMap;
use std::sync::Arc;

use entropy::{
    CommandRunner, CustomToolRegistry, DEFAULT_WEB_FETCH_MAX_CHARS, DEFAULT_WEB_SEARCH_MAX_CHARS,
    DefaultSubagentHandler, LocalShellRunner, LspManager, PromptConfig, SandboxedShellRunner,
    SubagentCapabilities, SubagentHandler, ToolId, ToolProvider, ToolSet, WebFetchProvider,
    WebSearchProvider, WireProtocol, Workspace, WorkspaceFolder, context, format_tool_for_wire,
    tool_prompt_lines,
};
use serde_json::Value;

use super::AppState;

/// UI state for the `/tools` per-tool payload inspector sub-view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolInspectState {
    pub scroll: usize,
    /// When `false` (default), displays the exact JSON formatted for the active [`WireProtocol`].
    /// When `true`, displays the canonical OpenAI-style tool definition prior to wire adaptation.
    pub show_canonical: bool,
}

/// Complete assembled canonical tool definitions for a given [`ToolSet`].
#[derive(Debug, Clone)]
pub struct AssembledToolDefinitions {
    pub definitions: Vec<Value>,
    pub mcp_tool_count: usize,
}

/// Exact payload snapshot sent (or previewed) to the model for a single [`ToolId`] row.
#[derive(Debug, Clone)]
pub struct ToolPayloadInspection {
    pub id: ToolId,
    pub wire: WireProtocol,
    pub enabled_in_draft: bool,
    pub will_send: bool,
    pub status_reason: Option<String>,
    pub canonical_definitions: Vec<Value>,
    pub wire_definitions: Vec<Value>,
    pub wire_tokens: u64,
    pub canonical_tokens: u64,
    pub wire_bytes: usize,
    pub canonical_bytes: usize,
    pub wire_wrapper_note: Option<&'static str>,
    pub prompt_lines: Vec<String>,
    pub swarm_delta_tokens: Option<u64>,
}

impl ToolPayloadInspection {
    /// Returns the active list of JSON definitions according to `show_canonical`.
    pub fn displayed_definitions(&self, show_canonical: bool) -> &[Value] {
        if show_canonical {
            &self.canonical_definitions
        } else {
            &self.wire_definitions
        }
    }

    /// Pretty-printed JSON representation of the currently displayed payload (for clipboard copy
    /// and viewer rendering).
    pub fn pretty_json(&self, show_canonical: bool) -> String {
        let defs = self.displayed_definitions(show_canonical);
        match defs {
            [] => String::new(),
            [single] => serde_json::to_string_pretty(single).unwrap_or_default(),
            many => serde_json::to_string_pretty(many).unwrap_or_default(),
        }
    }
}

impl AppState {
    /// Constructs a shell runner matching the active sandbox setting (pure/lazy; does not spawn).
    pub(crate) fn preview_shell_runner(&self) -> Arc<dyn CommandRunner> {
        if self.sandbox.is_enabled() {
            Arc::new(SandboxedShellRunner::new(&self.workspace_root, self.sandbox))
        } else {
            Arc::new(LocalShellRunner::new(&self.workspace_root))
        }
    }

    /// Builds the [`PromptConfig`] for `effective_ts` using the session's live settings.
    pub(crate) fn build_prompt_config_for_toolset(&self, effective_ts: ToolSet) -> PromptConfig {
        let minimal =
            effective_ts.is_bash_only() && self.capabilities.bash && self.capabilities.edits;
        let shell_label = self.preview_shell_runner().shell_description().to_string();
        let mut prompt_cfg =
            PromptConfig::local(&self.project_name, self.workspace_root.clone(), shell_label);
        if self.sandbox.is_enabled() {
            prompt_cfg.internet = self.sandbox.allows_network();
            prompt_cfg.environment_note = Some(format!(
                "Environment: OS sandbox (workspace + temp writable, credentials blocked; internet {}).",
                if self.sandbox.allows_network() { "on" } else { "off" }
            ));
        } else if minimal {
            prompt_cfg.environment_note = None;
        }
        prompt_cfg.edits = self.capabilities.edits;
        prompt_cfg.commands = self.capabilities.bash;
        prompt_cfg.subagents = self.capabilities.subagents && effective_ts.subagent && !minimal;
        prompt_cfg.trust_project_prompts = self.is_workspace_trusted();
        prompt_cfg.path_rules = self.config.permissions.path_boundary_rules();
        prompt_cfg.skills = if minimal || !self.config.auto_load_skills_enabled() {
            Vec::new()
        } else {
            self.skills.clone()
        };
        prompt_cfg.goal = self.chat.goal.clone();
        prompt_cfg.model =
            (!self.connection.model.is_empty()).then(|| self.connection.model.clone());
        prompt_cfg.minimal_context = minimal;
        prompt_cfg.toolset = Some(effective_ts);
        prompt_cfg.idle_background_secs = self
            .config
            .effective_idle_background_timeout_for_mode(minimal)
            .map(|d| d.as_secs());
        prompt_cfg.foreground_background_secs = self
            .config
            .effective_foreground_background_timeout_for_mode(minimal)
            .map(|d| d.as_secs());
        prompt_cfg.resource_meter = self.config.resource_meter_enabled();
        prompt_cfg
    }

    fn build_subagent_preview_handler(
        &self,
        shell_runner: Option<Arc<dyn CommandRunner>>,
        allow_worktree: bool,
        swarm_enabled: bool,
        board_enabled: bool,
    ) -> DefaultSubagentHandler {
        let folders = vec![WorkspaceFolder {
            path: self.workspace_root.clone(),
            writable: allow_worktree,
        }];
        DefaultSubagentHandler {
            project_name: self.project_name.clone(),
            folders,
            endpoint: self.connection.endpoint(),
            observer: None,
            persistence: Some(entropy::SubagentPersistence {
                store: self.store.clone(),
                project_id: self.project_id.clone(),
            }),
            sessions: None,
            max_steps: self.config.subagent.max_steps,
            max_tokens: self.config.subagent.max_tokens,
            max_duration_secs: self.config.subagent.max_duration_secs,
            lsp: None,
            capabilities: SubagentCapabilities {
                runner: shell_runner,
                sandbox: self.sandbox,
                sandbox_writable_paths: Vec::new(),
                allow_worktree,
                rules: self.config.permissions.clone(),
                secret_env_vars: Vec::new(),
                direct_secrets: Vec::new(),
                max_depth: self.config.subagent.max_depth.unwrap_or(1),
            },
            swarm_enabled,
            board: board_enabled.then(|| self.sessions.swarm_board()),
        }
    }

    /// Assembles all canonical tool definitions exposed to the model under `effective_ts`
    /// (built-in workspace tools + workflow tools + optional/external providers).
    pub fn assemble_tool_definitions_for_toolset(
        &self,
        effective_ts: ToolSet,
    ) -> AssembledToolDefinitions {
        let minimal =
            effective_ts.is_bash_only() && self.capabilities.bash && self.capabilities.edits;
        let shell_runner: Option<Arc<dyn CommandRunner>> =
            self.capabilities.bash.then(|| self.preview_shell_runner());
        let folders = vec![WorkspaceFolder {
            path: self.workspace_root.clone(),
            writable: self.capabilities.edits,
        }];
        let mut tool_defs: Vec<Value> =
            Workspace::new(&folders, shell_runner.clone(), self.capabilities.edits)
                .map(|mut ws| {
                    ws = ws
                        .with_edit_mode(self.config.edit_mode.unwrap_or_default())
                        .with_max_bash_timeout(self.config.effective_max_bash_timeout_secs())
                        .with_toolset(effective_ts)
                        .with_bash_only(minimal);
                    if !minimal
                        && effective_ts.lsp
                        && self.capabilities.bash
                        && !self.sandbox.is_enabled()
                        && let Some(lsp) = &self.lsp_manager
                    {
                        ws = ws.with_lsp(Arc::clone(lsp));
                    }
                    ws.definitions()
                })
                .unwrap_or_default();

        let mut mcp_tool_count = 0usize;
        if !minimal {
            if effective_ts.tasks {
                tool_defs.push(entropy::engine::tasks_tool_definition());
            }
            if effective_ts.ask_user {
                tool_defs.push(entropy::ask_user_tool_definition());
            }
            if self.capabilities.subagents && effective_ts.subagent {
                let sub = self.build_subagent_preview_handler(
                    effective_ts.bash.then(|| shell_runner.clone()).flatten(),
                    self.capabilities.edits && effective_ts.allows_edits(),
                    effective_ts.swarm,
                    effective_ts.board,
                );
                tool_defs.push(sub.tool_definition());
            }
            if effective_ts.git_read {
                tool_defs.extend(
                    entropy::GitReadProvider::new(
                        self.workspace_root.clone(),
                        self.config.permissions.path_boundary_rules(),
                    )
                    .definitions(),
                );
            }
            if effective_ts.memory {
                tool_defs.extend(
                    entropy::MemoryToolProvider::new(
                        self.workspace_root.clone(),
                        self.config.permissions.path_boundary_rules(),
                        self.capabilities.edits,
                    )
                    .definitions(),
                );
            }
            if effective_ts.board {
                tool_defs.extend(
                    entropy::BoardToolProvider::new(
                        self.sessions.swarm_board(),
                        self.chat.id.clone(),
                        "coordinator",
                    )
                    .definitions(),
                );
            }
            if effective_ts.web_fetch && self.sandbox.allows_network() {
                let cap = entropy::inline_output_cap(self.connection.context_window)
                    .min(DEFAULT_WEB_FETCH_MAX_CHARS);
                let mut fetcher = WebFetchProvider::new(cap);
                if let Some((fc_url, fc_key)) = self.config.web_search.firecrawl_scrape_target() {
                    fetcher = fetcher.with_firecrawl(fc_url, fc_key);
                }
                tool_defs.extend(fetcher.definitions());
            }
            if effective_ts.web_search && self.sandbox.allows_network() {
                let cap = entropy::inline_output_cap(self.connection.context_window)
                    .min(DEFAULT_WEB_SEARCH_MAX_CHARS);
                tool_defs.extend(
                    WebSearchProvider::from_config(&self.config.web_search, cap).definitions(),
                );
            }
            if effective_ts.custom
                && !self.config.tools.is_empty()
                && let Some(runner) = shell_runner
            {
                tool_defs.extend(
                    CustomToolRegistry::new(self.config.tools.clone(), runner).definitions(),
                );
            }
            let allow_mcp = effective_ts.mcp
                && (self.capabilities.edits || self.capabilities.bash)
                && self.sandbox.allows_network();
            if allow_mcp && let Some(mcp) = &self.mcp_manager {
                let defs = mcp.definitions();
                if !defs.is_empty() {
                    mcp_tool_count = mcp.tool_count();
                    tool_defs.extend(defs);
                }
            }
        }

        AssembledToolDefinitions {
            definitions: tool_defs,
            mcp_tool_count,
        }
    }

    /// Inspects the exact JSON schema(s), wire-protocol payload, token cost, and system-prompt
    /// guidance sent to the model for a single [`ToolId`] under `draft`.
    pub fn inspect_tool_payload(&self, draft: ToolSet, id: ToolId) -> ToolPayloadInspection {
        let wire = self.connection.wire;
        let enabled_in_draft = draft.is_enabled(id);
        let minimal = draft.is_bash_only() && self.capabilities.bash && self.capabilities.edits;
        let runner = self.preview_shell_runner();

        let (will_send, status_reason): (bool, Option<String>) = match id {
            ToolId::Write | ToolId::Edit | ToolId::ApplyPatch
                if !self.build_capabilities.edits =>
            {
                (
                    false,
                    Some("Locked by `--no-edits` — showing preview schema.".to_string()),
                )
            }
            ToolId::Bash if !self.build_capabilities.bash => (
                false,
                Some("Locked by `--no-bash` — showing preview schema.".to_string()),
            ),
            ToolId::Subagent | ToolId::Swarm if !self.build_capabilities.subagents => (
                false,
                Some("Locked by `--no-subagents` — showing preview schema.".to_string()),
            ),
            _ if minimal && id != ToolId::Bash => (
                false,
                Some(
                    "Suppressed by Minimal (bash-only) mode — showing preview schema.".to_string(),
                ),
            ),
            ToolId::Swarm if !draft.subagent => (
                false,
                Some(
                    "Requires `subagent` — extends the `subagent` schema with async controls."
                        .to_string(),
                ),
            ),
            ToolId::WebFetch | ToolId::WebSearch if !self.sandbox.allows_network() => (
                false,
                Some(
                    "Blocked by offline OS sandbox (`workspace`) — showing preview schema."
                        .to_string(),
                ),
            ),
            ToolId::Lsp if self.lsp_manager.is_none() => (
                false,
                Some("No LSP server active — showing preview schema.".to_string()),
            ),
            ToolId::Lsp if !self.capabilities.bash || self.sandbox.is_enabled() => (
                false,
                Some("LSP disabled under sandbox or `--no-bash` — showing preview schema.".to_string()),
            ),
            ToolId::Mcp if self.config.mcp.is_empty() => (
                false,
                Some("No MCP servers configured (use `/mcp` to add one).".to_string()),
            ),
            ToolId::Mcp if !self.sandbox.allows_network() => (
                false,
                Some("MCP blocked by offline OS sandbox (`workspace`).".to_string()),
            ),
            ToolId::Mcp if !self.capabilities.edits && !self.capabilities.bash => (
                false,
                Some("MCP disabled in read-only Plan mode.".to_string()),
            ),
            ToolId::Mcp
                if self
                    .mcp_manager
                    .as_ref()
                    .is_none_or(|m| m.definitions().is_empty()) =>
            {
                (
                    false,
                    Some("No live MCP tool definitions currently connected.".to_string()),
                )
            }
            ToolId::Custom if self.config.tools.is_empty() => (
                false,
                Some("No custom `[[tools]]` configured in `config.toml`.".to_string()),
            ),
            ToolId::Custom if !self.capabilities.bash => (
                false,
                Some("Custom tools require shell access (`--no-bash` active).".to_string()),
            ),
            ToolId::Swarm if enabled_in_draft => (
                true,
                Some(
                    "Extends the `subagent` tool schema with async controls (background, wait, steer, cancel, dry_run)."
                        .to_string(),
                ),
            ),
            _ if !enabled_in_draft => (
                false,
                Some("Disabled in draft — showing preview of what would be sent if enabled.".to_string()),
            ),
            _ => (true, None),
        };

        let mut single_ts = ToolSet::empty();
        single_ts.set(id, true);
        let folders = vec![WorkspaceFolder {
            path: self.workspace_root.clone(),
            writable: true,
        }];
        let mut swarm_delta_tokens: Option<u64> = None;

        let canonical_definitions: Vec<Value> = match id {
            ToolId::Read
            | ToolId::Glob
            | ToolId::Grep
            | ToolId::Write
            | ToolId::Edit
            | ToolId::ApplyPatch
            | ToolId::Bash
            | ToolId::Lsp => {
                let effective_edits = if matches!(
                    id,
                    ToolId::Write | ToolId::Edit | ToolId::ApplyPatch
                ) {
                    true
                } else {
                    self.capabilities.edits
                };
                Workspace::new(&folders, Some(Arc::clone(&runner)), effective_edits)
                    .map(|mut ws| {
                        ws = ws
                            .with_edit_mode(self.config.edit_mode.unwrap_or_default())
                            .with_max_bash_timeout(self.config.effective_max_bash_timeout_secs())
                            .with_toolset(single_ts)
                            .with_bash_only(id == ToolId::Bash && minimal);
                        if id == ToolId::Lsp {
                            let lsp = self.lsp_manager.clone().unwrap_or_else(|| {
                                Arc::new(LspManager::new(
                                    self.workspace_root.clone(),
                                    BTreeMap::new(),
                                    false,
                                ))
                            });
                            ws = ws.with_lsp(lsp);
                        }
                        ws.definitions()
                    })
                    .unwrap_or_default()
            }
            ToolId::Tasks => vec![entropy::engine::tasks_tool_definition()],
            ToolId::AskUser => vec![entropy::ask_user_tool_definition()],
            ToolId::Subagent => {
                let sub = self.build_subagent_preview_handler(
                    (self.capabilities.bash && draft.bash).then(|| Arc::clone(&runner)),
                    self.capabilities.edits && draft.allows_edits(),
                    draft.swarm,
                    draft.board,
                );
                vec![sub.tool_definition()]
            }
            ToolId::Swarm => {
                let sub_runner =
                    (self.capabilities.bash && draft.bash).then(|| Arc::clone(&runner));
                let allow_wt = self.capabilities.edits && draft.allows_edits();
                let without = self
                    .build_subagent_preview_handler(sub_runner.clone(), allow_wt, false, draft.board)
                    .tool_definition();
                let with = self
                    .build_subagent_preview_handler(sub_runner, allow_wt, true, draft.board)
                    .tool_definition();
                let tok_without = format_tool_for_wire(wire, &without)
                    .as_ref()
                    .map_or(0, context::estimate_value_tokens);
                let tok_with = format_tool_for_wire(wire, &with)
                    .as_ref()
                    .map_or(0, context::estimate_value_tokens);
                swarm_delta_tokens = Some(tok_with.saturating_sub(tok_without));
                vec![with]
            }
            ToolId::Board => entropy::BoardToolProvider::new(
                self.sessions.swarm_board(),
                self.chat.id.clone(),
                "coordinator",
            )
            .definitions(),
            ToolId::Memory => entropy::MemoryToolProvider::new(
                self.workspace_root.clone(),
                self.config.permissions.path_boundary_rules(),
                self.capabilities.edits,
            )
            .definitions(),
            ToolId::GitRead => entropy::GitReadProvider::new(
                self.workspace_root.clone(),
                self.config.permissions.path_boundary_rules(),
            )
            .definitions(),
            ToolId::WebFetch => {
                let cap = entropy::inline_output_cap(self.connection.context_window)
                    .min(DEFAULT_WEB_FETCH_MAX_CHARS);
                let mut fetcher = WebFetchProvider::new(cap);
                if let Some((fc_url, fc_key)) = self.config.web_search.firecrawl_scrape_target() {
                    fetcher = fetcher.with_firecrawl(fc_url, fc_key);
                }
                fetcher.definitions()
            }
            ToolId::WebSearch => {
                let cap = entropy::inline_output_cap(self.connection.context_window)
                    .min(DEFAULT_WEB_SEARCH_MAX_CHARS);
                WebSearchProvider::from_config(&self.config.web_search, cap).definitions()
            }
            ToolId::Custom => {
                if self.config.tools.is_empty() {
                    Vec::new()
                } else {
                    CustomToolRegistry::new(self.config.tools.clone(), Arc::clone(&runner))
                        .definitions()
                }
            }
            ToolId::Mcp => self
                .mcp_manager
                .as_ref()
                .map(|m| m.definitions())
                .unwrap_or_default(),
        };

        let wire_definitions: Vec<Value> = canonical_definitions
            .iter()
            .filter_map(|def| format_tool_for_wire(wire, def))
            .collect();

        let canonical_tokens: u64 = canonical_definitions
            .iter()
            .map(context::estimate_value_tokens)
            .sum();
        let wire_tokens: u64 = wire_definitions
            .iter()
            .map(context::estimate_value_tokens)
            .sum();
        let canonical_bytes: usize = canonical_definitions
            .iter()
            .map(|v| serde_json::to_string(v).map_or(0, |s| s.len()))
            .sum();
        let wire_bytes: usize = wire_definitions
            .iter()
            .map(|v| serde_json::to_string(v).map_or(0, |s| s.len()))
            .sum();

        let wire_wrapper_note = match wire {
            WireProtocol::AnthropicMessages => Some(
                "Anthropic /v1/messages also appends `\"cache_control\": {\"type\": \"ephemeral\"}` to the final tool in the `tools` array.",
            ),
            WireProtocol::GoogleGenAi => Some(
                "Google GenAI wraps all declarations inside `tools: [{ \"functionDeclarations\": [...] }]`.",
            ),
            WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses => None,
        };

        let mut prompt_ts = draft;
        if !enabled_in_draft {
            prompt_ts.set(id, true);
        }
        let prompt_cfg = self.build_prompt_config_for_toolset(prompt_ts);
        let prompt_lines = tool_prompt_lines(&prompt_cfg, id);

        ToolPayloadInspection {
            id,
            wire,
            enabled_in_draft,
            will_send,
            status_reason,
            canonical_definitions,
            wire_definitions,
            wire_tokens,
            canonical_tokens,
            wire_bytes,
            canonical_bytes,
            wire_wrapper_note,
            prompt_lines,
            swarm_delta_tokens,
        }
    }
}
