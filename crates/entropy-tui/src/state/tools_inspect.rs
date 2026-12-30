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

use crate::harness::{ExternalToolInfo, ExternalToolSource};

use super::AppState;

/// Merged read-only tool entry displayed in `/tools` when an external CLI harness is active.
#[derive(Debug, Clone)]
pub struct ExternalToolEntry {
    pub info: ExternalToolInfo,
    pub observed_calls: usize,
    pub last_args_sample: Option<String>,
}

/// Extracted human-readable instructions and parameter metadata for a single JSON tool schema.
#[derive(Debug, Clone)]
pub struct ParsedToolInstructions {
    pub name: String,
    pub description: Option<String>,
    pub params: Vec<ParsedToolParam>,
}

#[derive(Debug, Clone)]
pub struct ParsedToolParam {
    pub name: String,
    pub kind: String,
    pub required: bool,
    pub description: Option<String>,
}

/// Extracts human-readable instructions (`description`) and parameter descriptions from a canonical
/// OpenAI-style or raw JSON-schema tool definition.
pub fn extract_tool_instructions(def: &Value) -> ParsedToolInstructions {
    let fn_obj = def.get("function").unwrap_or(def);
    let name = fn_obj
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("tool")
        .to_string();
    let description = fn_obj
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let schema = fn_obj
        .get("parameters")
        .or_else(|| fn_obj.get("input_schema"))
        .or_else(|| fn_obj.get("inputSchema"))
        .unwrap_or(fn_obj);
    let params = extract_schema_params(schema);
    ParsedToolInstructions {
        name,
        description,
        params,
    }
}

/// Extracts parameter metadata from a JSON Schema `properties` + `required` object.
pub fn extract_schema_params(schema: &Value) -> Vec<ParsedToolParam> {
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    let required_set: std::collections::HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort_by(|a, b| {
        let ra = required_set.contains(a.as_str());
        let rb = required_set.contains(b.as_str());
        rb.cmp(&ra).then_with(|| a.cmp(b))
    });
    keys.into_iter()
        .map(|k| {
            let prop = &props[k];
            let kind = if let Some(t) = prop.get("type").and_then(Value::as_str) {
                t.to_string()
            } else if let Some(arr) = prop.get("type").and_then(Value::as_array) {
                arr.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" | ")
            } else if prop.get("enum").is_some() {
                "enum".to_string()
            } else {
                "any".to_string()
            };
            let description = prop
                .get("description")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            ParsedToolParam {
                name: k.clone(),
                kind,
                required: required_set.contains(k.as_str()),
                description,
            }
        })
        .collect()
}

fn external_category_rank(category: &str) -> u8 {
    if category == "Built-in" {
        0
    } else if category == "Agent Tools" {
        1
    } else if category.starts_with("MCP (") {
        2
    } else if category == "MCP Servers" {
        3
    } else if category == "Agent Commands" || category == "Slash Commands" {
        4
    } else if category == "Capabilities" {
        5
    } else if category == "Observed" {
        6
    } else {
        7
    }
}

fn external_tool_matches_observed(tool_name: &str, observed_name: &str) -> bool {
    if tool_name.eq_ignore_ascii_case(observed_name) {
        return true;
    }
    let t = tool_name.to_ascii_lowercase();
    let o = observed_name.to_ascii_lowercase();
    matches!(
        (t.as_str(), o.as_str()),
        ("commandexecution", "bash")
            | ("bash", "commandexecution")
            | ("filechange", "edit")
            | ("edit", "filechange")
            | ("multiedit", "edit")
            | ("websearch", "web_search")
            | ("web_search", "websearch")
            | ("webfetch", "web_fetch")
            | ("web_fetch", "webfetch")
            | ("agent", "subagent")
            | ("task", "subagent")
            | ("askuserquestion", "ask_user")
            | ("requestuserinput", "ask_user")
    )
}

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
                spend: None,
                hooks: None,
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
            if effective_ts.batch {
                tool_defs.push(entropy::BatchQueryProvider::tool_definition());
            }
            if effective_ts.session_search {
                tool_defs.push(entropy::SessionSearchProvider::tool_definition());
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
            ToolId::Batch => vec![entropy::BatchQueryProvider::tool_definition()],
            ToolId::SessionSearch => vec![entropy::SessionSearchProvider::tool_definition()],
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

    /// Builds the ordered read-only tool snapshot for the active external CLI harness by merging
    /// live/probed/catalog tools with any tool invocations observed in the current thread.
    pub fn external_tools_snapshot(&self) -> Vec<ExternalToolEntry> {
        let Some(spec) = self.connection.external_harness.as_deref() else {
            return Vec::new();
        };
        let mut entries: Vec<ExternalToolEntry> = self
            .external_harness
            .tools_for(spec)
            .into_iter()
            .map(|info| ExternalToolEntry {
                info,
                observed_calls: 0,
                last_args_sample: None,
            })
            .collect();

        // Scan assistant tool calls in this thread to attach live call counts & argument samples,
        // and surface any external tool that was invoked even if the harness didn't advertise it.
        let mut observed_order: Vec<String> = Vec::new();
        let mut observed_map: std::collections::HashMap<String, (usize, Option<String>)> =
            std::collections::HashMap::new();
        for msg in &self.chat.messages {
            if msg["role"].as_str() != Some("assistant") {
                continue;
            }
            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let Some(name) = call["function"]["name"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    let args = call["function"]["arguments"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let entry = observed_map.entry(name.to_string()).or_insert_with(|| {
                        observed_order.push(name.to_string());
                        (0, None)
                    });
                    entry.0 += 1;
                    if args.is_some() {
                        entry.1 = args;
                    }
                }
            }
        }

        for obs_name in observed_order {
            let (count, sample) = observed_map.remove(&obs_name).unwrap_or((0, None));
            if let Some(existing) = entries
                .iter_mut()
                .find(|e| external_tool_matches_observed(&e.info.name, &obs_name))
            {
                existing.observed_calls = existing.observed_calls.saturating_add(count);
                if sample.is_some() {
                    existing.last_args_sample = sample;
                }
            } else {
                entries.push(ExternalToolEntry {
                    info: ExternalToolInfo {
                        name: obs_name.clone(),
                        category: "Observed".to_string(),
                        source: ExternalToolSource::Observed,
                        summary: format!(
                            "Invoked {count} time{} in this thread",
                            if count == 1 { "" } else { "s" }
                        ),
                        instructions: Some(format!(
                            "Tool `{obs_name}` was invoked by the external harness during this thread, but the harness protocol did not publish formal tool instructions or an input schema."
                        )),
                        instructions_from_harness: false,
                        input_schema: None,
                    },
                    observed_calls: count,
                    last_args_sample: sample,
                });
            }
        }

        entries.sort_by(|a, b| {
            external_category_rank(&a.info.category)
                .cmp(&external_category_rank(&b.info.category))
                .then_with(|| a.info.category.cmp(&b.info.category))
                .then_with(|| a.info.source.cmp(&b.info.source))
                .then_with(|| {
                    a.info
                        .name
                        .to_ascii_lowercase()
                        .cmp(&b.info.name.to_ascii_lowercase())
                })
        });
        entries
    }
}
