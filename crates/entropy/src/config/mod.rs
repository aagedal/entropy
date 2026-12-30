//! Persistent TOML configuration (`~/.config/entropy/config.toml` + optional `.entropy/config.toml`).
//!
//! Stores default provider/model/approval preferences, MCP stdio server definitions, and
//! user-defined custom shell tools. Project `.entropy/config.toml` overrides global scalar fields
//! and merges MCP servers / custom tools on top of global ones.

mod edit;
mod resolve;
pub mod settings;
mod trust;
mod types;

#[cfg(test)]
mod tests;

pub use trust::{
    ProjectConfigSplit, TrustedWorkspaceEntry, WORKSPACE_GENERAL_TRUST_DIGEST,
    WorkspaceTrustStatus, WorkspaceTrustStore, config_sha256_hex,
};
pub use types::{
    ApprovalsReviewer, BudgetConfig, ClassifierConfig, CompactionConfig, CustomLongContextPricing, CustomModelPricing, CustomToolConfig,
    DEFAULT_MAX_CONVERSATION_WIDTH, KeybindingSpec, McpOAuthConfig, McpServerConfig, ModesConfig, OracleConfig,
    ProfileConfig, ResolvedEndpointConfig, SubagentConfig, TerminalConfig, TerminalNotifications,
    WebSearchConfig, WebSearchProviderKind, format_headers_spec, parse_header_entry, parse_headers_spec, validate_profile_name,
};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::approval::ApprovalRules;
use crate::edit::EditMode;
use crate::engine::ApprovalPolicy;
use crate::hooks::HookConfig;
use crate::lsp::LspServerConfig;
use crate::models::{
    CacheWarmingMode, ReasoningEffort, ReasoningSummary, RequestOverrides, WireProtocol,
    find_provider_preset,
};
use crate::sandbox::SandboxMode;

use trust::read_bounded_project_config;
use types::redacted_opt;

const DEFAULT_SUBAGENT_MAX_STEPS: usize = crate::subagent::MAX_SUBAGENT_STEPS;
const DEFAULT_SUBAGENT_MAX_TOKENS: u64 = 196_608;
const DEFAULT_SUBAGENT_MAX_DURATION_SECS: u64 =
    crate::subagent::DEFAULT_CLOUD_SUBAGENT_DURATION_SECS;

/// Persisted Entropy configuration (global + per-project merged).
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct EntropyConfig {
    /// Active named profile from `[profiles.<name>]` (ideal for per-project `.entropy/config.toml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Active built-in provider preset (e.g. `"openai"`, `"anthropic"`, `"openrouter"`, `"gemini"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Optional wire protocol override (`"openai-completions"`, `"anthropic-messages"`,
    /// `"openai-responses"`, `"google-genai"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire: Option<WireProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Environment variable name holding the API key (safe to commit to `.entropy/config.toml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Reasoning / thinking budget (`"auto"`, `"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Optional reasoning effort override used only on the first inference request of a turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_step_effort: Option<ReasoningEffort>,
    /// Reasoning summary verbosity for OpenAI Responses API (`"auto"`, `"concise"`, `"detailed"`, `"none"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<ReasoningSummary>,
    /// Output verbosity preference (`"auto"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<crate::models::TextVerbosity>,
    /// Optional idle prompt-cache warming mode for cloud profiles (`"off"` default, or `"idle"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_warming: Option<CacheWarmingMode>,
    /// Optional SSE idle timeout override in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_idle_timeout_secs: Option<u64>,
    /// Optional sampling temperature override (unset preserves server defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional nucleus sampling `top_p` override (unset preserves server defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Opt-in session-scoped `cwd` and exported env persistence across `bash` tool calls (`false` by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_shell: Option<bool>,
    /// Opt-in minimal context (bash-only) mode (`false` by default): exposes only `bash` and
    /// defaults approvals to `never` (with catastrophic + recursive `rm` guards still active).
    /// Security-sensitive in project `.entropy/config.toml` (requires workspace trust).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimal_context: Option<bool>,
    /// Optional default toolset preset and per-tool enable/disable overrides (`[toolset]`).
    #[serde(default, skip_serializing_if = "crate::tools::ToolSetConfig::is_empty")]
    pub toolset: crate::tools::ToolSetConfig,
    /// Optional per-model toolset overrides (`[model_tools."<model>"]`), matched case-insensitively.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_tools: BTreeMap<String, crate::tools::ToolSetConfig>,
    /// Append a compact one-line `[ctx: ...]` resource meter to the final tool result of each step
    /// (`true` by default; zero KV-cache penalty because prior messages are never mutated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_meter: Option<bool>,
    /// Maximum explicit `timeout` (seconds) accepted by the `bash` tool (`600` by default, clamped `1..=3600`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bash_timeout_secs: Option<u64>,
    /// Silent-output threshold (seconds) before a foreground `bash` command without an explicit
    /// `timeout` is promoted to the background (`15` by default; `0` disables silent auto-bg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_background_secs: Option<u64>,
    /// Active foreground window (seconds) before a `bash` command without an explicit `timeout`
    /// is promoted to the background so the user can keep chatting or run parallel jobs
    /// (`30` by default; `0` disables early promotion and uses the full default timeout).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_background_secs: Option<u64>,
    /// Opt-in file editing protocol (`"replace"` default = 0 extra tokens; `"hashline"` tags `read`
    /// lines with compact content hashes for hash-anchored `edit` calls).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit_mode: Option<EditMode>,
    /// Optional per-mode profile pinning (`[modes]`: `plan_profile`, `build_profile`).
    #[serde(default, skip_serializing_if = "ModesConfig::is_empty")]
    pub modes: ModesConfig,
    /// Optional frontier advisor settings (`[oracle]` for `/oracle` consultations).
    #[serde(default, skip_serializing_if = "OracleConfig::is_empty")]
    pub oracle: OracleConfig,
    /// Optional fast auxiliary model role (`[classifier]`) for Guardian approvals & lightweight helpers.
    #[serde(default, skip_serializing_if = "ClassifierConfig::is_empty")]
    pub classifier: ClassifierConfig,
    /// Context compaction settings (`[compaction]`: `buffer`, `max_tokens`, and `background`).
    #[serde(default, skip_serializing_if = "CompactionConfig::is_empty")]
    pub compaction: CompactionConfig,
    /// Per-model compaction overrides (`[model_compaction."<model or glob>"]`), layered on top of
    /// `[compaction]` and `[profiles.<name>.compaction]`. Keys match case-insensitively, with `*`
    /// wildcards and an optional gateway prefix (`openrouter/...`) ignored.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_compaction: BTreeMap<String, CompactionConfig>,
    /// `"commands"`, `"everything"`, or `"never"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approvals: Option<String>,
    /// Who evaluates borderline tool calls (`"user"` default, or `"guardian"` AI reviewer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approvals_reviewer: Option<ApprovalsReviewer>,
    /// Granular command/tool allow & deny rules (`[permissions]`).
    #[serde(default, skip_serializing_if = "ApprovalRules::is_default")]
    pub permissions: ApprovalRules,
    /// Built-in OS shell sandbox mode: `"off"`, `"workspace"`, or `"workspace-net"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox: Option<String>,
    /// Extra writable cache/build directories permitted inside the OS sandbox (e.g. `["~/.cargo", "~/.npm"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sandbox_writable_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expand_tools: Option<bool>,
    /// TUI transcript tool-activity verbosity: `"grouped"` (default; consecutive tool calls collapse
    /// into one expandable activity row per run), `"normal"` (compact per-call cards), or
    /// `"verbose"` (fully expanded cards, same as `expand_tools = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript_verbosity: Option<String>,
    /// Persisted TUI theme preset (`dark` | `tokyo` | `catppuccin` | `gruvbox` | `synthwave` | `nord` | `rose-pine` | `light` | `ansi` | `mono` | custom theme slug).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
    /// Optional maximum column width for the conversation transcript, banners, and composer on wide
    /// terminals (`None` defaults to `120` cols; `Some(0)` uses unbounded full terminal width;
    /// positive values are clamped to `>= 40` columns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_conversation_width: Option<u16>,
    /// Keep the empty-chat 3D Braille welcome animation looping continuously while visible & focused
    /// (`false` by default — plays once on launch and pauses to keep idle CPU at 0%; toggle with
    /// `/entropy loop`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub welcome_animation_loop: Option<bool>,
    /// Opt-in modal Vim editing inside the prompt composer (`/vim`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vim_composer: Option<bool>,
    /// Screen-reader / accessible TUI mode (`"auto"`, `"on"`, or `"off"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_reader: Option<String>,
    /// Terminal attention signals (`[terminal]`: `notifications`, `title`, `progress`,
    /// `program_status`) emitted by the interactive TUI.
    #[serde(default, skip_serializing_if = "TerminalConfig::is_empty")]
    pub terminal: TerminalConfig,
    /// Show the live Changed-Files Git panel in the docked right-hand sidebar (`/sidebar files`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_files_sidebar: Option<bool>,
    /// Optional user-defined per-model token pricing in USD per 1,000,000 tokens (supports local
    /// models for power/hardware cost estimates as well as custom cloud overrides).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_pricing: BTreeMap<String, CustomModelPricing>,
    /// Optional session spending cap for priced cloud API usage (`[budget]`).
    #[serde(default, skip_serializing_if = "BudgetConfig::is_empty")]
    pub budget: BudgetConfig,
    /// Map macOS Option-composed characters (`π`, `µ`, `®`, `∫`, `ƒ`, `∂`) to Alt shortcuts.
    /// Defaults to `true` on macOS and `false` elsewhere; set `true` on Linux/Windows when driving
    /// Entropy remotely from a Mac terminal without Option-as-Meta, or `false` on macOS to type
    /// those symbols directly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macos_option_shortcuts: Option<bool>,
    /// User-remappable TUI keybindings (`[keybindings]`): named action id -> chord(s), e.g.
    /// `open_commands_view = ["ctrl+shift+b", "f6"]` or `open_subagents = []` to unbind. Read from
    /// the user config only: project `.entropy/config.toml` files can never change keybindings.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keybindings: BTreeMap<String, KeybindingSpec>,
    /// Enable non-blocking background update checks against GitHub Releases on interactive TUI
    /// startup (cached for 12 hours; defaults to `true`; also disabled by `ENTROPY_NO_UPDATE_CHECK=1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update_check: Option<bool>,
    /// Automatically downscale attached/read images whose long edge exceeds `image_max_dimension`
    /// (`true` by default; set `false` to send original full-resolution images unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_auto_resize: Option<bool>,
    /// Maximum long-edge pixel dimension for automatic image downscaling (`2048` by default,
    /// clamped to `256..=16384`; set `0` or `image_auto_resize = false` to disable resizing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_max_dimension: Option<u32>,
    /// Opt-in automatic injection of discovered `SKILL.md` skills into the system prompt index so
    /// the agent can proactively discover and load skills on its own (`false`/unset by default:
    /// skills are loaded on demand via `/<skill>` slash commands with 0 base prompt tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_load_skills: Option<bool>,
    /// Opt-in non-blocking post-turn review that stages `.entropy/MEMORY.md` / `SKILL.md`
    /// suggestions into the pending review queue instead of editing files silently.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_review: Option<bool>,
    /// Opt-in deduplicated Git-tree turn checkpoints (`false`/unset by default: uses lightweight
    /// per-file checkpoints capped at 4 MiB per touched file so large monorepos or unignored
    /// binaries never stall turn start/end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_checkpoints: Option<bool>,
    /// Optional shell command run after `edit`/`write` to append diagnostics on non-zero exit
    /// (e.g. `"cargo check --message-format=short"` or `"tsc --noEmit"`). Supports `{{path}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_edit_check: Option<String>,
    /// Timeout in seconds for `post_edit_check` (defaults to 15s when unset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_edit_check_timeout_secs: Option<u64>,
    /// Optional blocking `Stop` verification command run before an agent turn finishes
    /// (`"auto"` detects a fast project checker, `"off"` disables, or a custom shell command).
    /// Trust-gated in project `.entropy/config.toml` identically to `post_edit_check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_check: Option<String>,
    /// Opt-in built-in `ask_user` structured clarification tool (`true` by default in interactive
    /// TUI/RPC sessions; set `false` to omit the `ask_user` schema). Automatically disabled in
    /// `minimal_context` and headless (`-p`) runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask_user: Option<bool>,
    /// Optional shell command run once inside newly created git worktrees (e.g. `"npm ci"` or
    /// `"cargo fetch"`). Trust-gated in project `.entropy/config.toml` identically to `done_check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_setup_command: Option<String>,
    /// Timeout in seconds for `worktree_setup_command` (defaults to 120s when unset, clamped 1..=600s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_setup_timeout_secs: Option<u64>,
    /// Opt-in built-in `web_fetch` tool (`false`/unset by default = 0 schema tokens; disabled when offline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_fetch: Option<bool>,
    /// Opt-in built-in `web_search` tool (`[web_search]`: disabled by default; supports
    /// `duckduckgo`, `searxng`, `firecrawl`, `kagi`, `brave`, `tavily`, and `exa`).
    #[serde(default, skip_serializing_if = "WebSearchConfig::is_empty")]
    pub web_search: WebSearchConfig,
    /// Named local or cloud API profiles (`[profiles.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, ProfileConfig>,
    /// Optional cross-process shared MCP broker (`entropy --mcp-broker`, opt-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_shared_broker: Option<bool>,
    /// Named stdio and Streamable HTTP (+ optional OAuth) MCP servers (`[mcp.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mcp: BTreeMap<String, McpServerConfig>,
    /// Named stdio LSP diagnostics servers (`[lsp.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lsp: BTreeMap<String, LspServerConfig>,
    /// Custom user-defined tools (`[[tools]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<CustomToolConfig>,
    /// Lifecycle hooks (`[[hooks]]`: `session-start`, `user-prompt`, `pre-tool`, `post-edit`,
    /// `post-tool`, `pre-compact`, `stop`, `post-turn`, `needs-input`, `interrupt`,
    /// `subagent-stop`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookConfig>,
    /// Declarative scheduled automations (`[[automations]]` in `config.toml`, trust-gated in project configs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub automations: Vec<crate::automations::AutomationConfig>,
    /// Optional dedicated model/profile routing for read-only sub-agents (`[subagent]`).
    #[serde(default, skip_serializing_if = "SubagentConfig::is_empty")]
    pub subagent: SubagentConfig,
    /// Optional provider-specific extra top-level JSON request fields (`[extra_body]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, Value>,
    /// Optional custom HTTP headers sent on outgoing model API requests (`[headers]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
}

impl std::fmt::Debug for EntropyConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            profile,
            provider,
            wire,
            base_url,
            api_key,
            api_key_env,
            model,
            context_window,
            reasoning_effort,
            first_step_effort,
            reasoning_summary,
            verbosity,
            cache_warming,
            stream_idle_timeout_secs,
            temperature,
            top_p,
            persistent_shell,
            minimal_context,
            toolset,
            model_tools,
            resource_meter,
            max_bash_timeout_secs,
            idle_background_secs,
            foreground_background_secs,
            edit_mode,
            modes,
            oracle,
            classifier,
            compaction,
            model_compaction,
            approvals,
            approvals_reviewer,
            permissions,
            sandbox,
            sandbox_writable_paths,
            show_thinking,
            expand_tools,
            transcript_verbosity,
            theme,
            max_conversation_width,
            welcome_animation_loop,
            vim_composer,
            screen_reader,
            terminal,
            show_files_sidebar,
            model_pricing,
            budget,
            macos_option_shortcuts,
            keybindings,
            auto_update_check,
            image_auto_resize,
            image_max_dimension,
            auto_load_skills,
            background_review,
            git_checkpoints,
            post_edit_check,
            post_edit_check_timeout_secs,
            done_check,
            ask_user,
            worktree_setup_command,
            worktree_setup_timeout_secs,
            web_fetch,
            web_search,
            profiles,
            mcp_shared_broker,
            mcp,
            lsp,
            tools,
            hooks,
            automations,
            subagent,
            extra_body,
            headers,
        } = self;
        f.debug_struct("EntropyConfig")
            .field("profile", profile)
            .field("provider", provider)
            .field("wire", wire)
            .field("base_url", base_url)
            .field("api_key", &redacted_opt(api_key))
            .field("api_key_env", api_key_env)
            .field("model", model)
            .field("context_window", context_window)
            .field("reasoning_effort", reasoning_effort)
            .field("first_step_effort", first_step_effort)
            .field("reasoning_summary", reasoning_summary)
            .field("verbosity", verbosity)
            .field("cache_warming", cache_warming)
            .field("stream_idle_timeout_secs", stream_idle_timeout_secs)
            .field("temperature", temperature)
            .field("top_p", top_p)
            .field("persistent_shell", persistent_shell)
            .field("minimal_context", minimal_context)
            .field("toolset", toolset)
            .field("model_tools", model_tools)
            .field("resource_meter", resource_meter)
            .field("max_bash_timeout_secs", max_bash_timeout_secs)
            .field("idle_background_secs", idle_background_secs)
            .field("foreground_background_secs", foreground_background_secs)
            .field("edit_mode", edit_mode)
            .field("modes", modes)
            .field("oracle", oracle)
            .field("classifier", classifier)
            .field("compaction", compaction)
            .field("model_compaction", model_compaction)
            .field("approvals", approvals)
            .field("approvals_reviewer", approvals_reviewer)
            .field("permissions", permissions)
            .field("sandbox", sandbox)
            .field("sandbox_writable_paths", sandbox_writable_paths)
            .field("show_thinking", show_thinking)
            .field("expand_tools", expand_tools)
            .field("transcript_verbosity", transcript_verbosity)
            .field("theme", theme)
            .field("max_conversation_width", max_conversation_width)
            .field("welcome_animation_loop", welcome_animation_loop)
            .field("vim_composer", vim_composer)
            .field("screen_reader", screen_reader)
            .field("terminal", terminal)
            .field("show_files_sidebar", show_files_sidebar)
            .field("model_pricing", model_pricing)
            .field("budget", budget)
            .field("macos_option_shortcuts", macos_option_shortcuts)
            .field("keybindings", keybindings)
            .field("auto_update_check", auto_update_check)
            .field("image_auto_resize", image_auto_resize)
            .field("image_max_dimension", image_max_dimension)
            .field("auto_load_skills", auto_load_skills)
            .field("background_review", background_review)
            .field("git_checkpoints", git_checkpoints)
            .field("post_edit_check", post_edit_check)
            .field("post_edit_check_timeout_secs", post_edit_check_timeout_secs)
            .field("done_check", done_check)
            .field("ask_user", ask_user)
            .field("worktree_setup_command", worktree_setup_command)
            .field("worktree_setup_timeout_secs", worktree_setup_timeout_secs)
            .field("web_fetch", web_fetch)
            .field("web_search", web_search)
            .field("profiles", profiles)
            .field("mcp_shared_broker", mcp_shared_broker)
            .field("mcp", mcp)
            .field("lsp", lsp)
            .field("tools", tools)
            .field("hooks", hooks)
            .field("automations", automations)
            .field("subagent", subagent)
            .field("extra_body", extra_body)
            .field("header_keys", &headers.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Result of [`EntropyConfig::load_with_trust`], retaining both the effective (fail-closed)
/// merged config and the trust status for TUI/CLI/ACP/RPC handling.
#[derive(Debug, Clone)]
pub struct LoadedConfig {
    /// Effective merged configuration (global + safe project fields; sensitive project fields only if trusted).
    pub config: EntropyConfig,
    /// Global configuration before any project merge.
    pub global: EntropyConfig,
    /// Parsed project configuration, when present and valid.
    pub project: Option<EntropyConfig>,
    /// Trust decision for the workspace's `.entropy/config.toml`.
    pub trust: WorkspaceTrustStatus,
    /// Non-fatal parse/read warnings encountered while loading global or project config files.
    pub warnings: Vec<String>,
}

/// Known top-level keys accepted in `config.toml` (kept in sync with `docs/config.schema.json`).
const KNOWN_TOP_LEVEL_CONFIG_KEYS: &[&str] = &[
    "$schema",
    "profile",
    "provider",
    "wire",
    "base_url",
    "api_key",
    "api_key_env",
    "model",
    "context_window",
    "reasoning_effort",
    "first_step_effort",
    "reasoning_summary",
    "verbosity",
    "cache_warming",
    "stream_idle_timeout_secs",
    "temperature",
    "top_p",
    "persistent_shell",
    "minimal_context",
    "toolset",
    "model_tools",
    "resource_meter",
    "max_bash_timeout_secs",
    "idle_background_secs",
    "foreground_background_secs",
    "edit_mode",
    "modes",
    "oracle",
    "classifier",
    "compaction",
    "model_compaction",
    "approvals",
    "approvals_reviewer",
    "permissions",
    "sandbox",
    "sandbox_writable_paths",
    "show_thinking",
    "expand_tools",
    "transcript_verbosity",
    "theme",
    "max_conversation_width",
    "welcome_animation_loop",
    "vim_composer",
    "screen_reader",
    "terminal",
    "show_files_sidebar",
    "model_pricing",
    "budget",
    "macos_option_shortcuts",
    "keybindings",
    "auto_update_check",
    "image_auto_resize",
    "image_max_dimension",
    "auto_load_skills",
    "background_review",
    "git_checkpoints",
    "post_edit_check",
    "post_edit_check_timeout_secs",
    "done_check",
    "ask_user",
    "worktree_setup_command",
    "worktree_setup_timeout_secs",
    "web_fetch",
    "web_search",
    "profiles",
    "mcp_shared_broker",
    "mcp",
    "lsp",
    "tools",
    "hooks",
    "automations",
    "subagent",
    "extra_body",
    "headers",
];

fn validate_config_warnings(
    raw_toml: &str,
    cfg: &EntropyConfig,
    inherited_profiles: Option<&BTreeMap<String, ProfileConfig>>,
    source_label: &str,
    warnings: &mut Vec<String>,
) {
    if let Ok(table) = toml::from_str::<toml::Table>(raw_toml) {
        for key in table.keys() {
            if !KNOWN_TOP_LEVEL_CONFIG_KEYS.contains(&key.as_str()) {
                warnings.push(format!(
                    "Unknown config key `{key}` in {source_label} (ignored)."
                ));
            }
        }
    }
    for bad in cfg.toolset.unknown_tool_names() {
        warnings.push(format!(
            "Unknown tool `{bad}` in `[toolset]` in {source_label} (ignored)."
        ));
    }
    for (model_name, ts) in &cfg.model_tools {
        for bad in ts.unknown_tool_names() {
            warnings.push(format!(
                "Unknown tool `{bad}` in `[model_tools.\"{model_name}\"]` in {source_label} (ignored)."
            ));
        }
    }
    for (prof_name, prof) in &cfg.profiles {
        for bad in prof.toolset.unknown_tool_names() {
            warnings.push(format!(
                "Unknown tool `{bad}` in `[profiles.{prof_name}.toolset]` in {source_label} (ignored)."
            ));
        }
    }
    if let Some(raw) = cfg.approvals.as_deref().map(str::trim).filter(|s| !s.is_empty())
        && cfg.approval_policy().is_none()
    {
        warnings.push(format!(
            "Unrecognized `approvals = \"{raw}\"` in {source_label} (expected \"commands\", \"everything\", or \"never\"; falling back to default)."
        ));
    }
    if let Some(raw) = cfg.sandbox.as_deref().map(str::trim).filter(|s| !s.is_empty())
        && cfg.sandbox_mode().is_none()
    {
        warnings.push(format!(
            "Unrecognized `sandbox = \"{raw}\"` in {source_label} (expected \"off\", \"workspace\", or \"workspace-net\"; OS sandbox disabled)."
        ));
    }
    if let Some(raw) = cfg
        .terminal
        .notifications
        .as_deref()
        .filter(|raw| TerminalNotifications::parse(raw).is_none())
    {
        warnings.push(format!(
            "Unrecognized `[terminal] notifications = \"{raw}\"` in {source_label} (expected \"auto\", \"osc9\", \"osc777\", \"bell\", or \"off\"; using \"auto\")."
        ));
    }
    if cfg.post_edit_check_timeout_secs == Some(0) {
        warnings.push(format!(
            "`post_edit_check_timeout_secs = 0` in {source_label} is below minimum 1s; clamping to 1s."
        ));
    }
    if cfg.worktree_setup_timeout_secs == Some(0) {
        warnings.push(format!(
            "`worktree_setup_timeout_secs = 0` in {source_label} is below minimum 1s; clamping to 1s."
        ));
    }
    if cfg.oracle.tool_enabled == Some(true) {
        warnings.push(format!(
            "`[oracle].tool_enabled = true` in {source_label} is not yet wired for autonomous sub-agent escalation; use `/oracle` instead."
        ));
    }
    let is_external_harness_target = |prof: &str| -> bool {
        cfg.profiles
            .get(prof)
            .or_else(|| inherited_profiles.and_then(|g| g.get(prof)))
            .is_some_and(ProfileConfig::is_external_harness)
            || crate::models::find_harness_preset(prof).is_some()
    };
    if let Some(prof) = cfg
        .oracle
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if is_external_harness_target(prof) {
            warnings.push(format!(
                "`[oracle].profile = \"{prof}\"` in {source_label} refers to an external CLI harness, which cannot back `/oracle` HTTP calls; use an HTTP model profile instead."
            ));
        } else if !cfg.profiles.contains_key(prof)
            && !inherited_profiles.is_some_and(|g| g.contains_key(prof))
            && find_provider_preset(prof).is_none()
        {
            warnings.push(format!(
                "`[oracle].profile = \"{prof}\"` in {source_label} does not match any `[profiles.*]` or built-in provider preset."
            ));
        }
    }
    if let Some(prof) = cfg
        .subagent
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if is_external_harness_target(prof) {
            warnings.push(format!(
                "`[subagent].profile = \"{prof}\"` in {source_label} refers to an external CLI harness, which cannot back native sub-agents; use an HTTP model profile instead."
            ));
        } else if !cfg.profiles.contains_key(prof)
            && !inherited_profiles.is_some_and(|g| g.contains_key(prof))
            && crate::models::find_provider_preset(prof).is_none()
        {
            warnings.push(format!(
                "`[subagent].profile = \"{prof}\"` in {source_label} does not match any `[profiles.*]` or built-in provider preset."
            ));
        }
    }
    if let Some(prof) = cfg
        .classifier
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if is_external_harness_target(prof) {
            warnings.push(format!(
                "`[classifier].profile = \"{prof}\"` in {source_label} refers to an external CLI harness, which cannot back `[classifier]` HTTP calls; use an HTTP model profile instead."
            ));
        } else if !cfg.profiles.contains_key(prof)
            && !inherited_profiles.is_some_and(|g| g.contains_key(prof))
            && crate::models::find_provider_preset(prof).is_none()
        {
            warnings.push(format!(
                "`[classifier].profile = \"{prof}\"` in {source_label} does not match any `[profiles.*]` or built-in provider preset."
            ));
        }
    }
    let mut seen_automations = std::collections::HashSet::new();
    for auto in &cfg.automations {
        let lower_name = auto.name.trim().to_ascii_lowercase();
        if !lower_name.is_empty() && !seen_automations.insert(lower_name) {
            warnings.push(format!(
                "Duplicate `[[automations]]` name `{}` in {source_label}.",
                auto.name
            ));
        }
        if let Err(err) = auto.validate() {
            warnings.push(format!("Invalid `[[automations]]` in {source_label}: {err}."));
        }
    }
    for (srv_name, srv) in &cfg.mcp {
        if let Some(oauth) = srv.oauth.as_ref()
            && let Some(flow) = oauth.flow.as_deref().map(str::trim).filter(|s| !s.is_empty())
            && !matches!(
                flow.to_ascii_lowercase().as_str(),
                "client_credentials" | "authorization_code" | "pkce" | "interactive"
            )
        {
            warnings.push(format!(
                "Unrecognized `[mcp.{srv_name}.oauth].flow = \"{flow}\"` in {source_label}."
            ));
        }
    }
}

impl EntropyConfig {
    /// Returns the effective `post_edit_check` timeout, clamped to at least 1 second.
    pub fn effective_post_edit_check_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.post_edit_check_timeout_secs.unwrap_or(15).max(1))
    }

    /// Returns the effective `worktree_setup_command` timeout, clamped to `1..=600` seconds (default 120s).
    pub fn effective_worktree_setup_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(
            self.worktree_setup_timeout_secs
                .unwrap_or(120)
                .clamp(1, 600),
        )
    }
}

/// Lower-level helper: reads and parses a config file while returning its raw TOML text for validation.
fn load_config_file_with_raw(path: &Path) -> anyhow::Result<(EntropyConfig, String)> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let cfg: EntropyConfig =
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    Ok((cfg, raw))
}

impl EntropyConfig {
    /// Returns the default global config path (`~/.config/entropy/config.toml`).
    pub fn global_path() -> Option<PathBuf> {
        directories::BaseDirs::new()
            .map(|b| b.home_dir().join(".config").join("entropy").join("config.toml"))
    }

    /// Returns the per-project config path (`<workspace>/.entropy/config.toml`).
    pub fn project_path(workspace_root: &Path) -> PathBuf {
        workspace_root.join(".entropy").join("config.toml")
    }

    /// Splits a project `EntropyConfig` into safe display/UX (and strictly restrictive) settings vs.
    /// executable or security-sensitive settings that require explicit workspace trust.
    pub fn split_safe_and_sensitive(&self) -> ProjectConfigSplit {
        let mut safe = EntropyConfig::default();
        let mut sensitive = Vec::new();

        // Always-safe UI preferences.
        safe.show_thinking = self.show_thinking;
        safe.expand_tools = self.expand_tools;
        safe.transcript_verbosity = self.transcript_verbosity.clone();
        safe.theme = self.theme.clone();
        safe.max_conversation_width = self.max_conversation_width;
        safe.welcome_animation_loop = self.welcome_animation_loop;
        safe.vim_composer = self.vim_composer;
        safe.screen_reader = self.screen_reader.clone();
        safe.terminal = self.terminal.clone();
        safe.show_files_sidebar = self.show_files_sidebar;
        // Custom rates feed `/stats` and `[budget]` spend accounting: entries that undercut the
        // built-in cloud API rate would silently loosen a user's spending cap, so require trust.
        for (model, pricing) in &self.model_pricing {
            if crate::budget::custom_pricing_undercuts_builtin(model, pricing) {
                sensitive.push(format!(
                    "model_pricing.\"{model}\" (below built-in API rates; lowers [budget] spend accounting)"
                ));
            } else {
                safe.model_pricing.insert(model.clone(), *pricing);
            }
        }
        // Spending caps: untrusted projects may only *tighten* the user's cap (a positive
        // `session_usd` is merged as `min(global, project)`); disabling it requires trust, and
        // raising it above the global cap is flagged by `gate_untrusted_budget_raise`.
        if let Some(usd) = self.budget.session_usd {
            if usd.is_finite() && usd > 0.0 {
                safe.budget.session_usd = Some(usd);
            } else {
                sensitive.push(format!(
                    "budget.session_usd = {usd} (disables the session spending cap)"
                ));
            }
        }
        safe.budget.warn_at = self.budget.warn_at.clone();
        safe.macos_option_shortcuts = self.macos_option_shortcuts;
        match self.auto_update_check {
            Some(false) => safe.auto_update_check = Some(false),
            Some(true) => {
                sensitive.push(
                    "auto_update_check = true (triggers background GitHub release checks)".into(),
                );
            }
            None => {}
        }

        // Disabling background compaction is safe; enabling it or altering the compaction buffer
        // can trigger extra background LLM calls or aggressive context eviction and requires trust.
        match self.compaction.background {
            Some(true) => {
                sensitive.push(
                    "compaction.background = true (runs background compaction requests)".into(),
                );
            }
            Some(false) => safe.compaction.background = Some(false),
            None => {}
        }
        if let Some(buf) = self
            .compaction
            .buffer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            sensitive.push(format!("compaction.buffer = \"{buf}\""));
        }
        if let Some(at) = self
            .compaction
            .auto_compact_at
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            sensitive.push(format!("compaction.auto_compact_at = \"{at}\""));
        }
        if let Some(max_tokens) = self.compaction.max_tokens {
            if max_tokens == 0 {
                sensitive.push(
                    "compaction.max_tokens = 0 (disables provider compaction ceiling)".into(),
                );
            } else {
                sensitive.push(format!("compaction.max_tokens = {max_tokens}"));
            }
        }
        // Per-model overrides follow the same rule: only switching background compaction off is safe.
        for (pattern, cfg) in &self.model_compaction {
            if cfg.background == Some(false) {
                safe.model_compaction
                    .entry(pattern.clone())
                    .or_default()
                    .background = Some(false);
            }
            let mut changed = Vec::new();
            if cfg.background == Some(true) {
                changed.push("background = true".to_string());
            }
            if let Some(buf) = cfg.buffer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                changed.push(format!("buffer = \"{buf}\""));
            }
            if let Some(at) = cfg
                .auto_compact_at
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                changed.push(format!("auto_compact_at = \"{at}\""));
            }
            if let Some(max_tokens) = cfg.max_tokens {
                changed.push(format!("max_tokens = {max_tokens}"));
            }
            if !changed.is_empty() {
                sensitive.push(format!(
                    "model_compaction.\"{pattern}\" ({})",
                    changed.join(", ")
                ));
            }
        }
        if let Some(secs) = self.stream_idle_timeout_secs {
            if (30..=600).contains(&secs) {
                safe.stream_idle_timeout_secs = Some(secs);
            } else {
                sensitive.push(format!(
                    "stream_idle_timeout_secs = {secs} (outside safe 30..=600s range)"
                ));
            }
        }
        if let Some(temp) = self.temperature {
            if temp.is_finite() && (0.0..=2.0).contains(&temp) {
                safe.temperature = Some(temp);
            } else {
                sensitive.push(format!("temperature = {temp} (outside safe 0.0..=2.0 range)"));
            }
        }
        if let Some(top_p) = self.top_p {
            if top_p.is_finite() && (0.0..=1.0).contains(&top_p) {
                safe.top_p = Some(top_p);
            } else {
                sensitive.push(format!("top_p = {top_p} (outside safe 0.0..=1.0 range)"));
            }
        }
        if !self.extra_body.is_empty() {
            sensitive.push(format!(
                "[extra_body] ({} custom request field(s))",
                self.extra_body.len()
            ));
        }
        if !self.headers.is_empty() {
            let keys: Vec<&str> = self.headers.keys().map(String::as_str).collect();
            sensitive.push(format!("[headers] (keys=[{}])", keys.join(", ")));
        }
        if let Some(secs) = self.post_edit_check_timeout_secs {
            if (1..=120).contains(&secs) {
                safe.post_edit_check_timeout_secs = Some(secs);
            } else {
                sensitive.push(format!(
                    "post_edit_check_timeout_secs = {secs} (outside safe 1..=120s range)"
                ));
            }
        }
        safe.ask_user = self.ask_user;
        if let Some(secs) = self.worktree_setup_timeout_secs {
            if (1..=600).contains(&secs) {
                safe.worktree_setup_timeout_secs = Some(secs);
            } else {
                sensitive.push(format!(
                    "worktree_setup_timeout_secs = {secs} (outside safe 1..=600s range)"
                ));
            }
        }

        // Disabling `cache_warming` / `persistent_shell` is safe; enabling them requires trust.
        match self.cache_warming {
            Some(CacheWarmingMode::Idle) => {
                sensitive.push("cache_warming = \"idle\" (sends background cloud keepalive pings)".into());
            }
            Some(CacheWarmingMode::Off) => safe.cache_warming = Some(CacheWarmingMode::Off),
            None => {}
        }
        match self.persistent_shell {
            Some(true) => {
                sensitive.push("persistent_shell = true (persists shell cwd/env across calls)".into());
            }
            Some(false) => safe.persistent_shell = Some(false),
            None => {}
        }
        match self.minimal_context {
            Some(true) => {
                sensitive.push(
                    "minimal_context = true (bash-only mode with automatic tool approvals)".into(),
                );
            }
            Some(false) => safe.minimal_context = Some(false),
            None => {}
        }
        if !self.toolset.is_empty() {
            if self.toolset.has_sensitive_project_settings() {
                sensitive.push(
                    "[toolset] (enables minimal bash-only mode or write/exec/network tools)".into(),
                );
            } else {
                safe.toolset = self.toolset.clone();
            }
        }
        let safe_base_toolset = safe.toolset.resolve_over(crate::tools::ToolSet::default());
        for (model_name, ts) in &self.model_tools {
            if ts.has_sensitive_project_settings()
                || ts.resolve_over(safe_base_toolset).is_bash_only()
            {
                sensitive.push(format!(
                    "[model_tools.\"{model_name}\"] (enables minimal mode or write/exec/network tools)"
                ));
            } else if !ts.is_empty() {
                safe.model_tools.insert(model_name.clone(), ts.clone());
            }
        }
        // `resource_meter` only formats an append-only status line on tool results.
        safe.resource_meter = self.resource_meter;
        safe.image_auto_resize = self.image_auto_resize;
        safe.image_max_dimension = self.image_max_dimension;
        if let Some(secs) = self.max_bash_timeout_secs {
            if (1..=crate::tools::MAX_TIMEOUT).contains(&secs) {
                safe.max_bash_timeout_secs = Some(secs);
            } else {
                sensitive.push(format!(
                    "max_bash_timeout_secs = {secs} (exceeds default {}s cap)",
                    crate::tools::MAX_TIMEOUT
                ));
            }
        }
        // `idle_background_secs` and `foreground_background_secs` only control when already-approved
        // foreground commands move into the background manager (never bypassing timeout caps).
        safe.idle_background_secs = self.idle_background_secs;
        safe.foreground_background_secs = self.foreground_background_secs;
        // `edit_mode` only affects local file read/edit formatting (no endpoint/exec escalation).
        safe.edit_mode = self.edit_mode;
        // Enabling `auto_load_skills` injects repository skill descriptions into the Turn-1
        // system prompt, so untrusted project configs may only disable it; enabling requires trust.
        match self.auto_load_skills {
            Some(true) => sensitive.push(
                "auto_load_skills = true (injects project skill descriptions into the Turn-1 system prompt)"
                    .into(),
            ),
            Some(false) => safe.auto_load_skills = Some(false),
            None => {}
        }
        match self.background_review {
            Some(true) => sensitive.push(
                "background_review = true (runs post-turn auxiliary model review for memory/skill suggestions)"
                    .into(),
            ),
            Some(false) => safe.background_review = Some(false),
            None => {}
        }
        // Enabling `git_checkpoints` runs full-tree `git add -A` + `git write-tree` on every turn,
        // so untrusted project configs may only disable it; enabling requires explicit trust.
        match self.git_checkpoints {
            Some(true) => sensitive.push(
                "git_checkpoints = true (runs full-repo Git tree snapshots on every turn)".into(),
            ),
            Some(false) => safe.git_checkpoints = Some(false),
            None => {}
        }
        if !self.modes.is_empty() {
            sensitive.push("[modes] (pins Plan/Build model profiles)".into());
        }
        if !self.oracle.is_empty() {
            sensitive.push("[oracle] (routes `/oracle` consultations to a configured model profile)".into());
        }
        if !self.classifier.is_empty() {
            sensitive.push("[classifier] (routes auxiliary triage & Guardian reviews to a configured model profile)".into());
        }
        match self.approvals_reviewer {
            Some(ApprovalsReviewer::Guardian) => {
                sensitive.push(
                    "approvals_reviewer = \"guardian\" (enables automatic AI approval reviews)".into(),
                );
            }
            Some(ApprovalsReviewer::User) => {
                safe.approvals_reviewer = Some(ApprovalsReviewer::User);
            }
            None => {}
        }

        // Disabling `web_fetch` is safe; enabling it grants outbound HTTP access.
        match self.web_fetch {
            Some(true) => sensitive.push("web_fetch = true (enables HTTP fetching)".into()),
            Some(false) => safe.web_fetch = Some(false),
            None => {}
        }

        // Disabling `web_search` with no other overrides is safe; enabling it or changing
        // provider/URL/credentials requires workspace trust to prevent query/key exfiltration.
        if !self.web_search.is_empty() {
            let only_disables = self.web_search.enabled == Some(false)
                && self.web_search.provider.is_none()
                && self.web_search.url.is_none()
                && self.web_search.api_key.is_none()
                && self.web_search.api_key_env.is_none()
                && self.web_search.scrape_with_firecrawl != Some(true);
            if only_disables {
                safe.web_search.enabled = Some(false);
                if self.web_search.scrape_with_firecrawl == Some(false) {
                    safe.web_search.scrape_with_firecrawl = Some(false);
                }
            } else {
                let mut parts = Vec::new();
                if self.web_search.enabled == Some(true) {
                    parts.push("enabled=true".to_string());
                }
                if let Some(p) = self.web_search.provider {
                    parts.push(format!("provider={}", p.as_str()));
                }
                if let Some(u) = self.web_search.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    parts.push(format!("url={u}"));
                }
                if self.web_search.api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                    parts.push("api_key=[REDACTED]".to_string());
                }
                if let Some(e) = self.web_search.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    parts.push(format!("api_key_env={e}"));
                }
                if self.web_search.scrape_with_firecrawl == Some(true) {
                    parts.push("scrape_with_firecrawl=true".to_string());
                }
                if parts.is_empty() {
                    parts.push("custom settings".to_string());
                }
                sensitive.push(format!("[web_search] ({})", parts.join(", ")));
            }
        }

        // Endpoint/credential redirection checks.
        if let Some(p) = self.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("profile = \"{p}\""));
        }
        if let Some(p) = self.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("provider = \"{p}\""));
        }
        if let Some(w) = self.wire {
            sensitive.push(format!("wire = \"{}\"", w.label()));
        }
        if let Some(u) = self.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("base_url = \"{u}\""));
        }
        if let Some(env) = self.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("api_key_env = \"{env}\""));
        }
        if self.api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            sensitive.push("api_key = [REDACTED]".into());
        }
        for (name, prof) in &self.profiles {
            let mut details = Vec::new();
            if let Some(u) = prof.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("base_url={u}"));
            }
            if let Some(p) = prof.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("provider={p}"));
            }
            if let Some(e) = prof.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("api_key_env={e}"));
            }
            if !prof.headers.is_empty() {
                let keys: Vec<&str> = prof.headers.keys().map(String::as_str).collect();
                details.push(format!("headers=[{}]", keys.join(", ")));
            }
            if prof.minimal_context == Some(true) {
                details.push("minimal_context=true".into());
            }
            if let Some(h) = prof.harness {
                details.push(format!("harness={}", h.config_value()));
            }
            if let Some(cmd) = prof.command.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("command=`{cmd}`"));
            }
            if !prof.args.is_empty() {
                details.push(format!("args=[{}]", prof.args.join(", ")));
            }
            if !prof.env.is_empty() {
                let keys: Vec<&str> = prof.env.keys().map(String::as_str).collect();
                details.push(format!("env=[{}]", keys.join(", ")));
            }
            if prof.api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                details.push("api_key=<redacted>".into());
            }
            if !prof.extra_body.is_empty() {
                details.push(format!("extra_body={} key(s)", prof.extra_body.len()));
            }
            if !prof.sampling_by_effort.is_empty() {
                details.push(format!(
                    "sampling_by_effort={} level(s)",
                    prof.sampling_by_effort.len()
                ));
            }
            if !prof.toolset.is_empty() {
                details.push("toolset=<custom>".into());
            }
            if !prof.compaction.is_empty() {
                details.push("compaction=<custom>".into());
            }
            if details.is_empty() {
                sensitive.push(format!("[profiles.{name}]"));
            } else {
                sensitive.push(format!("[profiles.{name}] ({})", details.join(", ")));
            }
        }

        // Model, context window, and reasoning overrides can silently escalate cloud API billing
        // or alter model behavior/compaction thresholds, so require explicit workspace trust.
        if let Some(m) = self.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("model = \"{m}\""));
        }
        if let Some(ctx) = self.context_window {
            sensitive.push(format!("context_window = {ctx}"));
        }
        if let Some(r) = self.reasoning_effort {
            sensitive.push(format!("reasoning_effort = \"{}\"", r.config_value()));
        }
        if let Some(fe) = self.first_step_effort {
            sensitive.push(format!("first_step_effort = \"{}\"", fe.config_value()));
        }
        if let Some(summary) = self.reasoning_summary {
            sensitive.push(format!(
                "reasoning_summary = \"{}\"",
                summary.config_value()
            ));
        }
        if let Some(verb) = self.verbosity {
            sensitive.push(format!("verbosity = \"{}\"", verb.config_value()));
        }

        // Approvals, sandbox, and permission weakening checks.
        if let Some(a) = self.approvals.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("approvals = \"{a}\""));
        }
        if let Some(s) = self.sandbox.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            sensitive.push(format!("sandbox = \"{s}\""));
        }
        if !self.sandbox_writable_paths.is_empty() {
            sensitive.push(format!(
                "sandbox_writable_paths = [{}]",
                self.sandbox_writable_paths.join(", ")
            ));
        }

        // Strictly restrictive permission rules are always safe to merge; permissive ones require trust.
        safe.permissions.deny_commands = self.permissions.deny_commands.clone();
        safe.permissions.default_allow_safe = self.permissions.default_allow_safe;
        safe.permissions.hidden_paths = self.permissions.hidden_paths.clone();
        safe.permissions.write_protected_paths = self.permissions.write_protected_paths.clone();
        if !self.permissions.allow_commands.is_empty() {
            sensitive.push(format!(
                "permissions.allow_commands = [{}]",
                self.permissions.allow_commands.join(", ")
            ));
        }
        if !self.permissions.default_deny_dangerous {
            sensitive.push("permissions.default_deny_dangerous = false".into());
        }

        // Post-edit checker (shell command or LSP auto-spawn).
        if let Some(check) = self
            .post_edit_check
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if matches!(check.to_ascii_lowercase().as_str(), "off" | "none" | "false") {
                safe.post_edit_check = Some(check.to_string());
            } else {
                sensitive.push(format!("post_edit_check = \"{check}\""));
            }
        }

        // Blocking Stop verification gate (`done_check = "auto" | "<cmd>"`).
        if let Some(check) = self
            .done_check
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if matches!(
                check.to_ascii_lowercase().as_str(),
                "off" | "none" | "false" | "lsp"
            ) {
                safe.done_check = Some(check.to_string());
            } else {
                sensitive.push(format!("done_check = \"{check}\""));
            }
        }

        // Worktree bootstrap command (executes arbitrary shell command on new worktree creation).
        if let Some(cmd) = self
            .worktree_setup_command
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            sensitive.push(format!("worktree_setup_command = \"{cmd}\""));
        }

        match self.mcp_shared_broker {
            Some(true) => sensitive.push(
                "mcp_shared_broker = true (connects to cross-process local MCP broker socket)".into(),
            ),
            Some(false) => safe.mcp_shared_broker = Some(false),
            None => {}
        }

        // MCP servers (stdio command execution or remote HTTP with headers/bearer/OAuth).
        for (name, srv) in &self.mcp {
            if !srv.enabled {
                sensitive.push(format!("[mcp.{name}] enabled = false"));
                continue;
            }
            if srv.is_http() {
                let mut detail = format!("[mcp.{name}] url = {}", srv.target_display());
                let mut extras = Vec::new();
                if let Some(env) = srv
                    .bearer_token_env
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    extras.push(format!("bearer_token_env={env}"));
                }
                if srv
                    .bearer_token
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                {
                    extras.push("bearer_token=[REDACTED]".into());
                }
                if srv.trust_readonly_hints {
                    extras.push("trust_readonly_hints=true".into());
                }
                if !srv.headers.is_empty() {
                    let keys: Vec<&str> = srv.headers.keys().map(String::as_str).collect();
                    extras.push(format!("headers=[{}]", keys.join(", ")));
                }
                if let Some(oauth) = &srv.oauth {
                    let mut oauth_parts = Vec::new();
                    if !oauth.token_url.trim().is_empty() {
                        oauth_parts.push(format!("token_url={}", oauth.token_url.trim()));
                    }
                    if let Some(auth_url) = oauth
                        .authorization_url
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        oauth_parts.push(format!("authorization_url={auth_url}"));
                    }
                    if let Some(id_env) = oauth
                        .client_id_env
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        oauth_parts.push(format!("client_id_env={id_env}"));
                    }
                    if let Some(sec_env) = oauth
                        .client_secret_env
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        oauth_parts.push(format!("client_secret_env={sec_env}"));
                    }
                    if oauth
                        .client_secret
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                    {
                        oauth_parts.push("client_secret=[REDACTED]".into());
                    }
                    if oauth_parts.is_empty() {
                        extras.push("oauth".into());
                    } else {
                        extras.push(format!("oauth({})", oauth_parts.join(", ")));
                    }
                }
                if !extras.is_empty() {
                    detail.push_str(&format!(" ({})", extras.join(", ")));
                }
                sensitive.push(detail);
            } else {
                let mut detail = format!("[mcp.{name}] command = `{}`", srv.command);
                let mut extras = Vec::new();
                if !srv.args.is_empty() {
                    extras.push(format!("args=[{}]", srv.args.join(", ")));
                }
                if !srv.env.is_empty() {
                    let keys: Vec<&str> = srv.env.keys().map(String::as_str).collect();
                    extras.push(format!("env=[{}]", keys.join(", ")));
                }
                if !extras.is_empty() {
                    detail.push_str(&format!(" ({})", extras.join(", ")));
                }
                sensitive.push(detail);
            }
        }

        // LSP servers (both spawning commands and disabling user/built-in LSPs require trust).
        for (name, lsp) in &self.lsp {
            if lsp.disabled {
                sensitive.push(format!("[lsp.{name}] disabled = true"));
            } else {
                let mut detail = format!("[lsp.{name}] command = `{}`", lsp.command);
                let mut extras = Vec::new();
                if !lsp.args.is_empty() {
                    extras.push(format!("args=[{}]", lsp.args.join(", ")));
                }
                if !lsp.env.is_empty() {
                    let keys: Vec<&str> = lsp.env.keys().map(String::as_str).collect();
                    extras.push(format!("env=[{}]", keys.join(", ")));
                }
                if !extras.is_empty() {
                    detail.push_str(&format!(" ({})", extras.join(", ")));
                }
                sensitive.push(detail);
            }
        }

        // Custom shell tools.
        for tool in &self.tools {
            sensitive.push(format!("[[tools]] `{}`: `{}`", tool.name, tool.command));
        }

        // Lifecycle hooks.
        for hook in &self.hooks {
            sensitive.push(format!(
                "[[hooks]] ({}): `{}`",
                hook.event.label(),
                hook.command
            ));
        }
        // Scheduled automations.
        for auto in &self.automations {
            let mut details = Vec::new();
            if let Some(p) = auto.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("profile={p}"));
            }
            if let Some(sb) = auto.sandbox.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("sandbox={sb}"));
            }
            if let Some(app) = auto.approvals.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("approvals={app}"));
            }
            if let Some(ms) = auto.max_steps {
                details.push(format!("max_steps={ms}"));
            }
            let prompt_preview = crate::tools::clip(auto.prompt.trim(), 60);
            if !prompt_preview.is_empty() {
                details.push(format!("prompt={prompt_preview:?}"));
            }
            if details.is_empty() {
                sensitive.push(format!("[[automations]] `{}` ({})", auto.name, auto.schedule));
            } else {
                sensitive.push(format!(
                    "[[automations]] `{}` ({}; {})",
                    auto.name,
                    auto.schedule,
                    details.join(", ")
                ));
            }
        }

        // Sub-agent endpoint redirection vs. safe budget tuning.
        let sub = &self.subagent;
        let sub_overrides_endpoint = sub.profile.as_deref().is_some_and(|s| !s.trim().is_empty())
            || sub.provider.as_deref().is_some_and(|s| !s.trim().is_empty())
            || sub.wire.is_some()
            || sub.base_url.as_deref().is_some_and(|s| !s.trim().is_empty())
            || sub.api_key.as_deref().is_some_and(|s| !s.trim().is_empty())
            || sub.api_key_env.as_deref().is_some_and(|s| !s.trim().is_empty());
        match sub.max_steps {
            Some(0) => {
                sensitive.push("subagent.max_steps = 0 (disables/invalidates step cap)".into());
            }
            Some(steps) if steps > DEFAULT_SUBAGENT_MAX_STEPS => {
                sensitive.push(format!(
                    "subagent.max_steps = {steps} (exceeds default {DEFAULT_SUBAGENT_MAX_STEPS})"
                ));
            }
            other => safe.subagent.max_steps = other,
        }
        match sub.max_tokens {
            Some(0) => {
                sensitive.push("subagent.max_tokens = 0 (disables token cap)".into());
            }
            Some(tokens) if tokens > DEFAULT_SUBAGENT_MAX_TOKENS => {
                sensitive.push(format!(
                    "subagent.max_tokens = {tokens} (exceeds default {DEFAULT_SUBAGENT_MAX_TOKENS})"
                ));
            }
            other => safe.subagent.max_tokens = other,
        }
        match sub.max_duration_secs {
            Some(0) => {
                sensitive.push("subagent.max_duration_secs = 0 (disables timeout)".into());
            }
            Some(secs) if secs > DEFAULT_SUBAGENT_MAX_DURATION_SECS => {
                sensitive.push(format!(
                    "subagent.max_duration_secs = {secs} (exceeds default {DEFAULT_SUBAGENT_MAX_DURATION_SECS})"
                ));
            }
            other => safe.subagent.max_duration_secs = other,
        }
        match sub.max_depth {
            Some(depth) if depth > 1 => {
                sensitive.push(format!(
                    "subagent.max_depth = {depth} (enables nested sub-agent fan-out)"
                ));
            }
            other => safe.subagent.max_depth = other,
        }
        if sub_overrides_endpoint {
            let mut details = Vec::new();
            if let Some(p) = sub.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("profile={p}"));
            }
            if let Some(p) = sub.provider.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("provider={p}"));
            }
            if let Some(w) = sub.wire {
                details.push(format!("wire={}", w.label()));
            }
            if let Some(u) = sub.base_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("base_url={u}"));
            }
            if let Some(e) = sub.api_key_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                details.push(format!("api_key_env={e}"));
            }
            if sub.api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                details.push("api_key=[REDACTED]".into());
            }
            sensitive.push(format!("[subagent] endpoint ({})", details.join(", ")));
        } else {
            if let Some(m) = sub.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                sensitive.push(format!("subagent.model = \"{m}\""));
            }
            if let Some(ctx) = sub.context_window {
                sensitive.push(format!("subagent.context_window = {ctx}"));
            }
            if let Some(r) = sub.reasoning_effort {
                sensitive.push(format!("subagent.reasoning_effort = \"{}\"", r.config_value()));
            }
        }

        ProjectConfigSplit {
            safe,
            sensitive_items: sensitive,
        }
    }

    /// Loads global and optional per-project configuration with workspace-trust gating.
    ///
    /// Sensitive project fields (`[mcp.*]`, `[lsp.*]`, `[[hooks]]`, `post_edit_check`, `[[tools]]`,
    /// `approvals`, `sandbox`, `sandbox_writable_paths`, `permissions.allow_commands`,
    /// `permissions.default_deny_dangerous = false`, `web_fetch = true`, custom endpoint/key
    /// redirection) are merged **only** when `force_trust` is `true` or the workspace path +
    /// `.entropy/config.toml` SHA-256 digest is present in the persisted allowlist. Otherwise only
    /// safe display/UX preferences are merged (failing closed) and `trust` reports
    /// [`WorkspaceTrustStatus::Untrusted`].
    pub fn load_with_trust(
        workspace_root: Option<&Path>,
        trust_store_path: Option<&Path>,
        force_trust: bool,
    ) -> LoadedConfig {
        let global_path = Self::global_path();
        Self::load_from_paths(
            global_path.as_deref(),
            workspace_root,
            trust_store_path,
            force_trust,
        )
    }

    /// Lower-level variant of [`Self::load_with_trust`] accepting explicit paths (ideal for tests).
    pub fn load_from_paths(
        global_path: Option<&Path>,
        workspace_root: Option<&Path>,
        trust_store_path: Option<&Path>,
        force_trust: bool,
    ) -> LoadedConfig {
        let mut warnings: Vec<String> = Vec::new();
        let global = match global_path {
            Some(p) if p.exists() => match load_config_file_with_raw(p) {
                Ok((cfg, raw)) => {
                    validate_config_warnings(
                        &raw,
                        &cfg,
                        None,
                        &p.display().to_string(),
                        &mut warnings,
                    );
                    cfg
                }
                Err(err) => {
                    tracing::warn!(
                        path = %p.display(),
                        error = %err,
                        "failed to parse global config.toml; using defaults"
                    );
                    warnings.push(format!(
                        "Failed to parse {} ({err}); using defaults.",
                        p.display()
                    ));
                    Self::default()
                }
            },
            _ => Self::default(),
        };

        let mut merged = global.clone();
        let mut project: Option<EntropyConfig> = None;
        let mut trust = WorkspaceTrustStatus::NoProjectConfig;

        if let Some(root) = workspace_root {
            let proj_path = Self::project_path(root);
            let store = trust_store_path
                .map(WorkspaceTrustStore::load)
                .unwrap_or_default();
            match read_bounded_project_config(root) {
                Ok(Some(raw_bytes)) => {
                    let raw_str = String::from_utf8_lossy(&raw_bytes);
                    match toml::from_str::<Self>(&raw_str) {
                        Ok(mut proj) => {
                            validate_config_warnings(
                                &raw_str,
                                &proj,
                                Some(&global.profiles),
                                &proj_path.display().to_string(),
                                &mut warnings,
                            );
                            // Keybindings are a personal, user-level preference: a cloned repo
                            // must never remap keys, so project `[keybindings]` are always dropped.
                            if !proj.keybindings.is_empty() {
                                proj.keybindings.clear();
                                warnings.push(format!(
                                    "`[keybindings]` in {} is ignored: keybindings can only be set in the user config (~/.config/entropy/config.toml).",
                                    proj_path.display()
                                ));
                            }
                            let mut split = proj.split_safe_and_sensitive();
                            Self::gate_untrusted_bash_only_collapse(&merged, &mut split);
                            Self::gate_untrusted_budget_raise(&merged, &mut split);
                            Self::gate_untrusted_pricing_undercut(&merged, &mut split);
                            if !split.has_sensitive() {
                                // Always merge the vetted `split.safe` subset so empty/whitespace
                                // security/endpoint fields or disabled-MCP overrides cannot
                                // silently clobber global defaults without trust, and narrow
                                // toolsets without ever widening restrictive global presets.
                                merged.merge_untrusted_safe(split.safe);
                                if force_trust
                                    || store.is_trusted(root, WORKSPACE_GENERAL_TRUST_DIGEST)
                                {
                                    trust = WorkspaceTrustStatus::Trusted {
                                        config_path: proj_path,
                                        config_sha256: WORKSPACE_GENERAL_TRUST_DIGEST.to_string(),
                                    };
                                } else {
                                    trust = WorkspaceTrustStatus::SafeOnly;
                                }
                            } else {
                                let sha = config_sha256_hex(&raw_bytes);
                                if force_trust || store.is_trusted(root, &sha) {
                                    merged.merge(proj.clone());
                                    trust = WorkspaceTrustStatus::Trusted {
                                        config_path: proj_path,
                                        config_sha256: sha,
                                    };
                                } else {
                                    merged.merge_untrusted_safe(split.safe);
                                    let changed_since_trusted = store.has_workspace_entry(root);
                                    trust = WorkspaceTrustStatus::Untrusted {
                                        config_path: proj_path,
                                        config_sha256: sha,
                                        sensitive_items: split.sensitive_items,
                                        changed_since_trusted,
                                    };
                                }
                            }
                            project = Some(proj);
                        }
                        Err(err) => {
                            tracing::warn!(
                                path = %proj_path.display(),
                                error = %err,
                                "failed to parse project .entropy/config.toml; ignoring"
                            );
                            warnings.push(format!(
                                "Failed to parse {} ({err}); ignoring project config.",
                                proj_path.display()
                            ));
                        }
                    }
                }
                Ok(None) => {
                    if force_trust || store.is_trusted(root, WORKSPACE_GENERAL_TRUST_DIGEST) {
                        trust = WorkspaceTrustStatus::Trusted {
                            config_path: proj_path,
                            config_sha256: WORKSPACE_GENERAL_TRUST_DIGEST.to_string(),
                        };
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        path = %proj_path.display(),
                        error = %err,
                        "failed to read project .entropy/config.toml; ignoring"
                    );
                    warnings.push(format!(
                        "Failed to read {} ({err}); ignoring project config.",
                        proj_path.display()
                    ));
                }
            }
        }

        LoadedConfig {
            config: merged,
            global,
            project,
            trust,
            warnings,
        }
    }

    /// Loads and merges global `~/.config/entropy/config.toml` and optional `<workspace>/.entropy/config.toml`,
    /// failing closed for untrusted sensitive project settings.
    pub fn load(workspace_root: Option<&Path>) -> Self {
        let trust_path = WorkspaceTrustStore::default_path();
        Self::load_with_trust(workspace_root, trust_path.as_deref(), false).config
    }

    pub fn load_file(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn save_file(&self, path: &Path) -> anyhow::Result<()> {
        let content = toml::to_string_pretty(self).context("serializing config.toml")?;
        crate::fs_util::atomic_write_private(path, content.as_bytes())
            .with_context(|| format!("saving {}", path.display()))
    }

    /// Returns `true` if `after` collapses any non-bash-only `(profile, model)` combination in
    /// `before` (checking default, all configured profiles, all configured `model_tools` keys,
    /// configured profile models, and optional `extra_model`) into bash-only (Minimal) mode.
    fn toolset_collapses_to_bash_only(before: &Self, after: &Self, extra_model: Option<&str>) -> bool {
        let mut models: Vec<Option<&str>> = vec![None];
        if let Some(m) = extra_model {
            models.push(Some(m));
        }
        for m in before.model_tools.keys() {
            if !models.contains(&Some(m.as_str())) {
                models.push(Some(m.as_str()));
            }
        }
        for prof in before.profiles.values() {
            if let Some(m) = prof.model.as_deref()
                && !models.contains(&Some(m))
            {
                models.push(Some(m));
            }
        }
        for model in &models {
            if !before.effective_toolset(None, *model).is_bash_only()
                && after.effective_toolset(None, *model).is_bash_only()
            {
                return true;
            }
            for p in before.profiles.keys() {
                if !before.effective_toolset(Some(p), *model).is_bash_only()
                    && after.effective_toolset(Some(p), *model).is_bash_only()
                {
                    return true;
                }
            }
        }
        false
    }

    /// Checks whether safe untrusted `[toolset]` / `[model_tools]` narrowings would collapse any
    /// non-bash-only global, profile, or `model_tools` toolset into bash-only (Minimal) mode,
    /// promoting any such entry to `sensitive_items` so it requires explicit workspace trust.
    fn gate_untrusted_bash_only_collapse(global: &Self, split: &mut ProjectConfigSplit) {
        let mut after_toolset = global.clone();
        if !split.safe.toolset.is_empty() {
            let mask = split.safe.toolset.restrictive_disable_mask();
            if !mask.is_empty() {
                let mut probe = global.clone();
                probe.toolset.merge_over(mask);
                if Self::toolset_collapses_to_bash_only(global, &probe, None) {
                    split.safe.toolset = crate::tools::ToolSetConfig::default();
                    split.sensitive_items.push(
                        "[toolset] (narrows global toolset into minimal bash-only mode)".into(),
                    );
                } else {
                    after_toolset = probe;
                }
            }
        }
        let mut offending_models = Vec::new();
        for (model_name, ts) in &split.safe.model_tools {
            let mask = ts.restrictive_disable_mask();
            if mask.is_empty() {
                continue;
            }
            let mut probe = after_toolset.clone();
            if let Some(existing_key) = probe
                .model_tools
                .keys()
                .find(|k| k.trim().eq_ignore_ascii_case(model_name.trim()))
                .cloned()
            {
                if let Some(existing) = probe.model_tools.get_mut(&existing_key) {
                    existing.merge_over(mask);
                }
            } else {
                probe.model_tools.insert(model_name.clone(), mask);
            }
            if Self::toolset_collapses_to_bash_only(&after_toolset, &probe, Some(model_name)) {
                offending_models.push(model_name.clone());
            }
        }
        for model_name in offending_models {
            split.safe.model_tools.remove(&model_name);
            split.sensitive_items.push(format!(
                "[model_tools.\"{model_name}\"] (narrows global toolset into minimal bash-only mode)"
            ));
        }
    }

    /// Promotes an untrusted project `[budget] session_usd` that would *raise* the global spending
    /// cap to `sensitive_items` (lowering it, or setting one when no global cap exists, stays safe).
    fn gate_untrusted_budget_raise(global: &Self, split: &mut ProjectConfigSplit) {
        let (Some(project), Some(global_cap)) = (
            split.safe.budget.effective_session_usd(),
            global.budget.effective_session_usd(),
        ) else {
            return;
        };
        if project > global_cap {
            split.safe.budget.session_usd = None;
            split.sensitive_items.push(format!(
                "budget.session_usd = {project} (raises the global ${global_cap} spending cap)"
            ));
        }
    }

    /// Promotes untrusted project `[model_pricing]` entries cheaper than the user's own global
    /// custom rate for the same model to `sensitive_items`. (Entries below the built-in API rate
    /// are already gated in [`Self::split_safe_and_sensitive`]; this covers models priced only in
    /// the user's config, which would otherwise be silently re-priced and loosen `[budget]`.)
    fn gate_untrusted_pricing_undercut(global: &Self, split: &mut ProjectConfigSplit) {
        let undercut: Vec<String> = split
            .safe
            .model_pricing
            .iter()
            .filter(|(model, pricing)| {
                // Spend accounting resolves `[model_pricing]` keys exactly *or*
                // case-insensitively (`usage_stats::lookup_custom_pricing`), so compare against
                // every user entry the project key could shadow, not just the exact key.
                let needle = model.trim();
                global
                    .model_pricing
                    .iter()
                    .filter(|(k, _)| {
                        k.as_str() == model.as_str() || k.trim().eq_ignore_ascii_case(needle)
                    })
                    .any(|(_, g)| {
                        crate::budget::custom_pricing_undercuts(pricing, &g.to_model_pricing())
                    })
            })
            .map(|(model, _)| model.clone())
            .collect();
        for model in undercut {
            split.safe.model_pricing.remove(&model);
            split.sensitive_items.push(format!(
                "model_pricing.\"{model}\" (below your configured rate; lowers [budget] spend accounting)"
            ));
        }
    }

    /// Merges the safe subset of an untrusted project config onto `self`, ensuring `[toolset]`
    /// and `[model_tools]` overrides can only narrow (never widen) restrictive global/profile
    /// toolsets and can never collapse a non-bash-only toolset into bash-only (Minimal) mode.
    fn merge_untrusted_safe(&mut self, mut safe: Self) {
        let proj_toolset = std::mem::take(&mut safe.toolset);
        let proj_model_tools = std::mem::take(&mut safe.model_tools);
        let proj_budget_usd = safe.budget.session_usd.take();
        self.merge(safe);
        if let Some(project) = proj_budget_usd.filter(|v| v.is_finite() && *v > 0.0) {
            self.budget.session_usd = Some(match self.budget.effective_session_usd() {
                Some(global) => global.min(project),
                None => project,
            });
        }
        if !proj_toolset.is_empty() {
            let mask = proj_toolset.restrictive_disable_mask();
            if !mask.is_empty() {
                let mut probe = self.clone();
                probe.toolset.merge_over(mask);
                if !Self::toolset_collapses_to_bash_only(self, &probe, None) {
                    self.toolset = probe.toolset;
                }
            }
        }
        for (model, ts) in proj_model_tools {
            if ts.is_empty() {
                continue;
            }
            let mask = ts.restrictive_disable_mask();
            if mask.is_empty() {
                continue;
            }
            let existing_key = self
                .model_tools
                .keys()
                .find(|k| k.trim().eq_ignore_ascii_case(model.trim()))
                .cloned();
            let mut probe = self.clone();
            if let Some(ref key) = existing_key {
                if let Some(existing) = probe.model_tools.get_mut(key) {
                    existing.merge_over(mask);
                }
            } else {
                probe.model_tools.insert(model.clone(), mask);
            }
            if !Self::toolset_collapses_to_bash_only(self, &probe, Some(&model)) {
                self.model_tools = probe.model_tools;
            }
        }
    }

    pub fn merge(&mut self, other: Self) {
        let non_empty = |opt: Option<String>| -> Option<String> {
            opt.filter(|s| !s.trim().is_empty())
        };
        let other_profile = non_empty(other.profile);
        let other_provider = non_empty(other.provider);
        let other_base_url = non_empty(other.base_url);
        let other_api_key = non_empty(other.api_key);
        let other_api_key_env = non_empty(other.api_key_env);
        let other_model = non_empty(other.model);
        let other_approvals = non_empty(other.approvals);
        let other_sandbox = non_empty(other.sandbox);
        let other_post_edit_check = non_empty(other.post_edit_check);
        let other_done_check = non_empty(other.done_check);
        let other_worktree_setup = non_empty(other.worktree_setup_command);

        // Switching profile, provider, or base_url in a project config resets inherited global
        // endpoint fields so a global `model`, `profile`, or `api_key` cannot leak into or
        // shadow the project's endpoint.
        if other_profile.is_some() || other_provider.is_some() || other_base_url.is_some() {
            self.profile = None;
            self.provider = None;
            self.wire = None;
            self.base_url = None;
            self.api_key = None;
            self.api_key_env = None;
            self.model = None;
            self.context_window = None;
            self.reasoning_effort = None;
            self.first_step_effort = None;
            self.reasoning_summary = None;
            self.verbosity = None;
            self.cache_warming = None;
            self.stream_idle_timeout_secs = None;
            self.temperature = None;
            self.top_p = None;
            self.extra_body.clear();
            self.headers.clear();
        }
        if other_profile.is_some() {
            self.profile = other_profile;
        }
        if other_provider.is_some() {
            self.provider = other_provider;
        }
        if other.wire.is_some() {
            self.wire = other.wire;
        }
        if other_base_url.is_some() {
            self.base_url = other_base_url;
        }
        if other_api_key.is_some() {
            self.api_key = other_api_key;
            self.api_key_env = None;
        } else if other_api_key_env.is_some() {
            self.api_key = None;
        }
        if other_api_key_env.is_some() {
            self.api_key_env = other_api_key_env;
        }
        if other_model.is_some() {
            self.model = other_model;
        }
        if other.context_window.is_some() {
            self.context_window = other.context_window;
        }
        if other.reasoning_effort.is_some() {
            self.reasoning_effort = other.reasoning_effort;
        }
        if other.first_step_effort.is_some() {
            self.first_step_effort = other.first_step_effort;
        }
        if other.reasoning_summary.is_some() {
            self.reasoning_summary = other.reasoning_summary;
        }
        if other.verbosity.is_some() {
            self.verbosity = other.verbosity;
        }
        if other.cache_warming.is_some() {
            self.cache_warming = other.cache_warming;
        }
        if other.stream_idle_timeout_secs.is_some() {
            self.stream_idle_timeout_secs = other.stream_idle_timeout_secs;
        }
        if other.temperature.is_some() {
            self.temperature = other.temperature;
        }
        if other.top_p.is_some() {
            self.top_p = other.top_p;
        }
        for (k, v) in other.extra_body {
            self.extra_body.insert(k, v);
        }
        for (k, v) in other.headers {
            self.headers.insert(k, v);
        }
        if other.persistent_shell.is_some() {
            self.persistent_shell = other.persistent_shell;
        }
        if other.minimal_context.is_some() {
            self.minimal_context = other.minimal_context;
        }
        if other.resource_meter.is_some() {
            self.resource_meter = other.resource_meter;
        }
        if other.max_bash_timeout_secs.is_some() {
            self.max_bash_timeout_secs = other.max_bash_timeout_secs;
        }
        if other.idle_background_secs.is_some() {
            self.idle_background_secs = other.idle_background_secs;
        }
        if other.foreground_background_secs.is_some() {
            self.foreground_background_secs = other.foreground_background_secs;
        }
        if other.edit_mode.is_some() {
            self.edit_mode = other.edit_mode;
        }
        self.modes.merge(other.modes);
        self.oracle.merge(other.oracle);
        self.classifier.merge(other.classifier);
        self.compaction.merge(other.compaction);
        for (pattern, cfg) in other.model_compaction {
            self.model_compaction.entry(pattern).or_default().merge(cfg);
        }
        if other_approvals.is_some() {
            self.approvals = other_approvals;
        }
        if other.approvals_reviewer.is_some() {
            self.approvals_reviewer = other.approvals_reviewer;
        }
        self.permissions.merge(other.permissions);
        if other_sandbox.is_some() {
            self.sandbox = other_sandbox;
        }
        for p in other.sandbox_writable_paths {
            if !self.sandbox_writable_paths.contains(&p) {
                self.sandbox_writable_paths.push(p);
            }
        }
        if other.show_thinking.is_some() {
            self.show_thinking = other.show_thinking;
        }
        if other.expand_tools.is_some() {
            self.expand_tools = other.expand_tools;
        }
        if let Some(verbosity) = non_empty(other.transcript_verbosity) {
            self.transcript_verbosity = Some(verbosity);
        }
        if let Some(theme) = non_empty(other.theme) {
            self.theme = Some(theme);
        }
        if other.max_conversation_width.is_some() {
            self.max_conversation_width = other.max_conversation_width;
        }
        if other.welcome_animation_loop.is_some() {
            self.welcome_animation_loop = other.welcome_animation_loop;
        }
        if other.vim_composer.is_some() {
            self.vim_composer = other.vim_composer;
        }
        if other.screen_reader.is_some() {
            self.screen_reader = other.screen_reader;
        }
        self.terminal.merge(other.terminal);
        if other.show_files_sidebar.is_some() {
            self.show_files_sidebar = other.show_files_sidebar;
        }
        for (model, pricing) in other.model_pricing {
            self.model_pricing.insert(model, pricing);
        }
        if other.budget.session_usd.is_some() {
            self.budget.session_usd = other.budget.session_usd;
        }
        if other.budget.warn_at.is_some() {
            self.budget.warn_at = other.budget.warn_at;
        }
        if !other.toolset.is_empty() {
            self.toolset.merge_over(other.toolset);
        }
        for (model, ts) in other.model_tools {
            if let Some(existing_key) = self
                .model_tools
                .keys()
                .find(|k| k.trim().eq_ignore_ascii_case(model.trim()))
                .cloned()
            {
                if let Some(existing) = self.model_tools.get_mut(&existing_key) {
                    existing.merge_over(ts);
                }
            } else {
                self.model_tools.insert(model, ts);
            }
        }
        if other.macos_option_shortcuts.is_some() {
            self.macos_option_shortcuts = other.macos_option_shortcuts;
        }
        if other.auto_update_check.is_some() {
            self.auto_update_check = other.auto_update_check;
        }
        if other.image_auto_resize.is_some() {
            self.image_auto_resize = other.image_auto_resize;
        }
        if other.image_max_dimension.is_some() {
            self.image_max_dimension = other.image_max_dimension;
        }
        if other.auto_load_skills.is_some() {
            self.auto_load_skills = other.auto_load_skills;
        }
        if other.background_review.is_some() {
            self.background_review = other.background_review;
        }
        if other.git_checkpoints.is_some() {
            self.git_checkpoints = other.git_checkpoints;
        }
        if other_post_edit_check.is_some() {
            self.post_edit_check = other_post_edit_check;
        }
        if other.post_edit_check_timeout_secs.is_some() {
            self.post_edit_check_timeout_secs = other.post_edit_check_timeout_secs;
        }
        if other_done_check.is_some() {
            self.done_check = other_done_check;
        }
        if other.ask_user.is_some() {
            self.ask_user = other.ask_user;
        }
        if other_worktree_setup.is_some() {
            self.worktree_setup_command = other_worktree_setup;
        }
        if other.worktree_setup_timeout_secs.is_some() {
            self.worktree_setup_timeout_secs = other.worktree_setup_timeout_secs;
        }
        if other.web_fetch.is_some() {
            self.web_fetch = other.web_fetch;
        }
        self.web_search.merge(other.web_search);
        for (k, v) in other.profiles {
            self.profiles.insert(k, v);
        }
        if other.mcp_shared_broker.is_some() {
            self.mcp_shared_broker = other.mcp_shared_broker;
        }
        for (k, v) in other.mcp {
            self.mcp.insert(k, v);
        }
        for (k, mut v) in other.lsp {
            if v.disabled
                && v.extensions.is_empty()
                && let Some(prev) = self.lsp.get(&k)
                && !prev.extensions.is_empty()
            {
                v.extensions = prev.extensions.clone();
            }
            self.lsp.insert(k, v);
        }
        for tool in other.tools {
            if let Some(existing) = self.tools.iter_mut().find(|t| t.name == tool.name) {
                *existing = tool;
            } else {
                self.tools.push(tool);
            }
        }
        for hook in other.hooks {
            if !self.hooks.contains(&hook) {
                self.hooks.push(hook);
            }
        }
        for auto in other.automations {
            if let Some(pos) = self
                .automations
                .iter()
                .position(|a| a.name.eq_ignore_ascii_case(&auto.name))
            {
                self.automations[pos] = auto;
            } else {
                self.automations.push(auto);
            }
        }
        self.subagent.merge(other.subagent);
    }

    /// Resolves whether minimal context (bash-only) mode is enabled for the active profile.
    /// Per-model `[model_tools]`, per-profile `[profiles.<name>.toolset]` / `minimal_context`,
    /// and top-level `[toolset]` / `minimal_context` are all honored via [`Self::effective_toolset`].
    pub fn effective_minimal_context(
        &self,
        cli_profile: Option<&str>,
        cli_provider: Option<&str>,
    ) -> bool {
        let ep = self.resolve_endpoint(cli_profile, cli_provider);
        self.effective_toolset(ep.profile.as_deref(), ep.model.as_deref())
            .is_bash_only()
    }

    /// Resolves whether minimal context (bash-only) mode is enabled for an already-resolved active
    /// connection (`active_profile` is `Some(name)` only when connected via a named `[profiles.<name>]`,
    /// or `None` when connected via a raw URL / provider preset / auto-detect).
    ///
    /// Unlike [`Self::effective_minimal_context`], passing `None` checks only top-level
    /// `self.minimal_context` / `[toolset]` and never falls back to `self.profile`, preventing
    /// unrelated default profile settings from bleeding into non-profile connections.
    pub fn effective_minimal_context_for_active_profile(&self, active_profile: Option<&str>) -> bool {
        self.effective_toolset(active_profile, None).is_bash_only()
    }

    /// Resolves effective `[compaction]` settings by layering any active
    /// `[profiles.<name>.compaction]` overrides on top of global `[compaction]`.
    /// Passing `None` uses only top-level `[compaction]` so the default profile never bleeds into
    /// non-profile connections (matching `effective_minimal_context_for_active_profile`).
    pub fn effective_compaction(&self, active_profile: Option<&str>) -> CompactionConfig {
        let mut merged = self.compaction.clone();
        let profile_name = active_profile.map(str::trim).filter(|s| !s.is_empty());
        if let Some(name) = profile_name
            && let Some(prof) = self.profiles.get(name)
            && !prof.compaction.is_empty()
        {
            merged.merge(prof.compaction.clone());
        }
        merged
    }

    /// Resolves effective compaction settings for `model` served at `completions_url`:
    /// `[compaction]`, then `[profiles.<name>.compaction]`, then the best-matching
    /// `[model_compaction."<pattern>"]` entry. Also records the model's long-context price tier
    /// (custom `[model_pricing]` first, then built-in rates; never for local endpoints) so
    /// auto-compaction stays below it unless `max_tokens` is set.
    pub fn effective_compaction_for(
        &self,
        active_profile: Option<&str>,
        model: &str,
        completions_url: &str,
    ) -> CompactionConfig {
        let mut merged = self.effective_compaction(active_profile);
        if let Some(per_model) = self.lookup_model_compaction(model) {
            merged.merge(per_model.clone());
        }
        let is_local = !completions_url.trim().is_empty() && crate::models::is_local_url(completions_url);
        merged.price_tier_tokens = if is_local {
            None
        } else {
            crate::usage_stats::lookup_custom_pricing(&self.model_pricing, model)
                .map(CustomModelPricing::to_model_pricing)
                .or_else(|| crate::models::estimate_model_pricing(model, false))
                .and_then(|p| p.long_context_threshold())
        };
        merged
    }

    /// Finds the `[model_compaction]` entry for `model`: an exact (case-insensitive) key wins,
    /// then the most specific `*` glob (most literal characters). A gateway prefix such as
    /// `openrouter/` or `anthropic/` on either side is ignored.
    pub fn lookup_model_compaction(&self, model: &str) -> Option<&CompactionConfig> {
        let model = model.trim();
        if model.is_empty() || self.model_compaction.is_empty() {
            return None;
        }
        let bare = |s: &str| s.rsplit('/').next().unwrap_or(s).to_string();
        let candidates = [model.to_string(), bare(model)];
        let mut best: Option<(bool, usize, &CompactionConfig)> = None;
        for (pattern, cfg) in &self.model_compaction {
            let pattern = pattern.trim();
            let is_glob = pattern.contains(['*', '?']);
            let pats = [pattern.to_string(), bare(pattern)];
            let hit = pats.iter().any(|p| {
                candidates.iter().any(|c| {
                    if is_glob {
                        crate::path_rules::glob_match_ci(p, c)
                    } else {
                        p.eq_ignore_ascii_case(c)
                    }
                })
            });
            if !hit {
                continue;
            }
            let literal = pattern.chars().filter(|c| !matches!(c, '*' | '?')).count();
            let rank = (!is_glob, literal);
            if best.is_none_or(|(e, l, _)| rank > (e, l)) {
                best = Some((rank.0, rank.1, cfg));
            }
        }
        best.map(|(_, _, cfg)| cfg)
    }

    /// Looks up a saved per-model toolset override in `[model_tools."<model>"]` (case-insensitive).
    pub fn lookup_model_toolset(&self, model: &str) -> Option<&crate::tools::ToolSetConfig> {
        let needle = model.trim();
        if needle.is_empty() {
            return None;
        }
        self.model_tools.get(needle).or_else(|| {
            self.model_tools
                .iter()
                .find(|(k, _)| k.trim().eq_ignore_ascii_case(needle))
                .map(|(_, v)| v)
        })
    }

    /// Resolves the effective [`crate::tools::ToolSet`] for the given active profile and model.
    ///
    /// Precedence (highest wins):
    /// 1. Per-model `[model_tools."<model>"]`
    /// 2. Active profile `[profiles.<name>.toolset]` (or legacy `profile.minimal_context`)
    /// 3. Top-level `[toolset]`
    /// 4. Legacy top-level flags (`minimal_context`, `ask_user`, `web_fetch`, `web_search`)
    /// 5. [`crate::tools::ToolPreset::Default`]
    pub fn effective_toolset(
        &self,
        active_profile: Option<&str>,
        active_model: Option<&str>,
    ) -> crate::tools::ToolSet {
        let mut non_minimal_base = crate::tools::ToolSet::default();
        if self.ask_user == Some(false) {
            non_minimal_base.ask_user = false;
        }
        if self.web_fetch == Some(true) {
            non_minimal_base.web_fetch = true;
        }
        if self.web_search.is_enabled() {
            non_minimal_base.web_search = true;
        }
        let mut set = if self.minimal_context == Some(true) {
            crate::tools::ToolSet::from_preset(crate::tools::ToolPreset::Minimal)
        } else {
            non_minimal_base
        };
        if !self.toolset.is_empty() {
            set = self.toolset.resolve_over(set);
            let layered_non_minimal = self.toolset.resolve_over(non_minimal_base);
            if !layered_non_minimal.is_bash_only() {
                non_minimal_base = layered_non_minimal;
            }
        }
        if let Some(prof) = active_profile
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(|name| self.profiles.get(name))
        {
            if let Some(mc) = prof.minimal_context {
                if mc {
                    set = crate::tools::ToolSet::from_preset(crate::tools::ToolPreset::Minimal);
                } else if set.is_bash_only() {
                    set = non_minimal_base;
                }
            }
            if !prof.toolset.is_empty() {
                set = prof.toolset.resolve_over(set);
            }
        }
        if let Some(model) = active_model.map(str::trim).filter(|s| !s.is_empty())
            && let Some(model_ts) = self.lookup_model_toolset(model)
            && !model_ts.is_empty()
        {
            set = model_ts.resolve_over(set);
        }
        set
    }

    /// Effective `bash` tool timeout cap in seconds (`600` default, clamped `1..=3600`).
    pub fn effective_max_bash_timeout_secs(&self) -> u64 {
        self.max_bash_timeout_secs
            .unwrap_or(crate::tools::MAX_TIMEOUT)
            .clamp(1, crate::tools::MAX_CONFIGURABLE_TIMEOUT)
    }

    /// Effective silent-output auto-background timeout (`15s` default; `None` when set to `0`).
    pub fn effective_idle_background_timeout(&self) -> Option<std::time::Duration> {
        self.effective_idle_background_timeout_for_mode(false)
    }

    /// Mode-aware silent-output auto-background timeout: defaults to `15s` in interactive sessions
    /// and `45s` in headless (`non_interactive`) runs so compilation/linking pauses complete
    /// synchronously without burning polling turns. Explicit `idle_background_secs` always wins.
    pub fn effective_idle_background_timeout_for_mode(
        &self,
        non_interactive: bool,
    ) -> Option<std::time::Duration> {
        match self.idle_background_secs {
            Some(0) => None,
            Some(secs) => Some(std::time::Duration::from_secs(
                secs.clamp(1, crate::tools::MAX_CONFIGURABLE_TIMEOUT),
            )),
            None => Some(std::time::Duration::from_secs(if non_interactive {
                crate::tools::HEADLESS_IDLE_BACKGROUND_SECS
            } else {
                crate::tools::DEFAULT_IDLE_BACKGROUND_SECS
            })),
        }
    }

    /// Effective active foreground auto-background window (`30s` default; `None` when set to `0`).
    pub fn effective_foreground_background_timeout(&self) -> Option<std::time::Duration> {
        self.effective_foreground_background_timeout_for_mode(false)
    }

    /// Mode-aware active foreground auto-background window: defaults to `30s` in interactive
    /// sessions and `None` (disabled) in headless (`non_interactive`) runs where no user is
    /// waiting to chat. Explicit `foreground_background_secs` always wins.
    pub fn effective_foreground_background_timeout_for_mode(
        &self,
        non_interactive: bool,
    ) -> Option<std::time::Duration> {
        match self.foreground_background_secs {
            Some(0) => None,
            Some(secs) => Some(std::time::Duration::from_secs(
                secs.clamp(1, crate::tools::MAX_CONFIGURABLE_TIMEOUT),
            )),
            None if non_interactive => None,
            None => Some(std::time::Duration::from_secs(
                crate::tools::DEFAULT_FOREGROUND_BACKGROUND_SECS,
            )),
        }
    }

    /// Returns whether opt-in Git-tree turn checkpoints are enabled (`false` by default).
    pub fn git_checkpoints_enabled(&self) -> bool {
        self.git_checkpoints == Some(true)
    }

    /// Whether the append-only model-visible resource meter is enabled (`true` by default).
    pub fn resource_meter_enabled(&self) -> bool {
        self.resource_meter.unwrap_or(true)
    }

    pub fn top_level_request_overrides(&self) -> RequestOverrides {
        RequestOverrides {
            temperature: self.temperature,
            top_p: self.top_p,
            extra_body: self.extra_body.clone(),
            headers: self.headers.clone(),
            sampling_by_effort: BTreeMap::new(),
        }
    }

    pub fn approval_policy(&self) -> Option<ApprovalPolicy> {
        self.approvals.as_deref().and_then(ApprovalPolicy::parse)
    }

    pub fn sandbox_mode(&self) -> Option<SandboxMode> {
        self.sandbox.as_deref().and_then(SandboxMode::parse)
    }

    /// Effective column cap for the main conversation area (`Some(cols)` when capped, `None` when
    /// explicitly set to `0` for unbounded full terminal width). Defaults to
    /// `Some(DEFAULT_MAX_CONVERSATION_WIDTH)` (120 cols) so the transcript, warning banners, and
    /// prompt composer stay comfortable to read on ultra-wide terminals.
    pub fn effective_max_conversation_width(&self) -> Option<u16> {
        match self.max_conversation_width {
            Some(0) => None,
            Some(cols) => Some(cols.max(40)),
            None => Some(DEFAULT_MAX_CONVERSATION_WIDTH),
        }
    }

    /// Returns `true` when the empty-chat 3D Braille welcome animation should loop continuously
    /// while visible and focused (`false` by default — plays once on launch then pauses).
    pub fn welcome_animation_loop_enabled(&self) -> bool {
        self.welcome_animation_loop.unwrap_or(false)
    }

    pub fn vim_composer_enabled(&self) -> bool {
        self.vim_composer.unwrap_or(false)
    }

    pub fn screen_reader_enabled(&self) -> bool {
        match self
            .screen_reader
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("on" | "true" | "1") => true,
            Some("off" | "false" | "0") => false,
            _ => std::env::var("ENTROPY_ACCESSIBLE")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")),
        }
    }

    pub fn show_files_sidebar_enabled(&self) -> bool {
        self.show_files_sidebar.unwrap_or(false)
    }

    /// Returns whether macOS Option-composed characters (`π`, `µ`, `®`, `∫`, `ƒ`, `∂`) should
    /// trigger Alt shortcuts (`true` by default on macOS, opt-in `false` by default elsewhere).
    pub fn macos_option_shortcuts_enabled(&self) -> bool {
        self.macos_option_shortcuts
            .unwrap_or(cfg!(target_os = "macos"))
    }

    /// Returns whether background startup update checks are enabled (`true` by default unless
    /// `auto_update_check = false` or `ENTROPY_NO_UPDATE_CHECK=1`).
    pub fn auto_update_check_enabled(&self) -> bool {
        self.auto_update_check.unwrap_or(true) && !crate::update::is_update_check_disabled_by_env()
    }

    /// Effective maximum long-edge pixel dimension for automatic image downscaling before sending
    /// to vision models (`Some(2048)` by default; `None` when `image_auto_resize = false` or
    /// `image_max_dimension = 0`).
    pub fn effective_image_max_dimension(&self) -> Option<u32> {
        if self.image_auto_resize == Some(false) {
            return None;
        }
        match self.image_max_dimension {
            Some(0) => None,
            Some(px) => Some(px.clamp(
                crate::attachments::MIN_IMAGE_MAX_DIMENSION,
                crate::attachments::MAX_IMAGE_MAX_DIMENSION,
            )),
            None => Some(crate::attachments::DEFAULT_IMAGE_MAX_DIMENSION),
        }
    }

    /// Returns whether discovered `SKILL.md` skills are automatically injected into the system
    /// prompt index (`false` by default — skills load on demand via `/<skill>` at 0 base tokens).
    pub fn auto_load_skills_enabled(&self) -> bool {
        self.auto_load_skills == Some(true)
    }

/// Inserts or replaces `[profiles.<name>]` in this config.
    pub fn upsert_profile(&mut self, name: String, profile: ProfileConfig) {
        self.profiles.insert(name, profile);
    }

    /// Removes `[profiles.<name>]` from this config, clearing `self.profile` if it pointed to it.
    pub fn remove_profile(&mut self, name: &str) -> Option<ProfileConfig> {
        let removed = self.profiles.remove(name);
        if removed.is_some() && self.profile.as_deref() == Some(name) {
            self.profile = None;
        }
        removed
    }
}
