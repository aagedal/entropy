//! Entropy TUI — standalone terminal frontend for the `entropy` coding agent harness.

mod acp;
mod connect;
mod headless;
mod highlight;
mod input;
mod resume;
mod rpc;
mod state;
mod stdio_writer;
mod ui;
#[cfg(test)]
mod tests;

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use base64::Engine as _;
use clap::{Parser, ValueEnum};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, MouseEventKind,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    BeginSynchronizedUpdate, EndSynchronizedUpdate, EnterAlternateScreen, LeaveAlternateScreen,
    disable_raw_mode, enable_raw_mode, supports_keyboard_enhancement,
};
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, CommandRunner, CustomToolRegistry,
    DEFAULT_WEB_FETCH_MAX_CHARS, DEFAULT_WEB_SEARCH_MAX_CHARS, DefaultSubagentHandler,
    EntropyConfig, EventSink, HookRunner, HostFileSystem, ImageAttachment, LocalShellRunner,
    LspManager, MAX_STEPS, McpManager, PromptConfig, ReasoningEffort, SandboxMode,
    SandboxedShellRunner, SessionManager, SubagentHandler, SubagentPersistence, ToolProvider,
    TurnConfig, WebFetchProvider, WebSearchProvider, Workspace, WorkspaceFolder,
    WorkspaceTrustStatus, WorkspaceTrustStore, build_user_message, files, git, models,
    project_id_for_path, run_turn, skills,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::{Terminal, TerminalOptions, Viewport};
use tokio::sync::mpsc;

use crate::connect::{Connection, ConnectionSpec, resolve_connection_spec};
use crate::headless::run_headless;
use crate::input::{
    AltShortcut, LoopEffect, MouseEffect, handle_key_event, handle_mouse_event,
    handle_overlay_paste, match_alt_shortcut_with,
};
use crate::state::{
    AppState, CliConfigOverrides, PendingWorkspaceTrust, QueuedPrompt, TuiEvent, TuiEventSink,
    TuiSubagentObserver, WorkspaceCapabilities,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ApprovalArg {
    Commands,
    Everything,
    Never,
}

impl From<ApprovalArg> for ApprovalPolicy {
    fn from(value: ApprovalArg) -> Self {
        match value {
            ApprovalArg::Commands => ApprovalPolicy::Commands,
            ApprovalArg::Everything => ApprovalPolicy::Everything,
            ApprovalArg::Never => ApprovalPolicy::Never,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SandboxArg {
    Off,
    Workspace,
    WorkspaceNet,
}

impl From<SandboxArg> for SandboxMode {
    fn from(value: SandboxArg) -> Self {
        match value {
            SandboxArg::Off => SandboxMode::Off,
            SandboxArg::Workspace => SandboxMode::Workspace,
            SandboxArg::WorkspaceNet => SandboxMode::WorkspaceNet,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ThinkArg {
    Auto,
    Off,
    Low,
    Medium,
    High,
    #[value(name = "xhigh", alias = "x-high", alias = "extra-high")]
    XHigh,
}

impl From<ThinkArg> for ReasoningEffort {
    fn from(value: ThinkArg) -> Self {
        match value {
            ThinkArg::Auto => ReasoningEffort::Auto,
            ThinkArg::Off => ReasoningEffort::Off,
            ThinkArg::Low => ReasoningEffort::Low,
            ThinkArg::Medium => ReasoningEffort::Medium,
            ThinkArg::High => ReasoningEffort::High,
            ThinkArg::XHigh => ReasoningEffort::XHigh,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EditModeArg {
    Replace,
    Hashline,
}

impl From<EditModeArg> for entropy::EditMode {
    fn from(value: EditModeArg) -> Self {
        match value {
            EditModeArg::Replace => entropy::EditMode::Replace,
            EditModeArg::Hashline => entropy::EditMode::Hashline,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum OutputFormat {
    #[default]
    Text,
    Jsonl,
}

#[derive(Debug, Parser)]
#[command(
    name = "entropy",
    version,
    about = "Entropy — lean, local-model-first coding agent TUI"
)]
struct Cli {
    /// Workspace directory to operate in (defaults to current working directory).
    #[arg(value_name = "DIR")]
    dir: Option<PathBuf>,

    /// Named profile from `[profiles.<name>]` in config.toml (e.g. `local`, `claude`, `openrouter`).
    #[arg(long, env = "ENTROPY_PROFILE")]
    profile: Option<String>,

    /// Built-in provider preset (`openai`, `anthropic`, `openrouter`, `gemini`, `deepseek`, `groq`, `ollama`, `llama-server`, ...).
    #[arg(long, env = "ENTROPY_PROVIDER")]
    provider: Option<String>,

    /// OpenAI-compatible API base URL (e.g. http://127.0.0.1:8787/v1 or https://openrouter.ai/api/v1).
    #[arg(long, env = "ENTROPY_BASE_URL")]
    url: Option<String>,

    /// API key for the model server (optional for local servers; cloud presets read their standard env var).
    #[arg(long, env = "ENTROPY_API_KEY")]
    api_key: Option<String>,

    /// Model ID to use (auto-selected from /v1/models when omitted).
    #[arg(short, long, env = "ENTROPY_MODEL")]
    model: Option<String>,

    /// Context window in tokens (auto-detected when the server reports it, else 65536).
    #[arg(long, env = "ENTROPY_CONTEXT_WINDOW")]
    context: Option<u64>,

    /// Idle timeout in seconds waiting for model response headers or SSE chunks (0 disables; default 300s).
    #[arg(
        long = "stream-idle-timeout",
        env = "ENTROPY_STREAM_IDLE_TIMEOUT_SECS",
        value_name = "SECS"
    )]
    stream_idle_timeout: Option<u64>,

    /// Reasoning / thinking budget: auto (server default), off, low, medium, high, or xhigh.
    #[arg(long, value_enum, env = "ENTROPY_THINK")]
    think: Option<ThinkArg>,

    /// Tool approval policy: ask before shell commands, everything, or never.
    #[arg(long, value_enum)]
    approvals: Option<ApprovalArg>,

    /// OS shell sandbox (macOS Seatbelt / Linux bwrap): workspace (default when flag passed), workspace-net, or off.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "workspace")]
    sandbox: Option<SandboxArg>,

    /// Start in read-only Plan mode (disables edits and shell commands; toggle anytime with Shift+Tab).
    #[arg(long)]
    plan: bool,

    /// Attach one or more image files (PNG, JPEG, WebP, GIF) to the initial prompt.
    #[arg(long = "image", value_name = "PATH")]
    images: Vec<PathBuf>,

    /// Resume the most recent session for this workspace.
    #[arg(short = 'c', long = "continue")]
    continue_last: bool,

    /// Resume a specific session ID.
    #[arg(long)]
    session: Option<String>,

    /// Run a single prompt non-interactively and print the response to stdout.
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// Run in bidirectional JSON-lines RPC mode over stdin/stdout (sequenced events, steer, approvals, replay).
    #[arg(long)]
    rpc: bool,

    /// Run as an Agent Client Protocol (ACP v1) JSON-RPC 2.0 stdio agent (for Zed, T3 Code, Neovim, JetBrains).
    #[arg(long)]
    acp: bool,

    /// Output format for non-interactive `-p` runs: `text` (default) or `jsonl` (structured event stream + summary).
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    output: OutputFormat,

    /// Maximum model turns per prompt before stopping (default 100).
    #[arg(long)]
    max_steps: Option<usize>,

    /// Disable file write/edit tools (read-only mode).
    #[arg(long)]
    no_edits: bool,

    /// Disable shell command execution (`bash` tool).
    #[arg(long)]
    no_bash: bool,

    /// Disable read-only `subagent` delegation tool.
    #[arg(long)]
    no_subagents: bool,

    /// Enable the opt-in `web_fetch` tool for bounded HTTP/HTTPS retrieval (disabled automatically under offline `--sandbox workspace`).
    #[arg(long)]
    web_fetch: bool,

    /// Enable the opt-in `web_search` tool (defaults to zero-key DuckDuckGo; configure searxng/firecrawl/kagi/brave/tavily/exa in config.toml; disabled automatically under offline `--sandbox workspace`).
    #[arg(long)]
    web_search: bool,

    /// Run in inline terminal viewport mode (preserves native terminal scrollback and text selection).
    #[arg(long)]
    inline: bool,

    /// Optional post-edit checker command (e.g. `cargo check --message-format=short`).
    #[arg(long)]
    check: Option<String>,

    /// Authenticate a remote Streamable HTTP MCP server via interactive OAuth 2.0 PKCE + DCR and exit.
    #[arg(long = "mcp-auth", value_name = "SERVER")]
    mcp_auth: Option<String>,

    /// Trust security-sensitive settings in `<workspace>/.entropy/config.toml` for this run
    /// (MCP/LSP servers, hooks, custom tools, post_edit_check, approvals/sandbox, custom endpoints).
    #[arg(long)]
    trust_workspace: bool,

    /// Custom directory for storing Entropy chat transcripts.
    #[arg(long)]
    chats_dir: Option<PathBuf>,

    /// Launch or re-attach this session inside an isolated git worktree (`-w` or `--worktree=<name>`).
    #[arg(
        short = 'w',
        long,
        value_name = "NAME",
        num_args = 0..=1,
        default_missing_value = "",
        require_equals = true
    )]
    worktree: Option<String>,

    /// Persist working directory (`cd`) and exported environment variables across `bash` tool calls.
    #[arg(long)]
    persistent_shell: bool,

    /// Minimal context (bash-only) mode: exposes only `bash` and turns off interactive approvals
    /// (catastrophic commands and non-/tmp recursive `rm` remain guarded). Off by default.
    #[arg(long, alias = "minimal-context", conflicts_with_all = ["no_bash", "no_edits"])]
    minimal: bool,

    /// Dry-run permission/sandbox evaluation for a shell command without executing it, then exit.
    /// Combine with `--output jsonl` for machine-readable JSON output.
    #[arg(long = "policy-check", value_name = "COMMAND")]
    policy_check: Option<String>,

    /// Opt-in file editing protocol: `replace` (default, 0 extra tokens) or `hashline` (content-hash line anchors).
    #[arg(long = "edit-mode", value_enum)]
    edit_mode: Option<EditModeArg>,

    /// Check GitHub Releases for a newer version of Entropy and exit (supports `--output jsonl`).
    #[arg(long = "check-update")]
    check_update: bool,

    /// Self-update Entropy to the latest GitHub Release (or `--update=vX.Y.Z`) with SHA-256 verification and exit.
    #[arg(
        long = "update",
        value_name = "TAG",
        num_args = 0..=1,
        default_missing_value = "",
        require_equals = true
    )]
    update: Option<String>,

    /// Force reinstall when using `--update` even if already up to date or managed by Homebrew/Cargo dev build.
    #[arg(long = "force-update")]
    force_update: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    entropy::cleanup_old_binary();
    let cli = Cli::parse();

    if cli.check_update {
        let info = entropy::check_for_update(true).await?;
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&info)?);
        } else if info.update_available {
            println!(
                "Update available: v{} -> {} ({})\nInstall method: {}\nUpgrade: {}",
                info.current_version,
                info.latest_tag,
                info.release_url,
                info.install_method.label(),
                info.install_method.upgrade_hint(),
            );
            if let Some(notes) = &info.release_notes {
                println!("\n{notes}");
            }
        } else {
            println!(
                "Entropy v{} is up to date (latest: {}).",
                info.current_version, info.latest_tag
            );
        }
        return Ok(());
    }

    if let Some(tag_arg) = cli.update {
        let target_version = (!tag_arg.trim().is_empty()).then_some(tag_arg);
        let opts = entropy::UpdateOptions {
            target_version,
            force: cli.force_update,
        };
        let outcome = entropy::perform_update(&opts).await?;
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&outcome)?);
        } else {
            match outcome {
                entropy::UpdateOutcome::AlreadyUpToDate {
                    current_version,
                    latest_tag,
                    ..
                } => {
                    println!(
                        "Entropy v{current_version} is already up to date (latest: {latest_tag}). Pass --force-update to reinstall."
                    );
                }
                entropy::UpdateOutcome::Updated {
                    from_version,
                    to_tag,
                    exe_path,
                    release_url,
                    sha256,
                    ..
                } => {
                    let short_sha: String = sha256.chars().take(12).collect();
                    println!(
                        "Updated Entropy v{from_version} -> {to_tag}\nBinary: {}\nSHA-256: {short_sha}…\nRelease: {release_url}",
                        exe_path.display()
                    );
                }
                entropy::UpdateOutcome::ManagedExternally {
                    install_method,
                    current_version,
                    latest_tag,
                    hint,
                    release_url,
                    ..
                } => {
                    println!(
                        "Entropy v{current_version} -> {latest_tag} appears to be installed via {}.\nRecommended upgrade: {hint}\n(Or pass --force-update to replace the binary directly.)\nRelease: {release_url}",
                        install_method.label()
                    );
                }
            }
        }
        return Ok(());
    }

    let raw_workspace_root = match cli.dir {
        Some(d) => state::canonicalize_workspace_path(&d)
            .with_context(|| format!("workspace folder not found: {}", d.display()))?,
        None => {
            let cwd =
                std::env::current_dir().context("couldn't determine current working directory")?;
            state::canonicalize_workspace_path(&cwd).unwrap_or(cwd)
        }
    };
    anyhow::ensure!(
        raw_workspace_root.is_dir(),
        "workspace path is not a directory: {}",
        raw_workspace_root.display()
    );

    let trust_store_path = WorkspaceTrustStore::default_path();

    if let Some(cmd_to_check) = cli.policy_check {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let config = loaded.config;
        let spec = ConnectionSpec::from_cli_and_config(
            &config,
            cli.profile.clone(),
            cli.provider.clone(),
            cli.url.clone(),
            cli.api_key.clone(),
            cli.model.clone(),
            cli.context,
            cli.think.map(Into::into),
        );
        let minimal_active = (cli.minimal
            || config.effective_minimal_context_for_active_profile(spec.profile.as_deref()))
            && !cli.plan
            && !cli.no_bash
            && !cli.no_edits;
        let sandbox = cli
            .sandbox
            .map(SandboxMode::from)
            .or_else(|| config.sandbox_mode())
            .unwrap_or(SandboxMode::Off);
        let base_policy = cli
            .approvals
            .map(ApprovalPolicy::from)
            .or_else(|| config.approval_policy())
            .unwrap_or(ApprovalPolicy::Commands);
        let policy = if minimal_active && cli.approvals.is_none() {
            ApprovalPolicy::Never
        } else {
            base_policy
        };
        let mut rules = config.permissions.clone();
        let workspace_trusted = cli.trust_workspace
            || matches!(loaded.trust, entropy::WorkspaceTrustStatus::Trusted { .. });
        rules.allow_trusted_verify = workspace_trusted || sandbox != SandboxMode::Off;
        if minimal_active {
            rules.default_deny_dangerous = true;
            rules.ask_on_recursive_rm = true;
        }
        let report = rules.explain_bash_command(&cmd_to_check, policy, sandbox);
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&report)?);
        } else {
            println!(
                "Decision: {}\nReason: {}\nPolicy: {} | Sandbox: {} | Trusted verify: {}",
                report.decision.to_uppercase(),
                report.reason,
                report.approval_policy,
                report.sandbox,
                if report.trusted_verify_enabled { "yes" } else { "no" },
            );
            if let Some(prefix) = &report.suggested_prefix {
                println!("Suggested allow prefix: {prefix}");
            }
        }
        return Ok(());
    }

    // Handle `--mcp-auth` and validate `--image` paths against the caller's workspace BEFORE
    // creating any new git worktree so early exits/errors never leak orphaned worktrees.
    if let Some(server_name) = cli.mcp_auth {
        let loaded_auth = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let config = loaded_auth.config;
        let Some(srv) = config.mcp.get(&server_name) else {
            let known: Vec<&str> = config.mcp.keys().map(String::as_str).collect();
            let trust_hint = if loaded_auth.trust.is_untrusted() {
                " Note: untrusted `.entropy/config.toml` MCP entries were withheld — pass `--trust-workspace` or trust this workspace in the TUI first."
            } else {
                ""
            };
            let hint = if known.is_empty() {
                format!("No MCP servers configured in config.toml.{trust_hint}")
            } else {
                format!("Configured MCP servers: {}.{trust_hint}", known.join(", "))
            };
            anyhow::bail!("Unknown MCP server `{server_name}`. {hint}");
        };
        let on_url = |url: &str| {
            eprintln!("Opening browser to authorize MCP server `{server_name}`:\n  {url}\nWaiting for OAuth callback on 127.0.0.1…");
        };
        let outcome = entropy::authorize_mcp_oauth(&server_name, srv, None, true, Some(&on_url)).await?;
        let expiry_note = outcome
            .token_expires_in
            .map(|s| format!("expires in ~{s}s"))
            .unwrap_or_else(|| "no expiry reported".into());
        let refresh_note = if outcome.has_refresh_token {
            "with refresh token"
        } else {
            "without refresh token"
        };
        println!(
            "Authorized MCP server `{}` ({}) — {expiry_note}, {refresh_note}.\nSaved credentials (0600) to {}.",
            outcome.server_name,
            outcome.server_url,
            outcome.store_path.display()
        );
        return Ok(());
    }

    let mut initial_images = Vec::new();
    for path in &cli.images {
        let resolved = if path.is_absolute() {
            path.clone()
        } else {
            raw_workspace_root.join(path)
        };
        initial_images.push(ImageAttachment::from_path(&resolved)?);
    }

    let worktree_info = if let Some(ref wt_arg) = cli.worktree {
        let name = (!wt_arg.trim().is_empty()).then_some(wt_arg.as_str());
        Some(entropy::create_or_attach_session_worktree(&raw_workspace_root, name).await?)
    } else {
        None
    };
    let workspace_root = worktree_info
        .as_ref()
        .map(|wt| wt.workspace_path.clone())
        .unwrap_or(raw_workspace_root);
    let project_id = project_id_for_path(&workspace_root);
    let custom_chats_dir = cli.chats_dir.clone();
    let store = match cli.chats_dir {
        Some(dir) => ChatStore::at(dir),
        None => ChatStore::default_store()?,
    };

    let loaded = EntropyConfig::load_with_trust(
        Some(&workspace_root),
        trust_store_path.as_deref(),
        cli.trust_workspace,
    );
    let config_warnings = loaded.warnings;
    let mut config = loaded.config;
    // Apply persisted TUI theme choice unless overridden by `ENTROPY_THEME` or `NO_COLOR`.
    if std::env::var_os("ENTROPY_THEME").is_none()
        && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && let Some(saved_theme) = config.theme.as_deref()
    {
        let _ = crate::ui::set_theme_by_name(saved_theme);
    }
    let cli_overrides = CliConfigOverrides {
        profile: cli.profile.clone(),
        provider: cli.provider.clone(),
        url: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model: cli.model.clone(),
        context: cli.context,
        think: cli.think.map(Into::into),
        stream_idle_timeout_secs: cli.stream_idle_timeout,
        approvals: cli.approvals.map(Into::into),
        sandbox: cli.sandbox.map(Into::into),
        check: cli.check.clone(),
        web_fetch: cli.web_fetch,
        web_search: cli.web_search,
        persistent_shell: cli.persistent_shell,
        minimal_context: cli.minimal,
        edit_mode: cli.edit_mode.map(Into::into),
    };
    if let Some(check_cmd) = cli.check {
        config.post_edit_check = Some(check_cmd);
    }
    if cli.web_fetch {
        config.web_fetch = Some(true);
    }
    if cli.web_search {
        config.web_search.enabled = Some(true);
    }
    if cli.persistent_shell {
        config.persistent_shell = Some(true);
    }
    if cli.minimal {
        config.minimal_context = Some(true);
        for prof in config.profiles.values_mut() {
            prof.minimal_context = None;
        }
    }
    if let Some(mode) = cli.edit_mode {
        config.edit_mode = Some(mode.into());
    }
    if let Some(timeout) = cli.stream_idle_timeout {
        config.stream_idle_timeout_secs = Some(timeout);
    }

    let spec = ConnectionSpec::from_cli_and_config(
        &config,
        cli.profile,
        cli.provider,
        cli.url,
        cli.api_key,
        cli.model,
        cli.context,
        cli.think.map(Into::into),
    )
    .with_stream_idle_timeout_override(cli.stream_idle_timeout);
    let minimal_active = (cli.minimal
        || config.effective_minimal_context_for_active_profile(spec.profile.as_deref()))
        && !cli.plan
        && !cli.no_bash
        && !cli.no_edits;
    let base_approvals: ApprovalPolicy = cli
        .approvals
        .map(Into::into)
        .or_else(|| config.approval_policy())
        .unwrap_or(ApprovalPolicy::Commands);
    let approvals: ApprovalPolicy = if minimal_active && cli.approvals.is_none() {
        ApprovalPolicy::Never
    } else {
        base_approvals
    };
    let sandbox: SandboxMode = cli
        .sandbox
        .map(Into::into)
        .or_else(|| config.sandbox_mode())
        .unwrap_or(SandboxMode::Off);
    if cli.sandbox.is_some() || sandbox.is_enabled() {
        config.sandbox = Some(sandbox.config_value().to_string());
    }

    let base_capabilities = WorkspaceCapabilities {
        edits: !cli.no_edits,
        bash: !cli.no_bash,
        subagents: !cli.no_subagents,
    };
    let effective_capabilities = WorkspaceCapabilities {
        edits: base_capabilities.edits && !cli.plan,
        bash: base_capabilities.bash && !cli.plan,
        subagents: base_capabilities.subagents,
    };
    let max_steps = cli.max_steps.unwrap_or(MAX_STEPS).max(1);

    let initial_chat = if let Some(id) = cli.session {
        store.load(&project_id, &id)?
    } else if cli.continue_last {
        store
            .list(&project_id)
            .first()
            .and_then(|s| store.load(&project_id, &s.id).ok())
            .unwrap_or_else(|| Chat::new(&project_id))
    } else {
        Chat::new(&project_id)
    };

    let warn_untrusted_non_interactive = |trust: &WorkspaceTrustStatus| {
        if let WorkspaceTrustStatus::Untrusted {
            config_path,
            sensitive_items,
            changed_since_trusted,
            ..
        } = trust
        {
            let reason = if *changed_since_trusted {
                "changed since it was last trusted"
            } else {
                "is not in the workspace trust allowlist"
            };
            let clean_path =
                ui::format::sanitize_terminal_text(&config_path.display().to_string());
            let clean_items: Vec<String> = sensitive_items
                .iter()
                .map(|s| ui::format::sanitize_terminal_text(s))
                .collect();
            eprintln!(
                "[entropy] Withheld {} sensitive setting(s) from {clean_path} ({reason}): {}. Pass `--trust-workspace` or run interactive TUI to trust.",
                sensitive_items.len(),
                clean_items.join("; ")
            );
        }
    };

    let workspace_trusted =
        cli.trust_workspace || matches!(loaded.trust, WorkspaceTrustStatus::Trusted { .. });

    if cli.acp {
        warn_untrusted_non_interactive(&loaded.trust);
        let connection = resolve_connection_spec(spec).await;
        return acp::run_acp_stdio(acp::AcpConfig {
            workspace_root,
            store,
            connection,
            config,
            approvals,
            sandbox,
            capabilities: base_capabilities,
            start_in_plan_mode: cli.plan,
            max_steps,
            workspace_trusted,
            cli_overrides,
        })
        .await;
    }

    if cli.rpc {
        warn_untrusted_non_interactive(&loaded.trust);
        let connection = resolve_connection_spec(spec).await;
        return rpc::run_rpc_stdio(rpc::RpcConfig {
            workspace_root,
            store,
            connection,
            config,
            approvals,
            sandbox,
            capabilities: base_capabilities,
            start_in_plan_mode: cli.plan,
            initial_chat,
            max_steps,
            include_deltas: true,
            workspace_trusted,
        })
        .await;
    }

    if let Some(prompt_text) = cli.prompt {
        for warn in &config_warnings {
            eprintln!("Warning: {warn}");
        }
        warn_untrusted_non_interactive(&loaded.trust);
        if minimal_active {
            eprintln!(
                "[entropy] Warning: minimal context mode (bash-only) active — interactive approvals are OFF (catastrophic commands and non-/tmp recursive rm remain guarded). Consider `--sandbox workspace`."
            );
        }
        let connection = resolve_connection_spec(spec).await;
        let res = run_headless(
            workspace_root,
            store,
            connection,
            config,
            approvals,
            effective_capabilities,
            initial_chat,
            prompt_text,
            initial_images,
            cli.output,
            max_steps,
            workspace_trusted,
        )
        .await;
        if let Some(wt) = worktree_info
            && cli.output == OutputFormat::Text
        {
            eprintln!(
                "Session worktree: branch `{}` at {}",
                wt.branch,
                wt.path.display()
            );
        }
        return res;
    }

    let pending_trust = match (&loaded.trust, loaded.project) {
        (
            WorkspaceTrustStatus::Untrusted {
                config_path,
                config_sha256,
                sensitive_items,
                changed_since_trusted,
            },
            Some(project_config),
        ) => Some(Box::new(PendingWorkspaceTrust {
            config_path: config_path.clone(),
            config_sha256: config_sha256.clone(),
            sensitive_items: sensitive_items.clone(),
            changed_since_trusted: *changed_since_trusted,
            global_config: loaded.global,
            project_config,
            cli_overrides: cli_overrides.clone(),
        })),
        _ => None,
    };

    // Launch TUI immediately with zero network blocking; resolve connection & probes in the background.
    let pending_connection = Connection::pending(&spec);
    let wt_for_summary = worktree_info.clone();
    let res = Box::pin(run_tui(
        workspace_root,
        store,
        custom_chats_dir,
        pending_connection,
        spec,
        config,
        config_warnings,
        loaded.trust,
        pending_trust,
        cli_overrides,
        cli.trust_workspace,
        approvals,
        base_capabilities,
        cli.plan,
        max_steps,
        initial_chat,
        initial_images,
        cli.inline,
        worktree_info,
    ))
    .await;
    if let Some(wt) = wt_for_summary {
        eprintln!(
            "Session worktree: branch `{}` at {}",
            wt.branch,
            wt.path.display()
        );
    }
    res
}



/// Filters configured MCP servers according to active workspace capabilities and sandbox mode.
///
/// - In read-only modes (both edits and bash disabled), no MCP servers are connected because MCP
///   tools can mutate external state or execute arbitrary code outside Entropy's sandbox.
/// - Remote HTTP servers require network access (`sandbox.allows_network()`).
/// - Local stdio servers spawn host subprocesses outside the OS sandbox, so they require
///   `capabilities.bash && !sandbox.is_enabled()`.
pub(crate) fn filter_allowed_mcp_servers(
    servers: &std::collections::BTreeMap<String, entropy::McpServerConfig>,
    capabilities: WorkspaceCapabilities,
    sandbox: SandboxMode,
) -> std::collections::BTreeMap<String, entropy::McpServerConfig> {
    if !capabilities.edits && !capabilities.bash {
        return std::collections::BTreeMap::new();
    }
    servers
        .iter()
        .filter(|(_, srv)| {
            if srv.is_http() {
                sandbox.allows_network()
            } else {
                capabilities.bash && !sandbox.is_enabled()
            }
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Optional host-delegated I/O overrides (used by ACP v1 `fs/*` and `terminal/*`).
#[derive(Default)]
pub(crate) struct TurnHostOverrides {
    pub host_fs: Option<Arc<dyn HostFileSystem>>,
    pub runner: Option<Arc<dyn CommandRunner>>,
    pub workspace_trusted: bool,
    pub goal: Option<String>,
    pub pending_mcp: Option<Arc<entropy::PendingMcpProvider>>,
    pub minimal_context: bool,
}

/// Constructs a session-scoped [`entropy::PersistentShellRunner`] that applies OS sandboxing (if
/// enabled) and always strips Entropy's built-in + config-referenced provider secret env vars.
pub(crate) fn build_persistent_shell_runner(
    workspace_root: &std::path::Path,
    sandbox: SandboxMode,
    config: &EntropyConfig,
) -> Arc<entropy::PersistentShellRunner> {
    let stripped_env = entropy::collect_config_secret_env_vars(config);
    let inner: Arc<dyn CommandRunner> = if sandbox.is_enabled() {
        let extra_paths: Vec<PathBuf> = config
            .sandbox_writable_paths
            .iter()
            .filter_map(|raw| entropy::expand_sandbox_path(raw, workspace_root))
            .collect();
        Arc::new(
            SandboxedShellRunner::new(workspace_root, sandbox)
                .with_extra_writable_paths(extra_paths)
                .with_stripped_env(stripped_env),
        )
    } else {
        Arc::new(LocalShellRunner::new(workspace_root).with_stripped_env(stripped_env))
    };
    Arc::new(entropy::PersistentShellRunner::new(inner, workspace_root))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_turn_config_with_host(
    project_name: &str,
    project_id: &str,
    workspace_root: &PathBuf,
    store: ChatStore,
    connection: &connect::Connection,
    config: &EntropyConfig,
    post_edit_check: Option<&str>,
    mcp: Option<Arc<McpManager>>,
    lsp: Option<Arc<LspManager>>,
    discovered_skills: &[entropy::Skill],
    approvals: ApprovalPolicy,
    sandbox: SandboxMode,
    capabilities: WorkspaceCapabilities,
    sessions: Option<Arc<SessionManager>>,
    checkpoint: Option<Arc<CheckpointRecorder>>,
    subagent_tx: Option<mpsc::UnboundedSender<TuiEvent>>,
    non_interactive: bool,
    host: TurnHostOverrides,
) -> anyhow::Result<TurnConfig> {
    let folders = vec![WorkspaceFolder {
        path: workspace_root.clone(),
        writable: capabilities.edits,
    }];
    let extra_sandbox_paths: Vec<PathBuf> = config
        .sandbox_writable_paths
        .iter()
        .filter_map(|raw| entropy::expand_sandbox_path(raw, workspace_root))
        .collect();
    let config_secret_env_vars = entropy::collect_config_secret_env_vars(config);
    let config_direct_secrets = entropy::collect_config_direct_secrets(config);
    let (shell_runner, shell_label): (Arc<dyn CommandRunner>, String) = if let Some(host_runner) =
        host.runner
    {
        if sandbox.is_enabled() && !host_runner.is_sandboxed() {
            let sb = Arc::new(
                SandboxedShellRunner::new(workspace_root, sandbox)
                    .with_extra_writable_paths(extra_sandbox_paths.clone())
                    .with_stripped_env(config_secret_env_vars.clone()),
            );
            let runner: Arc<dyn CommandRunner> = if config.persistent_shell == Some(true) {
                Arc::new(entropy::PersistentShellRunner::new(sb, workspace_root))
            } else {
                sb
            };
            let label = runner.shell_description().to_string();
            (runner, label)
        } else {
            let label = host_runner.shell_description().to_string();
            (host_runner, label)
        }
    } else if sandbox.is_enabled() {
        let sb = Arc::new(
            SandboxedShellRunner::new(workspace_root, sandbox)
                .with_extra_writable_paths(extra_sandbox_paths.clone())
                .with_stripped_env(config_secret_env_vars.clone()),
        );
        let runner: Arc<dyn CommandRunner> = if config.persistent_shell == Some(true) {
            Arc::new(entropy::PersistentShellRunner::new(sb, workspace_root))
        } else {
            sb
        };
        let label = runner.shell_description().to_string();
        (runner, label)
    } else {
        let local = Arc::new(
            LocalShellRunner::new(workspace_root)
                .with_stripped_env(config_secret_env_vars.clone()),
        );
        let runner: Arc<dyn CommandRunner> = if config.persistent_shell == Some(true) {
            Arc::new(entropy::PersistentShellRunner::new(local, workspace_root))
        } else {
            local
        };
        let label = runner.shell_description().to_string();
        (runner, label)
    };
    let runner: Option<Arc<dyn CommandRunner>> = capabilities
        .bash
        .then(|| shell_runner.clone());

    let minimal_context = host.minimal_context && capabilities.bash && capabilities.edits;
    let mut prompt_cfg = PromptConfig::local(project_name, workspace_root.clone(), shell_label.clone());
    if sandbox.is_enabled() {
        prompt_cfg.internet = sandbox.allows_network();
        prompt_cfg.environment_note = Some(format!(
            "Environment: commands run in an OS sandbox (writes confined to workspace + temp, credentials blocked; internet {}).",
            if sandbox.allows_network() { "on" } else { "off" }
        ));
    } else if minimal_context {
        prompt_cfg.environment_note = Some(format!(
            "Environment: commands run locally in {shell_label} inside the project folder; catastrophic destructive commands are blocked."
        ));
    }
    prompt_cfg.commands = capabilities.bash;
    prompt_cfg.edits = capabilities.edits;
    prompt_cfg.subagents = capabilities.subagents && !minimal_context;
    prompt_cfg.trust_project_prompts = host.workspace_trusted;
    prompt_cfg.skills = if minimal_context {
        Vec::new()
    } else {
        discovered_skills.to_vec()
    };
    prompt_cfg.goal = host.goal;
    prompt_cfg.model = (!connection.model.is_empty()).then(|| connection.model.clone());
    prompt_cfg.minimal_context = minimal_context;

    let endpoint = connection.endpoint();
    let runtime_profile = entropy::RuntimeProfile::detect(&endpoint);
    let mut workspace = Workspace::new(&folders, runner.clone(), capabilities.edits)?
        .with_block_anchor_threshold(runtime_profile.block_anchor_threshold as f32)
        .with_edit_mode(config.edit_mode.unwrap_or_default())
        .with_secret_env_vars(config_secret_env_vars.clone())
        .with_direct_secrets(config_direct_secrets.clone())
        .with_max_bash_timeout(config.effective_max_bash_timeout_secs())
        .with_bash_only(minimal_context);
    if let Some(host_fs) = host.host_fs {
        workspace = workspace.with_host_fs(host_fs);
    }
    if !discovered_skills.is_empty() {
        workspace = workspace.with_allowed_read_files(discovered_skills.iter().map(|s| s.path.clone()));
    }
    if let Some(sess) = &sessions {
        sess.file_tracker()
            .set_dedup_window(runtime_profile.read_dedup_window);
        workspace = workspace
            .with_read_tracker(sess.file_tracker())
            .with_background_processes(sess.background_processes());
    }
    if let Some(ckpt) = checkpoint {
        workspace = workspace.with_checkpoint(ckpt);
    }
    if let Some(cmd) = entropy::resolve_post_edit_check_with_trust(
        post_edit_check,
        workspace_root,
        host.workspace_trusted,
    ) {
        let timeout = Duration::from_secs(config.post_edit_check_timeout_secs.unwrap_or(15));
        workspace = workspace.with_post_edit_check(cmd, timeout);
    }
    // Gate unsandboxed host LSP subprocesses identically to stdio MCP servers so `--sandbox`,
    // `--plan`, `--minimal`, and `--no-bash` never launch host language servers unnecessarily.
    let effective_lsp = if capabilities.bash && !sandbox.is_enabled() && !minimal_context {
        lsp
    } else {
        None
    };
    if let Some(lsp_mgr) = &effective_lsp {
        workspace = workspace.with_lsp(lsp_mgr.clone());
    }

    let mut effective_rules = config.permissions.clone();
    effective_rules.allow_trusted_verify = host.workspace_trusted || sandbox.is_enabled();
    if minimal_context {
        effective_rules.default_deny_dangerous = true;
        effective_rules.ask_on_recursive_rm = true;
    }

    let subagent_endpoint = config
        .resolve_subagent_endpoint(&endpoint)
        .unwrap_or_else(|| endpoint.clone());
    let subagents: Option<Arc<dyn SubagentHandler>> = (capabilities.subagents && !minimal_context).then(|| {
        Arc::new(DefaultSubagentHandler {
            project_name: project_name.to_string(),
            folders,
            endpoint: subagent_endpoint,
            observer: subagent_tx.map(|tx| {
                Arc::new(TuiSubagentObserver { tx }) as Arc<dyn entropy::SubagentObserver>
            }),
            persistence: Some(SubagentPersistence {
                store: store.clone(),
                project_id: project_id.to_string(),
            }),
            sessions,
            max_steps: config.subagent.max_steps,
            max_tokens: config.subagent.max_tokens,
            max_duration_secs: config.subagent.max_duration_secs,
            lsp: effective_lsp,
            capabilities: entropy::SubagentCapabilities {
                runner,
                sandbox,
                sandbox_writable_paths: extra_sandbox_paths,
                allow_worktree: capabilities.edits,
                rules: effective_rules.clone(),
                secret_env_vars: config_secret_env_vars.clone(),
                direct_secrets: config_direct_secrets.clone(),
            },
        }) as Arc<dyn SubagentHandler>
    });

    let hooks = if !config.hooks.is_empty() && capabilities.bash {
        let hr = HookRunner::new(config.hooks.clone(), shell_runner.clone());
        (!hr.is_empty()).then_some(hr)
    } else {
        None
    };

    let mut extra_tools: Vec<Arc<dyn ToolProvider>> = Vec::new();
    if !minimal_context {
    if config.web_fetch == Some(true) && sandbox.allows_network() {
        let cap = entropy::inline_output_cap(endpoint.context_window)
            .min(DEFAULT_WEB_FETCH_MAX_CHARS);
        let mut fetcher = WebFetchProvider::new(cap);
        if let Some((fc_url, fc_key)) = config.web_search.firecrawl_scrape_target() {
            fetcher = fetcher.with_firecrawl(fc_url, fc_key);
        }
        extra_tools.push(Arc::new(fetcher));
    }
    if config.web_search.is_enabled() && sandbox.allows_network() {
        let cap = entropy::inline_output_cap(endpoint.context_window)
            .min(DEFAULT_WEB_SEARCH_MAX_CHARS);
        extra_tools.push(Arc::new(WebSearchProvider::from_config(
            &config.web_search,
            cap,
        )));
    }
    if !config.tools.is_empty() && capabilities.bash {
        extra_tools.push(Arc::new(CustomToolRegistry::new(
            config.tools.clone(),
            shell_runner,
        )));
    }
    let allow_mcp = if !capabilities.edits && !capabilities.bash {
        // Read-only `--plan` / `--no-edits --no-bash` mode must not expose side-effecting MCP tools.
        false
    } else if !sandbox.allows_network() {
        // Offline sandbox disallows both remote HTTP MCPs and unsandboxed local stdio MCPs.
        false
    } else {
        let allow_stdio = capabilities.bash && !sandbox.is_enabled();
        allow_stdio
            || mcp.as_ref().is_some_and(|m| {
                let connected: Vec<_> = m.statuses().iter().filter(|s| s.connected).collect();
                !connected.is_empty()
                    && connected.iter().all(|s| {
                        config
                            .mcp
                            .get(&s.name)
                            .map(entropy::McpServerConfig::is_http)
                            .unwrap_or_else(|| {
                                let target = s.command.trim().to_ascii_lowercase();
                                target.starts_with("http://") || target.starts_with("https://")
                            })
                    })
            })
            || host.pending_mcp.as_ref().is_some_and(|p| {
                !p.server_names().is_empty()
                    && p.server_names().iter().all(|name| {
                        config
                            .mcp
                            .get(name)
                            .is_some_and(entropy::McpServerConfig::is_http)
                    })
            })
    };
    if allow_mcp {
        if let Some(mcp_mgr) = mcp {
            if mcp_mgr.tool_count() > 0 {
                extra_tools.push(mcp_mgr);
            }
        } else if let Some(pending) = host.pending_mcp
            && !pending.server_names().is_empty()
        {
            extra_tools.push(pending);
        }
    }
    }

    Ok(TurnConfig {
        store,
        endpoint,
        system_prompt: entropy::prompt::build(&prompt_cfg),
        workspace,
        approvals,
        approval_rules: effective_rules,
        non_interactive,
        subagents,
        extra_tools,
        hooks,
        compaction: config.compaction.clone(),
        minimal_context,
        resource_meter: config.resource_meter_enabled(),
        max_steps: MAX_STEPS,
    })
}


static KBD_ENHANCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Best-effort terminal mode teardown used by `TerminalGuard::restore_raw` (and panic hook).
/// Always emits `EndSynchronizedUpdate` first so a mid-frame panic never leaves the terminal
/// buffering output indefinitely, and attempts every restore step without short-circuiting.
fn restore_terminal_with<W, F>(
    out: &mut W,
    pop_kbd: bool,
    inline_mode: bool,
    entered_alt: bool,
    enabled_paste: bool,
    disable_raw: F,
) -> io::Result<()>
where
    W: io::Write,
    F: FnOnce() -> io::Result<()>,
{
    let _ = execute!(out, EndSynchronizedUpdate);
    if pop_kbd {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
    let raw_res = disable_raw();
    let exec_res = if inline_mode {
        if enabled_paste {
            execute!(out, DisableBracketedPaste)
        } else {
            Ok(())
        }
    } else if entered_alt {
        execute!(
            out,
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        )
    } else {
        Ok(())
    };
    let cursor_res = execute!(out, crossterm::cursor::Show);
    raw_res?;
    exec_res?;
    cursor_res?;
    Ok(())
}

#[cfg(unix)]
struct ResizeSignal {
    sigwinch: Option<tokio::signal::unix::Signal>,
}

#[cfg(not(unix))]
struct ResizeSignal;

impl ResizeSignal {
    fn install() -> Self {
        #[cfg(unix)]
        {
            Self {
                sigwinch: tokio::signal::unix::signal(
                    tokio::signal::unix::SignalKind::window_change(),
                )
                .ok(),
            }
        }
        #[cfg(not(unix))]
        {
            Self
        }
    }

    async fn wait(&mut self) {
        #[cfg(unix)]
        {
            if let Some(s) = self.sigwinch.as_mut() {
                let _ = s.recv().await;
                return;
            }
        }
        std::future::pending::<()>().await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_tui(
    workspace_root: PathBuf,
    store: ChatStore,
    custom_chats_dir: Option<PathBuf>,
    connection: connect::Connection,
    initial_spec: ConnectionSpec,
    config: EntropyConfig,
    config_warnings: Vec<String>,
    workspace_trust: WorkspaceTrustStatus,
    pending_trust: Option<Box<PendingWorkspaceTrust>>,
    cli_overrides: state::CliConfigOverrides,
    cli_trust_workspace: bool,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    start_in_plan_mode: bool,
    max_steps: usize,
    initial_chat: Chat,
    initial_images: Vec<ImageAttachment>,
    inline_mode: bool,
    worktree_info: Option<entropy::SessionWorktreeInfo>,
) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;

    let term_restored = Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct TerminalGuard {
        inline_mode: bool,
        entered_alt: bool,
        enabled_paste: bool,
        restored: Arc<std::sync::atomic::AtomicBool>,
        active: bool,
    }
    impl TerminalGuard {
        fn restore_raw(
            inline_mode: bool,
            entered_alt: bool,
            enabled_paste: bool,
            restored: &std::sync::atomic::AtomicBool,
        ) {
            if restored.swap(true, Ordering::SeqCst) {
                return;
            }
            let mut out = io::stdout();
            let pop_kbd = KBD_ENHANCED.swap(false, Ordering::SeqCst);
            let _ = restore_terminal_with(
                &mut out,
                pop_kbd,
                inline_mode,
                entered_alt,
                enabled_paste,
                disable_raw_mode,
            );
        }
    }
    impl Drop for TerminalGuard {
        fn drop(&mut self) {
            if self.active {
                Self::restore_raw(
                    self.inline_mode,
                    self.entered_alt,
                    self.enabled_paste,
                    &self.restored,
                );
                self.active = false;
            }
        }
    }

    // Install a panic hook so terminal raw mode / alternate screen is restored only when the
    // TUI thread itself panics (background Tokio worker panics must not corrupt the active screen).
    let tui_thread = std::thread::current().id();
    let hook_restored = Arc::clone(&term_restored);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().id() == tui_thread {
            TerminalGuard::restore_raw(inline_mode, !inline_mode, true, &hook_restored);
        }
        prev_hook(info);
    }));

    enable_raw_mode()?;
    let mut term_guard = TerminalGuard {
        inline_mode,
        entered_alt: false,
        enabled_paste: false,
        restored: Arc::clone(&term_restored),
        active: true,
    };

    let mut stdout = io::stdout();
    let kbd_enhanced = supports_keyboard_enhancement().unwrap_or(false);
    let mut terminal = if inline_mode {
        let (_, rows) = crossterm::terminal::size().unwrap_or((100, 28));
        let inline_h = rows.saturating_sub(4).clamp(10, 18);
        execute!(stdout, EnableBracketedPaste)?;
        term_guard.enabled_paste = true;
        if kbd_enhanced
            && execute!(
                stdout,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )
            .is_ok()
        {
            KBD_ENHANCED.store(true, Ordering::SeqCst);
        }
        let backend = CrosstermBackend::new(stdout);
        Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Inline(inline_h),
            },
        )?
    } else {
        execute!(
            stdout,
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        )?;
        term_guard.entered_alt = true;
        term_guard.enabled_paste = true;
        if kbd_enhanced
            && execute!(
                stdout,
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )
            .is_ok()
        {
            KBD_ENHANCED.store(true, Ordering::SeqCst);
        }
        let backend = CrosstermBackend::new(stdout);
        Terminal::new(backend)?
    };

    let mut app_state = AppState::new(
        workspace_root,
        store,
        connection,
        config,
        approvals,
        capabilities,
        initial_chat,
    )
    .with_cli_options(start_in_plan_mode, max_steps)
    .with_cli_launch_flags(cli_overrides, cli_trust_workspace)
    .with_workspace_trust(workspace_trust, pending_trust);
    app_state.pending_images = initial_images;
    app_state.inline_mode = inline_mode;
    if app_state.minimal_context {
        app_state.saved_approvals_before_minimal = Some(
            app_state
                .cli_overrides
                .approvals
                .or_else(|| app_state.config.approval_policy())
                .unwrap_or(ApprovalPolicy::Commands),
        );
        let approvals_note = match app_state.effective_approvals() {
            ApprovalPolicy::Never => "approvals OFF",
            ApprovalPolicy::Commands => "approvals: commands",
            ApprovalPolicy::Everything => "approvals: everything",
        };
        app_state.push_notice(
            format!(
                "Minimal context mode ON (bash-only, {approvals_note}; catastrophic commands & non-/tmp `rm -rf` remain guarded). Use `/minimal off` to restore full tools & approvals."
            ),
            true,
        );
    }
    for warn in config_warnings {
        app_state.push_notice(warn, true);
    }
    if let Some(wt) = worktree_info {
        let verb = if wt.reused { "Attached to" } else { "Created" };
        app_state.push_notice(
            format!(
                "{verb} isolated session worktree `{}` ({}).",
                wt.branch,
                wt.path.display()
            ),
            false,
        );
        app_state.worktree_info = Some(wt);
    }

    // Ensure terminal is always restored even on error or panic.
    let result = tui_event_loop(&mut terminal, app_state, initial_spec, custom_chats_dir).await;

    // Best-effort restore every terminal mode without short-circuiting so a failure in
    // `disable_raw_mode()` never skips leaving the alternate screen or showing the cursor.
    let _ = execute!(terminal.backend_mut(), EndSynchronizedUpdate);
    if KBD_ENHANCED.swap(false, Ordering::SeqCst) {
        let _ = execute!(terminal.backend_mut(), PopKeyboardEnhancementFlags);
    }
    let raw_res = disable_raw_mode();
    let exec_res = if inline_mode {
        execute!(terminal.backend_mut(), DisableBracketedPaste)
    } else {
        execute!(
            terminal.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        )
    };
    let cursor_res = terminal.show_cursor();
    term_restored.store(true, Ordering::SeqCst);
    term_guard.active = false;
    raw_res?;
    exec_res?;
    cursor_res?;
    result
}

fn is_repeatable_key(key: &crossterm::event::KeyEvent) -> bool {
    use crossterm::event::{KeyCode, KeyModifiers};
    if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c' | 'q')) {
        return false;
    }
    matches!(
        key.code,
        KeyCode::Backspace
            | KeyCode::Delete
            | KeyCode::Left
            | KeyCode::Right
            | KeyCode::Up
            | KeyCode::Down
            | KeyCode::PageUp
            | KeyCode::PageDown
            | KeyCode::Home
            | KeyCode::End
            | KeyCode::Char(_)
    )
}

#[cfg(unix)]
struct TermSignals {
    sigterm: Option<tokio::signal::unix::Signal>,
    sighup: Option<tokio::signal::unix::Signal>,
}

#[cfg(not(unix))]
struct TermSignals;

impl TermSignals {
    fn install() -> Self {
        #[cfg(unix)]
        {
            Self {
                sigterm: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .ok(),
                sighup: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok(),
            }
        }
        #[cfg(not(unix))]
        {
            Self
        }
    }

    async fn wait(&mut self) {
        #[cfg(unix)]
        {
            let term = async {
                if let Some(s) = self.sigterm.as_mut() {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            let hup = async {
                if let Some(s) = self.sighup.as_mut() {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            tokio::select! {
                _ = term => {}
                _ = hup => {}
            }
        }
        #[cfg(not(unix))]
        {
            std::future::pending::<()>().await
        }
    }
}

async fn tui_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    mut state: AppState,
    initial_spec: ConnectionSpec,
    custom_chats_dir: Option<PathBuf>,
) -> anyhow::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<TuiEvent>();
    let mut term_events = EventStream::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(80));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Dedicated 20 FPS ticker for the looping 3D Braille welcome animation (0% CPU once chat starts).
    let mut welcome_ticker = tokio::time::interval(Duration::from_millis(50));
    welcome_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut term_signals = TermSignals::install();
    let mut resize_signal = ResizeSignal::install();
    let mut last_screen_buffer: Option<ratatui::buffer::Buffer> = None;
    let mut ws_refresh_in_flight = false;
    let mut ws_refresh_dirty = false;

    if state.config.web_search.is_enabled() {
        if !state.sandbox.allows_network() {
            state.push_notice(
                "Web search is disabled while offline sandbox (`--sandbox workspace`) is active.",
                false,
            );
        } else if state.config.web_search.provider.is_none() {
            state.push_notice(
                "Web search enabled (provider: duckduckgo, zero-key default). You can configure other providers (`searxng`, `firecrawl`, `kagi`, `brave`, `tavily`, `exa`) under `[web_search]` in `~/.config/entropy/config.toml`.",
                false,
            );
        }
    }

    // Kick off ALL initialization probes asynchronously in parallel so frame 1 renders in <10ms
    // and the user can immediately type and even queue a prompt before the backend responds.
    {
        state.connect_seq = state.connect_seq.wrapping_add(1);
        let connect_seq = state.connect_seq;
        let tx = tx.clone();
        tokio::spawn(async move {
            let conn = resolve_connection_spec(initial_spec).await;
            let _ = tx.send(TuiEvent::Connected {
                seq: connect_seq,
                connection: conn,
            });
        });
    }
    {
        let root = state.workspace_root.clone();
        let trusted = state.is_workspace_trusted();
        let ws_seq = state.workspace_seq;
        let tx = tx.clone();
        tokio::task::spawn_blocking(move || {
            let global_dirs = skills::default_global_dirs();
            let discovered = skills::discover_in_with_trust(Some(&root), &global_dirs, trusted);
            let _ = tx.send(TuiEvent::SkillsLoaded {
                seq: ws_seq,
                skills: discovered,
            });
        });
    }
    {
        let root = state.workspace_root.clone();
        let ws_seq = state.workspace_seq;
        let tx = tx.clone();
        tokio::task::spawn_blocking(move || {
            let indexed = files::index_workspace_files(&root);
            let _ = tx.send(TuiEvent::FilesIndexed {
                seq: ws_seq,
                files: indexed,
            });
        });
    }
    spawn_git_probe(&state.workspace_root, state.workspace_seq, &tx);
    if state.config.auto_update_check_enabled() {
        let tx_upd = tx.clone();
        tokio::spawn(async move {
            let result = entropy::check_for_update(false)
                .await
                .map_err(|e| format!("{e:#}"));
            let _ = tx_upd.send(TuiEvent::UpdateCheckFinished {
                result,
                silent: true,
            });
        });
    }
    spawn_mcp_connect_with_pending(&mut state, &tx);

    let mut dirty = true;
    let mut urgent_draw = true;
    const FRAME_BUDGET: Duration = Duration::from_millis(16);
    let mut last_draw_at = Instant::now() - FRAME_BUDGET;
    let mut osc7577 = resume::Osc7577Resume::from_env();
    let mut idle_check = tokio::time::interval(Duration::from_secs(15));
    idle_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut warm_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut warm_handle_seq: u64 = 0;
    const IDLE_WARM_AFTER: Duration = Duration::from_secs(270);
    const MAX_IDLE_WARMS: u8 = 3;

    while !state.should_quit {
        if osc7577.is_active() {
            // Only emit `--session <id>` once the chat has messages persisted to disk;
            // otherwise restoring a brand-new empty chat would fail with file-not-found.
            let session_arg = if state.chat.messages.is_empty() {
                ""
            } else {
                state.chat.id.as_str()
            };
            let cmd = resume::build_resume_command(
                session_arg,
                &state.workspace_root,
                custom_chats_dir.as_deref(),
                state.connection.profile.as_deref(),
                state.plan_mode,
                state.sandbox,
                state.persistent_shell,
            );
            osc7577.update(cmd);
        }
        if (state.busy || state.warm_seq != warm_handle_seq)
            && let Some(handle) = warm_handle.take()
        {
            handle.abort();
            state.cache_warm_in_flight = false;
        }
        let mut pending_frame_wait: Option<Duration> = None;
        if dirty {
            let elapsed = last_draw_at.elapsed();
            if urgent_draw || elapsed >= FRAME_BUDGET {
                if state.inline_mode {
                    flush_inline_messages(terminal, &mut state)?;
                }
                let _ = execute!(terminal.backend_mut(), BeginSynchronizedUpdate);
                let draw_res = terminal.draw(|f| ui::draw(f, &state)).map(|completed| {
                    if state.overlay.is_some() && state.screen_selection.is_some() {
                        last_screen_buffer = Some(completed.buffer.clone());
                    } else if state.overlay.is_none() {
                        last_screen_buffer = None;
                    }
                });
                let _ = execute!(terminal.backend_mut(), EndSynchronizedUpdate);
                draw_res?;
                dirty = false;
                urgent_draw = false;
                last_draw_at = Instant::now();
            } else {
                pending_frame_wait = Some(FRAME_BUDGET.saturating_sub(elapsed));
            }
        }

        let welcome_visible = state.chat.messages.is_empty()
            && state.streaming_content.is_empty()
            && state.streaming_reasoning.is_empty()
            && state.overlay.is_none()
            && state.pending_approval.is_none();
        let welcome_stage_fits = state
            .transcript_render_width
            .get()
            .saturating_sub(6)
            .clamp(24, 78)
            .saturating_sub(4)
            >= 50;
        let welcome_animating =
            welcome_visible && welcome_stage_fits && !state.busy && !state.inline_mode;
        let needs_animation = state.busy
            || state.connection.connecting
            || welcome_animating
            || state.queued_prompt.is_some()
            || !state.queued_turn_items.is_empty()
            || state.active_subagents.values().any(|s| s.is_running());
        let toast_expiry = if !needs_animation {
            state.toast_remaining()
        } else {
            None
        };

        tokio::select! {
            biased;
            _ = term_signals.wait() => {
                state.should_quit = true;
            }
            _ = resize_signal.wait() => {
                state.clear_selection();
                dirty = true;
                urgent_draw = true;
            }
            maybe_ev = term_events.next() => {
                let Some(Ok(first_ev)) = maybe_ev else {
                    break;
                };
                // Drain immediately ready terminal events (up to 64) before drawing so high-rate
                // mouse drags, wheel bursts, and key repeats coalesce cleanly within FRAME_BUDGET.
                let mut next_ev = Some(first_ev);
                let mut stream_closed = false;
                let mut processed = 0usize;
                while let Some(ev) = next_ev.take() {
                    let mut recreated_stream = false;
                    match ev {
                        Event::Key(key)
                            if key.kind == KeyEventKind::Press
                                || (key.kind == KeyEventKind::Repeat
                                    && state.pending_approval.is_none()
                                    && is_repeatable_key(&key)) =>
                        {
                            dirty = true;
                            if key.kind == KeyEventKind::Press {
                                urgent_draw = true;
                            }
                            match handle_key_event(&mut state, key, &tx) {
                                LoopEffect::None => {}
                                LoopEffect::OpenEditor => {
                                    drop(term_events);
                                    if let Err(err) = open_external_editor(terminal, &mut state) {
                                        state.push_notice(format!("External editor error: {err:#}"), true);
                                    }
                                    term_events = EventStream::new();
                                    recreated_stream = true;
                                }
                                LoopEffect::EditMemory => {
                                    drop(term_events);
                                    if let Err(err) = open_memory_editor(terminal, &mut state) {
                                        state.push_notice(format!("Memory editor error: {err:#}"), true);
                                    }
                                    term_events = EventStream::new();
                                    recreated_stream = true;
                                }
                                LoopEffect::EditConfig => {
                                    drop(term_events);
                                    if let Err(err) = open_config_editor(terminal, &mut state) {
                                        state.push_notice(format!("Config editor error: {err:#}"), true);
                                    }
                                    term_events = EventStream::new();
                                    recreated_stream = true;
                                }
                                LoopEffect::PasteClipboardImage => {
                                    spawn_clipboard_image_attach(&tx);
                                }
                                LoopEffect::RawScrollback => {
                                    if state.inline_mode {
                                        state.raw_mode = !state.raw_mode;
                                        state.push_notice(
                                            if state.raw_mode {
                                                "Raw borderless rendering: on (copy-friendly)."
                                            } else {
                                                "Raw borderless rendering: off."
                                            },
                                            false,
                                        );
                                    } else {
                                        drop(term_events);
                                        enter_raw_scrollback_view(terminal, &state)?;
                                        term_events = EventStream::new();
                                        recreated_stream = true;
                                    }
                                }
                                LoopEffect::CopyLastResponse => {
                                    copy_last_response(&mut state);
                                }
                                LoopEffect::CopyText { label, text } => {
                                    copy_text_to_clipboard(&mut state, &label, &text);
                                }
                            }
                        }
                        Event::Mouse(mouse) => {
                            let is_continuous_motion = matches!(
                                mouse.kind,
                                MouseEventKind::Drag(_)
                                    | MouseEventKind::ScrollUp
                                    | MouseEventKind::ScrollDown
                            );
                            match handle_mouse_event(&mut state, mouse) {
                                MouseEffect::None => {}
                                MouseEffect::Redraw => {
                                    dirty = true;
                                    if !is_continuous_motion {
                                        urgent_draw = true;
                                    }
                                }
                                MouseEffect::CopyText { label, text } => {
                                    copy_text_to_clipboard(&mut state, &label, &text);
                                    dirty = true;
                                    urgent_draw = true;
                                }
                                MouseEffect::CopyScreenSelection => {
                                    if let Some(sel) = state.screen_selection
                                        && let Some(buf) = last_screen_buffer.as_ref()
                                        && let Some(text) = ui::extract_screen_selection(buf, sel)
                                    {
                                        copy_text_to_clipboard(&mut state, "selection", &text);
                                    }
                                    dirty = true;
                                    urgent_draw = true;
                                }
                            }
                        }
                        Event::Paste(pasted) => {
                            if handle_paste_event(&mut state, &pasted, &tx) {
                                dirty = true;
                                urgent_draw = true;
                            }
                        }
                        Event::Resize(_, _) => {
                            state.clear_selection();
                            dirty = true;
                            urgent_draw = true;
                        }
                        _ => {}
                    }
                    processed += 1;
                    if state.should_quit || recreated_stream || processed >= 64 {
                        break;
                    }
                    // Drain any already-buffered terminal events directly via non-blocking
                    // `crossterm::event::poll(ZERO)` rather than `term_events.next().now_or_never()`:
                    // `now_or_never()` polls `EventStream` with a no-op waker, which arms
                    // crossterm's background reader thread with that no-op waker and causes
                    // `EventStream` to ignore the real Tokio waker on the subsequent `select!`,
                    // stalling idle resize/input wakeups until the 15s `idle_check` tick.
                    match crossterm::event::poll(Duration::ZERO) {
                        Ok(true) => match crossterm::event::read() {
                            Ok(ev) => next_ev = Some(ev),
                            Err(_) => {
                                stream_closed = true;
                                break;
                            }
                        },
                        Ok(false) => break,
                        Err(_) => {
                            stream_closed = true;
                            break;
                        }
                    }
                }
                if stream_closed {
                    break;
                }
            }
            Some(ev) = rx.recv() => {
                dirty = true;
                let is_streaming_chunk = |e: &TuiEvent| {
                    matches!(
                        e,
                        TuiEvent::DeltaAvailable { .. }
                            | TuiEvent::Harness {
                                event: entropy::HarnessEvent::Delta { .. }
                                    | entropy::HarnessEvent::ToolOutput { .. },
                                ..
                            }
                            | TuiEvent::Subagent(entropy::SubagentEvent::LiveText { .. })
                    )
                };
                if !is_streaming_chunk(&ev) {
                    urgent_draw = true;
                }
                let mut refresh_git = matches!(
                    &ev,
                    TuiEvent::TurnFinished { .. }
                        | TuiEvent::ShellFinished { .. }
                        | TuiEvent::PatchApplied { .. }
                );
                if matches!(&ev, TuiEvent::FilesIndexed { seq, .. } if *seq == state.workspace_seq) {
                    ws_refresh_in_flight = false;
                    if ws_refresh_dirty {
                        ws_refresh_dirty = false;
                        refresh_git = true;
                    }
                }
                let mut check_queued = matches!(
                    &ev,
                    TuiEvent::Connected { seq, .. } if *seq == state.connect_seq
                );
                state.apply_event(ev);
                // Cap per-tick draining so high-volume ToolOutput/Delta bursts never starve
                // user input (Esc / Ctrl+C) or terminal redraws.
                let mut drained = 0usize;
                while drained < 256
                    && let Ok(next) = rx.try_recv()
                {
                    drained += 1;
                    if !is_streaming_chunk(&next) {
                        urgent_draw = true;
                    }
                    if matches!(
                        &next,
                        TuiEvent::TurnFinished { .. }
                            | TuiEvent::ShellFinished { .. }
                            | TuiEvent::PatchApplied { .. }
                    ) {
                        refresh_git = true;
                    }
                    if matches!(
                        &next,
                        TuiEvent::FilesIndexed { seq, .. } if *seq == state.workspace_seq
                    ) {
                        ws_refresh_in_flight = false;
                        if ws_refresh_dirty {
                            ws_refresh_dirty = false;
                            refresh_git = true;
                        }
                    }
                    if matches!(
                        &next,
                        TuiEvent::Connected { seq, .. } if *seq == state.connect_seq
                    ) {
                        check_queued = true;
                    }
                    state.apply_event(next);
                }
                if refresh_git {
                    if ws_refresh_in_flight {
                        ws_refresh_dirty = true;
                    } else {
                        ws_refresh_in_flight = true;
                        let ws_seq = state.workspace_seq;
                        spawn_git_probe(&state.workspace_root, ws_seq, &tx);
                        let root = state.workspace_root.clone();
                        let tx_idx = tx.clone();
                        tokio::task::spawn_blocking(move || {
                            let indexed = files::index_workspace_files(&root);
                            let _ = tx_idx.send(TuiEvent::FilesIndexed {
                                seq: ws_seq,
                                files: indexed,
                            });
                        });
                    }
                }
                if check_queued {
                    flush_queued_prompt(&mut state, &tx);
                }
            }
            _ = tokio::time::sleep(pending_frame_wait.unwrap_or(Duration::from_secs(3600))), if pending_frame_wait.is_some() => {
                urgent_draw = true;
            }
            _ = welcome_ticker.tick(), if welcome_animating => {
                if state.toast.is_some() && state.active_toast().is_none() {
                    state.toast = None;
                }
                state.tick = state.tick.wrapping_add(1);
                dirty = true;
                urgent_draw = true;
            }
            _ = ticker.tick(), if needs_animation && !welcome_animating => {
                if state.toast.is_some() && state.active_toast().is_none() {
                    state.toast = None;
                }
                state.tick = state.tick.wrapping_add(1);
                dirty = true;
                urgent_draw = true;
            }
            _ = tokio::time::sleep(toast_expiry.unwrap_or(Duration::from_secs(3600))), if toast_expiry.is_some() => {
                if state.toast.is_some() && state.active_toast().is_none() {
                    state.toast = None;
                    dirty = true;
                    urgent_draw = true;
                }
            }
            _ = idle_check.tick() => {
                let can_warm = state.connection.cache_warming == entropy::CacheWarmingMode::Idle
                    && state.connection.wire == entropy::WireProtocol::AnthropicMessages
                    && !state.busy
                    && !state.connection.connecting
                    && !state.cache_warm_in_flight
                    && !state.chat.messages.is_empty()
                    && state.idle_warm_count < MAX_IDLE_WARMS
                    && state
                        .last_llm_activity
                        .is_some_and(|t| t.elapsed() >= IDLE_WARM_AFTER);
                if can_warm {
                    let workspace_trusted = state.is_workspace_trusted();
                    let host = TurnHostOverrides {
                        host_fs: None,
                        runner: state
                            .persistent_shell
                            .then(|| state.persistent_shell_runner()),
                        workspace_trusted,
                        goal: state.chat.goal.clone(),
                        pending_mcp: state.mcp_pending.clone(),
                        minimal_context: state.minimal_context,
                    };
                    if let Ok(turn_cfg) = build_turn_config_with_host(
                        &state.project_name,
                        &state.project_id,
                        &state.workspace_root,
                        state.store.clone(),
                        &state.connection,
                        &state.config,
                        state.post_edit_check.as_deref(),
                        state.mcp_manager.clone(),
                        state.lsp_manager.clone(),
                        &state.skills,
                        state.approvals,
                        state.sandbox,
                        state.capabilities,
                        Some(state.sessions.clone()),
                        None,
                        None,
                        false,
                        host,
                    ) {
                        state.cache_warm_in_flight = true;
                        state.idle_warm_count = state.idle_warm_count.saturating_add(1);
                        state.warm_seq = state.warm_seq.wrapping_add(1);
                        let seq = state.warm_seq;
                        warm_handle_seq = seq;
                        let chat_id = state.chat.id.clone();
                        let tools = turn_cfg.tool_definitions();
                        let ep = turn_cfg.endpoint;
                        let model = ep.model.clone();
                        let completions_url = ep.completions_url.clone();
                        let mut active = entropy::context::active_messages_for_wire(
                            &state.chat,
                            entropy::WireProtocol::AnthropicMessages,
                        );
                        let warm_budget = entropy::ContextBudget::for_window_and_wire(
                            ep.context_window,
                            entropy::WireProtocol::AnthropicMessages,
                        )
                        .with_compaction_buffer(state.config.compaction.buffer.as_deref());
                        let _ = entropy::context::reapply_existing_pruning_stubs(
                            &mut active,
                            &warm_budget,
                            &state.chat.prune_state,
                        );
                        let sys = turn_cfg.system_prompt;
                        let tx_warm = tx.clone();
                        warm_handle = Some(tokio::spawn(async move {
                            let client = entropy::http_client();
                            let res =
                                entropy::warm_prompt_cache(&client, &ep, &sys, &active, &tools)
                                    .await
                                    .map_err(|e| format!("{e:#}"));
                            let _ = tx_warm.send(TuiEvent::CacheWarmed {
                                seq,
                                chat_id,
                                model,
                                completions_url,
                                result: res,
                            });
                        }));
                    }
                }
            }
        }
    }

    if let Some(handle) = warm_handle.take() {
        handle.abort();
    }
    if state.should_quit {
        osc7577.clear();
    }
    state.sessions.stop_all();
    Ok(())
}

/// Computes the exclusive upper message index safe to flush to native scrollback in `--inline`
/// mode, stopping before any assistant message that still has pending/unanswered tool calls.
pub(crate) fn inline_flushable_limit(
    messages: &[serde_json::Value],
    emitted: usize,
    completed_calls: &std::collections::HashSet<String>,
) -> usize {
    let mut limit = emitted.min(messages.len());
    while limit < messages.len() {
        let msg = &messages[limit];
        if msg["role"].as_str() == Some("assistant")
            && let Some(calls) = msg["tool_calls"].as_array()
            && calls.iter().any(|c| {
                let id = c["id"].as_str().unwrap_or("");
                !id.is_empty() && !completed_calls.contains(id)
            })
        {
            break;
        }
        limit += 1;
    }
    limit
}

/// Flushes newly finalized messages directly into native terminal scrollback in `--inline` mode.
fn flush_inline_messages(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let total = state.chat.messages.len();
    if state.emitted_message_count >= total {
        return Ok(());
    }
    let width = terminal.size().map(|s| s.width as usize).unwrap_or(100).max(20);
    let mut cache = state.transcript_cache.borrow_mut();
    cache.sync_metadata(&state.chat.messages);
    let flush_limit = inline_flushable_limit(
        &state.chat.messages,
        state.emitted_message_count,
        &cache.completed_calls,
    );
    if flush_limit <= state.emitted_message_count {
        return Ok(());
    }
    state.transcript_selection = None;
    for idx in state.emitted_message_count..flush_limit {
        let leading_notices: Vec<&crate::state::NoticeEntry> = state
            .notices
            .iter()
            .filter(|n| n.after_message == idx)
            .collect();
        let lines = ui::render_message_for_scrollback_with_completed(
            &state.chat.messages[idx],
            &cache.call_meta,
            &cache.completed_calls,
            &leading_notices,
            state.show_thinking,
            state.expand_tools,
            state.raw_mode,
            width,
        );
        if !lines.is_empty() {
            let h = lines.len().min(u16::MAX as usize) as u16;
            terminal.insert_before(h, |buf| {
                use ratatui::widgets::Widget;
                ratatui::widgets::Paragraph::new(lines).render(buf.area, buf);
            })?;
        }
    }
    drop(cache);
    state.emitted_message_count = flush_limit;
    Ok(())
}

/// Leaves alternate screen & disables mouse capture so the user can natively scroll, select,
/// and copy any part of the plain-text transcript, then restores the TUI on keypress.
fn enter_raw_scrollback_view(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &AppState,
) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    let had_kbd = KBD_ENHANCED.swap(false, Ordering::SeqCst);
    if had_kbd {
        let _ = execute!(terminal.backend_mut(), PopKeyboardEnhancementFlags);
    }
    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    )?;
    terminal.show_cursor()?;

    let plain = ui::format_plain_transcript(state);
    let mut out = io::stdout();
    writeln!(out, "\n--- Entropy Raw Scrollback (native select & copy active) ---")?;
    if plain.trim().is_empty() {
        writeln!(out, "(empty transcript)")?;
    } else {
        write!(out, "{plain}")?;
    }
    writeln!(
        out,
        "--- Press Enter, Esc, q, {}, or F4 to return to Entropy ---",
        ui::ALT_R_LABEL
    )?;
    out.flush()?;

    let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
    enable_raw_mode()?;
    loop {
        match crossterm::event::read() {
            Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                let exit = matches!(key.code, KeyCode::Enter | KeyCode::Esc | KeyCode::Char('q'))
                    || matches!(
                        match_alt_shortcut_with(key, macos_opt_chars),
                        Some(AltShortcut::RawScrollback)
                    )
                    || (key.modifiers.contains(KeyModifiers::CONTROL)
                        && key.code == KeyCode::Char('c'));
                if exit {
                    break;
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }

    execute!(
        terminal.backend_mut(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    if had_kbd
        && execute!(
            terminal.backend_mut(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )
        .is_ok()
    {
        KBD_ENHANCED.store(true, Ordering::SeqCst);
    }
    terminal.clear()?;
    Ok(())
}

/// Routes bracketed paste events with the same precedence as `handle_key_event`:
/// modal overlay -> pending approval (inline feedback or ignored) -> transcript search -> composer.
/// Returns `true` when state changed and a redraw is needed.
pub(crate) fn handle_paste_event(
    state: &mut AppState,
    pasted: &str,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    if state.overlay.is_some() {
        handle_overlay_paste(state, pasted, tx)
    } else if state.pending_approval.is_some() {
        if let Some(draft) = state.approval_feedback.as_mut() {
            let clean = crate::ui::format::sanitize_terminal_text(pasted);
            let single = clean.split_whitespace().collect::<Vec<_>>().join(" ");
            if !single.is_empty() {
                draft.push_str(&single);
                return true;
            }
        }
        false
    } else if let Some(search) = state.transcript_search.as_mut() {
        let clean = crate::ui::format::sanitize_terminal_text(pasted);
        let single = clean.split_whitespace().collect::<Vec<_>>().join(" ");
        if !single.is_empty() {
            search.query.push_str(&single);
            search.current = 0;
            search.pending_jump.set(true);
            state.auto_follow = false;
            return true;
        }
        false
    } else {
        if !try_attach_dropped_image(state, pasted, tx) {
            state.composer.insert_paste(pasted);
            state.on_composer_edited();
        }
        true
    }
}

/// Terminal suspend/restore primitive operations used around external subprocesses (e.g. `$EDITOR`).
trait TerminalSuspendOps {
    fn pop_kbd(&mut self);
    fn disable_raw(&mut self) -> io::Result<()>;
    fn suspend_modes(&mut self, inline_mode: bool) -> io::Result<()>;
    fn enable_raw(&mut self) -> io::Result<()>;
    fn enter_alt(&mut self) -> io::Result<()>;
    fn enable_mouse(&mut self) -> io::Result<()>;
    fn enable_paste(&mut self) -> io::Result<()>;
    fn push_kbd(&mut self) -> io::Result<()>;
    fn clear_terminal(&mut self) -> io::Result<()>;
}

struct CrosstermSuspendOps<'a>(&'a mut Terminal<CrosstermBackend<io::Stdout>>);

impl TerminalSuspendOps for CrosstermSuspendOps<'_> {
    fn pop_kbd(&mut self) {
        let _ = execute!(self.0.backend_mut(), PopKeyboardEnhancementFlags);
    }

    fn disable_raw(&mut self) -> io::Result<()> {
        disable_raw_mode()
    }

    fn suspend_modes(&mut self, inline_mode: bool) -> io::Result<()> {
        if inline_mode {
            execute!(self.0.backend_mut(), DisableBracketedPaste)?;
        } else {
            execute!(
                self.0.backend_mut(),
                LeaveAlternateScreen,
                DisableMouseCapture,
                DisableBracketedPaste
            )?;
        }
        self.0.show_cursor()
    }

    fn enable_raw(&mut self) -> io::Result<()> {
        enable_raw_mode()
    }

    fn enter_alt(&mut self) -> io::Result<()> {
        execute!(self.0.backend_mut(), EnterAlternateScreen)
    }

    fn enable_mouse(&mut self) -> io::Result<()> {
        execute!(self.0.backend_mut(), EnableMouseCapture)
    }

    fn enable_paste(&mut self) -> io::Result<()> {
        execute!(self.0.backend_mut(), EnableBracketedPaste)
    }

    fn push_kbd(&mut self) -> io::Result<()> {
        use std::sync::atomic::Ordering;
        execute!(
            self.0.backend_mut(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )?;
        KBD_ENHANCED.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn clear_terminal(&mut self) -> io::Result<()> {
        self.0.clear()
    }
}

/// Best-effort restoration of all TUI terminal modes after suspending for an external process.
/// Attempts every step without short-circuiting on `?` and returns the first error encountered
/// only after every restoration step has been attempted.
fn restore_after_suspend<O: TerminalSuspendOps>(
    ops: &mut O,
    inline_mode: bool,
    had_kbd: bool,
) -> io::Result<()> {
    let mut first_err: Option<io::Error> = None;
    let mut record = |res: io::Result<()>| {
        if let Err(err) = res
            && first_err.is_none()
        {
            first_err = Some(err);
        }
    };
    record(ops.enable_raw());
    if inline_mode {
        record(ops.enable_paste());
    } else {
        record(ops.enter_alt());
        record(ops.enable_mouse());
        record(ops.enable_paste());
    }
    if had_kbd {
        let _ = ops.push_kbd();
    }
    record(ops.clear_terminal());
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Suspends the terminal, invokes `run_cmd`, and always performs best-effort terminal restoration.
/// If suspend fails partway after `disable_raw()` succeeded, restores terminal modes before
/// propagating the suspend error.
fn run_with_terminal_suspend<O, F, T>(
    ops: &mut O,
    inline_mode: bool,
    had_kbd: bool,
    run_cmd: F,
) -> anyhow::Result<T>
where
    O: TerminalSuspendOps,
    F: FnOnce() -> T,
{
    if had_kbd {
        ops.pop_kbd();
    }
    if let Err(err) = ops.disable_raw() {
        if had_kbd {
            let _ = ops.push_kbd();
        }
        return Err(err.into());
    }
    if let Err(suspend_err) = ops.suspend_modes(inline_mode) {
        let _ = restore_after_suspend(ops, inline_mode, had_kbd);
        return Err(suspend_err.into());
    }
    let output = run_cmd();
    restore_after_suspend(ops, inline_mode, had_kbd)?;
    Ok(output)
}

/// Splits an `$VISUAL` / `$EDITOR` command string into `(program, args)`.
///
/// If the trimmed string directly matches an existing file path (e.g. an unquoted path with spaces
/// such as `C:\Program Files\Notepad++\notepad++.exe`), it is executed directly without splitting.
/// Otherwise, tokens are split respecting single and double quotes (with POSIX backslash escaping
/// on Unix and preserving Windows path backslashes outside `\"`).
fn resolve_editor_command(editor: &str) -> (String, Vec<String>) {
    let default_editor = if cfg!(windows) { "notepad" } else { "vi" };
    let trimmed = editor.trim();
    if trimmed.is_empty() {
        return (default_editor.into(), Vec::new());
    }
    if std::path::Path::new(trimmed).is_file() {
        return (trimmed.to_string(), Vec::new());
    }
    let mut parts = split_editor_args(trimmed, cfg!(windows));
    if parts.is_empty() || parts[0].trim().is_empty() {
        return (default_editor.into(), Vec::new());
    }
    let program = parts.remove(0);
    (program, parts)
}

fn split_editor_args(input: &str, windows: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(&next) = chars.peek() {
                    if windows {
                        if next == '"' {
                            chars.next();
                            cur.push('"');
                        } else {
                            cur.push('\\');
                        }
                    } else if matches!(next, '"' | '\\' | '$' | '`') {
                        chars.next();
                        cur.push(next);
                    } else {
                        cur.push('\\');
                    }
                } else {
                    cur.push('\\');
                }
            } else {
                cur.push(ch);
            }
            continue;
        }

        if ch.is_whitespace() {
            if has_token {
                out.push(std::mem::take(&mut cur));
                has_token = false;
            }
        } else if ch == '\'' {
            in_single = true;
            has_token = true;
        } else if ch == '"' {
            in_double = true;
            has_token = true;
        } else if ch == '\\' {
            has_token = true;
            if let Some(&next) = chars.peek() {
                if windows {
                    if next == '"' {
                        chars.next();
                        cur.push('"');
                    } else {
                        cur.push('\\');
                    }
                } else {
                    chars.next();
                    cur.push(next);
                }
            } else {
                cur.push('\\');
            }
        } else {
            cur.push(ch);
            has_token = true;
        }
    }
    if has_token {
        out.push(cur);
    }
    out
}

/// Resolves `$VISUAL` / `$EDITOR`, suspends the TUI, runs the editor on `path`, and restores the TUI.
fn run_external_editor_on_path(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    inline_mode: bool,
    path: &std::path::Path,
) -> anyhow::Result<(String, io::Result<std::process::ExitStatus>)> {
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("EDITOR").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "notepad".into()
            } else {
                "vi".into()
            }
        });

    use std::sync::atomic::Ordering;
    let had_kbd = KBD_ENHANCED.swap(false, Ordering::SeqCst);
    let mut ops = CrosstermSuspendOps(terminal);
    let status = run_with_terminal_suspend(&mut ops, inline_mode, had_kbd, || {
        let (program, args) = resolve_editor_command(&editor);
        let mut cmd = std::process::Command::new(&program);
        for arg in &args {
            cmd.arg(arg);
        }
        cmd.arg(path);
        cmd.status()
    })?;

    Ok((editor, status))
}

/// Suspends the TUI to edit the current composer buffer in `$VISUAL` / `$EDITOR` (`Ctrl+G`).
fn open_external_editor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let tmp_path = {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher as _, Hasher as _};
        use std::io::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static EDITOR_SEQ: AtomicU64 = AtomicU64::new(1);
        let mut created: Option<(std::path::PathBuf, std::fs::File)> = None;
        let mut last_err: Option<std::io::Error> = None;
        for _ in 0..16 {
            let seq = EDITOR_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(seq);
            hasher.write_u32(std::process::id());
            let rand_hex = format!("{:016x}", hasher.finish());
            let p = std::env::temp_dir().join(format!(
                "entropy-prompt-{}-{seq}-{rand_hex}.md",
                std::process::id()
            ));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.mode(0o600);
            }
            match opts.open(&p) {
                Ok(f) => {
                    created = Some((p, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e.into()),
            }
        }
        let (p, mut f) = created.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "couldn't create unique temporary editor file",
                )
            })
        })?;
        let expanded = state.composer.expanded_text();
        if let Err(e) = f.write_all(expanded.as_bytes()) {
            drop(f);
            let _ = std::fs::remove_file(&p);
            return Err(e.into());
        }
        p
    };

    let (editor, status) = match run_external_editor_on_path(terminal, state.inline_mode, &tmp_path) {
        Ok(res) => res,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
    };

    match status {
        Ok(st) if st.success() => {
            if let Ok(edited) = std::fs::read_to_string(&tmp_path) {
                let cleaned = edited
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .trim_end_matches('\n')
                    .to_string();
                state.composer.clear();
                state.composer.insert_str(&cleaned);
                state.on_composer_edited();
            }
        }
        Ok(st) => {
            state.push_notice(format!("Editor `{editor}` exited with {st}."), true);
        }
        Err(e) => {
            state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true);
        }
    }
    let _ = std::fs::remove_file(&tmp_path);
    Ok(())
}

/// Suspends the TUI to edit `.entropy/MEMORY.md` directly in `$VISUAL` / `$EDITOR` (`/memory edit`).
fn open_memory_editor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let path = entropy::project_memory_path(&state.workspace_root);
    let existed = path.exists();
    if !existed {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, "# Project Memory\n\n- ")?;
    }

    let (editor, status) = run_external_editor_on_path(terminal, state.inline_mode, &path)?;
    match status {
        Ok(st) if st.success() => {
            let raw = std::fs::read_to_string(&path).unwrap_or_default();
            let trimmed = raw.trim();
            if trimmed.is_empty() || (!existed && trimmed == "# Project Memory\n\n-") {
                let _ = std::fs::remove_file(&path);
                state.push_notice(
                    format!("{} is empty — removed (0 prompt tokens).", entropy::PROJECT_MEMORY_FILE),
                    false,
                );
            } else if let Some(loaded) = entropy::load_project_memory(&state.workspace_root) {
                let toks = entropy::context::estimate_value_tokens(&serde_json::Value::String(loaded));
                state.push_notice(
                    format!(
                        "Updated {} (~{toks} tok, {} / {} chars).",
                        entropy::PROJECT_MEMORY_FILE,
                        trimmed.len(),
                        entropy::MAX_MEMORY_CHARS
                    ),
                    false,
                );
            }
        }
        Ok(st) => {
            state.push_notice(format!("Editor `{editor}` exited with {st}."), true);
        }
        Err(e) => {
            state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true);
        }
    }
    Ok(())
}

/// Suspends the TUI to edit `~/.config/entropy/config.toml` directly in `$VISUAL` / `$EDITOR` (`/config edit`).
fn open_config_editor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
    let Some(path) = EntropyConfig::global_path() else {
        anyhow::bail!("Couldn't determine home directory for config.toml.");
    };
    if !path.exists() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            &path,
            "# Entropy global configuration\n# approvals = \"commands\"\n# sandbox = \"off\"\n# reasoning_effort = \"auto\"\n",
        )?;
    }
    let (editor, status) = run_external_editor_on_path(terminal, state.inline_mode, &path)?;
    match status {
        Ok(st) if st.success() => {
            let trust_path = WorkspaceTrustStore::default_path();
            match state.reload_global_config_from(&path, trust_path.as_deref()) {
                Ok(msg) => state.push_notice(msg, false),
                Err(e) => state.push_notice(
                    format!("Saved {}, but TOML parse failed: {e}", path.display()),
                    true,
                ),
            }
        }
        Ok(st) => state.push_notice(format!("Editor `{editor}` exited with {st}."), true),
        Err(e) => state.push_notice(format!("Couldn't launch `{editor}`: {e}"), true),
    }
    Ok(())
}

/// Detects a single dragged-and-dropped local image path in a bracketed paste and attaches it
/// asynchronously off the UI thread (falling back to inserting the raw pasted text if the path is
/// not an existing valid image file).
fn try_attach_dropped_image(
    state: &mut AppState,
    pasted: &str,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    let trimmed = pasted.trim();
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
        return false;
    }
    let unquoted = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .or_else(|| trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
        .unwrap_or(trimmed)
        .replace("\\ ", " ");
    let candidate = PathBuf::from(&unquoted);
    let ext = candidate
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("png" | "jpg" | "jpeg" | "webp" | "gif")) {
        return false;
    }
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let tx = tx.clone();
        let raw_pasted = pasted.to_string();
        handle.spawn_blocking(move || {
            let image = if candidate.is_file() {
                ImageAttachment::from_path(&candidate).ok()
            } else {
                None
            };
            let _ = tx.send(TuiEvent::DroppedImageLoaded {
                pasted: raw_pasted,
                image,
            });
        });
        return true;
    }
    if !candidate.is_file() {
        return false;
    }
    match ImageAttachment::from_path(&candidate) {
        Ok(img) => {
            if state.pending_images.len() >= entropy::MAX_IMAGES_PER_MESSAGE {
                state.set_warn_toast(format!(
                    "Maximum {} image attachments per message reached.",
                    entropy::MAX_IMAGES_PER_MESSAGE
                ));
                return true;
            }
            let label = img.name.clone();
            state.pending_images.push(img);
            state.push_notice(format!("Attached dropped image `{label}`."), false);
            true
        }
        Err(_) => false,
    }
}

/// Reads a PNG image from the OS clipboard (`wl-paste`, `xclip`, `pngpaste`, or macOS `osascript`)
/// asynchronously off the TUI thread and delivers it via [`TuiEvent::ClipboardImageLoaded`] (`Ctrl+V`).
fn spawn_clipboard_image_attach(tx: &mpsc::UnboundedSender<TuiEvent>) {
    let tx = tx.clone();
    tokio::task::spawn_blocking(move || {
        let result = capture_clipboard_image();
        let _ = tx.send(TuiEvent::ClipboardImageLoaded { result });
    });
}

fn capture_clipboard_image() -> Result<ImageAttachment, String> {
    const NO_IMAGE_MSG: &str = "No image found in clipboard (requires `wl-paste`, `xclip`, `pngpaste`, or macOS clipboard image).";
    #[cfg(target_os = "macos")]
    {
        let tmp = create_private_clipboard_temp_file()
            .map_err(|e| format!("Clipboard temp file error: {e}"))?;
        let captured = capture_macos_clipboard_png(&tmp);
        let result = if !captured {
            Err(NO_IMAGE_MSG.into())
        } else {
            ImageAttachment::from_path(&tmp)
                .map(|mut img| {
                    img.name = "clipboard.png".into();
                    img.path = None;
                    img
                })
                .map_err(|e| format!("Clipboard image error: {e:#}"))
        };
        let _ = std::fs::remove_file(&tmp);
        result
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use std::process::{Command, Stdio};
        for (bin, args) in [
            ("wl-paste", &["--no-newline", "--type", "image/png"][..]),
            ("xclip", &["-selection", "clipboard", "-t", "image/png", "-o"][..]),
        ] {
            if let Ok(out) = Command::new(bin)
                .args(args)
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                && out.status.success()
                && !out.stdout.is_empty()
            {
                return ImageAttachment::from_bytes("clipboard.png", &out.stdout)
                    .map_err(|e| format!("Clipboard image error: {e:#}"));
            }
        }
        Err(NO_IMAGE_MSG.into())
    }
    #[cfg(not(unix))]
    {
        Err(NO_IMAGE_MSG.into())
    }
}

#[cfg(target_os = "macos")]
fn create_private_clipboard_temp_file() -> io::Result<std::path::PathBuf> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher as _, Hasher as _};
    use std::os::unix::fs::OpenOptionsExt as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CLIP_SEQ: AtomicU64 = AtomicU64::new(1);
    let mut last_err: Option<io::Error> = None;
    for _ in 0..16 {
        let seq = CLIP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(seq);
        hasher.write_u32(std::process::id());
        let rand_hex = format!("{:016x}", hasher.finish());
        let path = std::env::temp_dir().join(format!(
            "entropy-clip-{}-{seq}-{rand_hex}.png",
            std::process::id()
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true).mode(0o600);
        match opts.open(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::AlreadyExists, "temp file collision")))
}

#[cfg(target_os = "macos")]
fn capture_macos_clipboard_png(dest: &std::path::Path) -> bool {
    use std::process::{Command, Stdio};

    if Command::new("pngpaste")
        .arg(dest)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        && std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        return true;
    }
    const SCRIPT: &str = "\
on run argv\n\
  set outPath to item 1 of argv\n\
  set f to missing value\n\
  try\n\
    set img to the clipboard as «class PNGf»\n\
    set f to open for access (POSIX file outPath) with write permission\n\
    set eof f to 0\n\
    write img to f\n\
    close access f\n\
    return \"ok\"\n\
  on error\n\
    if f is not missing value then\n\
      try\n\
        close access f\n\
      end try\n\
    end if\n\
    return \"err\"\n\
  end try\n\
end run";
    if let Ok(out) = Command::new("osascript")
        .args(["-e", SCRIPT, "--"])
        .arg(dest)
        .output()
        && out.status.success()
        && String::from_utf8_lossy(&out.stdout).trim() == "ok"
        && std::fs::metadata(dest).is_ok_and(|m| m.is_file() && m.len() > 0)
    {
        return true;
    }
    false
}

/// Copies the last non-empty assistant response to the clipboard (OSC 52 + OS clipboard tool).
fn copy_last_response(state: &mut AppState) {
    let Some(text) = state.last_assistant_response() else {
        state.push_notice("No assistant response to copy yet.", false);
        return;
    };
    copy_text_to_clipboard(state, "last response", &text);
}

fn copy_text_to_clipboard(state: &mut AppState, label: &str, text: &str) {
    // 1. Emit OSC 52 escape sequence for bounded payloads (works natively in Ghostty, Kitty,
    // WezTerm, iTerm2, SSH, tmux; cap at 64 KiB so giant payloads don't stall/truncate terminals).
    const MAX_OSC52_BYTES: usize = 64 * 1024;
    if text.len() <= MAX_OSC52_BYTES {
        let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
        let mut out = io::stdout();
        let _ = write!(out, "\x1b]52;c;{b64}\x07");
        let _ = out.flush();
    }

    // 2. Best-effort OS clipboard command on a detached thread so the TUI event loop never blocks
    // waiting on `pbcopy`/`wl-copy`/`xclip`/`xsel`.
    #[cfg(unix)]
    {
        let payload = text.to_string();
        let _ = std::thread::Builder::new()
            .name("entropy-clipboard".into())
            .spawn(move || {
                #[cfg(target_os = "macos")]
                {
                    if let Ok(mut child) = std::process::Command::new("pbcopy")
                        .stdin(std::process::Stdio::piped())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn()
                    {
                        if let Some(mut stdin) = child.stdin.take() {
                            let _ = stdin.write_all(payload.as_bytes());
                        }
                        let _ = child.wait();
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    for (prog, args) in [
                        ("wl-copy", &[][..]),
                        ("xclip", &["-selection", "clipboard"][..]),
                        ("xsel", &["--clipboard", "--input"][..]),
                    ] {
                        if let Ok(mut child) = std::process::Command::new(prog)
                            .args(args)
                            .stdin(std::process::Stdio::piped())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .spawn()
                        {
                            if let Some(mut stdin) = child.stdin.take() {
                                let _ = stdin.write_all(payload.as_bytes());
                            }
                            if child.wait().is_ok_and(|s| s.success()) {
                                break;
                            }
                        }
                    }
                }
            });
    }

    #[cfg(windows)]
    {
        let payload = text.to_string();
        let _ = std::thread::Builder::new()
            .name("entropy-clipboard".into())
            .spawn(move || {
                if let Ok(mut child) = std::process::Command::new("clip.exe")
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(payload.as_bytes());
                    }
                    let _ = child.wait();
                }
            });
    }

    state.set_toast(format!(
        "Copied {label} ({} chars) to clipboard.",
        text.chars().count()
    ));
}

/// Spawns a non-blocking MCP server connection task and registers a [`entropy::PendingMcpProvider`]
/// on `state.mcp_pending` so any turn submitted immediately awaits MCP discovery without dropping
/// MCP tools on the first turn.
pub(crate) fn spawn_mcp_connect_with_pending(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let allowed_mcp =
        filter_allowed_mcp_servers(&state.config.mcp, state.capabilities, state.sandbox);
    state.mcp_seq = state.mcp_seq.wrapping_add(1);
    state.mcp_manager = None;
    state.mcp_pending = None;
    if allowed_mcp.is_empty() {
        return;
    }
    let mcp_seq = state.mcp_seq;
    let server_names: Vec<String> = allowed_mcp.keys().cloned().collect();
    let (mcp_watch_tx, mcp_watch_rx) = tokio::sync::watch::channel(None);
    state.mcp_pending = Some(Arc::new(entropy::PendingMcpProvider::new(
        server_names,
        mcp_watch_rx,
    )));
    let root = state.workspace_root.clone();
    let tx = tx.clone();
    tokio::spawn(async move {
        let mgr = Arc::new(McpManager::connect_all(&allowed_mcp, &root).await);
        let _ = mcp_watch_tx.send(Some(mgr.clone()));
        let _ = tx.send(TuiEvent::McpReady {
            seq: mcp_seq,
            manager: mgr,
        });
    });
}


pub(crate) fn spawn_quick_shell(
    workspace_root: &std::path::Path,
    ws_seq: u64,
    sandbox: SandboxMode,
    sandbox_writable_paths: Vec<String>,
    stripped_env: Vec<String>,
    command: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let root = workspace_root.to_path_buf();
    let tx = tx.clone();
    tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let result = if sandbox.is_enabled() {
            let extra: Vec<PathBuf> = sandbox_writable_paths
                .iter()
                .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                .collect();
            SandboxedShellRunner::new(&root, sandbox)
                .with_extra_writable_paths(extra)
                .with_stripped_env(stripped_env)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        } else {
            LocalShellRunner::new(&root)
                .with_stripped_env(stripped_env)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        };
        match result {
            Ok(out) => {
                let is_error = out.exit_summary != "exit code 0";
                let formatted = entropy::clip(&out.format(), 8_000);
                let _ = tx.send(TuiEvent::ShellFinished {
                    seq: ws_seq,
                    command,
                    output: formatted,
                    is_error,
                });
            }
            Err(err) => {
                let _ = tx.send(TuiEvent::ShellFinished {
                    seq: ws_seq,
                    command,
                    output: err,
                    is_error: true,
                });
            }
        }
    });
}

pub(crate) fn spawn_git_probe(
    workspace_root: &std::path::Path,
    seq: u64,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let root = workspace_root.to_path_buf();
    let tx = tx.clone();
    tokio::task::spawn_blocking(move || {
        let summary = git::probe_summary(&root);
        let _ = tx.send(TuiEvent::GitUpdated { seq, summary });
    });
}

pub(crate) fn spawn_model_refresh(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    state.models_seq = state.models_seq.wrapping_add(1);
    let seq = state.models_seq;
    let base_url = state.connection.base_url.clone();
    if base_url.trim().is_empty() {
        let _ = tx.send(TuiEvent::ModelsLoaded {
            seq,
            result: Err(format!(
                "No endpoint connected. Start a local server and run `/connect`, or press {} (`/provider`).",
                crate::ui::ALT_P_LABEL
            )),
        });
        return;
    }
    let api_key = state.connection.api_key.clone();
    let tx = tx.clone();
    tokio::spawn(async move {
        let res = models::fetch_models(&base_url, &api_key)
            .await
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(TuiEvent::ModelsLoaded { seq, result: res });
    });
}

/// Automatically sends a queued startup prompt once background backend discovery finishes,
/// or restores the draft cleanly back into the composer if no model became ready.
fn flush_queued_prompt(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let Some(queued) = state.queued_prompt.take() else {
        return;
    };
    if state.connection.is_ready() && !state.connection.missing_required_key() {
        if !queued.images.is_empty() {
            let mut merged = queued.images;
            merged.append(&mut state.pending_images);
            state.pending_images = merged;
        }
        submit_user_message(state, queued.text, tx);
    } else {
        let existing = state.composer.expanded_text();
        let combined = if existing.is_empty() {
            queued.text
        } else if !queued.text.is_empty() {
            format!("{}\n\n{}", queued.text, existing)
        } else {
            existing
        };
        state.composer.clear();
        state.composer.insert_str(&combined);
        state.on_composer_edited();
        if !queued.images.is_empty() {
            let mut merged = queued.images;
            merged.append(&mut state.pending_images);
            state.pending_images = merged;
        }
        state.push_notice(
            "Backend isn't ready yet — your queued prompt was restored to the composer.",
            false,
        );
    }
}

pub(crate) fn submit_user_message(
    state: &mut AppState,
    text: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    if state.busy {
        let images = std::mem::take(&mut state.pending_images);
        if text.trim().is_empty() && images.is_empty() {
            return;
        }
        if state.steer_running_turn_with_images(&text, &images) {
            return;
        }
        state.pending_images = images;
        state.push_notice(
            "An operation is already running on this chat — press Esc to cancel or wait a moment.",
            false,
        );
        return;
    }

    // If the user typed and submitted before background connection finished, queue the prompt
    // unless an explicit endpoint + model + key is already optimistically ready to fire right away!
    if state.connection.connecting
        && (!state.connection.is_ready() || state.connection.missing_required_key())
    {
        let images = std::mem::take(&mut state.pending_images);
        if let Some(existing) = state.queued_prompt.as_mut() {
            if !text.trim().is_empty() {
                if !existing.text.trim().is_empty() {
                    existing.text.push('\n');
                }
                existing.text.push_str(&text);
            }
            for img in images {
                if existing.images.len() < entropy::MAX_IMAGES_PER_MESSAGE {
                    existing.images.push(img);
                }
            }
        } else {
            state.queued_prompt = Some(QueuedPrompt { text, images });
        }
        return;
    }

    if state.connection.missing_required_key() {
        let env_hint = state
            .connection
            .api_key_env
            .as_deref()
            .unwrap_or("ENTROPY_API_KEY");
        state.push_notice(
            format!(
                "Missing API key for {}. Export `{env_hint}` or run `/connect <provider> <key>` ({} to switch).",
                state.connection.source_label,
                ui::ALT_P_LABEL,
            ),
            true,
        );
        return;
    }

    if !state.connection.is_ready() {
        state.push_notice(
            format!(
                "No model selected yet. Press {} (`/model`) to pick a model, or {} (`/provider`) to switch backend.",
                ui::ALT_M_LABEL,
                ui::ALT_P_LABEL,
            ),
            true,
        );
        return;
    }

    let (stopped, steer_rx, follow_up_rx) =
        match state.sessions.begin_turn(&state.chat.id, &state.project_id) {
            Ok(chans) => chans,
            Err(e) => {
                state.push_notice(format!("{e:#}"), true);
                return;
            }
        };

    let turn_message_index = state.chat.messages.len();
    let checkpoint = Arc::new(CheckpointRecorder::new(turn_message_index, &text));

    let images = std::mem::take(&mut state.pending_images);
    let user_msg = build_user_message(&text, &images, None);
    state.chat.messages.push(user_msg);

    if !launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx, true) {
        state.chat.messages.pop();
        let max_idx = state.chat.messages.len();
        for notice in &mut state.notices {
            notice.after_message = notice.after_message.min(max_idx);
        }
        state.notices_gen = state.notices_gen.wrapping_add(1);
        state.pending_images = images;
    }
}

pub(crate) fn resume_interrupted_turn(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    if state.connection.missing_required_key() {
        let env_hint = state
            .connection
            .api_key_env
            .as_deref()
            .unwrap_or("ENTROPY_API_KEY");
        state.push_notice(
            format!(
                "Missing API key for {}. Export `{env_hint}` or run `/connect <provider> <key>` ({} to switch).",
                state.connection.source_label,
                ui::ALT_P_LABEL,
            ),
            true,
        );
        return;
    }
    if !state.connection.is_ready() {
        state.push_notice(
            format!(
                "No model selected yet. Press {} (`/model`) to pick a model, or {} (`/provider`) to switch backend.",
                ui::ALT_M_LABEL,
                ui::ALT_P_LABEL,
            ),
            true,
        );
        return;
    }

    let (stopped, steer_rx, follow_up_rx) =
        match state.sessions.begin_turn(&state.chat.id, &state.project_id) {
            Ok(chans) => chans,
            Err(e) => {
                state.push_notice(format!("{e:#}"), true);
                return;
            }
        };

    let turn_message_index = state.chat.messages.len();
    let checkpoint = Arc::new(CheckpointRecorder::new(turn_message_index, "Resumed turn"));
    let _ = launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx, false);
}

fn launch_turn_task(
    state: &mut AppState,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
    save_before_run: bool,
) -> bool {
    let workspace_trusted = state.is_workspace_trusted();
    let host = TurnHostOverrides {
        host_fs: None,
        runner: state
            .persistent_shell
            .then(|| state.persistent_shell_runner()),
        workspace_trusted,
        goal: state.chat.goal.clone(),
        pending_mcp: state.mcp_pending.clone(),
        minimal_context: state.minimal_context,
    };
    let mut cfg = match build_turn_config_with_host(
        &state.project_name,
        &state.project_id,
        &state.workspace_root,
        state.store.clone(),
        &state.connection,
        &state.config,
        state.post_edit_check.as_deref(),
        state.mcp_manager.clone(),
        state.lsp_manager.clone(),
        &state.skills,
        state.approvals,
        state.sandbox,
        state.capabilities,
        Some(state.sessions.clone()),
        Some(checkpoint.clone()),
        Some(tx.clone()),
        false,
        host,
    ) {
        Ok(cfg) => cfg,
        Err(e) => {
            state.sessions.end_turn(&state.chat.id);
            state.push_notice(format!("Couldn't initialize workspace: {e:#}"), true);
            return false;
        }
    };
    cfg.max_steps = state.max_steps;

    state.active_turn_id = state.active_turn_id.wrapping_add(1).max(1);
    let turn_id = state.active_turn_id;
    state.busy = true;
    state.busy_label = None;
    state.turn_started_at = Some(Instant::now());
    state.step_started_at = None;
    state.clear_streaming();
    state.live_tool_outputs.clear();
    state.live_tool_output_gen = state.live_tool_output_gen.wrapping_add(1);
    state.scroll_to_bottom();

    let sessions = state.sessions.clone();
    let store = state.store.clone();
    let workspace_root = state.workspace_root.clone();
    let lsp_for_at_expand = state.lsp_manager.clone();
    let mut chat_clone = state.chat.clone();
    let project_id = state.project_id.clone();
    let chat_id = chat_clone.id.clone();
    let tx = tx.clone();

    tokio::spawn(async move {
        struct TuiTurnGuard {
            sessions: Arc<SessionManager>,
            project_id: String,
            chat_id: String,
            turn_id: u64,
            tx: Option<mpsc::UnboundedSender<TuiEvent>>,
        }
        impl Drop for TuiTurnGuard {
            fn drop(&mut self) {
                if let Some(tx) = self.tx.take() {
                    self.sessions.end_turn(&self.chat_id);
                    let _ = tx.send(TuiEvent::TurnFinished {
                        project_id: self.project_id.clone(),
                        chat_id: self.chat_id.clone(),
                        turn_id: self.turn_id,
                        error: Some("internal error: turn task panicked".into()),
                        checkpoint: None,
                        chat: None,
                    });
                }
            }
        }
        let mut guard = TuiTurnGuard {
            sessions: sessions.clone(),
            project_id: project_id.clone(),
            chat_id: chat_id.clone(),
            turn_id,
            tx: Some(tx.clone()),
        };
        if save_before_run {
            let expanded_opt = if let Some(last_msg) = chat_clone.messages.last() {
                let raw_prompt = match &last_msg["content"] {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Array(parts) => parts
                        .iter()
                        .find(|p| p["type"].as_str() == Some("text"))
                        .and_then(|p| p["text"].as_str())
                        .map(str::to_string),
                    _ => None,
                };
                if let Some(raw_text) =
                    raw_prompt.filter(|t| crate::state::has_special_at_mentions(t))
                {
                    let ws_root = workspace_root.clone();
                    let lsp_opt = lsp_for_at_expand.clone();
                    tokio::task::spawn_blocking(move || {
                        crate::state::expand_special_at_mentions(
                            &raw_text,
                            &ws_root,
                            lsp_opt.as_deref(),
                        )
                    })
                    .await
                    .ok()
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(expanded) = expanded_opt
                && let Some(last_msg) = chat_clone.messages.last_mut()
            {
                if last_msg["content"].is_string() {
                    last_msg["content"] = serde_json::Value::String(expanded);
                } else if let Some(parts) = last_msg["content"].as_array_mut()
                    && let Some(text_part) = parts
                        .iter_mut()
                        .find(|p| p["type"].as_str() == Some("text"))
                {
                    text_part["text"] = serde_json::Value::String(expanded);
                }
            }
        }
        if save_before_run
            && let Err(e) = store.save_async(&mut chat_clone).await
        {
            sessions.end_turn(&chat_id);
            guard.tx = None;
            let _ = tx.send(TuiEvent::TurnFinished {
                project_id,
                chat_id,
                turn_id,
                error: Some(format!("Couldn't save chat: {e:#}")),
                checkpoint: None,
                chat: None,
            });
            return;
        }
        let sink: Arc<dyn EventSink> = Arc::new(TuiEventSink::new(
            tx.clone(),
            turn_id,
            workspace_root,
        ));
        let res = run_turn(
            &sessions,
            sink,
            cfg,
            &mut chat_clone,
            stopped,
            steer_rx,
            follow_up_rx,
        )
        .await;
        sessions.end_turn(&chat_id);
        guard.tx = None;
        let _ = tx.send(TuiEvent::TurnFinished {
            project_id,
            chat_id,
            turn_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: checkpoint.finish(),
            chat: Some(Box::new(chat_clone)),
        });
    });
    true
}

