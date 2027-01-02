//! Entropy TUI — standalone terminal frontend for the `entropy` coding agent harness.

mod acp;
mod connect;
mod harness;
mod headless;
mod highlight;
mod input;
mod platform;
mod resume;
mod rpc;
mod state;
mod stdio_writer;
mod term_status;
mod ui;
#[cfg(test)]
mod tests;

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::{Parser, ValueEnum};
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
    EnableFocusChange, Event, EventStream, KeyCode, KeyEventKind, KeyModifiers,
    KeyboardEnhancementFlags, MouseEventKind, PopKeyboardEnhancementFlags,
    PushKeyboardEnhancementFlags,
};
use crossterm::{execute, queue};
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

use crate::connect::{
    Connection, ConnectionSpec, resolve_connection_spec, resolve_connection_spec_with_tools,
};
use crate::headless::run_headless;
use crate::input::{
    LoopEffect, MouseEffect, handle_key_event, handle_mouse_event, handle_overlay_paste,
};
use crate::platform::{
    EnableButtonMouseCapture, copy_last_response, copy_text_to_clipboard, open_config_editor,
    open_external_editor, open_memory_editor, spawn_clipboard_image_attach,
    try_attach_dropped_image,
};
#[cfg(test)]
use crate::platform::{
    TerminalSuspendOps, resolve_editor_command, run_with_terminal_suspend, split_editor_args,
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
enum ReasoningSummaryArg {
    Auto,
    Concise,
    Detailed,
    #[value(alias = "off")]
    None,
}

impl From<ReasoningSummaryArg> for entropy::ReasoningSummary {
    fn from(value: ReasoningSummaryArg) -> Self {
        match value {
            ReasoningSummaryArg::Auto => entropy::ReasoningSummary::Auto,
            ReasoningSummaryArg::Concise => entropy::ReasoningSummary::Concise,
            ReasoningSummaryArg::Detailed => entropy::ReasoningSummary::Detailed,
            ReasoningSummaryArg::None => entropy::ReasoningSummary::None,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum VerbosityArg {
    Auto,
    Low,
    Medium,
    High,
}

impl From<VerbosityArg> for entropy::TextVerbosity {
    fn from(value: VerbosityArg) -> Self {
        match value {
            VerbosityArg::Auto => entropy::TextVerbosity::Auto,
            VerbosityArg::Low => entropy::TextVerbosity::Low,
            VerbosityArg::Medium => entropy::TextVerbosity::Medium,
            VerbosityArg::High => entropy::TextVerbosity::High,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum WireArg {
    #[value(name = "openai-completions", alias = "completions", alias = "chat")]
    OpenAiCompletions,
    #[value(name = "openai-responses", alias = "responses")]
    OpenAiResponses,
    #[value(name = "anthropic-messages", alias = "anthropic", alias = "messages")]
    AnthropicMessages,
    #[value(name = "google-genai", alias = "google", alias = "gemini", alias = "genai")]
    GoogleGenAi,
}

impl From<WireArg> for entropy::WireProtocol {
    fn from(value: WireArg) -> Self {
        match value {
            WireArg::OpenAiCompletions => Self::OpenAiCompletions,
            WireArg::OpenAiResponses => Self::OpenAiResponses,
            WireArg::AnthropicMessages => Self::AnthropicMessages,
            WireArg::GoogleGenAi => Self::GoogleGenAi,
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

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ToolPresetArg {
    Default,
    Lean,
    Minimal,
    #[value(name = "read-only")]
    ReadOnly,
    #[value(name = "chat-only", alias = "chat", alias = "none")]
    ChatOnly,
    #[value(name = "all", alias = "all-tools")]
    All,
}

impl From<ToolPresetArg> for entropy::ToolPreset {
    fn from(value: ToolPresetArg) -> Self {
        match value {
            ToolPresetArg::Default => entropy::ToolPreset::Default,
            ToolPresetArg::Lean => entropy::ToolPreset::Lean,
            ToolPresetArg::Minimal => entropy::ToolPreset::Minimal,
            ToolPresetArg::ReadOnly => entropy::ToolPreset::ReadOnly,
            ToolPresetArg::ChatOnly => entropy::ToolPreset::ChatOnly,
            ToolPresetArg::All => entropy::ToolPreset::All,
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

    /// OpenAI-compatible API base URL (e.g. `http://127.0.0.1:8787/v1` or `https://openrouter.ai/api/v1`).
    #[arg(long, env = "ENTROPY_BASE_URL")]
    url: Option<String>,

    /// Wire protocol override for custom endpoints: `openai-completions`, `openai-responses`, `anthropic-messages`, or `google-genai`.
    #[arg(long, value_enum, env = "ENTROPY_WIRE")]
    wire: Option<WireArg>,

    /// API key for the model server (optional for local servers; cloud presets read their standard env var).
    #[arg(long, env = "ENTROPY_API_KEY")]
    api_key: Option<String>,

    /// Environment variable name holding the API key for this endpoint (e.g. `LITELLM_API_KEY`).
    #[arg(long = "api-key-env", env = "ENTROPY_API_KEY_ENV", value_name = "VAR")]
    api_key_env: Option<String>,

    /// Custom HTTP header to send with model requests (`Name: Value`; repeatable).
    #[arg(long = "header", value_name = "NAME:VALUE")]
    headers: Vec<String>,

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

    /// Reasoning summary detail for OpenAI Responses API: auto, concise, detailed, or none.
    #[arg(long = "reasoning-summary", value_enum, env = "ENTROPY_REASONING_SUMMARY")]
    reasoning_summary: Option<ReasoningSummaryArg>,

    /// Output verbosity preference (OpenAI Responses `text.verbosity` and headless `-p` output): auto, low, medium, or high.
    #[arg(long, value_enum, env = "ENTROPY_VERBOSITY")]
    verbosity: Option<VerbosityArg>,

    /// Tool approval policy: ask before shell commands, everything, or never.
    #[arg(long, value_enum)]
    approvals: Option<ApprovalArg>,

    /// Who reviews borderline tool approvals: `user` (default) or `guardian` (AI reviewer, fails closed to user).
    #[arg(long, value_name = "REVIEWER")]
    approvals_reviewer: Option<String>,

    /// OS shell sandbox (macOS Seatbelt / Linux bwrap): workspace (default when flag passed), workspace-net, or off.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "workspace")]
    sandbox: Option<SandboxArg>,

    /// Start in read-only Plan mode (disables edits and shell commands; toggle anytime with Shift+Tab).
    #[arg(long)]
    plan: bool,

    /// Attach one or more image files (PNG, JPEG, WebP, GIF) to the initial prompt.
    #[arg(long = "image", value_name = "PATH")]
    images: Vec<PathBuf>,

    /// Maximum long-edge pixel dimension for automatic image downscaling (default 2048; 0 disables).
    #[arg(long = "image-max-dimension", value_name = "PX")]
    image_max_dimension: Option<u32>,

    /// Disable automatic image downscaling and send original full-resolution images unchanged.
    #[arg(long = "no-image-resize")]
    no_image_resize: bool,

    /// Resume the most recent session for this workspace.
    #[arg(short = 'c', long = "continue")]
    continue_last: bool,

    /// Resume a specific session ID.
    #[arg(long)]
    session: Option<String>,

    /// Run a single prompt non-interactively and print the response to stdout.
    #[arg(short = 'p', long, conflicts_with_all = ["rpc", "acp"])]
    prompt: Option<String>,

    /// Run in bidirectional JSON-lines RPC mode over stdin/stdout (sequenced events, steer, approvals, replay).
    #[arg(long, conflicts_with_all = ["prompt", "acp"])]
    rpc: bool,

    /// Run as an Agent Client Protocol (ACP v1) JSON-RPC 2.0 stdio agent (for Zed, T3 Code, Neovim, JetBrains).
    #[arg(long, conflicts_with_all = ["prompt", "rpc"])]
    acp: bool,

    /// Output format for non-interactive `-p` runs: `text` (default) or `jsonl` (structured event stream + summary).
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    output: OutputFormat,

    /// Maximum model turns per prompt before stopping (default 100).
    #[arg(long)]
    max_steps: Option<usize>,

    /// Session spending cap in USD for priced cloud API usage (overrides `[budget] session_usd`;
    /// `0` disables). Runs stop at the next step boundary once reached (headless exits with code 3).
    #[arg(long = "max-cost", value_name = "USD", env = "ENTROPY_MAX_COST", value_parser = parse_max_cost_arg)]
    max_cost: Option<f64>,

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

    /// Select a built-in toolset preset (`default`, `lean`, `minimal`, `read-only`, `chat-only`, or `all`).
    #[arg(long = "tool-preset", value_enum, conflicts_with = "minimal")]
    tool_preset: Option<ToolPresetArg>,

    /// Explicit comma-separated tool list or +/- modifiers (e.g. `read,write,edit,bash` or `+web_search,-tasks`).
    #[arg(long = "tools", value_name = "LIST", conflicts_with_all = ["minimal", "tool_preset"])]
    tools: Option<String>,

    /// Dry-run permission/sandbox evaluation for a shell command without executing it, then exit.
    /// Combine with `--output jsonl` for machine-readable JSON output.
    #[arg(long = "policy-check", value_name = "COMMAND")]
    policy_check: Option<String>,

    /// Audit workspace prompts, memory, unprotected `.env*` secrets, path boundaries, and Stop
    /// verification gate deterministically, then exit (supports `--output jsonl`).
    #[arg(long)]
    doctor: bool,

    /// Opt-in automatic injection of discovered `SKILL.md` skills into the agent's system prompt
    /// index (off by default: skills load on demand via `/<skill>` with 0 base prompt tokens).
    #[arg(long = "auto-load-skills")]
    auto_load_skills: bool,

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

    /// Save the endpoint specified by `--url` / `--provider` / `--wire` / `--model` / `--api-key-env` / `--header`
    /// as `[profiles.<NAME>]` in `~/.config/entropy/config.toml` and exit (supports `--output jsonl`).
    #[arg(long = "save-profile", value_name = "NAME")]
    save_profile: Option<String>,

    /// List configured custom endpoint profiles from config.toml and exit (supports `--output jsonl`).
    #[arg(long = "list-profiles")]
    list_profiles: bool,

    /// Remove a saved `[profiles.<NAME>]` entry from `~/.config/entropy/config.toml` and exit.
    #[arg(long = "remove-profile", value_name = "NAME")]
    remove_profile: Option<String>,

    /// Enable lightweight Persistent mode (verifies file edits with build/test checks before stopping).
    #[arg(long)]
    persistent: bool,

    /// List configured `[[automations]]` routines with schedule validation and exit.
    #[arg(long = "list-automations")]
    list_automations: bool,

    /// Run a named `[[automations]]` routine headlessly and exit.
    #[arg(long = "automation", value_name = "NAME", conflicts_with_all = ["prompt", "rpc", "acp"])]
    automation: Option<String>,

    /// Accessible / screen-reader mode (disables decorative animations and rounded borders).
    #[arg(long)]
    accessible: bool,

    /// Execute shell commands & file edits on a remote SSH host (`[user@]host[:port]:/remote/path`).
    #[arg(long, value_name = "TARGET")]
    ssh: Option<String>,
}

/// Resolves the configured (or auto-detected) endpoint for `entropy doctor` with a hard time cap,
/// then reads the probed local-server metadata. Remote endpoints and external harnesses are
/// skipped; an unreachable local server is reported rather than failing the audit.
async fn doctor_local_server_snapshot(
    spec: &ConnectionSpec,
) -> Option<entropy::LocalServerSnapshot> {
    if spec.external_harness.is_some() {
        return None;
    }
    let resolved = tokio::time::timeout(
        std::time::Duration::from_secs(4),
        connect::resolve_connection_spec(spec.clone()),
    )
    .await;
    match resolved {
        Ok(conn) if !conn.is_external_harness() => entropy::local_server_snapshot(
            &conn.base_url,
            &conn.model,
            conn.reachable,
            conn.startup_warning.as_deref(),
            &conn.available_models,
        ),
        Ok(_) => None,
        Err(_) => spec.url.as_deref().and_then(|url| {
            entropy::local_server_snapshot(
                url,
                spec.model.as_deref().unwrap_or(""),
                false,
                Some("Timed out waiting for the server to answer."),
                &[],
            )
        }),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    struct OffloadCleanupGuard;
    impl Drop for OffloadCleanupGuard {
        fn drop(&mut self) {
            entropy::cleanup_offloaded_outputs();
        }
    }
    let _offload_cleanup = OffloadCleanupGuard;
    entropy::cleanup_old_binary();
    let mut cli = Cli::parse();

    if cli.check_update {
        use std::io::IsTerminal as _;
        let info = entropy::check_for_update(true).await?;
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&info)?);
        } else {
            let stdout_tty = std::io::stdout().is_terminal();
            if info.update_available {
                let summary = format!(
                    "Update available: v{} -> {} ({})\nInstall method: {}\nUpgrade: {}",
                    info.current_version,
                    info.latest_tag,
                    info.release_url,
                    info.install_method.label(),
                    info.install_method.upgrade_hint(),
                );
                println!("{}", headless::format_headless_text(&summary, stdout_tty, true));
                if let Some(notes) = &info.release_notes {
                    println!("\n{}", headless::format_headless_text(notes, stdout_tty, true));
                }
            } else {
                let summary = format!(
                    "Entropy v{} is up to date (latest: {}).",
                    info.current_version, info.latest_tag
                );
                println!("{}", headless::format_headless_text(&summary, stdout_tty, false));
            }
        }
        return Ok(());
    }

    if let Some(tag_arg) = cli.update {
        let target_version = (!tag_arg.trim().is_empty()).then_some(tag_arg);
        let opts = entropy::UpdateOptions {
            target_version,
            force: cli.force_update,
        };
        use std::io::IsTerminal as _;
        let show_progress = cli.output != OutputFormat::Jsonl;
        let stderr_tty = std::io::stderr().is_terminal();
        let dl_started = std::sync::Mutex::new(None::<Instant>);
        let last_non_tty_milestone = std::sync::Mutex::new((None::<u64>, None::<Instant>));
        let outcome = if show_progress {
            let res = entropy::perform_update_with_progress(&opts, |progress| {
                use std::io::Write as _;
                let mut err = std::io::stderr();
                let mut should_print_non_tty = true;
                let line = match progress {
                    entropy::UpdateProgress::FetchingMetadata { target } => match target {
                        Some(t) => format!("[1/5] Checking release {t}..."),
                        None => "[1/5] Checking latest GitHub release...".to_string(),
                    },
                    entropy::UpdateProgress::FetchingChecksums { tag } => {
                        format!("[2/5] Fetching SHA256SUMS.txt for {tag}...")
                    }
                    entropy::UpdateProgress::Downloading {
                        tag,
                        downloaded_bytes,
                        total_bytes,
                        ..
                    } => {
                        let mut guard = dl_started.lock().unwrap_or_else(|e| e.into_inner());
                        let start = *guard.get_or_insert_with(Instant::now);
                        let secs = start.elapsed().as_secs_f64();
                        let speed = if secs >= 0.05 && downloaded_bytes > 0 {
                            format!(" · {:.1} MB/s", (downloaded_bytes as f64 / 1_048_576.0) / secs)
                        } else {
                            String::new()
                        };
                        let dl_mb = downloaded_bytes as f64 / 1_048_576.0;
                        if let Some(total) = total_bytes.filter(|&t| t > 0) {
                            let pct = ((downloaded_bytes.saturating_mul(100)) / total).min(100);
                            if !stderr_tty {
                                let bucket = pct / 25;
                                let mut m = last_non_tty_milestone
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                if m.0 == Some(bucket) {
                                    should_print_non_tty = false;
                                } else {
                                    m.0 = Some(bucket);
                                }
                            }
                            let filled = ((pct as usize) * 20) / 100;
                            let bar = format!("{}{}", "█".repeat(filled), "░".repeat(20 - filled));
                            let tot_mb = total as f64 / 1_048_576.0;
                            format!(
                                "[3/5] Downloading {tag} [{bar}] {pct:>3}% ({dl_mb:.1}/{tot_mb:.1} MB{speed})"
                            )
                        } else {
                            if !stderr_tty {
                                let mut m = last_non_tty_milestone
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                let now = Instant::now();
                                if m.1.is_some_and(|prev| now.duration_since(prev) < Duration::from_secs(2))
                                    && downloaded_bytes > 0
                                {
                                    should_print_non_tty = false;
                                } else {
                                    m.1 = Some(now);
                                }
                            }
                            format!("[3/5] Downloading {tag} ({dl_mb:.1} MB{speed})")
                        }
                    }
                    entropy::UpdateProgress::VerifyingChecksum { tag } => {
                        format!("[4/5] Verifying SHA-256 checksum for {tag}...")
                    }
                    entropy::UpdateProgress::Installing { tag } => {
                        format!("[5/5] Extracting and installing {tag}...")
                    }
                };
                if stderr_tty {
                    let safe_line = ui::format::sanitize_terminal_text(&line);
                    let rendered = crossterm::terminal::size()
                        .ok()
                        .map(|(w, _)| w.saturating_sub(1) as usize)
                        .filter(|&max_cols| max_cols > 0)
                        .map(|max_cols| ui::format::truncate_display(&safe_line, max_cols))
                        .unwrap_or(safe_line);
                    let _ = write!(err, "\r\x1b[2K{rendered}");
                    let _ = err.flush();
                } else if should_print_non_tty {
                    let _ = writeln!(err, "{line}");
                }
            })
            .await;
            if stderr_tty {
                use std::io::Write as _;
                let mut err = std::io::stderr();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
            res?
        } else {
            entropy::perform_update(&opts).await?
        };
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&outcome)?);
        } else {
            let stdout_tty = std::io::stdout().is_terminal();
            let text = match outcome {
                entropy::UpdateOutcome::AlreadyUpToDate {
                    current_version,
                    latest_tag,
                    ..
                } => format!(
                    "Entropy v{current_version} is already up to date (latest: {latest_tag}). Pass --force-update to reinstall."
                ),
                entropy::UpdateOutcome::Updated {
                    from_version,
                    to_tag,
                    exe_path,
                    release_url,
                    sha256,
                    ..
                } => {
                    let short_sha: String = sha256.chars().take(12).collect();
                    format!(
                        "Updated Entropy v{from_version} -> {to_tag}\nBinary: {}\nSHA-256: {short_sha}…\nRelease: {release_url}",
                        exe_path.display()
                    )
                }
                entropy::UpdateOutcome::ManagedExternally {
                    install_method,
                    current_version,
                    latest_tag,
                    hint,
                    release_url,
                    ..
                } => format!(
                    "Entropy v{current_version} -> {latest_tag} appears to be installed via {}.\nRecommended upgrade: {hint}\n(Or pass --force-update to replace the binary directly.)\nRelease: {release_url}",
                    install_method.label()
                ),
            };
            println!("{}", headless::format_headless_text(&text, stdout_tty, true));
        }
        return Ok(());
    }

    let mut cli_headers = std::collections::BTreeMap::new();
    for raw_hdr in &cli.headers {
        let (k, v) = entropy::parse_header_entry(raw_hdr).map_err(anyhow::Error::msg)?;
        cli_headers.insert(k, v);
    }

    if let Some(profile_name) = cli.save_profile.as_deref() {
        let path = EntropyConfig::global_path()
            .ok_or_else(|| anyhow::anyhow!("Could not determine global config directory"))?;
        let saved = save_profile_cli_to(
            &path,
            profile_name,
            cli.provider.as_deref(),
            cli.url.as_deref(),
            cli.wire.map(Into::into),
            cli.api_key.as_deref(),
            cli.api_key_env.as_deref(),
            cli.model.as_deref(),
            cli.context,
            cli.think.map(Into::into),
            cli.stream_idle_timeout,
            cli_headers,
        )?;
        if cli.output == OutputFormat::Jsonl {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "event": "profile_saved",
                    "name": saved.name,
                    "base_url": saved.base_url,
                    "provider": saved.provider,
                    "wire": saved.wire.config_value(),
                    "model": saved.model,
                    "api_key_env": saved.api_key_env,
                    "has_api_key": saved.has_api_key,
                    "config_path": path.display().to_string(),
                }))?
            );
        } else {
            let target_desc = saved
                .base_url
                .as_deref()
                .or(saved.provider.as_deref())
                .unwrap_or("(custom)");
            println!(
                "Saved endpoint profile `{}` ({}, wire: {}) to {}.\nUse it anytime with `entropy --profile {}` or `/provider {}`.",
                saved.name,
                target_desc,
                saved.wire.label(),
                path.display(),
                saved.name,
                saved.name,
            );
        }
        return Ok(());
    }

    if let Some(profile_name) = cli.remove_profile.as_deref() {
        let path = EntropyConfig::global_path()
            .ok_or_else(|| anyhow::anyhow!("Could not determine global config directory"))?;
        let removed = remove_profile_cli_from(&path, profile_name)?;
        if cli.output == OutputFormat::Jsonl {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "event": "profile_removed",
                    "name": profile_name,
                    "removed": removed,
                    "config_path": path.display().to_string(),
                }))?
            );
        } else if removed {
            println!(
                "Removed endpoint profile `{profile_name}` from {}.",
                path.display()
            );
        } else {
            anyhow::bail!(
                "No endpoint profile named `{profile_name}` found in {}.",
                path.display()
            );
        }
        return Ok(());
    }

    let (raw_workspace_root, missing_dir_notice) =
        resolve_cli_workspace_root(cli.dir.as_deref(), cli.session.is_some())?;
    let trust_store_path = WorkspaceTrustStore::default_path();

    if cli.list_automations {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        if loaded.config.automations.is_empty() {
            if cli.output == OutputFormat::Text {
                println!("No [[automations]] configured.");
            }
        } else {
            let now_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            for a in &loaded.config.automations {
                let (valid, next_epoch, err_msg) = match a.validate() {
                    Ok(spec) => (true, spec.next_run_after(now_secs), None),
                    Err(e) => (false, None, Some(e)),
                };
                if cli.output == OutputFormat::Jsonl {
                    println!(
                        "{}",
                        serde_json::json!({
                            "name": a.name,
                            "enabled": a.enabled,
                            "schedule": a.schedule,
                            "valid": valid,
                            "next_run_epoch": next_epoch,
                            "error": err_msg,
                        })
                    );
                } else {
                    let sched_info = match (valid, next_epoch, err_msg) {
                        (true, Some(next), _) => {
                            let delta = next.saturating_sub(now_secs);
                            if delta < 60 {
                                "ok (next in <1m)".into()
                            } else {
                                format!("ok (next in {}m)", delta / 60)
                            }
                        }
                        (true, None, _) => "ok".into(),
                        (false, _, Some(e)) => format!("invalid: {e}"),
                        (false, _, None) => "invalid".into(),
                    };
                    println!(
                        "{}\tenabled={}\tschedule={}\tstatus={}",
                        a.name, a.enabled, a.schedule, sched_info
                    );
                }
            }
        }
        return Ok(());
    }

    if let Some(auto_name) = cli.automation.clone() {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let auto = loaded
            .config
            .automations
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(auto_name.trim()))
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Automation `{auto_name}` not found in config (if defined in .entropy/config.toml, pass --trust-workspace)."
                )
            })?;
        if !auto.enabled {
            anyhow::bail!("Automation `{}` is disabled (`enabled = false`).", auto.name);
        }
        auto.validate().map_err(|e| anyhow::anyhow!(e))?;
        cli.prompt = Some(auto.prompt);
        if cli.profile.is_none() {
            cli.profile = auto.profile;
        }
        if cli.max_steps.is_none() {
            cli.max_steps = Some(auto.max_steps.unwrap_or(40));
        }
        if cli.max_cost.is_none() {
            cli.max_cost = auto.max_cost_usd;
        }
        if cli.approvals.is_none()
            && let Some(app) = auto.approvals.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            cli.approvals = Some(match app.to_ascii_lowercase().as_str() {
                "commands" => ApprovalArg::Commands,
                "everything" => ApprovalArg::Everything,
                "never" => ApprovalArg::Never,
                other => anyhow::bail!(
                    "Automation `{}` has invalid approvals policy `{other}`.",
                    auto.name
                ),
            });
        }
        if cli.sandbox.is_none()
            && let Some(sb) = auto.sandbox.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            cli.sandbox = Some(match sb.to_ascii_lowercase().as_str() {
                "off" => SandboxArg::Off,
                "workspace" => SandboxArg::Workspace,
                "workspace-net" => SandboxArg::WorkspaceNet,
                other => anyhow::bail!(
                    "Automation `{}` has invalid sandbox mode `{other}`.",
                    auto.name
                ),
            });
        }
    }

    if cli.list_profiles {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let cfg = &loaded.config;
        if cli.output == OutputFormat::Jsonl {
            let items: Vec<serde_json::Value> = cfg
                .profiles
                .iter()
                .map(|(name, prof)| {
                    let wire = prof.effective_wire();
                    serde_json::json!({
                        "name": name,
                        "active": cfg.profile.as_deref() == Some(name.as_str()),
                        "provider": prof.provider,
                        "base_url": prof.base_url,
                        "wire": wire.config_value(),
                        "model": prof.model,
                        "context_window": prof.context_window,
                        "api_key_env": prof.api_key_env,
                        "has_api_key": prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty()),
                        "header_keys": prof.headers.keys().collect::<Vec<_>>(),
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "default_profile": cfg.profile,
                    "profiles": items,
                }))?
            );
        } else if cfg.profiles.is_empty() {
            println!(
                "No custom endpoint profiles configured yet.\nAdd one with `entropy --url http://127.0.0.1:8001/v1 --save-profile my-local` or inside the TUI via `/provider add`."
            );
        } else {
            for (name, prof) in &cfg.profiles {
                let marker = if cfg.profile.as_deref() == Some(name.as_str()) {
                    "●"
                } else {
                    " "
                };
                let wire = prof.effective_wire();
                let target = prof
                    .base_url
                    .as_deref()
                    .or(prof.provider.as_deref())
                    .unwrap_or("(default)");
                let model = prof
                    .model
                    .as_deref()
                    .map(|m| format!(" · model={m}"))
                    .unwrap_or_default();
                let auth = if prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty()) {
                    " · key=saved"
                } else if let Some(env) = prof.api_key_env.as_deref() {
                    if std::env::var(env).is_ok_and(|v| !v.trim().is_empty()) {
                        " · key=env(set)"
                    } else {
                        " · key=env(unset)"
                    }
                } else {
                    ""
                };
                println!("{marker} {name:<18} {target}  [{}]{model}{auth}", wire.label());
            }
        }
        return Ok(());
    }

    if cli.doctor {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let project_name = raw_workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace");
        let spec = ConnectionSpec::from_cli_and_config(
            &loaded.config,
            cli.profile.clone(),
            cli.provider.clone(),
            cli.url.clone(),
            cli.api_key.clone(),
            cli.model.clone(),
            cli.context,
            cli.think.map(Into::into),
        );
        let ctx_window = spec
            .context_window
            .or_else(|| {
                spec.model
                    .as_deref()
                    .and_then(entropy::infer_context_window)
            })
            .unwrap_or(connect::DEFAULT_CONTEXT_WINDOW);
        let server = doctor_local_server_snapshot(&spec).await;
        let report = entropy::audit_workspace(
            project_name,
            &raw_workspace_root,
            ctx_window,
            &loaded.config,
            &loaded.trust,
        )
        .with_local_server(server.as_ref());
        if cli.output == OutputFormat::Jsonl {
            println!("{}", serde_json::to_string(&report)?);
        } else {
            use std::io::IsTerminal as _;
            let stdout_tty = std::io::stdout().is_terminal();
            println!(
                "{}",
                headless::format_headless_text(&report.to_markdown(), stdout_tty, true)
            );
        }
        return Ok(());
    }

    if let Some(cmd_to_check) = cli.policy_check.clone() {
        let loaded = EntropyConfig::load_with_trust(
            Some(&raw_workspace_root),
            trust_store_path.as_deref(),
            cli.trust_workspace,
        );
        let mut config = loaded.config;
        let cli_toolset = resolve_cli_toolset(&cli, &config)?;
        if cli.web_fetch {
            config.web_fetch = Some(true);
        }
        if cli.web_search {
            config.web_search.enabled = Some(true);
        }
        if cli.minimal {
            config.minimal_context = Some(true);
            config.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal).to_config();
            for prof in config.profiles.values_mut() {
                prof.minimal_context = None;
                prof.toolset = entropy::ToolSetConfig::default();
            }
            config.model_tools.clear();
        } else if let Some(ts) = cli_toolset {
            config.toolset = ts.to_config();
            config.minimal_context = ts.is_bash_only().then_some(true);
            for prof in config.profiles.values_mut() {
                prof.minimal_context = None;
                prof.toolset = entropy::ToolSetConfig::default();
            }
            config.model_tools.clear();
        }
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
            || config
                .effective_toolset(spec.profile.as_deref(), spec.model.as_deref())
                .is_bash_only())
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
        let untrusted_pending = matches!(loaded.trust, entropy::WorkspaceTrustStatus::Untrusted { .. });
        let cli_forced_minimal = cli.minimal || cli_toolset.is_some_and(|t| t.is_bash_only());
        let policy = if minimal_active
            && cli.approvals.is_none()
            && (cli_forced_minimal || !untrusted_pending)
        {
            ApprovalPolicy::Never
        } else {
            base_policy
        };
        let mut rules = config.permissions.clone();
        let workspace_trusted = cli.trust_workspace
            || matches!(loaded.trust, entropy::WorkspaceTrustStatus::Trusted { .. });
        rules.allow_trusted_verify = workspace_trusted || sandbox != SandboxMode::Off;
        rules.sandbox_enforces_path_rules = sandbox != SandboxMode::Off;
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

    if cli.acp && !cli.images.is_empty() {
        anyhow::bail!(
            "`--image` cannot be used with `--acp` (send images via ACP `session/prompt` content blocks instead)."
        );
    }
    if cli.rpc && !cli.images.is_empty() {
        anyhow::bail!(
            "`--image` cannot be used with `--rpc` (send images via RPC `prompt` commands instead)."
        );
    }
    if cli.acp && (cli.session.is_some() || cli.continue_last) {
        anyhow::bail!(
            "`--session` / `--continue` cannot be used with `--acp` (use ACP `session/load` or `session/resume` instead)."
        );
    }

    let pre_loaded_config = if !cli.images.is_empty() || cli.worktree.is_some() {
        Some(
            EntropyConfig::load_with_trust(
                Some(&raw_workspace_root),
                trust_store_path.as_deref(),
                cli.trust_workspace,
            )
            .config,
        )
    } else {
        None
    };

    let initial_images = if cli.images.is_empty() {
        Vec::new()
    } else {
        let mut img_cfg = pre_loaded_config.clone().unwrap_or_default();
        if cli.no_image_resize {
            img_cfg.image_auto_resize = Some(false);
        } else if let Some(max_dim) = cli.image_max_dimension {
            img_cfg.image_max_dimension = Some(max_dim);
            if max_dim > 0 {
                img_cfg.image_auto_resize = Some(true);
            }
        }
        load_cli_images(
            &cli.images,
            &raw_workspace_root,
            img_cfg.effective_image_max_dimension(),
        )?
    };

    let custom_chats_dir = cli.chats_dir.clone().map(|dir| {
        if dir.is_absolute() {
            state::canonicalize_workspace_path(&dir).unwrap_or(dir)
        } else {
            let joined = std::env::current_dir()
                .map(|cwd| cwd.join(&dir))
                .unwrap_or(dir);
            state::canonicalize_workspace_path(&joined).unwrap_or(joined)
        }
    });
    let store = match custom_chats_dir.clone() {
        Some(dir) => ChatStore::at(dir),
        None => ChatStore::default_store()?,
    };
    if cli.worktree.is_some()
        && let Some(ref id) = cli.session
    {
        validate_session_exists_before_worktree(&store, &raw_workspace_root, id)?;
    }

    let worktree_info = if let Some(ref wt_arg) = cli.worktree {
        let name = (!wt_arg.trim().is_empty()).then_some(wt_arg.as_str());
        let pre_rules = pre_loaded_config
            .as_ref()
            .map(|c| c.permissions.path_boundary_rules())
            .unwrap_or_default();
        Some(
            entropy::create_or_attach_session_worktree_with_rules(
                &raw_workspace_root,
                name,
                &pre_rules,
            )
            .await?,
        )
    } else {
        None
    };
    let raw_workspace_root_for_trust = raw_workspace_root.clone();
    let workspace_root = worktree_info
        .as_ref()
        .map(|wt| wt.workspace_path.clone())
        .unwrap_or(raw_workspace_root);
    let project_id = project_id_for_path(&workspace_root);

    let loaded = EntropyConfig::load_with_trust(
        Some(&workspace_root),
        trust_store_path.as_deref(),
        cli.trust_workspace,
    );
    let mut config_warnings = loaded.warnings;
    if let Some(notice) = missing_dir_notice {
        config_warnings.push(notice);
    }
    let mut config = loaded.config;
    // Load any custom themes from `~/.config/entropy/themes/` and apply persisted theme choice
    // unless overridden by `ENTROPY_THEME` or `NO_COLOR`.
    crate::ui::reload_custom_themes();
    if std::env::var_os("ENTROPY_THEME").is_none()
        && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && let Some(saved_theme) = config.theme.as_deref()
    {
        let _ = crate::ui::set_theme_by_name(saved_theme);
    }
    let cli_toolset: Option<entropy::ToolSet> = resolve_cli_toolset(&cli, &config)?;
    let parsed_ssh_target = match cli.ssh.as_deref() {
        Some(raw) => Some(entropy::SshTarget::parse(raw).map_err(|e| anyhow::anyhow!(e))?),
        None => None,
    };
    let parsed_approvals_reviewer = match cli.approvals_reviewer.as_deref() {
        Some(raw_rev) => Some(entropy::ApprovalsReviewer::parse(raw_rev).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --approvals-reviewer `{raw_rev}` (expected `user` or `guardian`)."
            )
        })?),
        None => None,
    };

    let cli_overrides = CliConfigOverrides {
        profile: cli.profile.clone(),
        provider: cli.provider.clone(),
        url: cli.url.clone(),
        wire: cli.wire.map(Into::into),
        api_key: cli.api_key.clone(),
        api_key_env: cli.api_key_env.clone(),
        headers: cli_headers.clone(),
        model: cli.model.clone(),
        context: cli.context,
        think: cli.think.map(Into::into),
        reasoning_summary: cli.reasoning_summary.map(Into::into),
        verbosity: cli.verbosity.map(Into::into),
        stream_idle_timeout_secs: cli.stream_idle_timeout,
        approvals: cli.approvals.map(Into::into),
        approvals_reviewer: parsed_approvals_reviewer,
        sandbox: cli.sandbox.map(Into::into),
        check: cli.check.clone(),
        web_fetch: cli.web_fetch,
        web_search: cli.web_search,
        persistent_shell: cli.persistent_shell,
        persistent: cli.persistent,
        accessible: cli.accessible,
        ssh_target: parsed_ssh_target,
        minimal_context: cli.minimal || cli_toolset.is_some_and(|t| t.is_bash_only()),
        toolset: cli_toolset,
        auto_load_skills: cli.auto_load_skills,
        edit_mode: cli.edit_mode.map(Into::into),
        image_max_dimension: cli.image_max_dimension,
        no_image_resize: cli.no_image_resize,
        max_cost_usd: cli.max_cost,
    };
    cli_overrides.apply(&mut config);

    let spec = cli_overrides
        .connection_spec(&config)
        .with_workspace_root(workspace_root.clone());
    let resolved_startup_ts = config.effective_toolset(
        spec.profile.as_deref(),
        spec.model.as_deref(),
    );
    let minimal_active = (cli.minimal || resolved_startup_ts.is_bash_only())
        && !cli.plan
        && !cli.no_bash
        && !cli.no_edits;
    let workspace_trusted =
        cli.trust_workspace || matches!(loaded.trust, WorkspaceTrustStatus::Trusted { .. });
    let untrusted_pending = matches!(loaded.trust, WorkspaceTrustStatus::Untrusted { .. });
    let base_approvals: ApprovalPolicy = cli
        .approvals
        .map(Into::into)
        .or_else(|| config.approval_policy())
        .unwrap_or(ApprovalPolicy::Commands);
    let approvals: ApprovalPolicy = if minimal_active
        && cli.approvals.is_none()
        && (cli.minimal || cli_toolset.is_some_and(|t| t.is_bash_only()) || !untrusted_pending)
    {
        ApprovalPolicy::Never
    } else {
        base_approvals
    };
    let sandbox: SandboxMode = cli
        .sandbox
        .map(Into::into)
        .or_else(|| config.sandbox_mode())
        .unwrap_or(SandboxMode::Off);
    if cli.sandbox.is_some() {
        config.sandbox = Some(sandbox.config_value().to_string());
    }

    // Run `worktree_setup_command` once when `--worktree` freshly created a worktree — only after
    // CLI overrides and sandbox resolution, gated on workspace trust (even when configured
    // globally), checked against `ApprovalRules`, routed through `SandboxedShellRunner` when
    // sandboxing is enabled, and with output scrubbed through `SecretMasker`.
    if let Some(ref wt) = worktree_info
        && !wt.reused
        && let Some(setup_cmd) = config
            .worktree_setup_command
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let origin_trusted = workspace_trusted
            || matches!(
                EntropyConfig::load_with_trust(
                    Some(&raw_workspace_root_for_trust),
                    trust_store_path.as_deref(),
                    cli.trust_workspace,
                )
                .trust,
                WorkspaceTrustStatus::Trusted { .. }
            );
        if !origin_trusted {
            config_warnings.push(
                "Skipped worktree_setup_command because workspace is not trusted yet (pass `--trust-workspace` or run `/trust`)."
                    .into(),
            );
        } else {
            let setup_masker = build_config_secret_masker(&config, None);
            if let Some(reason) = config.permissions.check_denied_command(setup_cmd) {
                config_warnings.push(format!(
                    "Skipped worktree_setup_command blocked by approval rules: {reason}"
                ));
            } else if sandbox.is_enabled() {
                let extra_sandbox_paths: Vec<PathBuf> = config
                    .sandbox_writable_paths
                    .iter()
                    .filter_map(|raw| entropy::expand_sandbox_path(raw, &wt.workspace_path))
                    .collect();
                let runner = SandboxedShellRunner::new(&wt.workspace_path, sandbox)
                    .with_extra_writable_paths(extra_sandbox_paths)
                    .with_stripped_env(entropy::collect_config_secret_env_vars(&config))
                    .with_path_rules(config.permissions.path_boundary_rules());
                let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
                match entropy::CommandRunner::run(
                    &runner,
                    setup_cmd,
                    config.effective_worktree_setup_timeout(),
                    cancel_rx,
                )
                .await
                {
                    Ok(out) if out.exit_summary == "exit code 0" => {
                        config_warnings.push(format!(
                            "Ran worktree_setup_command (sandboxed) in new worktree `{}`.",
                            wt.branch
                        ));
                    }
                    Ok(out) => {
                        let detail = setup_masker.mask(out.output.trim());
                        config_warnings.push(format!(
                            "worktree_setup_command failed ({}): {}",
                            out.exit_summary,
                            entropy::clip(&detail, 1_500)
                        ));
                    }
                    Err(err) => {
                        config_warnings.push(format!(
                            "worktree_setup_command failed: {}",
                            setup_masker.mask(&err)
                        ));
                    }
                }
            } else {
                let secret_env_vars = entropy::collect_config_secret_env_vars(&config);
                match entropy::run_worktree_setup_command(
                    &wt.workspace_path,
                    setup_cmd,
                    config.effective_worktree_setup_timeout(),
                    &secret_env_vars,
                )
                .await
                {
                    Ok(_) => {
                        config_warnings.push(format!(
                            "Ran worktree_setup_command in new worktree `{}`.",
                            wt.branch
                        ));
                    }
                    Err(err) => {
                        config_warnings.push(format!(
                            "worktree_setup_command failed: {}",
                            setup_masker.mask(&format!("{err:#}"))
                        ));
                    }
                }
            }
        }
    }

    let base_capabilities = WorkspaceCapabilities {
        edits: !cli.no_edits,
        bash: !cli.no_bash,
        subagents: !cli.no_subagents,
    };
    let max_steps = cli.max_steps.unwrap_or(MAX_STEPS).max(1);

    let mut initial_chat = if let Some(id) = cli.session {
        let (chat, migrated_notice) =
            load_or_fork_session_for_workspace(&store, &project_id, &id, &workspace_root)?;
        if let Some(notice) = migrated_notice {
            config_warnings.push(notice);
        }
        chat
    } else if cli.continue_last {
        store
            .list(&project_id)
            .first()
            .and_then(|s| store.load(&project_id, &s.id).ok())
            .unwrap_or_else(|| Chat::new(&project_id))
    } else {
        Chat::new(&project_id)
    };
    if !initial_chat.messages.is_empty() && !cli.acp && !cli.rpc && cli.prompt.is_none() {
        let report = initial_chat.reconcile_interrupted();
        if let Some(summary) = report.summary(initial_chat.goal.is_some()) {
            let _ = store.save(&mut initial_chat);
            config_warnings.push(summary);
        }
    }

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

    if cli.acp {
        if cli_overrides.ssh_target.is_some() {
            anyhow::bail!(
                "`--ssh` is not supported with `--acp` (ACP delegates file and terminal access to the editor host)."
            );
        }
        warn_untrusted_non_interactive(&loaded.trust);
        let connection = resolve_connection_spec(spec).await;
        if connection.is_external_harness() {
            anyhow::bail!(
                "External CLI harness `{}` is only supported in the interactive TUI (not `--acp`). Select a native provider/profile instead.",
                connection.source_label
            );
        }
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
        if connection.is_external_harness() {
            anyhow::bail!(
                "External CLI harness `{}` is only supported in the interactive TUI (not `--rpc`). Select a native provider/profile instead.",
                connection.source_label
            );
        }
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
            persistent: cli_overrides.persistent,
            ssh_target: cli_overrides.ssh_target.clone(),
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
            base_capabilities,
            cli.plan,
            initial_chat,
            prompt_text,
            initial_images,
            cli.output,
            max_steps,
            workspace_trusted,
            cli_overrides.persistent,
            cli_overrides.ssh_target.clone(),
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
        if let Err(err) = &res
            && err.downcast_ref::<headless::BudgetExhausted>().is_some()
        {
            eprintln!("Error: {err}");
            io::stderr().flush().ok();
            std::process::exit(EXIT_BUDGET_EXHAUSTED);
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

/// Parses `--max-cost <USD>` (`5`, `$2.50`, `0` = disabled).
fn parse_max_cost_arg(raw: &str) -> Result<f64, String> {
    entropy::budget::parse_usd(raw)
        .ok_or_else(|| format!("invalid USD amount `{raw}` (expected e.g. `5`, `2.50`, or `0`)"))
}

/// Process exit code for headless `-p` / `--automation` runs stopped by the spending cap.
pub(crate) const EXIT_BUDGET_EXHAUSTED: i32 = 3;

/// Optional host-delegated I/O overrides (used by ACP v1 `fs/*` and `terminal/*`).
#[derive(Default)]
pub(crate) struct TurnHostOverrides {
    pub host_fs: Option<Arc<dyn HostFileSystem>>,
    pub runner: Option<Arc<dyn CommandRunner>>,
    /// True when `runner` delegates command execution to an external host (e.g. ACP `terminal/*`)
    /// rather than a local/persistent Entropy shell runner.
    pub external_runner: bool,
    pub workspace_trusted: bool,
    pub goal: Option<String>,
    pub pending_mcp: Option<Arc<entropy::PendingMcpProvider>>,
    pub minimal_context: bool,
    pub toolset: Option<entropy::ToolSet>,
    pub chat_id: Option<String>,
    /// Shared session spending tracker (`[budget]` / `--max-cost` / `/budget`).
    pub spend: Option<Arc<entropy::SpendTracker>>,
    /// Plan mode: pass the Build-mode `capabilities` and toolset so the tool list stays
    /// byte-identical across Plan ↔ Build (prompt caches survive the toggle); edits, commands and
    /// other side-effecting calls are then refused at call time via
    /// [`Workspace::with_plan_mode`]. Hooks are skipped and the prompt keeps its Plan-mode text.
    pub plan_mode: bool,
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
                .with_stripped_env(stripped_env.clone())
                .with_path_rules(config.permissions.path_boundary_rules()),
        )
    } else {
        Arc::new(LocalShellRunner::new(workspace_root).with_stripped_env(stripped_env.clone()))
    };
    Arc::new(
        entropy::PersistentShellRunner::new(inner, workspace_root)
            .with_extra_stripped_env(stripped_env),
    )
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
    if connection.is_external_harness() {
        anyhow::bail!(
            "External CLI harness `{}` is currently only supported in interactive TUI mode; select a native API profile or pass `--url`/`--model` for headless, ACP, or RPC mode.",
            connection.source_label
        );
    }
    let spend = host.spend.clone();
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
    let has_external_runner = host.external_runner;
    let (shell_runner, shell_label): (Arc<dyn CommandRunner>, String) = if let Some(host_runner) =
        host.runner
    {
        if !has_external_runner && sandbox.is_enabled() && !host_runner.is_sandboxed() {
            let sb = Arc::new(
                SandboxedShellRunner::new(workspace_root, sandbox)
                    .with_extra_writable_paths(extra_sandbox_paths.clone())
                    .with_stripped_env(config_secret_env_vars.clone())
                    .with_path_rules(config.permissions.path_boundary_rules()),
            );
            let runner: Arc<dyn CommandRunner> = if config.persistent_shell == Some(true) {
                Arc::new(
                    entropy::PersistentShellRunner::new(sb, workspace_root)
                        .with_extra_stripped_env(config_secret_env_vars.clone()),
                )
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
                .with_stripped_env(config_secret_env_vars.clone())
                .with_path_rules(config.permissions.path_boundary_rules()),
        );
        let runner: Arc<dyn CommandRunner> = if config.persistent_shell == Some(true) {
            Arc::new(
                entropy::PersistentShellRunner::new(sb, workspace_root)
                    .with_extra_stripped_env(config_secret_env_vars.clone()),
            )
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
            Arc::new(
                entropy::PersistentShellRunner::new(local, workspace_root)
                    .with_extra_stripped_env(config_secret_env_vars.clone()),
            )
        } else {
            local
        };
        let label = runner.shell_description().to_string();
        (runner, label)
    };
    let runner: Option<Arc<dyn CommandRunner>> = capabilities
        .bash
        .then(|| shell_runner.clone());

    let mut effective_toolset = host.toolset.unwrap_or_else(|| {
        config.effective_toolset(
            connection.profile.as_deref(),
            (!connection.model.is_empty()).then_some(connection.model.as_str()),
        )
    });
    let plan_mode = host.plan_mode;
    if host.minimal_context && capabilities.bash && capabilities.edits && !plan_mode {
        effective_toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal);
    }
    if plan_mode && effective_toolset.is_bash_only() {
        // Bash-only with `bash` refused would leave nothing to call; fall back to read-only tools.
        effective_toolset = effective_toolset.for_plan_mode();
    }
    if !capabilities.edits {
        effective_toolset.write = false;
        effective_toolset.edit = false;
        effective_toolset.apply_patch = false;
    }
    if !capabilities.bash {
        effective_toolset.bash = false;
    }
    if !capabilities.subagents {
        effective_toolset.subagent = false;
        effective_toolset.swarm = false;
    }
    let minimal_context = (host.minimal_context || effective_toolset.is_bash_only())
        && capabilities.bash
        && capabilities.edits
        && !plan_mode;
    let effective_idle_bg =
        config.effective_idle_background_timeout_for_mode(non_interactive || minimal_context);
    let effective_fg_bg =
        config.effective_foreground_background_timeout_for_mode(non_interactive || minimal_context);
    let mut prompt_cfg = PromptConfig::local(project_name, workspace_root.clone(), shell_label.clone());
    if sandbox.is_enabled() {
        prompt_cfg.internet = sandbox.allows_network();
        prompt_cfg.environment_note = Some(format!(
            "Environment: OS sandbox (workspace + temp writable, credentials blocked; internet {}).",
            if sandbox.allows_network() { "on" } else { "off" }
        ));
    } else if minimal_context {
        // Use `prompt.rs`'s compact minimal environment line instead of repeating the folder path.
        prompt_cfg.environment_note = None;
    }
    prompt_cfg.commands = capabilities.bash && !plan_mode;
    prompt_cfg.edits = capabilities.edits && !plan_mode;
    // Plan mode still lets `write`/`edit` create plan files under `.entropy/plans/<name>/`.
    prompt_cfg.plan_files =
        plan_mode && capabilities.edits && (effective_toolset.write || effective_toolset.edit);
    prompt_cfg.subagents = capabilities.subagents && effective_toolset.subagent && !minimal_context;
    prompt_cfg.trust_project_prompts = host.workspace_trusted;
    prompt_cfg.path_rules = config.permissions.path_boundary_rules();
    prompt_cfg.skills = if minimal_context || !config.auto_load_skills_enabled() {
        Vec::new()
    } else {
        discovered_skills.to_vec()
    };
    prompt_cfg.goal = host.goal;
    prompt_cfg.model = (!connection.model.is_empty()).then(|| connection.model.clone());
    prompt_cfg.minimal_context = minimal_context;
    prompt_cfg.toolset = Some(effective_toolset);
    prompt_cfg.idle_background_secs = effective_idle_bg.map(|d| d.as_secs());
    prompt_cfg.foreground_background_secs = effective_fg_bg.map(|d| d.as_secs());
    prompt_cfg.resource_meter = config.resource_meter_enabled();

    let endpoint = connection.endpoint_for_config(config);
    let runtime_profile = entropy::RuntimeProfile::detect(&endpoint);
    let mut workspace = Workspace::new(&folders, runner.clone(), capabilities.edits)?
        .with_path_rules(config.permissions.path_boundary_rules())
        .with_block_anchor_threshold(runtime_profile.block_anchor_threshold as f32)
        .with_edit_mode(config.edit_mode.unwrap_or_default())
        .with_secret_env_vars(config_secret_env_vars.clone())
        .with_direct_secrets(config_direct_secrets.clone())
        .with_max_bash_timeout(config.effective_max_bash_timeout_secs())
        .with_image_max_dimension(config.effective_image_max_dimension())
        // Minimal mode hides the `bg` polling parameter from the `bash` tool schema, so use the
        // longer silent-idle window (45s) and disable 30s active foreground auto-backgrounding by
        // default unless explicitly configured in `config.toml`.
        .with_idle_background_timeout(effective_idle_bg)
        .with_foreground_background_timeout(effective_fg_bg)
        .with_toolset(effective_toolset)
        .with_bash_only(minimal_context)
        .with_omit_bash_description(minimal_context && non_interactive)
        .with_plan_mode(plan_mode);
    if sandbox.is_enabled() && capabilities.bash && !has_external_runner {
        workspace = workspace.with_unsandboxed_retry_runner(Arc::new(
            LocalShellRunner::new(workspace_root)
                .with_stripped_env(config_secret_env_vars.clone()),
        ));
    }
    let batch_host_fs = host.host_fs.clone();
    if let Some(host_fs) = host.host_fs {
        workspace = workspace.with_host_fs(host_fs);
    }
    if !discovered_skills.is_empty() {
        workspace = workspace.with_allowed_read_files(discovered_skills.iter().map(|s| s.path.clone()));
    }
    if let Some(sess) = &sessions {
        let tracker = match host.chat_id.as_deref() {
            Some(cid) => sess.file_tracker_for_chat(cid),
            None => sess.file_tracker(),
        };
        tracker.set_dedup_window(runtime_profile.read_dedup_window);
        workspace = workspace
            .with_read_tracker(tracker)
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
        let timeout = config.effective_post_edit_check_timeout();
        workspace = workspace.with_post_edit_check(cmd, timeout);
    }
    // Gate unsandboxed host LSP subprocesses identically to stdio MCP servers so `--sandbox`,
    // `--plan`, `--minimal`, and `--no-bash` never launch host language servers unnecessarily.
    let effective_lsp =
        if capabilities.bash && !sandbox.is_enabled() && !minimal_context && effective_toolset.lsp {
            lsp
        } else {
            None
        };
    if let Some(lsp_mgr) = &effective_lsp {
        workspace = workspace.with_lsp(lsp_mgr.clone());
    }

    let mut effective_rules = config.permissions.clone();
    effective_rules.allow_trusted_verify = host.workspace_trusted || sandbox.is_enabled();
    effective_rules.sandbox_enforces_path_rules = sandbox.is_enabled();
    if minimal_context {
        effective_rules.default_deny_dangerous = true;
        effective_rules.ask_on_recursive_rm = true;
    }

    let shared_board = effective_toolset.board.then(|| {
        sessions
            .as_ref()
            .map(|s| s.swarm_board())
            .unwrap_or_else(|| Arc::new(entropy::SwarmBoard::new()))
    });
    let subagent_endpoint = config
        .resolve_subagent_endpoint(&endpoint)
        .unwrap_or_else(|| endpoint.clone());
    let subagents: Option<Arc<dyn SubagentHandler>> =
        (capabilities.subagents && effective_toolset.subagent && !minimal_context).then(|| {
        Arc::new(DefaultSubagentHandler {
            project_name: project_name.to_string(),
            folders: folders.clone(),
            endpoint: subagent_endpoint,
            observer: subagent_tx.map(|tx| {
                Arc::new(TuiSubagentObserver { tx }) as Arc<dyn entropy::SubagentObserver>
            }),
            persistence: Some(SubagentPersistence {
                store: store.clone(),
                project_id: project_id.to_string(),
            }),
            sessions: sessions.clone(),
            max_steps: config.subagent.max_steps,
            max_tokens: config.subagent.max_tokens,
            max_duration_secs: config.subagent.max_duration_secs,
            lsp: effective_lsp.clone(),
            capabilities: entropy::SubagentCapabilities {
                runner: runner.filter(|_| effective_toolset.bash),
                sandbox,
                sandbox_writable_paths: extra_sandbox_paths,
                allow_worktree: capabilities.edits && effective_toolset.allows_edits(),
                rules: effective_rules.clone(),
                secret_env_vars: config_secret_env_vars.clone(),
                direct_secrets: config_direct_secrets.clone(),
                max_depth: config.subagent.max_depth.unwrap_or(1),
                spend: spend.clone(),
                // Model-spawned sub-agents get the parent's full hook runner per call (`run_with_hooks`).
                hooks: None,
            },
            swarm_enabled: effective_toolset.swarm,
            board: shared_board.clone(),
        }) as Arc<dyn SubagentHandler>
    });

    let hooks = if capabilities.bash && !plan_mode {
        let mut combined_hooks = config.hooks.clone();
        if let Some(done_cmd) = entropy::resolve_post_edit_check_with_trust(
            config.done_check.as_deref(),
            workspace_root,
            host.workspace_trusted,
        ) {
            let already_present = combined_hooks.iter().any(|h| {
                h.enabled
                    && h.event == entropy::HookEvent::Stop
                    && h.command.trim() == done_cmd.trim()
            });
            if !already_present {
                combined_hooks.push(entropy::HookConfig {
                    event: entropy::HookEvent::Stop,
                    command: done_cmd,
                    tools: vec![
                        "write".into(),
                        "edit".into(),
                        "apply_patch".into(),
                        "bash".into(),
                        "lsp".into(),
                        "subagent".into(),
                    ],
                    timeout_secs: Some(120),
                    enabled: true,
                    rewrite: false,
                    on_failure: entropy::HookFailurePolicy::Keep,
                });
            }
        }
        if !combined_hooks.is_empty() {
            let hr = HookRunner::new(combined_hooks, shell_runner.clone());
            (!hr.is_empty()).then_some(hr)
        } else {
            None
        }
    } else {
        None
    };

    let mut extra_tools: Vec<Arc<dyn ToolProvider>> = Vec::new();
    if !minimal_context {
    if effective_toolset.git_read {
        extra_tools.push(Arc::new(entropy::GitReadProvider::new(
            workspace_root.clone(),
            config.permissions.path_boundary_rules(),
        )));
    }
    if effective_toolset.batch {
        let mut batch_ws = Workspace::new(&folders, None, false)?
            .with_path_rules(config.permissions.path_boundary_rules())
            .with_edit_mode(config.edit_mode.unwrap_or_default())
            .with_image_max_dimension(config.effective_image_max_dimension());
        if let Some(host_fs) = batch_host_fs {
            batch_ws = batch_ws.with_host_fs(host_fs);
        }
        if let Some(lsp_mgr) = &effective_lsp {
            batch_ws = batch_ws.with_lsp(lsp_mgr.clone());
        }
        if !discovered_skills.is_empty() {
            batch_ws = batch_ws
                .with_allowed_read_files(discovered_skills.iter().map(|s| s.path.clone()));
        }
        if let Some(sess) = &sessions {
            let tracker = match host.chat_id.as_deref() {
                Some(cid) => sess.file_tracker_for_chat(cid),
                None => sess.file_tracker(),
            };
            batch_ws = batch_ws.with_read_tracker(tracker);
        }
        extra_tools.push(Arc::new(entropy::BatchQueryProvider::new(
            Arc::new(batch_ws),
            entropy::GitReadProvider::new(
                workspace_root.clone(),
                config.permissions.path_boundary_rules(),
            ),
        )));
    }
    if effective_toolset.session_search {
        let endpoint_secrets = entropy::collect_endpoint_direct_secrets(&endpoint);
        let mut direct_keys: Vec<(&str, &str)> = Vec::new();
        for s in &endpoint_secrets {
            direct_keys.push(("ENDPOINT_SECRET", s.as_str()));
        }
        for s in &config_direct_secrets {
            direct_keys.push(("CONFIG_SECRET", s.as_str()));
        }
        let masker = Arc::new(entropy::SecretMasker::from_provider_env(
            &config_secret_env_vars,
            &direct_keys,
        ));
        extra_tools.push(Arc::new(
            entropy::SessionSearchProvider::new(store.clone(), project_id)
                .with_exclude_chat_id(host.chat_id.clone())
                .with_secret_masker(masker),
        ));
    }
    if effective_toolset.memory {
        extra_tools.push(Arc::new(entropy::MemoryToolProvider::new(
            workspace_root.clone(),
            config.permissions.path_boundary_rules(),
            capabilities.edits,
        )));
    }
    if let Some(board) = shared_board {
        let board_chat = host
            .chat_id
            .clone()
            .unwrap_or_else(|| project_id.to_string());
        extra_tools.push(Arc::new(entropy::BoardToolProvider::new(
            board,
            board_chat,
            "coordinator",
        )));
    }
    if effective_toolset.web_fetch && sandbox.allows_network() {
        let cap = entropy::inline_output_cap(endpoint.context_window)
            .min(DEFAULT_WEB_FETCH_MAX_CHARS);
        let mut fetcher = WebFetchProvider::new(cap);
        if let Some((fc_url, fc_key)) = config.web_search.firecrawl_scrape_target() {
            fetcher = fetcher.with_firecrawl(fc_url, fc_key);
        }
        extra_tools.push(Arc::new(fetcher));
    }
    if effective_toolset.web_search && sandbox.allows_network() {
        let cap = entropy::inline_output_cap(endpoint.context_window)
            .min(DEFAULT_WEB_SEARCH_MAX_CHARS);
        extra_tools.push(Arc::new(WebSearchProvider::from_config(
            &config.web_search,
            cap,
        )));
    }
    if effective_toolset.custom && !config.tools.is_empty() && capabilities.bash {
        extra_tools.push(Arc::new(CustomToolRegistry::new(
            config.tools.clone(),
            shell_runner,
        )));
    }
    let allow_mcp = if !effective_toolset.mcp || (!capabilities.edits && !capabilities.bash) {
        // Read-only `--plan` / `--no-edits --no-bash` mode must not expose side-effecting MCP tools.
        false
    } else if !sandbox.allows_network() {
        // Offline sandbox disallows both remote HTTP MCPs and unsandboxed local stdio MCPs.
        false
    } else {
        let allow_stdio = capabilities.bash && !sandbox.is_enabled();
        allow_stdio
            || mcp.as_ref().is_some_and(|m| {
                let statuses = m.live_statuses();
                let enabled: Vec<_> = statuses
                    .iter()
                    .filter(|s| s.error.as_deref() != Some("disabled"))
                    .collect();
                !enabled.is_empty()
                    && enabled.iter().all(|s| {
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
                    && (p.all_http()
                        || p.server_names().iter().all(|name| {
                            config
                                .mcp
                                .get(name)
                                .is_some_and(entropy::McpServerConfig::is_http)
                        }))
            })
    };
    if allow_mcp {
        if let Some(mcp_mgr) = mcp {
            if !entropy::ToolProvider::definitions(mcp_mgr.as_ref()).is_empty() {
                extra_tools.push(mcp_mgr);
            }
        } else if let Some(pending) = host.pending_mcp
            && !pending.server_names().is_empty()
        {
            extra_tools.push(pending);
        }
    }
    }

    let guardian_endpoint = (config.approvals_reviewer
        == Some(entropy::ApprovalsReviewer::Guardian))
    .then(|| {
        config
            .resolve_classifier_endpoint(&endpoint)
            .or_else(|| config.resolve_oracle_endpoint(&endpoint))
            .unwrap_or_else(|| endpoint.clone())
    });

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
        compaction: connection.effective_compaction(config),
        minimal_context,
        resource_meter: config.resource_meter_enabled(),
        tasks_enabled: effective_toolset.tasks,
        ask_user: false,
        guardian_endpoint,
        persistent: false,
        max_steps: MAX_STEPS,
        spend,
    })
}

fn load_cli_images(
    images: &[PathBuf],
    workspace_root: &std::path::Path,
    effective_image_max_dim: Option<u32>,
) -> anyhow::Result<Vec<ImageAttachment>> {
    if images.len() > entropy::MAX_IMAGES_PER_MESSAGE {
        anyhow::bail!(
            "Too many `--image` attachments ({}); at most {} images are supported per message.",
            images.len(),
            entropy::MAX_IMAGES_PER_MESSAGE
        );
    }
    let mut out = Vec::with_capacity(images.len());
    for path in images {
        let resolved = if path.is_absolute() {
            path.clone()
        } else {
            workspace_root.join(path)
        };
        out.push(ImageAttachment::from_path_with_max_dim(
            &resolved,
            effective_image_max_dim,
        )?);
    }
    Ok(out)
}

pub(crate) static KBD_ENHANCED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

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
    term_status::emergency_reset(out);
    let _ = execute!(out, DisableFocusChange);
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
                let already_restored = self.restored.load(Ordering::SeqCst);
                Self::restore_raw(
                    self.inline_mode,
                    self.entered_alt,
                    self.enabled_paste,
                    &self.restored,
                );
                if already_restored {
                    // `terminal` drops *before* `term_guard`, so a mid-frame panic after the
                    // panic hook ran `restore_raw` can flush a buffered `BeginSynchronizedUpdate`
                    // from `terminal`'s `BufWriter`. Emit `EndSynchronizedUpdate` again here so
                    // sync-capable terminals never stay wedged buffering output.
                    let mut out = io::stdout();
                    let _ = execute!(out, EndSynchronizedUpdate);
                    let _ = out.flush();
                }
                self.active = false;
            }
        }
    }

    // Track whether the current OS thread is actively polling `tui_event_loop` (even as Tokio's
    // multi-threaded runtime migrates the task across worker threads) so the panic hook restores
    // raw mode / alternate screen on TUI panics without letting background worker panics corrupt
    // an active screen.
    thread_local! {
        static ON_TUI_LOOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    struct TuiLoopScopeGuard(bool);
    impl Drop for TuiLoopScopeGuard {
        fn drop(&mut self) {
            ON_TUI_LOOP.with(|flag| flag.set(self.0));
        }
    }
    struct TuiScopedFuture<F>(F);
    impl<F: std::future::Future> std::future::Future for TuiScopedFuture<F> {
        type Output = F::Output;
        fn poll(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            let prev = ON_TUI_LOOP.with(|flag| flag.replace(true));
            let _guard = TuiLoopScopeGuard(prev);
            // SAFETY: structural projection of pinned `TuiScopedFuture<F>` to its single field.
            let inner = unsafe { self.map_unchecked_mut(|s| &mut s.0) };
            inner.poll(cx)
        }
    }

    let hook_restored = Arc::clone(&term_restored);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if ON_TUI_LOOP.with(std::cell::Cell::get) {
            TerminalGuard::restore_raw(inline_mode, !inline_mode, true, &hook_restored);
        }
        prev_hook(info);
    }));

    enable_raw_mode()?;
    let setup_tui_scope = TuiLoopScopeGuard(ON_TUI_LOOP.with(|flag| flag.replace(true)));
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
        execute!(stdout, EnableBracketedPaste, EnableFocusChange)?;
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
        let backend = CrosstermBackend::new(io::BufWriter::with_capacity(64 * 1024, stdout));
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
            EnableButtonMouseCapture,
            EnableBracketedPaste,
            EnableFocusChange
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
        let backend = CrosstermBackend::new(io::BufWriter::with_capacity(64 * 1024, stdout));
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

    // Drop the synchronous setup scope guard before awaiting `TuiScopedFuture` (which tracks
    // `ON_TUI_LOOP` across every poll on any Tokio worker thread).
    drop(setup_tui_scope);

    // Ensure terminal is always restored even on error or panic.
    let result =
        TuiScopedFuture(tui_event_loop(&mut terminal, app_state, initial_spec, custom_chats_dir))
            .await;

    // Best-effort restore every terminal mode without short-circuiting so a failure in
    // `disable_raw_mode()` never skips leaving the alternate screen or showing the cursor.
    let _ = execute!(terminal.backend_mut(), EndSynchronizedUpdate);
    term_status::emergency_reset(terminal.backend_mut());
    let _ = execute!(terminal.backend_mut(), DisableFocusChange);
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
    sigint: Option<tokio::signal::unix::Signal>,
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
                sigint: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
                    .ok(),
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
            let int = async {
                if let Some(s) = self.sigint.as_mut() {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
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
                _ = int => {}
                _ = term => {}
                _ = hup => {}
            }
        }
        #[cfg(not(unix))]
        {
            if tokio::signal::ctrl_c().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }
}

async fn tui_event_loop<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    mut state: AppState,
    initial_spec: ConnectionSpec,
    custom_chats_dir: Option<PathBuf>,
) -> anyhow::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<TuiEvent>();
    let mut term_events = EventStream::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(80));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Dedicated 20 FPS ticker for the one-shot 3D Braille launch / `/entropy` animation
    // (disarmed automatically once the cycle completes, leaving 0 idle wakeups).
    let mut welcome_ticker = tokio::time::interval(Duration::from_millis(50));
    welcome_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut term_signals = TermSignals::install();
    let mut resize_signal = ResizeSignal::install();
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
        state.broadcast_connect_seq = Some(state.connect_seq);
        let connect_seq = state.connect_seq;
        let tx = tx.clone();
        let ext_rt = state.external_harness.clone();
        tokio::spawn(async move {
            let (conn, tools) = resolve_connection_spec_with_tools(initial_spec).await;
            if let Some(ext) = conn.external_harness.as_deref()
                && !tools.is_empty()
            {
                ext_rt.record_tools(ext, tools);
            }
            let _ = tx.send(TuiEvent::Connected {
                seq: connect_seq,
                chat_id: None,
                connection: Box::new(conn),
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
        let path_rules = state.config.permissions.path_boundary_rules();
        let ws_seq = state.workspace_seq;
        let tx = tx.clone();
        tokio::task::spawn_blocking(move || {
            let indexed = files::index_workspace_files_with_rules(&root, &path_rules);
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
    let mut last_draw_at = Instant::now()
        .checked_sub(FRAME_BUDGET)
        .unwrap_or_else(Instant::now);
    #[derive(PartialEq, Eq)]
    struct OscResumeKey {
        empty_chat: bool,
        chat_id: String,
        workspace_seq: u64,
        profile: Option<String>,
        plan_mode: bool,
        minimal_context: bool,
        sandbox: SandboxMode,
        persistent_shell: bool,
    }
    let mut osc7577 = resume::Osc7577Resume::from_env();
    let mut last_osc_key: Option<OscResumeKey> = None;
    let mut terminal_focused = true;
    let mut attention = term_status::Tracker::default();
    let mut warm_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut warm_handle_seq: u64 = 0;
    const IDLE_WARM_AFTER: Duration = Duration::from_secs(270);
    const MAX_IDLE_WARMS: u8 = 3;

    let mut terminated_by_signal = false;

    while !state.should_quit {
        if osc7577.is_active() {
            let osc_unchanged = last_osc_key.as_ref().is_some_and(|k| {
                k.empty_chat == state.chat.messages.is_empty()
                    && k.chat_id == state.chat.id
                    && k.workspace_seq == state.workspace_seq
                    && k.profile == state.connection.profile
                    && k.plan_mode == state.plan_mode
                    && k.minimal_context == state.minimal_context
                    && k.sandbox == state.sandbox
                    && k.persistent_shell == state.persistent_shell
            });
            if !osc_unchanged {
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
                    state.minimal_context,
                    state.sandbox,
                    state.persistent_shell,
                );
                osc7577.update(cmd);
                last_osc_key = Some(OscResumeKey {
                    empty_chat: state.chat.messages.is_empty(),
                    chat_id: state.chat.id.clone(),
                    workspace_seq: state.workspace_seq,
                    profile: state.connection.profile.clone(),
                    plan_mode: state.plan_mode,
                    minimal_context: state.minimal_context,
                    sandbox: state.sandbox,
                    persistent_shell: state.persistent_shell,
                });
            }
        }
        // Terminal attention signals (OSC 7501 status, OSC 9;4 progress, title, notifications).
        // Written straight to the backend here, where its buffer is already flushed.
        let _ = attention.emit(
            terminal.backend_mut(),
            &term_status::snapshot(&state, terminal_focused),
        );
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
                let _ = queue!(terminal.backend_mut(), BeginSynchronizedUpdate);
                let draw_res = terminal.draw(|f| ui::draw(f, &state)).map(|_| ());
                let _ = execute!(terminal.backend_mut(), EndSynchronizedUpdate);
                draw_res?;
                dirty = false;
                urgent_draw = false;
                last_draw_at = Instant::now();
            } else {
                pending_frame_wait = Some(FRAME_BUDGET.saturating_sub(elapsed));
            }
        }

        if state.welcome_anim_remaining > 0 && !state.chat.messages.is_empty() {
            state.welcome_anim_remaining = 0;
        }
        let entropy_overlay_animating = matches!(
            state.overlay,
            Some(crate::state::Overlay::Entropy {
                remaining,
                paused: false,
                ..
            }) if remaining.is_none_or(|r| r > 0)
        ) && terminal_focused;
        let welcome_looping =
            state.config.welcome_animation_loop_enabled() && !state.welcome_anim_paused;
        let welcome_animating = state.can_animate_welcome_card()
            && terminal_focused
            && (welcome_looping || state.welcome_anim_remaining > 0);
        let fast_animating = welcome_animating || entropy_overlay_animating;
        let needs_animation = state.busy
            || state.has_working_background_threads()
            || state.connection.connecting
            || state.update_in_progress
            || fast_animating
            || state.queued_prompt.is_some()
            || state.queued_compact.is_some()
            || !state.queued_turn_items.is_empty()
            || state.active_subagents.values().any(|s| s.is_running())
            || state.has_running_bash_commands();
        let needs_idle_warm_check = state.connection.cache_warming
            == entropy::CacheWarmingMode::Idle
            && state.connection.wire == entropy::WireProtocol::AnthropicMessages
            && state.connection.is_ready()
            && !state.busy
            && !state.connection.connecting
            && !state.cache_warm_in_flight
            && !state.chat.messages.is_empty()
            && state.idle_warm_count < MAX_IDLE_WARMS
            && state.last_llm_activity.is_some();
        let idle_warm_wait = if needs_idle_warm_check {
            state.last_llm_activity.map(|t| {
                IDLE_WARM_AFTER
                    .saturating_sub(t.elapsed())
                    .saturating_add(Duration::from_millis(5))
            })
        } else {
            None
        };
        let toast_expiry = if !needs_animation {
            state.toast_remaining()
        } else {
            None
        };

        tokio::select! {
            biased;
            _ = term_signals.wait() => {
                // Terminal close/restart (`SIGTERM`/`SIGHUP`): exit cleanly without clearing
                // OSC 7577 resume registration so the terminal can reopen this session.
                terminated_by_signal = true;
                break;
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
                                    && state
                                        .pending_question
                                        .as_ref()
                                        .is_none_or(|q| q.editing_custom)
                                    && is_repeatable_key(&key)) =>
                        {
                            dirty = true;
                            if key.kind == KeyEventKind::Press {
                                urgent_draw = true;
                                attention.mark_seen();
                            }
                            let prev_minimal_key = state.minimal_context;
                            let prev_mcp_seq_key = state.mcp_seq;
                            let key_effect = handle_key_event(&mut state, key, &tx);
                            if state.minimal_context != prev_minimal_key
                                && state.mcp_seq == prev_mcp_seq_key
                                && !matches!(key_effect, LoopEffect::EditConfig)
                            {
                                spawn_mcp_connect_with_pending(&mut state, &tx);
                            }
                            match key_effect {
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
                                    let prev_sandbox = state.sandbox;
                                    let prev_minimal = state.minimal_context;
                                    let prev_mcp = state.config.mcp.clone();
                                    drop(term_events);
                                    if let Err(err) = open_config_editor(terminal, &mut state) {
                                        state.push_notice(format!("Config editor error: {err:#}"), true);
                                    }
                                    if state.sandbox != prev_sandbox
                                        || state.minimal_context != prev_minimal
                                        || state.config.mcp != prev_mcp
                                    {
                                        spawn_mcp_connect_with_pending(&mut state, &tx);
                                    }
                                    term_events = EventStream::new();
                                    recreated_stream = true;
                                }
                                LoopEffect::PasteClipboardImage => {
                                    spawn_clipboard_image_attach(
                                        &tx,
                                        state.config.effective_image_max_dimension(),
                                    );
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
                                LoopEffect::OpenLink(target) => {
                                    platform::open_link_target(&mut state, target);
                                }
                                LoopEffect::StopBackgroundProcess(bg_id) => {
                                    let bg_mgr = state.sessions.background_processes();
                                    let tx_stop = tx.clone();
                                    let chat_id = state.chat.id.clone();
                                    state.set_info_toast(format!("Stopping background process `{bg_id}`…"));
                                    tokio::spawn(async move {
                                        let msg = match bg_mgr.stop(&bg_id).await {
                                            Ok(summary) => summary,
                                            Err(err) => format!("Couldn't stop `{bg_id}`: {err}"),
                                        };
                                        let _ = tx_stop.send(TuiEvent::Harness {
                                            turn_id: 0,
                                            event: entropy::HarnessEvent::Notice {
                                                chat: chat_id,
                                                text: msg,
                                            },
                                        });
                                    });
                                }
                                LoopEffect::BackgroundForegroundCommand => {
                                    state
                                        .sessions
                                        .background_processes()
                                        .request_background_foreground();
                                    state.set_info_toast(
                                        "Moving foreground command to background…",
                                    );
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
                                MouseEffect::OpenLink(target) => {
                                    platform::open_link_target(&mut state, target);
                                    dirty = true;
                                    urgent_draw = true;
                                }
                                MouseEffect::CopyScreenSelection => {
                                    if let Some(sel) = state.screen_selection {
                                        let mut extracted: Option<String> = None;
                                        let _ = queue!(
                                            terminal.backend_mut(),
                                            BeginSynchronizedUpdate
                                        );
                                        let draw_res =
                                            terminal.draw(|f| ui::draw(f, &state)).map(|completed| {
                                                extracted = ui::extract_screen_selection(
                                                    completed.buffer,
                                                    sel,
                                                );
                                            });
                                        let _ = execute!(
                                            terminal.backend_mut(),
                                            EndSynchronizedUpdate
                                        );
                                        draw_res?;
                                        last_draw_at = Instant::now();
                                        if let Some(text) = extracted {
                                            copy_text_to_clipboard(&mut state, "selection", &text);
                                        }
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
                        Event::FocusLost => {
                            terminal_focused = false;
                        }
                        Event::FocusGained => {
                            terminal_focused = true;
                            attention.mark_seen();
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
                if !state.should_quit {
                    flush_queued_work(&mut state, &tx);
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
                            | TuiEvent::Subagent(
                                entropy::SubagentEvent::LiveText { .. }
                                    | entropy::SubagentEvent::LiveThinking { .. },
                            )
                            | TuiEvent::UpdateProgress(entropy::UpdateProgress::Downloading { .. })
                    )
                };
                let was_minimal = state.minimal_context;
                let mut refresh_git = false;
                let mut reconnect_mcp = false;
                let mut current_ev = Some(ev);
                // Cap per-tick draining so high-volume ToolOutput/Delta bursts never starve
                // user input (Esc / Ctrl+C) or terminal redraws.
                let mut drained = 0usize;
                while let Some(ev) = current_ev.take() {
                    if !is_streaming_chunk(&ev) {
                        urgent_draw = true;
                    }
                    if matches!(
                        &ev,
                        TuiEvent::McpAuthSucceeded { seq } if *seq == state.workspace_seq
                    ) {
                        reconnect_mcp = true;
                    }
                    if matches!(
                        &ev,
                        TuiEvent::ShellFinished { seq, .. } if *seq == state.workspace_seq
                    ) || matches!(
                        &ev,
                        TuiEvent::PatchApplied { workspace_seq, .. }
                            if *workspace_seq == state.workspace_seq
                    ) {
                        refresh_git = true;
                    }
                    if matches!(
                        &ev,
                        TuiEvent::FilesIndexed { seq, .. } if *seq == state.workspace_seq
                    ) {
                        ws_refresh_in_flight = false;
                        if ws_refresh_dirty {
                            ws_refresh_dirty = false;
                            refresh_git = true;
                        }
                    }
                    let outcome = state.apply_event_with_outcome(ev);
                    if outcome.accepted_turn_mutated_files {
                        refresh_git = true;
                    }
                    if drained < 256
                        && let Ok(next) = rx.try_recv()
                    {
                        drained += 1;
                        current_ev = Some(next);
                    }
                }
                if state.minimal_context != was_minimal && !state.config.mcp.is_empty() {
                    spawn_mcp_connect_with_pending(&mut state, &tx);
                }
                if refresh_git {
                    if ws_refresh_in_flight {
                        ws_refresh_dirty = true;
                    } else {
                        ws_refresh_in_flight = true;
                        let ws_seq = state.workspace_seq;
                        spawn_git_probe(&state.workspace_root, ws_seq, &tx);
                        let root = state.workspace_root.clone();
                        let path_rules = state.config.permissions.path_boundary_rules();
                        let tx_idx = tx.clone();
                        tokio::task::spawn_blocking(move || {
                            let indexed = files::index_workspace_files_with_rules(&root, &path_rules);
                            let _ = tx_idx.send(TuiEvent::FilesIndexed {
                                seq: ws_seq,
                                files: indexed,
                            });
                        });
                    }
                }
                flush_queued_work(&mut state, &tx);
                if reconnect_mcp {
                    spawn_mcp_connect_with_pending(&mut state, &tx);
                }
            }
            _ = tokio::time::sleep(pending_frame_wait.unwrap_or(Duration::from_secs(3600))), if pending_frame_wait.is_some() => {
                urgent_draw = true;
            }
            _ = welcome_ticker.tick(), if fast_animating => {
                if state.toast.is_some() && state.active_toast().is_none() {
                    state.toast = None;
                }
                if let Some(crate::state::Overlay::Entropy {
                    anim_tick,
                    remaining,
                    paused: false,
                    ..
                }) = &mut state.overlay
                    && remaining.is_none_or(|r| r > 0)
                {
                    *anim_tick = anim_tick.wrapping_add(1);
                    if let Some(rem) = remaining.as_mut() {
                        *rem -= 1;
                        if *rem == 0 {
                            *anim_tick = 0;
                        }
                    }
                } else if welcome_animating {
                    state.tick = state.tick.wrapping_add(1);
                    if !welcome_looping {
                        state.welcome_anim_remaining =
                            state.welcome_anim_remaining.saturating_sub(1);
                        if state.welcome_anim_remaining == 0 {
                            // Land cleanly on the ordered 3D "E" rest frame.
                            state.tick = 0;
                        }
                    }
                }
                dirty = true;
                urgent_draw = true;
            }
            _ = ticker.tick(), if needs_animation && !fast_animating => {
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
            _ = tokio::time::sleep(idle_warm_wait.unwrap_or(Duration::from_secs(3600))), if idle_warm_wait.is_some() => {
                let can_warm = state.connection.cache_warming == entropy::CacheWarmingMode::Idle
                    && !state.connection.is_external_harness()
                    && state.connection.wire == entropy::WireProtocol::AnthropicMessages
                    && state.connection.is_ready()
                    && !state.busy
                    && !state.connection.connecting
                    && !state.cache_warm_in_flight
                    && !state.chat.messages.is_empty()
                    && !state.spend.is_exhausted()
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
                        external_runner: false,
                        workspace_trusted,
                        goal: state.chat.goal.clone(),
                        pending_mcp: state.mcp_pending.clone(),
                        minimal_context: state.minimal_context,
                        toolset: Some(state.effective_toolset()),
                        chat_id: Some(state.chat.id.clone()),
                        spend: None,
                        plan_mode: state.plan_mode,
                    };
                    if let Ok(mut turn_cfg) = build_turn_config_with_host(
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
                        state.turn_capabilities(),
                        Some(state.sessions.clone()),
                        None,
                        None,
                        false,
                        host,
                    ) {
                        turn_cfg.ask_user = state.effective_toolset().ask_user;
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
                        .with_compaction_config(
                            &state.connection.effective_compaction(&state.config),
                        );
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
    if state.should_quit && !terminated_by_signal {
        osc7577.clear();
    }
    state.sessions.stop_all();
    state.external_harness.shutdown_all().await;
    state
        .sessions
        .background_processes()
        .stop_all_and_wait(Duration::from_secs(2))
        .await;
    Ok(())
}

/// Builds a [`entropy::SecretMasker`] covering provider env vars, config secret env vars,
/// direct config secrets, and an optional active endpoint's API key.
pub(crate) fn build_config_secret_masker(
    config: &EntropyConfig,
    endpoint: Option<&entropy::ModelEndpoint>,
) -> entropy::SecretMasker {
    let extra_env = entropy::collect_config_secret_env_vars(config);
    let direct_owned = entropy::collect_config_direct_secrets(config);
    let endpoint_owned = endpoint
        .map(entropy::collect_endpoint_direct_secrets)
        .unwrap_or_default();
    let mut direct_refs: Vec<(&str, &str)> = direct_owned
        .iter()
        .map(|s| ("CONFIG_SECRET", s.as_str()))
        .collect();
    for s in &endpoint_owned {
        direct_refs.push(("ENDPOINT_SECRET", s.as_str()));
    }
    entropy::SecretMasker::from_provider_env(&extra_env, &direct_refs)
}

/// Builds a [`entropy::SecretMasker`] covering provider env vars, config secret env vars,
/// direct config secrets, and the active endpoint's API key (for one-shot helpers like `/commit`
/// and `/pr`).
pub(crate) fn build_secret_masker(
    config: &EntropyConfig,
    endpoint: &entropy::ModelEndpoint,
) -> entropy::SecretMasker {
    build_config_secret_masker(config, Some(endpoint))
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
fn flush_inline_messages<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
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
            state.tool_visibility,
            &state.tool_durations_ms,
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
fn enter_raw_scrollback_view<W: io::Write>(
    terminal: &mut Terminal<CrosstermBackend<W>>,
    state: &AppState,
) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    let had_kbd = KBD_ENHANCED.swap(false, Ordering::SeqCst);
    if had_kbd {
        let _ = execute!(terminal.backend_mut(), PopKeyboardEnhancementFlags);
    }
    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), DisableFocusChange);
    let _ = execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    );
    let _ = terminal.show_cursor();

    let plain = ui::format_plain_transcript(state);
    let write_res: io::Result<()> = (|| {
        let out = terminal.backend_mut();
        writeln!(
            out,
            "\n--- Entropy Raw Scrollback (native select & copy active) ---"
        )?;
        if plain.trim().is_empty() {
            writeln!(out, "(empty transcript)")?;
        } else {
            write!(out, "{plain}")?;
        }
        let toggle_keys = state.keymap.label("open_raw_scrollback");
        if toggle_keys.is_empty() {
            writeln!(out, "--- Press Enter, Esc, or q to return to Entropy ---")?;
        } else {
            writeln!(
                out,
                "--- Press Enter, Esc, q, or {} to return to Entropy ---",
                toggle_keys.replace(" / ", ", ")
            )?;
        }
        out.flush()
    })();

    if write_res.is_ok() {
        let macos_opt_chars = state.config.macos_option_shortcuts_enabled();
        let _ = enable_raw_mode();
        loop {
            match crossterm::event::read() {
                Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                    let exit = matches!(
                        key.code,
                        KeyCode::Enter | KeyCode::Esc | KeyCode::Char('q')
                    ) || state
                        .keymap
                        .is_bound(key, "open_raw_scrollback", macos_opt_chars)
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
    }

    // Best-effort terminal restoration even if writing to stdout failed so raw mode / alternate
    // screen / mouse capture never leak into the host shell.
    let _ = enable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        EnterAlternateScreen,
        EnableButtonMouseCapture,
        EnableBracketedPaste,
        EnableFocusChange
    );
    if had_kbd
        && execute!(
            terminal.backend_mut(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )
        .is_ok()
    {
        KBD_ENHANCED.store(true, Ordering::SeqCst);
    }
    let _ = terminal.clear();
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
    } else if let Some(q) = state.pending_question.as_mut() {
        if q.editing_custom {
            let clean = crate::ui::format::sanitize_terminal_text(pasted);
            let single = clean.split_whitespace().collect::<Vec<_>>().join(" ");
            if !single.is_empty()
                && let Some(slot) = q.custom_answers.get_mut(q.current_q)
            {
                slot.push_str(&single);
                return true;
            }
        }
        false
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
    } else if state.transcript_copy_mode.is_some() {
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

/// Spawns a non-blocking MCP server connection task and registers a [`entropy::PendingMcpProvider`]
/// on `state.mcp_pending` so any turn submitted immediately awaits MCP discovery without dropping
/// MCP tools on the first turn.
pub(crate) fn spawn_mcp_connect_with_pending(
    state: &mut AppState,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    state.mcp_seq = state.mcp_seq.wrapping_add(1);
    state.mcp_manager = None;
    state.mcp_pending = None;
    state.mcp_statuses.clear();
    if state.minimal_context || !state.effective_toolset().mcp {
        return;
    }
    let allowed_mcp =
        filter_allowed_mcp_servers(&state.config.mcp, state.turn_capabilities(), state.sandbox);
    if allowed_mcp.is_empty() {
        return;
    }
    let mcp_seq = state.mcp_seq;
    let server_names: Vec<String> = allowed_mcp.keys().cloned().collect();
    let all_http = allowed_mcp.values().all(entropy::McpServerConfig::is_http);
    let (mcp_watch_tx, mcp_watch_rx) = tokio::sync::watch::channel(None);
    state.mcp_pending = Some(Arc::new(
        entropy::PendingMcpProvider::new(server_names, mcp_watch_rx).with_all_http(all_http),
    ));
    let root = state.workspace_root.clone();
    let stripped_env = entropy::collect_config_secret_env_vars(&state.config);
    entropy::register_process_stripped_env_vars(&stripped_env);
    let tx = tx.clone();
    tokio::spawn(async move {
        let (mgr, timed_out_statuses) = match tokio::time::timeout(
            Duration::from_secs(20),
            McpManager::connect_all_with_stripped_env(&allowed_mcp, &root, &stripped_env),
        )
        .await
        {
            Ok(m) => (Arc::new(m), None),
            Err(_) => {
                let statuses: Vec<entropy::McpServerStatus> = allowed_mcp
                    .iter()
                    .map(|(name, cfg)| entropy::McpServerStatus {
                        name: name.clone(),
                        command: cfg
                            .url
                            .clone()
                            .unwrap_or_else(|| cfg.command.clone()),
                        connected: false,
                        tools: Vec::new(),
                        resources: 0,
                        prompts: 0,
                        protocol: cfg.protocol.clone(),
                        error: Some("connection timed out after 20s".to_string()),
                    })
                    .collect();
                let empty = std::collections::BTreeMap::new();
                (
                    Arc::new(McpManager::connect_all(&empty, &root).await),
                    Some(statuses),
                )
            }
        };
        let _ = mcp_watch_tx.send(Some(mgr.clone()));
        let _ = tx.send(TuiEvent::McpReady {
            seq: mcp_seq,
            manager: mgr,
            timed_out_statuses,
        });
    });
}


#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_quick_shell(
    workspace_root: &std::path::Path,
    ws_seq: u64,
    sandbox: SandboxMode,
    sandbox_writable_paths: Vec<String>,
    stripped_env: Vec<String>,
    path_rules: entropy::PathBoundaryRules,
    ssh_target: Option<entropy::SshTarget>,
    command: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let root = workspace_root.to_path_buf();
    let tx = tx.clone();
    tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let result = if let Some(target) = ssh_target {
            entropy::SshCommandRunner::new(target)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        } else if sandbox.is_enabled() {
            let extra: Vec<PathBuf> = sandbox_writable_paths
                .iter()
                .filter_map(|raw| entropy::expand_sandbox_path(raw, &root))
                .collect();
            SandboxedShellRunner::new(&root, sandbox)
                .with_extra_writable_paths(extra)
                .with_stripped_env(stripped_env.clone())
                .with_path_rules(path_rules)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        } else {
            LocalShellRunner::new(&root)
                .with_stripped_env(stripped_env.clone())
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
        let (summary, changed_files) = match git::probe_summary_with_files(&root) {
            Some((s, files)) => (Some(s), files),
            None => (None, Vec::new()),
        };
        let _ = tx.send(TuiEvent::GitUpdated {
            seq,
            summary,
            changed_files,
        });
    });
}

pub(crate) fn spawn_model_refresh(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    state.models_seq = state.models_seq.wrapping_add(1);
    let seq = state.models_seq;
    let chat_id = state.chat.id.clone();
    state.thread_models_seq.insert(chat_id.clone(), seq);
    if let Some(ext_spec) = state.connection.external_harness.as_deref().cloned() {
        let ws = state.workspace_root.clone();
        let tx = tx.clone();
        tokio::spawn(async move {
            let probe = crate::harness::probe_external_harness(&ext_spec, Some(&ws)).await;
            if !probe.tools.is_empty() {
                let _ = tx.send(TuiEvent::ExternalToolsLoaded {
                    spec: ext_spec.clone(),
                    tools: probe.tools,
                    notify: false,
                });
            }
            let res = if probe.installed {
                Ok(probe.models)
            } else {
                Err(probe.warning.unwrap_or_else(|| {
                    format!("External harness `{}` is not found on PATH.", ext_spec.command)
                }))
            };
            let _ = tx.send(TuiEvent::ModelsLoaded {
                seq,
                chat_id: Some(chat_id),
                result: res,
            });
        });
        return;
    }
    let base_url = state.connection.base_url.clone();
    if base_url.trim().is_empty() {
        let _ = tx.send(TuiEvent::ModelsLoaded {
            seq,
            chat_id: Some(chat_id),
            result: Err(format!(
                "No endpoint connected. Start a local server and run `/connect`, or press {} (`/provider`).",
                crate::ui::ALT_P_LABEL
            )),
        });
        return;
    }
    let api_key = state.connection.api_key.clone();
    let wire = state.connection.wire;
    let headers = state.connection.request_overrides.headers.clone();
    let tx = tx.clone();
    tokio::spawn(async move {
        let res = models::fetch_models_for_wire_with_headers_and_timeout(
            &base_url,
            &api_key,
            Some(wire),
            &headers,
            Duration::from_secs(5),
        )
        .await
        .map_err(|e| format!("{e:#}"));
        let _ = tx.send(TuiEvent::ModelsLoaded {
            seq,
            chat_id: Some(chat_id),
            result: res,
        });
    });
}

/// Flushes pending `queued_compact` (first) or `queued_prompt` (second) on both the active
/// foreground thread and any idle, connected parked background threads (in deterministic
/// `open_thread_order` order).
pub(crate) fn flush_queued_work(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    input::launch_commit_split(state, tx);
    input::spawn_commit_split_verification(state, tx);
    // 1. Active foreground thread (held while its `/commit split` verification runs).
    if !state.busy
        && state.commit_split_verifying.as_deref() != Some(state.chat.id.as_str())
        && !state.connection.connecting
        && state.pending_approval.is_none()
        && state.pending_question.is_none()
    {
        if let Some(focus) = state.queued_compact.take() {
            if state.connection.is_ready() && !state.connection.missing_required_key() {
                if focus.is_some() {
                    state.push_notice("Running queued `/compact` with custom focus…", false);
                } else {
                    state.push_notice("Running queued `/compact`…", false);
                }
                input::start_compact_task(state, focus, tx);
            } else {
                state.push_notice(
                    "Skipped queued `/compact` — model backend is not ready.",
                    true,
                );
            }
        }
        if !state.busy && state.queued_prompt.is_some() {
            flush_queued_prompt(state, tx);
        }
    }

    // 2. Parked background threads (ordered deterministically by `open_thread_order`, followed by
    //    any stray keys sorted lexicographically).
    let mut bg_ids: Vec<String> = state
        .open_thread_order
        .iter()
        .filter(|id| id.as_str() != state.chat.id.as_str())
        .filter(|id| background_thread_ready_to_flush(state, id))
        .cloned()
        .collect();
    let mut extras: Vec<String> = state
        .background_threads
        .keys()
        .filter(|id| !bg_ids.iter().any(|seen| seen == *id))
        .filter(|id| background_thread_ready_to_flush(state, id))
        .cloned()
        .collect();
    extras.sort();
    bg_ids.extend(extras);

    if bg_ids.is_empty() {
        return;
    }

    let mut started_single: Option<(String, &'static str)> = None;
    let mut started_count = 0usize;
    let mut warn_toast: Option<String> = None;

    for bg_id in bg_ids {
        let title = state
            .background_threads
            .get(&bg_id)
            .map(|bg| crate::state::truncate_inline(&bg.chat.title, 28))
            .unwrap_or_else(|| "thread".into());
        let is_ready = state
            .background_threads
            .get(&bg_id)
            .is_some_and(|bg| bg.connection.is_ready() && !bg.connection.missing_required_key());

        let queued_compact = state
            .background_threads
            .get_mut(&bg_id)
            .and_then(|bg| bg.queued_compact.take());
        if let Some(focus) = queued_compact {
            if is_ready {
                if let Some(bg) = state.background_threads.get_mut(&bg_id) {
                    let msg = if focus.is_some() {
                        "Running queued `/compact` with custom focus…"
                    } else {
                        "Running queued `/compact`…"
                    };
                    bg.push_notice(msg.into(), false);
                }
                if input::start_background_compact_task(state, &bg_id, focus, tx) {
                    started_count += 1;
                    started_single = Some((title.clone(), "queued `/compact`"));
                    continue;
                }
                warn_toast = Some(format!(
                    "Thread \"{title}\" couldn't start queued `/compact` · press {} to view",
                    ui::ALT_T_LABEL
                ));
            } else {
                if let Some(bg) = state.background_threads.get_mut(&bg_id) {
                    bg.push_notice(
                        "Skipped queued `/compact` — model backend is not ready.".into(),
                        true,
                    );
                    bg.unread = true;
                }
                warn_toast = Some(format!(
                    "Thread \"{title}\" skipped queued `/compact` (backend not ready)"
                ));
            }
        }

        let still_idle = state
            .background_threads
            .get(&bg_id)
            .is_some_and(|bg| !bg.busy);
        if !still_idle {
            continue;
        }
        let queued_prompt = state
            .background_threads
            .get_mut(&bg_id)
            .and_then(|bg| bg.queued_prompt.take());
        let Some(queued) = queued_prompt else {
            continue;
        };
        if queued.is_empty() {
            continue;
        }
        if is_ready {
            if submit_background_user_message(state, &bg_id, queued, tx) {
                let updated_title = state
                    .background_threads
                    .get(&bg_id)
                    .map(|bg| crate::state::truncate_inline(&bg.chat.title, 28))
                    .unwrap_or(title);
                started_count += 1;
                started_single = Some((updated_title, "queued prompt"));
            } else {
                warn_toast = Some(format!(
                    "Thread \"{title}\" couldn't start queued prompt · press {} to view",
                    ui::ALT_T_LABEL
                ));
            }
        } else {
            if let Some(bg) = state.background_threads.get_mut(&bg_id) {
                crate::state::restore_queued_prompt_to_bg_draft(bg, queued);
                bg.push_notice(
                    "Backend isn't ready yet — your queued prompt was restored to the composer."
                        .into(),
                    false,
                );
                bg.unread = true;
            }
            warn_toast = Some(format!(
                "Thread \"{title}\" couldn't run queued prompt (backend not ready)"
            ));
        }
    }

    if let Some(warn) = warn_toast {
        state.set_warn_toast(warn);
    } else if started_count > 1 {
        state.set_info_toast(format!(
            "Started queued work on {started_count} background threads · press {} to view",
            ui::ALT_T_LABEL
        ));
    } else if let Some((title, what)) = started_single {
        state.set_info_toast(format!("Thread \"{title}\" started {what}…"));
    }
}

fn background_thread_ready_to_flush(state: &AppState, chat_id: &str) -> bool {
    if state.commit_split_verifying.as_deref() == Some(chat_id) {
        return false;
    }
    state.background_threads.get(chat_id).is_some_and(|bg| {
        !bg.busy
            && !bg.connection.connecting
            && bg.pending_approval.is_none()
            && bg.pending_question.is_none()
            && (bg.queued_compact.is_some() || bg.queued_prompt.is_some())
    })
}

/// Automatically sends a queued startup prompt once background backend discovery finishes,
/// or restores the draft cleanly back into the composer if no model became ready.
fn flush_queued_prompt(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    // While initial/reconnect discovery is still in flight or a turn is active, leave any queued
    // prompt (e.g. from `McpPromptResolved`) waiting cleanly until the connection is ready / idle.
    if state.connection.connecting || state.busy {
        return;
    }
    let Some(queued) = state.queued_prompt.take() else {
        return;
    };
    // A send-now whose follow-ups the engine already consumed has nothing left to send.
    if queued.is_empty() {
        return;
    }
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

fn submit_background_user_message(
    state: &mut AppState,
    chat_id: &str,
    queued: QueuedPrompt,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> bool {
    if let Some(notice) = state.budget_block_notice() {
        if let Some(bg) = state.background_threads.get_mut(chat_id) {
            crate::state::restore_queued_prompt_to_bg_draft(bg, queued);
            bg.push_notice(notice, true);
            bg.unread = true;
        }
        return false;
    }
    let (stopped, steer_rx, follow_up_rx) =
        match state.sessions.begin_turn(chat_id, &state.project_id) {
            Ok(chans) => chans,
            Err(e) => {
                if let Some(bg) = state.background_threads.get_mut(chat_id) {
                    crate::state::restore_queued_prompt_to_bg_draft(bg, queued);
                    bg.push_notice(format!("{e:#}"), true);
                    bg.unread = true;
                }
                return false;
            }
        };

    let (turn_message_index, images) = {
        let Some(bg) = state.background_threads.get_mut(chat_id) else {
            state.sessions.end_turn(chat_id);
            return false;
        };
        let mut images = queued.images;
        if !bg.pending_images.is_empty() {
            images.append(&mut bg.pending_images);
        }
        bg.pending_images = split_image_overflow(&mut images);
        let idx = bg.chat.messages.len();
        crate::state::ensure_title_from_prompt(&mut bg.chat, &queued.text);
        let user_msg = build_user_message(&queued.text, &images, None);
        bg.chat.messages.push(user_msg);
        if let Some(notice) = image_overflow_notice(bg.pending_images.len()) {
            bg.push_notice(notice, false);
        }
        (idx, images)
    };
    let checkpoint = Arc::new(CheckpointRecorder::new(turn_message_index, &queued.text));

    if !launch_background_turn_task(
        state,
        chat_id,
        stopped,
        steer_rx,
        follow_up_rx,
        checkpoint,
        tx,
        true,
    ) {
        if let Some(bg) = state.background_threads.get_mut(chat_id) {
            bg.chat.messages.pop();
            let max_idx = bg.chat.messages.len();
            for notice in &mut bg.notices {
                notice.after_message = notice.after_message.min(max_idx);
            }
            crate::state::restore_queued_prompt_to_bg_draft(
                bg,
                QueuedPrompt {
                    text: queued.text,
                    images,
                },
            );
            bg.unread = true;
        }
        return false;
    }
    true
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

    if let Some(notice) = state.budget_block_notice() {
        // Never drop the blocked prompt: a queued/send-now message may arrive while the user is
        // already typing the next draft, so prepend it like a cancelled queued prompt.
        // (Images already moved into `pending_images` and stay there.)
        if !text.is_empty() {
            state.restore_queued_prompt_to_composer(crate::state::QueuedPrompt {
                text: text.clone(),
                images: Vec::new(),
            });
        }
        state.push_notice(notice, true);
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
            // No cap here: the send path keeps images past the per-message limit in the composer.
            existing.images.extend(images);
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

    let mut images = std::mem::take(&mut state.pending_images);
    state.pending_images = split_image_overflow(&mut images);
    state.ensure_chat_title_from_prompt(&text);
    let user_msg = build_user_message(&text, &images, None);
    state.chat.messages.push(user_msg);

    if !launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx, true) {
        state.chat.messages.pop();
        // Keep the prompt (e.g. to confirm a reprocess warning by pressing Enter again).
        state.restore_queued_prompt_to_composer(QueuedPrompt {
            text,
            images: Vec::new(),
        });
        let max_idx = state.chat.messages.len();
        for notice in &mut state.notices {
            notice.after_message = notice.after_message.min(max_idx);
        }
        state.notices_gen = state.notices_gen.wrapping_add(1);
        images.append(&mut state.pending_images);
        state.pending_images = images;
    } else if let Some(notice) = image_overflow_notice(state.pending_images.len()) {
        state.push_notice(notice, false);
    }
}

/// Splits off the images beyond `MAX_IMAGES_PER_MESSAGE` (e.g. after "send now" merged several
/// image-carrying follow-ups) so they stay as composer attachments instead of being dropped.
fn split_image_overflow(images: &mut Vec<ImageAttachment>) -> Vec<ImageAttachment> {
    if images.len() > entropy::MAX_IMAGES_PER_MESSAGE {
        images.split_off(entropy::MAX_IMAGES_PER_MESSAGE)
    } else {
        Vec::new()
    }
}

fn image_overflow_notice(kept: usize) -> Option<String> {
    (kept > 0).then(|| {
        let noun = if kept == 1 { "image" } else { "images" };
        format!(
            "Only {} images fit in one message — {kept} more {noun} kept as attachments in the composer for your next message.",
            entropy::MAX_IMAGES_PER_MESSAGE
        )
    })
}

pub(crate) fn resume_interrupted_turn(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    if let Some(notice) = state.budget_block_notice() {
        state.push_notice(notice, true);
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
    let checkpoint = Arc::new(CheckpointRecorder::new(turn_message_index, "Resumed turn"));
    let _ = launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx, false);
}

/// Asks for confirmation before a send that would reprocess a non-trivial conversation because
/// the cached prefix changed (model/provider switch, different tools array, or a system prompt
/// rewrite too large for a `<runtime_update>` delta). Returns `false` after warning; sending
/// again with the same would-be prefix confirms and records it so the engine stays quiet.
fn confirm_prefix_reprocess(state: &mut AppState, cfg: &TurnConfig) -> bool {
    let Some(notice) = entropy::reprocess_notice(cfg, &state.chat) else {
        state.pending_reprocess_confirm = None;
        return true;
    };
    if state.pending_reprocess_confirm.take() == Some(notice.fingerprint) {
        state.chat.prefix_fingerprint = Some(notice.fingerprint);
        return true;
    }
    state.pending_reprocess_confirm = Some(notice.fingerprint);
    state.push_notice(
        format!("{} Press Enter again to send.", notice.message()),
        false,
    );
    false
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
    if let Some(ext_spec) = state.connection.external_harness.as_deref().cloned() {
        let ext_spec = crate::harness::spec_with_compaction_threshold(
            ext_spec,
            crate::harness::harness_compaction_threshold(&state.config, &state.connection),
        );
        return launch_external_harness_turn_task(
            state,
            ext_spec,
            stopped,
            steer_rx,
            follow_up_rx,
            checkpoint,
            tx,
            save_before_run,
        );
    }
    let workspace_trusted = state.is_workspace_trusted();
    let (ssh_runner, ssh_fs) = match state.ssh_target.clone() {
        Some(target) => (
            Some(Arc::new(entropy::SshCommandRunner::new(target.clone()))
                as Arc<dyn entropy::CommandRunner>),
            Some(Arc::new(entropy::SshHostFileSystem::new(
                target,
                state.workspace_root.clone(),
            )) as Arc<dyn entropy::HostFileSystem>),
        ),
        None => (None, None),
    };
    let host = TurnHostOverrides {
        host_fs: ssh_fs,
        runner: ssh_runner.clone().or_else(|| {
            state
                .persistent_shell
                .then(|| state.persistent_shell_runner())
        }),
        external_runner: ssh_runner.is_some(),
        workspace_trusted,
        goal: state.chat.goal.clone(),
        pending_mcp: state.mcp_pending.clone(),
        minimal_context: state.minimal_context,
        toolset: Some(state.effective_toolset()),
        chat_id: Some(state.chat.id.clone()),
        spend: Some(state.spend.clone()),
        plan_mode: state.plan_mode,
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
        state.turn_capabilities(),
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
    cfg.ask_user = state.effective_toolset().ask_user;
    cfg.persistent = state.persistent_mode;
    if save_before_run && !confirm_prefix_reprocess(state, &cfg) {
        state.sessions.end_turn(&state.chat.id);
        return false;
    }

    let turn_id = state.allocate_turn_id();
    state.busy = true;
    state.busy_label = None;
    state.turn_started_at = Some(Instant::now());
    state.step_started_at = None;
    state.clear_streaming();
    state.live_tool_outputs.clear();
    state.live_tool_output_gen = state.live_tool_output_gen.wrapping_add(1);
    state.scroll_to_bottom();

    let at_expand_masker = build_config_secret_masker(&state.config, Some(&cfg.endpoint));
    spawn_native_turn_task(
        cfg,
        state.sessions.clone(),
        state.store.clone(),
        state.workspace_root.clone(),
        state.config.git_checkpoints_enabled(),
        state.lsp_manager.clone(),
        at_expand_masker,
        state.chat.clone(),
        state.project_id.clone(),
        turn_id,
        stopped,
        steer_rx,
        follow_up_rx,
        checkpoint,
        tx.clone(),
        save_before_run,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn launch_background_turn_task(
    state: &mut AppState,
    chat_id: &str,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
    save_before_run: bool,
) -> bool {
    let Some((bg_conn, bg_chat, bg_persistent_mode)) = state
        .background_threads
        .get(chat_id)
        .map(|bg| (bg.connection.clone(), bg.chat.clone(), bg.persistent_mode))
    else {
        state.sessions.end_turn(chat_id);
        return false;
    };

    if let Some(ext_spec) = bg_conn.external_harness.as_deref().cloned() {
        let ext_spec = crate::harness::spec_with_compaction_threshold(
            ext_spec,
            crate::harness::harness_compaction_threshold(&state.config, &bg_conn),
        );
        let turn_id = state.next_unique_turn_id();
        if let Some(bg) = state.background_threads.get_mut(chat_id) {
            bg.active_turn_id = turn_id;
            bg.busy = true;
            bg.busy_label = None;
            bg.turn_started_at = Some(Instant::now());
            bg.step_started_at = None;
            bg.streaming_content.clear();
            bg.streaming_reasoning.clear();
            bg.live_tool_outputs.clear();
            if bg.last_error.is_none() {
                bg.unread = false;
            }
        }
        let provider_id = bg_conn.profile.clone().or_else(|| bg_conn.provider.clone());
        let model = (!bg_conn.model.trim().is_empty()).then(|| bg_conn.model.clone());
        // Never leak foreground Minimal-context `ApprovalPolicy::Never` into a parked external
        // harness thread; honour only the user's base approval policy or that chat's `[a]` flag.
        let bg_ext_approvals = if state.sessions.is_auto_allow_session_for_chat(chat_id) {
            ApprovalPolicy::Never
        } else if state.minimal_context {
            state
                .saved_approvals_before_minimal
                .unwrap_or(state.approvals)
        } else {
            state.approvals
        };
        spawn_external_harness_turn_task(
            ext_spec,
            state.sessions.clone(),
            state.external_harness.clone(),
            state.store.clone(),
            state.workspace_root.clone(),
            state.config.git_checkpoints_enabled(),
            state.config.permissions.path_boundary_rules(),
            provider_id,
            model,
            bg_conn.reasoning_effort,
            bg_conn.reasoning_summary,
            bg_ext_approvals,
            state.sandbox,
            state.plan_mode,
            bg_chat,
            state.project_id.clone(),
            turn_id,
            stopped,
            steer_rx,
            follow_up_rx,
            checkpoint,
            tx.clone(),
            save_before_run,
            state.spend.clone(),
        );
        return true;
    }

    let workspace_trusted = state.is_workspace_trusted();
    let (ssh_runner, ssh_fs) = match state.ssh_target.clone() {
        Some(target) => (
            Some(Arc::new(entropy::SshCommandRunner::new(target.clone()))
                as Arc<dyn entropy::CommandRunner>),
            Some(Arc::new(entropy::SshHostFileSystem::new(
                target,
                state.workspace_root.clone(),
            )) as Arc<dyn entropy::HostFileSystem>),
        ),
        None => (None, None),
    };
    let runner = ssh_runner.clone().or_else(|| {
        state
            .persistent_shell
            .then(|| state.persistent_shell_runner_for_chat(chat_id))
    });
    let (bg_toolset, bg_minimal_context, bg_approvals) =
        state.resolved_turn_policy_for_connection(&bg_conn);
    let host = TurnHostOverrides {
        host_fs: ssh_fs,
        runner,
        external_runner: ssh_runner.is_some(),
        workspace_trusted,
        goal: bg_chat.goal.clone(),
        pending_mcp: state.mcp_pending.clone(),
        minimal_context: bg_minimal_context,
        toolset: Some(bg_toolset),
        chat_id: Some(chat_id.to_string()),
        spend: Some(state.spend.clone()),
        plan_mode: state.plan_mode,
    };
    let mut cfg = match build_turn_config_with_host(
        &state.project_name,
        &state.project_id,
        &state.workspace_root,
        state.store.clone(),
        &bg_conn,
        &state.config,
        state.post_edit_check.as_deref(),
        state.mcp_manager.clone(),
        state.lsp_manager.clone(),
        &state.skills,
        bg_approvals,
        state.sandbox,
        state.turn_capabilities(),
        Some(state.sessions.clone()),
        Some(checkpoint.clone()),
        Some(tx.clone()),
        false,
        host,
    ) {
        Ok(cfg) => cfg,
        Err(e) => {
            state.sessions.end_turn(chat_id);
            if let Some(bg) = state.background_threads.get_mut(chat_id) {
                bg.push_notice(format!("Couldn't initialize workspace: {e:#}"), true);
            }
            return false;
        }
    };
    cfg.max_steps = state.max_steps;
    cfg.ask_user = bg_toolset.ask_user && !bg_minimal_context;
    cfg.persistent = bg_persistent_mode;

    let turn_id = state.next_unique_turn_id();
    if let Some(bg) = state.background_threads.get_mut(chat_id) {
        bg.active_turn_id = turn_id;
        bg.busy = true;
        bg.busy_label = None;
        bg.turn_started_at = Some(Instant::now());
        bg.step_started_at = None;
        bg.streaming_content.clear();
        bg.streaming_reasoning.clear();
        bg.live_tool_outputs.clear();
        if bg.last_error.is_none() {
            bg.unread = false;
        }
    }

    let at_expand_masker = build_config_secret_masker(&state.config, Some(&cfg.endpoint));
    spawn_native_turn_task(
        cfg,
        state.sessions.clone(),
        state.store.clone(),
        state.workspace_root.clone(),
        state.config.git_checkpoints_enabled(),
        state.lsp_manager.clone(),
        at_expand_masker,
        bg_chat,
        state.project_id.clone(),
        turn_id,
        stopped,
        steer_rx,
        follow_up_rx,
        checkpoint,
        tx.clone(),
        save_before_run,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn spawn_native_turn_task(
    cfg: TurnConfig,
    sessions: Arc<SessionManager>,
    store: ChatStore,
    workspace_root: PathBuf,
    git_checkpoints_enabled: bool,
    lsp_for_at_expand: Option<Arc<LspManager>>,
    at_expand_masker: entropy::SecretMasker,
    mut chat_clone: Chat,
    project_id: String,
    turn_id: u64,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: mpsc::UnboundedSender<TuiEvent>,
    save_before_run: bool,
) {
    let chat_id = chat_clone.id.clone();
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
                    let path_rules = cfg.workspace.path_rules().clone();
                    let masker = at_expand_masker.clone();
                    tokio::task::spawn_blocking(move || {
                        entropy::expand_special_at_mentions_with_rules_and_masker(
                            &raw_text,
                            &ws_root,
                            lsp_opt.as_deref(),
                            &path_rules,
                            Some(&masker),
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
            // Roll back the unsaved user message so the UI does not leave a ghost prompt in
            // `state.chat.messages` (especially for a brand-new chat not yet on disk).
            chat_clone.messages.pop();
            sessions.end_turn(&chat_id);
            guard.tx = None;
            let _ = tx.send(TuiEvent::TurnFinished {
                project_id,
                chat_id,
                turn_id,
                error: Some(format!("Couldn't save chat: {e:#}")),
                checkpoint: None,
                chat: Some(Box::new(chat_clone)),
            });
            return;
        }
        if git_checkpoints_enabled {
            let ckpt_for_git = Arc::clone(&checkpoint);
            let ws_for_git = workspace_root.clone();
            let _ = tokio::task::spawn_blocking(move || {
                ckpt_for_git.capture_git_baseline_in_workspace(&ws_for_git);
            })
            .await;
        }
        let sink: Arc<dyn EventSink> = Arc::new(
            TuiEventSink::new(tx.clone(), turn_id, workspace_root)
                .with_path_rules(cfg.approval_rules.path_boundary_rules()),
        );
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
        let finished_ckpt = tokio::task::spawn_blocking(move || checkpoint.take_finish())
            .await
            .ok()
            .flatten();
        guard.tx = None;
        let _ = tx.send(TuiEvent::TurnFinished {
            project_id,
            chat_id,
            turn_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: finished_ckpt,
            chat: Some(Box::new(chat_clone)),
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn launch_external_harness_turn_task(
    state: &mut AppState,
    ext_spec: entropy::ExternalHarnessSpec,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
    save_before_run: bool,
) -> bool {
    let turn_id = state.allocate_turn_id();
    state.busy = true;
    state.busy_label = None;
    state.turn_started_at = Some(Instant::now());
    state.step_started_at = None;
    state.clear_streaming();
    state.live_tool_outputs.clear();
    state.live_tool_output_gen = state.live_tool_output_gen.wrapping_add(1);
    state.scroll_to_bottom();

    let provider_id = state
        .connection
        .profile
        .clone()
        .or_else(|| state.connection.provider.clone());
    let model = (!state.connection.model.trim().is_empty()).then(|| state.connection.model.clone());
    spawn_external_harness_turn_task(
        ext_spec,
        state.sessions.clone(),
        state.external_harness.clone(),
        state.store.clone(),
        state.workspace_root.clone(),
        state.config.git_checkpoints_enabled(),
        state.config.permissions.path_boundary_rules(),
        provider_id,
        model,
        state.connection.reasoning_effort,
        state.connection.reasoning_summary,
        state.effective_approvals(),
        state.sandbox,
        state.plan_mode,
        state.chat.clone(),
        state.project_id.clone(),
        turn_id,
        stopped,
        steer_rx,
        follow_up_rx,
        checkpoint,
        tx.clone(),
        save_before_run,
        state.spend.clone(),
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn spawn_external_harness_turn_task(
    ext_spec: entropy::ExternalHarnessSpec,
    sessions: Arc<SessionManager>,
    runtime: Arc<crate::harness::ExternalHarnessRuntime>,
    store: ChatStore,
    workspace_root: PathBuf,
    git_checkpoints_enabled: bool,
    path_rules: entropy::PathBoundaryRules,
    provider_id: Option<String>,
    model: Option<String>,
    reasoning_effort: ReasoningEffort,
    reasoning_summary: entropy::ReasoningSummary,
    approvals: ApprovalPolicy,
    sandbox: SandboxMode,
    plan_mode: bool,
    mut chat_clone: Chat,
    project_id: String,
    turn_id: u64,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: mpsc::UnboundedSender<TuiEvent>,
    save_before_run: bool,
    spend: Arc<entropy::SpendTracker>,
) {
    let chat_id = chat_clone.id.clone();
    tokio::spawn(async move {
        struct ExtTurnGuard {
            sessions: Arc<SessionManager>,
            project_id: String,
            chat_id: String,
            turn_id: u64,
            tx: Option<mpsc::UnboundedSender<TuiEvent>>,
        }
        impl Drop for ExtTurnGuard {
            fn drop(&mut self) {
                if let Some(tx) = self.tx.take() {
                    self.sessions.end_turn(&self.chat_id);
                    let _ = tx.send(TuiEvent::TurnFinished {
                        project_id: self.project_id.clone(),
                        chat_id: self.chat_id.clone(),
                        turn_id: self.turn_id,
                        error: Some("internal error: external harness task panicked".into()),
                        checkpoint: None,
                        chat: None,
                    });
                }
            }
        }
        let mut guard = ExtTurnGuard {
            sessions: sessions.clone(),
            project_id: project_id.clone(),
            chat_id: chat_id.clone(),
            turn_id,
            tx: Some(tx.clone()),
        };

        let prompt_text = chat_clone
            .messages
            .iter()
            .rev()
            .find(|m| m["role"].as_str() == Some("user"))
            .map(crate::harness::extract_prompt_text_from_message)
            .unwrap_or_default();

        if save_before_run
            && let Err(e) = store.save_async(&mut chat_clone).await
        {
            chat_clone.messages.pop();
            sessions.end_turn(&chat_id);
            guard.tx = None;
            let _ = tx.send(TuiEvent::TurnFinished {
                project_id,
                chat_id,
                turn_id,
                error: Some(format!("Couldn't save chat: {e:#}")),
                checkpoint: None,
                chat: Some(Box::new(chat_clone)),
            });
            return;
        }
        if git_checkpoints_enabled {
            let ckpt_for_git = Arc::clone(&checkpoint);
            let ws_for_git = workspace_root.clone();
            let _ = tokio::task::spawn_blocking(move || {
                ckpt_for_git.capture_git_baseline_in_workspace(&ws_for_git);
            })
            .await;
        }

        let budget_model = model
            .clone()
            .unwrap_or_else(|| ext_spec.command.clone());
        let sink: Arc<dyn EventSink> = Arc::new(BudgetRecordingSink {
            inner: Arc::new(
                TuiEventSink::new(tx.clone(), turn_id, workspace_root.clone())
                    .with_path_rules(path_rules),
            ),
            spend,
            model: budget_model,
        });
        let req = crate::harness::ExternalTurnRequest {
            spec: ext_spec,
            provider_id,
            workspace_root,
            prompt: prompt_text,
            model,
            reasoning_effort,
            reasoning_summary,
            approvals,
            sandbox,
            plan_mode,
            store,
        };
        let res = runtime
            .run_turn(
                &sessions,
                sink,
                req,
                &mut chat_clone,
                stopped,
                steer_rx,
                follow_up_rx,
            )
            .await;
        sessions.end_turn(&chat_id);
        let finished_ckpt = tokio::task::spawn_blocking(move || checkpoint.take_finish())
            .await
            .ok()
            .flatten();
        guard.tx = None;
        let _ = tx.send(TuiEvent::TurnFinished {
            project_id,
            chat_id,
            turn_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: finished_ckpt,
            chat: Some(Box::new(chat_clone)),
        });
    });
}

/// Records external CLI harness turn costs (reported via `HarnessEvent::Metrics`) against the
/// shared session spending tracker and surfaces newly crossed `[budget]` thresholds as notices.
pub(crate) struct BudgetRecordingSink {
    pub inner: Arc<dyn EventSink>,
    pub spend: Arc<entropy::SpendTracker>,
    pub model: String,
}

impl EventSink for BudgetRecordingSink {
    fn emit(&self, event: entropy::HarnessEvent) {
        let notices = match &event {
            entropy::HarnessEvent::Metrics { chat, metrics } => {
                self.spend.record_usd(&self.model, false, metrics.estimated_cost_usd);
                Some((chat.clone(), self.spend.take_notices()))
            }
            _ => None,
        };
        self.inner.emit(event);
        if let Some((chat, notices)) = notices {
            for text in notices {
                self.inner.emit(entropy::HarnessEvent::Notice {
                    chat: chat.clone(),
                    text,
                });
            }
        }
    }

    fn wants_deltas(&self) -> bool {
        self.inner.wants_deltas()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SavedProfileSummary {
    pub name: String,
    pub provider: Option<String>,
    pub base_url: Option<String>,
    pub wire: entropy::WireProtocol,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
    pub has_api_key: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn save_profile_cli_to(
    path: &std::path::Path,
    raw_name: &str,
    provider: Option<&str>,
    url: Option<&str>,
    wire: Option<entropy::WireProtocol>,
    api_key: Option<&str>,
    api_key_env: Option<&str>,
    model: Option<&str>,
    context_window: Option<u64>,
    reasoning_effort: Option<ReasoningEffort>,
    stream_idle_timeout_secs: Option<u64>,
    headers: std::collections::BTreeMap<String, String>,
) -> anyhow::Result<SavedProfileSummary> {
    let name = entropy::validate_profile_name(raw_name).map_err(anyhow::Error::msg)?;
    let url_trimmed = url.map(str::trim).filter(|s| !s.is_empty());
    let provider_trimmed = provider.map(str::trim).filter(|s| !s.is_empty());
    if url_trimmed.is_none() && provider_trimmed.is_none() {
        anyhow::bail!(
            "Pass `--url <URL>` (e.g. `http://127.0.0.1:8001/v1`) or `--provider <PRESET>` with `--save-profile {name}`."
        );
    }
    let normalized_url = match url_trimmed {
        Some(u) => Some(entropy::validate_and_normalize_endpoint_url(u).map_err(anyhow::Error::msg)?),
        None => None,
    };
    let preset = match provider_trimmed {
        Some(p) => Some(
            entropy::find_provider_preset(p)
                .ok_or_else(|| anyhow::anyhow!("Unknown built-in provider preset `{p}`"))?,
        ),
        None => None,
    };
    let api_key_env_clean = match api_key_env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(env_name) => {
            if !env_name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || env_name.as_bytes()[0].is_ascii_digit()
            {
                anyhow::bail!("Invalid `--api-key-env` variable name `{env_name}`");
            }
            Some(env_name.to_string())
        }
        None => None,
    };
    let api_key_clean = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mut cfg = if path.exists() {
        EntropyConfig::load_file(path)?
    } else {
        EntropyConfig::default()
    };
    let mut prof = cfg.profiles.get(&name).cloned().unwrap_or_default();
    let prev_provider = prof.provider.clone();
    let prev_base_url = prof.base_url.as_deref().map(entropy::normalize_base_url);
    let prev_had_harness = prof.harness.is_some()
        || prof.command.is_some()
        || !prof.args.is_empty()
        || !prof.env.is_empty();
    let target_specified = preset.is_some() || normalized_url.is_some();
    if target_specified {
        // Saving a native `--url`/`--provider` profile must clear any stale external CLI harness
        // fields so `ProfileConfig::external_harness_spec()` does not shadow the new endpoint.
        prof.harness = None;
        prof.command = None;
        prof.args.clear();
        prof.env.clear();
    }
    if let Some(p) = preset {
        prof.provider = Some(p.id.to_string());
        if normalized_url.is_none() {
            prof.base_url = None;
        }
    } else if normalized_url.is_some() {
        prof.provider = None;
    }
    if let Some(u) = normalized_url.clone() {
        prof.base_url = Some(u);
    }
    let next_base_url = prof.base_url.as_deref().map(entropy::normalize_base_url);
    let effective_target_changed = target_specified
        && (prev_had_harness || prof.provider != prev_provider || next_base_url != prev_base_url);
    if effective_target_changed {
        // Switching an existing profile to a different provider or endpoint URL must not carry
        // stale credentials, custom headers, or model/context settings over to the new host.
        prof.api_key = None;
        prof.api_key_env = None;
        prof.headers.clear();
        prof.extra_body.clear();
        prof.model = None;
        prof.context_window = None;
    }
    if let Some(explicit_wire) = wire {
        prof.wire = entropy::ProfileConfig::wire_override_for_target(
            explicit_wire,
            prof.provider.as_deref(),
            prof.base_url.as_deref(),
        );
    } else if effective_target_changed {
        // Switching to a new provider preset or URL without `--wire` resets any stale wire
        // override from the previous profile so resolution infers cleanly from the new target.
        prof.wire = None;
    }
    if let Some(k) = api_key_clean.clone() {
        prof.api_key = Some(k);
        prof.api_key_env = None;
    } else if let Some(env_name) = api_key_env_clean.clone() {
        prof.api_key_env = Some(env_name);
        prof.api_key = None;
    }
    if let Some(m) = model.map(str::trim).filter(|s| !s.is_empty()) {
        prof.model = Some(m.to_string());
    }
    if let Some(ctx) = context_window {
        prof.context_window = Some(ctx);
    }
    if let Some(re) = reasoning_effort {
        prof.reasoning_effort = Some(re);
    }
    if let Some(timeout) = stream_idle_timeout_secs {
        prof.stream_idle_timeout_secs = Some(timeout);
    }
    for (k, v) in headers {
        prof.headers.insert(k, v);
    }

    let summary = SavedProfileSummary {
        name: name.clone(),
        provider: prof.provider.clone(),
        base_url: prof.base_url.clone(),
        wire: prof.effective_wire(),
        model: prof.model.clone(),
        api_key_env: prof.api_key_env.clone(),
        has_api_key: prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty()),
    };
    cfg.upsert_profile(name, prof);
    cfg.save_file(path)?;
    Ok(summary)
}

pub(crate) fn remove_profile_cli_from(
    path: &std::path::Path,
    raw_name: &str,
) -> anyhow::Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let mut cfg = EntropyConfig::load_file(path)?;
    let removed = cfg.remove_profile(raw_name.trim()).is_some();
    if removed {
        cfg.save_file(path)?;
    }
    Ok(removed)
}

/// Resolves `--tool-preset` or `--tools` from CLI flags while preserving explicit `--web-fetch`
/// and `--web-search` flags (unless explicitly negated via `-web_fetch` / `-web_search` in `--tools`).
pub(crate) fn resolve_cli_toolset(
    cli: &Cli,
    config: &EntropyConfig,
) -> anyhow::Result<Option<entropy::ToolSet>> {
    if let Some(preset) = cli.tool_preset {
        let mut ts = entropy::ToolSet::from_preset(preset.into());
        if cli.web_fetch {
            ts.web_fetch = true;
        }
        if cli.web_search {
            ts.web_search = true;
        }
        return Ok(Some(ts));
    }
    if let Some(ref raw_tools) = cli.tools {
        let base_spec = ConnectionSpec::from_cli_and_config(
            config,
            cli.profile.clone(),
            cli.provider.clone(),
            cli.url.clone(),
            cli.api_key.clone(),
            cli.model.clone(),
            cli.context,
            cli.think.map(Into::into),
        );
        let mut base = config.effective_toolset(
            base_spec.profile.as_deref(),
            base_spec.model.as_deref(),
        );
        if cli.web_fetch {
            base.web_fetch = true;
        }
        if cli.web_search {
            base.web_search = true;
        }
        let mut ts = entropy::ToolSet::parse_cli_spec(raw_tools, base)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let negates = |target: entropy::ToolId| -> bool {
            raw_tools.split(',').map(str::trim).any(|part| {
                part.strip_prefix('-')
                    .and_then(entropy::ToolId::parse)
                    == Some(target)
            })
        };
        if cli.web_fetch && !negates(entropy::ToolId::WebFetch) {
            ts.web_fetch = true;
        }
        if cli.web_search && !negates(entropy::ToolId::WebSearch) {
            ts.web_search = true;
        }
        return Ok(Some(ts));
    }
    Ok(None)
}

/// Resolves the initial workspace directory from CLI `[DIR]`, falling back gracefully to the
/// current working directory (or `$HOME`) when resuming a saved `--session` whose original
/// workspace directory was moved or deleted (e.g. via OSC 7577 terminal resume).
pub(crate) fn resolve_cli_workspace_root(
    cli_dir: Option<&std::path::Path>,
    has_session: bool,
) -> anyhow::Result<(PathBuf, Option<String>)> {
    let fallback_cwd = || -> anyhow::Result<PathBuf> {
        if let Ok(cwd) = std::env::current_dir() {
            let resolved = state::canonicalize_workspace_path(&cwd).unwrap_or(cwd);
            if resolved.is_dir() {
                return Ok(resolved);
            }
        }
        if let Some(home) = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf())
            && home.is_dir()
        {
            return Ok(state::canonicalize_workspace_path(&home).unwrap_or(home));
        }
        anyhow::bail!("couldn't determine current working directory")
    };

    match cli_dir {
        Some(d) => match state::canonicalize_workspace_path(d) {
            Ok(resolved) if resolved.is_dir() => Ok((resolved, None)),
            _ if has_session => {
                let fallback = fallback_cwd()?;
                let notice = format!(
                    "Original workspace `{}` no longer exists — falling back to `{}`.",
                    d.display(),
                    fallback.display()
                );
                Ok((fallback, Some(notice)))
            }
            Ok(not_dir) => anyhow::bail!("workspace path is not a directory: {}", not_dir.display()),
            Err(err) => Err(err).with_context(|| format!("workspace folder not found: {}", d.display())),
        },
        None => Ok((fallback_cwd()?, None)),
    }
}

/// Verifies that `--session <id>` resolves to an existing persisted chat before `--worktree`
/// creates a new git worktree and branch, so invalid `--session` IDs fail fast without leaking
/// orphaned worktrees.
pub(crate) fn validate_session_exists_before_worktree(
    store: &ChatStore,
    raw_workspace_root: &std::path::Path,
    session_id: &str,
) -> anyhow::Result<()> {
    let raw_project_id = project_id_for_path(raw_workspace_root);
    match store.load(&raw_project_id, session_id) {
        Ok(_) => Ok(()),
        Err(load_err) => {
            if let Ok(Some(_)) = store.find_by_id(session_id) {
                Ok(())
            } else {
                Err(load_err)
            }
        }
    }
}

/// Loads `session_id` from `project_id`, or if the workspace was moved/deleted (so `session_id`
/// lives under an earlier project slug), forks the session into `project_id` while leaving the
/// original persisted session untouched.
pub(crate) fn load_or_fork_session_for_workspace(
    store: &ChatStore,
    project_id: &str,
    session_id: &str,
    workspace_root: &std::path::Path,
) -> anyhow::Result<(Chat, Option<String>)> {
    match store.load(project_id, session_id) {
        Ok(chat) => Ok((chat, None)),
        Err(load_err) => {
            if let Ok(Some((source_project, source_chat))) = store.find_by_id(session_id)
                && source_project != project_id
            {
                let forked = store.fork_into_project(&source_chat, project_id)?;
                let notice = format!(
                    "Session `{session_id}` belonged to another/moved workspace — forked into `{}` as `{}` (original preserved).",
                    workspace_root.display(),
                    forked.id
                );
                return Ok((forked, Some(notice)));
            }
            Err(load_err)
        }
    }
}

