//! Entropy TUI — standalone terminal frontend for the `entropy` coding agent harness.

mod connect;
mod highlight;
mod rpc;
mod state;
mod ui;

use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use base64::Engine as _;
use clap::{Parser, ValueEnum};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, CommandRunner, CustomToolRegistry,
    DefaultSubagentHandler, EntropyConfig, EventSink, HarnessEvent, HookRunner, ImageAttachment,
    LocalShellRunner, LspManager, MAX_STEPS, McpManager, PromptConfig, ReasoningEffort,
    SandboxMode, SandboxedShellRunner,
    SessionManager, SubagentHandler, SubagentPersistence, ToolProvider, TurnConfig, Workspace,
    WorkspaceFolder, build_user_message, compact_chat_with_focus, files, git, models,
    project_id_for_path, run_turn, skills,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::{Terminal, TerminalOptions, Viewport};
use tokio::sync::mpsc;

use crate::connect::{Connection, ConnectionSpec, resolve_connection_spec};
use crate::state::{
    AgentDetailView, AppState, CommandAction, Overlay, QueuedPrompt, TuiEvent, TuiEventSink,
    TuiSubagentObserver, WorkspaceCapabilities, filtered_models, filtered_providers,
    filtered_sessions,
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
}

impl From<ThinkArg> for ReasoningEffort {
    fn from(value: ThinkArg) -> Self {
        match value {
            ThinkArg::Auto => ReasoningEffort::Auto,
            ThinkArg::Off => ReasoningEffort::Off,
            ThinkArg::Low => ReasoningEffort::Low,
            ThinkArg::Medium => ReasoningEffort::Medium,
            ThinkArg::High => ReasoningEffort::High,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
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

    /// Reasoning / thinking budget: auto (server default), off, low, medium, or high.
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

    /// Output format for non-interactive `-p` runs: `text` (default) or `jsonl` (structured event stream + summary).
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    output: OutputFormat,

    /// Maximum model turns per prompt before stopping (default 60).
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

    /// Run in inline terminal viewport mode (preserves native terminal scrollback and text selection).
    #[arg(long)]
    inline: bool,

    /// Optional post-edit checker command (e.g. `cargo check --message-format=short`).
    #[arg(long)]
    check: Option<String>,

    /// Custom directory for storing Entropy chat transcripts.
    #[arg(long)]
    chats_dir: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    let workspace_root = match cli.dir {
        Some(d) => std::fs::canonicalize(&d)
            .with_context(|| format!("workspace folder not found: {}", d.display()))?,
        None => std::env::current_dir().context("couldn't determine current working directory")?,
    };
    let project_id = project_id_for_path(&workspace_root);
    let store = match cli.chats_dir {
        Some(dir) => ChatStore::at(dir),
        None => ChatStore::default_store()?,
    };

    let mut config = EntropyConfig::load(Some(&workspace_root));
    if let Some(check_cmd) = cli.check {
        config.post_edit_check = Some(check_cmd);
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
    );
    let approvals: ApprovalPolicy = cli
        .approvals
        .map(Into::into)
        .or_else(|| config.approval_policy())
        .unwrap_or(ApprovalPolicy::Commands);
    let sandbox: SandboxMode = cli
        .sandbox
        .map(Into::into)
        .or_else(|| config.sandbox_mode())
        .unwrap_or(SandboxMode::Off);
    if sandbox.is_enabled() {
        config.sandbox = Some(sandbox.config_value().to_string());
    }

    let mut initial_images = Vec::new();
    for path in &cli.images {
        let resolved = if path.is_absolute() {
            path.clone()
        } else {
            workspace_root.join(path)
        };
        initial_images.push(ImageAttachment::from_path(&resolved)?);
    }

    let capabilities = WorkspaceCapabilities {
        edits: !cli.no_edits && !cli.plan,
        bash: !cli.no_bash && !cli.plan,
        subagents: !cli.no_subagents,
    };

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

    if cli.rpc {
        let connection = resolve_connection_spec(spec).await;
        return rpc::run_rpc_stdio(rpc::RpcConfig {
            workspace_root,
            store,
            connection,
            config,
            approvals,
            sandbox,
            capabilities,
            initial_chat,
            max_steps: cli.max_steps.unwrap_or(MAX_STEPS).max(1),
            include_deltas: true,
        })
        .await;
    }

    if let Some(prompt_text) = cli.prompt {
        let connection = resolve_connection_spec(spec).await;
        return run_headless(
            workspace_root,
            store,
            connection,
            config,
            approvals,
            capabilities,
            initial_chat,
            prompt_text,
            initial_images,
            cli.output,
            cli.max_steps.unwrap_or(MAX_STEPS).max(1),
        )
        .await;
    }

    // Launch TUI immediately with zero network blocking; resolve connection & probes in the background.
    let pending_connection = Connection::pending(&spec);
    run_tui(
        workspace_root,
        store,
        pending_connection,
        spec,
        config,
        approvals,
        capabilities,
        initial_chat,
        initial_images,
        cli.inline,
    )
    .await
}

struct StdoutSink;

impl EventSink for StdoutSink {
    fn emit(&self, event: HarnessEvent) {
        match event {
            HarnessEvent::Message { message, .. } => {
                if message["role"].as_str() == Some("assistant") {
                    if let Some(text) = message["content"].as_str()
                        && !text.trim().is_empty()
                    {
                        println!("{text}");
                    }
                    if let Some(calls) = message["tool_calls"].as_array() {
                        for call in calls {
                            let name = call["function"]["name"].as_str().unwrap_or("tool");
                            eprintln!("[tool] {name}");
                        }
                    }
                }
            }
            HarnessEvent::Notice { text, .. } => {
                eprintln!("[entropy] {text}");
            }
            _ => {}
        }
    }
}

#[derive(Debug, Default)]
struct JsonlStats {
    steps: usize,
    tool_calls: usize,
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
    first_prompt_tokens: Option<u64>,
    peak_prompt_tokens: u64,
    llm_ms: u64,
    tool_ms: u64,
    estimated_cost_usd: Option<f64>,
}

struct JsonlSink {
    stats: std::sync::Mutex<JsonlStats>,
    writer: std::sync::Mutex<Box<dyn Write + Send>>,
}

impl JsonlSink {
    fn stdout() -> Self {
        Self::with_writer(Box::new(io::stdout()))
    }

    fn with_writer(writer: Box<dyn Write + Send>) -> Self {
        Self {
            stats: std::sync::Mutex::new(JsonlStats::default()),
            writer: std::sync::Mutex::new(writer),
        }
    }

    fn write_json_line(&self, value: &serde_json::Value) {
        if let Ok(line) = serde_json::to_string(value)
            && let Ok(mut w) = self.writer.lock()
        {
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    }

    fn emit_summary(
        &self,
        chat_id: &str,
        connection: &connect::Connection,
        elapsed: Duration,
        error: Option<&str>,
    ) {
        let stats = self.stats.lock().unwrap();
        let cache_hit_pct = if stats.prompt_tokens > 0 && stats.cached_tokens > 0 {
            Some(
                ((stats.cached_tokens.min(stats.prompt_tokens) as f64 / stats.prompt_tokens as f64)
                    * 100.0)
                    .round() as u64,
            )
        } else {
            None
        };
        let tokens_per_sec = if stats.completion_tokens > 0 && stats.llm_ms > 0 {
            Some(((stats.completion_tokens as f64) / (stats.llm_ms as f64 / 1_000.0) * 10.0).round() / 10.0)
        } else {
            None
        };
        let summary = serde_json::json!({
            "type": "summary",
            "chat": chat_id,
            "model": connection.model,
            "wire": connection.wire.label(),
            "context_window": connection.context_window,
            "steps": stats.steps,
            "tool_calls": stats.tool_calls,
            "first_prompt_tokens": stats.first_prompt_tokens,
            "peak_prompt_tokens": stats.peak_prompt_tokens,
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "total_tokens": stats.total_tokens,
            "cached_tokens": stats.cached_tokens,
            "cache_write_tokens": stats.cache_write_tokens,
            "cache_hit_pct": cache_hit_pct,
            "elapsed_ms": elapsed.as_millis() as u64,
            "llm_ms": stats.llm_ms,
            "tool_ms": stats.tool_ms,
            "tokens_per_sec": tokens_per_sec,
            "estimated_cost_usd": stats.estimated_cost_usd,
            "ok": error.is_none(),
            "error": error,
        });
        self.write_json_line(&summary);
    }
}

impl EventSink for JsonlSink {
    fn emit(&self, event: HarnessEvent) {
        match &event {
            // Skip high-frequency partial text deltas so JSONL traces stay clean & compact.
            HarnessEvent::Delta { .. } => return,
            HarnessEvent::Message { message, .. } => {
                if message["role"].as_str() == Some("assistant") {
                    let mut stats = self.stats.lock().unwrap();
                    stats.steps += 1;
                    if let Some(calls) = message["tool_calls"].as_array() {
                        stats.tool_calls += calls.len();
                    }
                }
            }
            HarnessEvent::Usage {
                used,
                prompt,
                completion,
                cached,
                cache_write,
                estimated,
                ..
            } if !*estimated => {
                let mut stats = self.stats.lock().unwrap();
                let p = if *prompt > 0 { *prompt } else { *used };
                if stats.first_prompt_tokens.is_none() && p > 0 {
                    stats.first_prompt_tokens = Some(p);
                }
                stats.peak_prompt_tokens = stats.peak_prompt_tokens.max(p);
                stats.prompt_tokens = stats.prompt_tokens.saturating_add(p);
                stats.completion_tokens = stats.completion_tokens.saturating_add(*completion);
                stats.total_tokens = stats.total_tokens.saturating_add(*used);
                stats.cached_tokens = stats.cached_tokens.saturating_add(*cached);
                stats.cache_write_tokens = stats.cache_write_tokens.saturating_add(*cache_write);
            }
            HarnessEvent::Metrics { metrics, .. } => {
                let mut stats = self.stats.lock().unwrap();
                stats.llm_ms = stats.llm_ms.saturating_add(metrics.llm_ms);
                stats.tool_ms = stats.tool_ms.saturating_add(metrics.tool_ms);
                if let Some(cost) = metrics.estimated_cost_usd {
                    stats.estimated_cost_usd = Some(stats.estimated_cost_usd.unwrap_or(0.0) + cost);
                }
            }
            _ => {}
        }
        if let Ok(val) = serde_json::to_value(&event) {
            self.write_json_line(&val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_headless(
    workspace_root: PathBuf,
    store: ChatStore,
    connection: connect::Connection,
    config: EntropyConfig,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    mut chat: Chat,
    prompt_text: String,
    images: Vec<ImageAttachment>,
    output: OutputFormat,
    max_steps: usize,
) -> anyhow::Result<()> {
    let started_at = Instant::now();
    if !connection.is_ready() {
        bail!(
            "{}",
            connection
                .startup_warning
                .unwrap_or_else(|| "No model configured. Pass --url and --model.".into())
        );
    }
    let mcp = if !config.mcp.is_empty() {
        Some(Arc::new(McpManager::connect_all(&config.mcp, &workspace_root).await))
    } else {
        None
    };

    let sessions = Arc::new(SessionManager::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, &chat.project)?;
    chat.messages
        .push(build_user_message(&prompt_text, &images, None));
    store.save(&mut chat)?;

    let project_name = workspace_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace")
        .to_string();
    let project_id = chat.project.clone();
    let lsp_auto = entropy::is_lsp_post_edit_mode(config.post_edit_check.as_deref());
    let lsp = if lsp_auto || !config.lsp.is_empty() {
        let mgr = LspManager::new(&workspace_root, config.lsp.clone(), lsp_auto);
        mgr.is_active().then(|| Arc::new(mgr))
    } else {
        None
    };
    let mut cfg = build_turn_config(
        &project_name,
        &project_id,
        &workspace_root,
        store,
        &connection,
        &config,
        config.post_edit_check.as_deref(),
        mcp,
        lsp,
        approvals,
        config.sandbox_mode().unwrap_or(SandboxMode::Off),
        capabilities,
        Some(sessions.clone()),
        None,
        None,
        true,
    )?;
    cfg.max_steps = max_steps;

    let jsonl_sink = (output == OutputFormat::Jsonl).then(|| Arc::new(JsonlSink::stdout()));
    let sink: Arc<dyn EventSink> = match &jsonl_sink {
        Some(js) => js.clone(),
        None => Arc::new(StdoutSink),
    };

    let res = run_turn(
        &sessions,
        sink,
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await;
    sessions.end_turn(&chat.id);
    if let Some(js) = &jsonl_sink {
        let err_msg = res.as_ref().err().map(|e| format!("{e:#}"));
        js.emit_summary(&chat.id, &connection, started_at.elapsed(), err_msg.as_deref());
    }
    io::stdout().flush().ok();
    res
}

#[allow(clippy::too_many_arguments)]
fn build_turn_config(
    project_name: &str,
    project_id: &str,
    workspace_root: &PathBuf,
    store: ChatStore,
    connection: &connect::Connection,
    config: &EntropyConfig,
    post_edit_check: Option<&str>,
    mcp: Option<Arc<McpManager>>,
    lsp: Option<Arc<LspManager>>,
    approvals: ApprovalPolicy,
    sandbox: SandboxMode,
    capabilities: WorkspaceCapabilities,
    sessions: Option<Arc<SessionManager>>,
    checkpoint: Option<Arc<CheckpointRecorder>>,
    subagent_tx: Option<mpsc::UnboundedSender<TuiEvent>>,
    non_interactive: bool,
) -> anyhow::Result<TurnConfig> {
    let folders = vec![WorkspaceFolder {
        path: workspace_root.clone(),
        writable: capabilities.edits,
    }];
    let (shell_runner, shell_label): (Arc<dyn CommandRunner>, String) = if sandbox.is_enabled() {
        let sb = Arc::new(SandboxedShellRunner::new(workspace_root, sandbox));
        let label = sb.shell_label().to_string();
        (sb as Arc<dyn CommandRunner>, label)
    } else {
        let local = Arc::new(LocalShellRunner::new(workspace_root));
        let label = local.shell_label().to_string();
        (local as Arc<dyn CommandRunner>, label)
    };
    let runner: Option<Arc<dyn CommandRunner>> = capabilities
        .bash
        .then(|| shell_runner.clone());

    let mut prompt_cfg = PromptConfig::local(project_name, workspace_root.clone(), shell_label);
    if sandbox.is_enabled() {
        prompt_cfg.internet = sandbox.allows_network();
        prompt_cfg.environment_note = Some(format!(
            "Environment: commands run in an OS sandbox (writes confined to workspace + temp, credentials blocked; internet {}).",
            if sandbox.allows_network() { "on" } else { "off" }
        ));
    }
    prompt_cfg.commands = capabilities.bash;
    prompt_cfg.edits = capabilities.edits;
    prompt_cfg.subagents = capabilities.subagents;

    let mut workspace = Workspace::new(&folders, runner, capabilities.edits)?;
    if let Some(sess) = &sessions {
        workspace = workspace.with_read_tracker(sess.file_tracker());
    }
    if let Some(ckpt) = checkpoint {
        workspace = workspace.with_checkpoint(ckpt);
    }
    if let Some(cmd) = entropy::resolve_post_edit_check(post_edit_check, workspace_root) {
        let timeout = Duration::from_secs(config.post_edit_check_timeout_secs.unwrap_or(15));
        workspace = workspace.with_post_edit_check(cmd, timeout);
    }
    if let Some(lsp_mgr) = lsp {
        workspace = workspace.with_lsp(lsp_mgr);
    }

    let endpoint = connection.endpoint();
    let subagent_endpoint = config
        .resolve_subagent_endpoint(&endpoint)
        .unwrap_or_else(|| endpoint.clone());
    let subagents: Option<Arc<dyn SubagentHandler>> = capabilities.subagents.then(|| {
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
        }) as Arc<dyn SubagentHandler>
    });

    let hooks = if !config.hooks.is_empty() && capabilities.bash {
        let hr = HookRunner::new(config.hooks.clone(), shell_runner.clone());
        (!hr.is_empty()).then_some(hr)
    } else {
        None
    };

    let mut extra_tools: Vec<Arc<dyn ToolProvider>> = Vec::new();
    if !config.tools.is_empty() && capabilities.bash {
        extra_tools.push(Arc::new(CustomToolRegistry::new(
            config.tools.clone(),
            shell_runner,
        )));
    }
    if let Some(mcp_mgr) = mcp
        && mcp_mgr.tool_count() > 0
    {
        extra_tools.push(mcp_mgr);
    }

    Ok(TurnConfig {
        store,
        endpoint,
        system_prompt: entropy::prompt::build(&prompt_cfg),
        workspace,
        approvals,
        approval_rules: config.permissions.clone(),
        non_interactive,
        subagents,
        extra_tools,
        hooks,
        max_steps: MAX_STEPS,
    })
}

/// Effects returned by key/command handlers that need direct terminal access.
enum LoopEffect {
    None,
    OpenEditor,
    RawScrollback,
    CopyLastResponse,
}

#[allow(clippy::too_many_arguments)]
async fn run_tui(
    workspace_root: PathBuf,
    store: ChatStore,
    connection: connect::Connection,
    initial_spec: ConnectionSpec,
    config: EntropyConfig,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    initial_chat: Chat,
    initial_images: Vec<ImageAttachment>,
    inline_mode: bool,
) -> anyhow::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    let mut terminal = if inline_mode {
        let (_, rows) = crossterm::terminal::size().unwrap_or((100, 28));
        let inline_h = rows.saturating_sub(4).clamp(10, 18);
        execute!(stdout, EnableBracketedPaste)?;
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
    );
    app_state.pending_images = initial_images;
    app_state.inline_mode = inline_mode;

    // Ensure terminal is always restored even on error.
    let result = tui_event_loop(&mut terminal, app_state, initial_spec).await;

    disable_raw_mode()?;
    if inline_mode {
        execute!(terminal.backend_mut(), DisableBracketedPaste)?;
    } else {
        execute!(
            terminal.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        )?;
    }
    terminal.show_cursor()?;
    result
}

async fn tui_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    mut state: AppState,
    initial_spec: ConnectionSpec,
) -> anyhow::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<TuiEvent>();
    let mut term_events = EventStream::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(80));

    // Kick off ALL initialization probes asynchronously in parallel so frame 1 renders in <10ms
    // and the user can immediately type and even queue a prompt before the backend responds.
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            let conn = resolve_connection_spec(initial_spec).await;
            let _ = tx.send(TuiEvent::Connected(conn));
        });
    }
    {
        let root = state.workspace_root.clone();
        let tx = tx.clone();
        tokio::task::spawn_blocking(move || {
            let global_dirs = skills::default_global_dirs();
            let discovered = skills::discover_in(Some(&root), &global_dirs);
            let _ = tx.send(TuiEvent::SkillsLoaded(discovered));
        });
    }
    {
        let root = state.workspace_root.clone();
        let tx = tx.clone();
        tokio::task::spawn_blocking(move || {
            let indexed = files::index_workspace_files(&root);
            let _ = tx.send(TuiEvent::FilesIndexed(indexed));
        });
    }
    spawn_git_probe(&state.workspace_root, &tx);
    if !state.config.mcp.is_empty() {
        let servers = state.config.mcp.clone();
        let root = state.workspace_root.clone();
        let tx = tx.clone();
        tokio::spawn(async move {
            let mgr = Arc::new(McpManager::connect_all(&servers, &root).await);
            let _ = tx.send(TuiEvent::McpReady(mgr));
        });
    }

    while !state.should_quit {
        if state.inline_mode {
            flush_inline_messages(terminal, &mut state)?;
        }
        terminal.draw(|f| ui::draw(f, &state))?;

        tokio::select! {
            _ = ticker.tick() => {
                state.tick = state.tick.wrapping_add(1);
            }
            Some(ev) = rx.recv() => {
                let mut refresh_git = matches!(&ev, TuiEvent::TurnFinished { .. } | TuiEvent::ShellFinished { .. });
                let mut check_queued = matches!(&ev, TuiEvent::Connected(_));
                state.apply_event(ev);
                while let Ok(next) = rx.try_recv() {
                    if matches!(&next, TuiEvent::TurnFinished { .. } | TuiEvent::ShellFinished { .. }) {
                        refresh_git = true;
                    }
                    if matches!(&next, TuiEvent::Connected(_)) {
                        check_queued = true;
                    }
                    state.apply_event(next);
                }
                if refresh_git {
                    spawn_git_probe(&state.workspace_root, &tx);
                }
                if check_queued {
                    flush_queued_prompt(&mut state, &tx);
                }
            }
            maybe_ev = term_events.next() => {
                let Some(Ok(ev)) = maybe_ev else {
                    break;
                };
                match ev {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        match handle_key_event(&mut state, key, &tx) {
                            LoopEffect::None => {}
                            LoopEffect::OpenEditor => {
                                drop(term_events);
                                open_external_editor(terminal, &mut state)?;
                                term_events = EventStream::new();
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
                                }
                            }
                            LoopEffect::CopyLastResponse => {
                                copy_last_response(&mut state);
                            }
                        }
                    }
                    Event::Mouse(mouse) => match mouse.kind {
                        MouseEventKind::ScrollUp => state.scroll_up(3),
                        MouseEventKind::ScrollDown => state.scroll_down(3),
                        _ => {}
                    },
                    Event::Paste(pasted)
                        if state.overlay.is_none() && state.pending_approval.is_none() =>
                    {
                        state.composer.insert_str(&pasted);
                        state.on_composer_edited();
                    }
                    _ => {}
                }
            }
        }
    }

    state.sessions.stop_all();
    Ok(())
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
    let mut call_meta: HashMap<String, (String, String)> = HashMap::new();
    for msg in &state.chat.messages {
        if let Some(calls) = msg["tool_calls"].as_array() {
            for c in calls {
                if let Some(id) = c["id"].as_str() {
                    let name = c["function"]["name"].as_str().unwrap_or("tool").to_string();
                    let args = c["function"]["arguments"].as_str().unwrap_or("").to_string();
                    call_meta.insert(id.to_string(), (name, args));
                }
            }
        }
    }
    let width = terminal.size().map(|s| s.width as usize).unwrap_or(100).max(20);
    for idx in state.emitted_message_count..total {
        let lines = ui::render_message_for_scrollback(
            &state.chat.messages[idx],
            &call_meta,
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
    state.emitted_message_count = total;
    Ok(())
}

/// Leaves alternate screen & disables mouse capture so the user can natively scroll, select,
/// and copy any part of the plain-text transcript, then restores the TUI on keypress.
fn enter_raw_scrollback_view(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &AppState,
) -> anyhow::Result<()> {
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
        "--- Press Enter, Esc, q, or {} to return to Entropy ---",
        ui::ALT_R_LABEL
    )?;
    out.flush()?;

    enable_raw_mode()?;
    loop {
        if let Ok(Event::Key(key)) = crossterm::event::read()
            && key.kind == KeyEventKind::Press
        {
            let exit = matches!(key.code, KeyCode::Enter | KeyCode::Esc | KeyCode::Char('q'))
                || matches!(match_alt_shortcut(key), Some(AltShortcut::RawScrollback))
                || (key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c'));
            if exit {
                break;
            }
        }
    }

    execute!(
        terminal.backend_mut(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    terminal.clear()?;
    Ok(())
}

/// Suspends the TUI to edit the current composer buffer in `$VISUAL` / `$EDITOR` (`Ctrl+G`).
fn open_external_editor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
) -> anyhow::Result<()> {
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

    let tmp_path = std::env::temp_dir().join(format!("entropy-prompt-{}.md", std::process::id()));
    std::fs::write(&tmp_path, &state.composer.text)?;

    disable_raw_mode()?;
    if state.inline_mode {
        execute!(terminal.backend_mut(), DisableBracketedPaste)?;
    } else {
        execute!(
            terminal.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        )?;
    }
    terminal.show_cursor()?;

    let mut parts = editor.split_whitespace();
    let program = parts.next().unwrap_or("vi");
    let mut cmd = std::process::Command::new(program);
    for arg in parts {
        cmd.arg(arg);
    }
    cmd.arg(&tmp_path);
    let status = cmd.status();

    enable_raw_mode()?;
    if state.inline_mode {
        execute!(terminal.backend_mut(), EnableBracketedPaste)?;
    } else {
        execute!(
            terminal.backend_mut(),
            EnterAlternateScreen,
            EnableMouseCapture,
            EnableBracketedPaste
        )?;
    }
    terminal.clear()?;

    match status {
        Ok(st) if st.success() => {
            if let Ok(edited) = std::fs::read_to_string(&tmp_path) {
                let cleaned = edited.trim_end_matches('\n').to_string();
                state.composer.text = cleaned;
                state.composer.cursor = state.composer.text.len();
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

/// Copies the last non-empty assistant response to the clipboard (OSC 52 + OS clipboard tool).
fn copy_last_response(state: &mut AppState) {
    let Some(text) = state.last_assistant_response() else {
        state.push_notice("No assistant response to copy yet.", false);
        return;
    };

    // 1. Emit OSC 52 escape sequence (works natively in Ghostty, Kitty, WezTerm, iTerm2, SSH, tmux).
    let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    let mut out = io::stdout();
    let _ = write!(out, "\x1b]52;c;{b64}\x07");
    let _ = out.flush();

    // 2. Best-effort OS clipboard command so local paste works even in terminals without OSC 52.
    #[cfg(target_os = "macos")]
    {
        if let Ok(mut child) = std::process::Command::new("pbcopy")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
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
                    let _ = stdin.write_all(text.as_bytes());
                }
                if child.wait().is_ok_and(|s| s.success()) {
                    break;
                }
            }
        }
    }

    state.push_notice(
        format!("Copied last response ({} chars) to clipboard.", text.chars().count()),
        false,
    );
}

/// Cross-platform Alt/Option shortcuts, including macOS terminals that send composed Unicode
/// characters (`π`, `µ`, `®`) or Emacs word-jump chords (`Alt+B` / `Alt+F`) instead of raw Alt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AltShortcut {
    Provider,
    Model,
    RawScrollback,
    WordLeft,
    WordRight,
    FollowUpEnter,
}

fn match_alt_shortcut(key: KeyEvent) -> Option<AltShortcut> {
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    if key.modifiers.contains(KeyModifiers::ALT) {
        match key.code {
            KeyCode::Char('p' | 'P') => return Some(AltShortcut::Provider),
            KeyCode::Char('m' | 'M') => return Some(AltShortcut::Model),
            KeyCode::Char('r' | 'R') => return Some(AltShortcut::RawScrollback),
            KeyCode::Left | KeyCode::Char('b' | 'B') => return Some(AltShortcut::WordLeft),
            KeyCode::Right | KeyCode::Char('f' | 'F') => return Some(AltShortcut::WordRight),
            KeyCode::Enter => return Some(AltShortcut::FollowUpEnter),
            _ => {}
        }
    }

    // Default macOS terminals (without "Use Option as Meta") translate Opt+P -> `π`,
    // Opt+M -> `µ`, and Opt+R -> `®` with no ALT modifier flag.
    #[cfg(target_os = "macos")]
    match key.code {
        KeyCode::Char('π' | '∏') => return Some(AltShortcut::Provider),
        KeyCode::Char('µ' | 'μ') => return Some(AltShortcut::Model),
        KeyCode::Char('®') => return Some(AltShortcut::RawScrollback),
        _ => {}
    }

    None
}

fn handle_key_event(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    // Global quit shortcut.
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('q') {
        state.should_quit = true;
        return LoopEffect::None;
    }

    // Ctrl+C: stop running turn if busy; otherwise require double-tap within ~1.5s to quit.
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
        if state.busy {
            state.sessions.stop(&state.chat.id);
            state.push_notice("Stopping current turn…", false);
            return LoopEffect::None;
        }
        if let Some(prev) = state.last_ctrl_c_tick
            && state.tick.saturating_sub(prev) < 20
        {
            state.should_quit = true;
            return LoopEffect::None;
        }
        state.last_ctrl_c_tick = Some(state.tick);
        state.push_notice("Press Ctrl+C again (or Ctrl+Q) to quit.", false);
        return LoopEffect::None;
    }

    // Overlay navigation takes precedence.
    if state.overlay.is_some() {
        handle_overlay_key(state, key, tx);
        return LoopEffect::None;
    }

    // Pending approval prompt takes precedence over typing.
    if state.pending_approval.is_some() {
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                state.answer_approval(true, false);
            }
            KeyCode::Char('p') | KeyCode::Char('P') => {
                state.answer_approval_allow_prefix();
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                state.answer_approval(true, true);
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                state.answer_approval(false, false);
            }
            _ => {}
        }
        return LoopEffect::None;
    }

    // Alt / macOS Option shortcuts when composer is focused.
    if let Some(shortcut) = match_alt_shortcut(key) {
        match shortcut {
            AltShortcut::RawScrollback => return LoopEffect::RawScrollback,
            AltShortcut::Provider => {
                state.open_providers_overlay();
                return LoopEffect::None;
            }
            AltShortcut::Model => {
                let action = state.open_models_overlay();
                return dispatch_action(state, action, tx);
            }
            AltShortcut::WordLeft => {
                state.composer.move_word_left();
                return LoopEffect::None;
            }
            AltShortcut::WordRight => {
                state.composer.move_word_right();
                return LoopEffect::None;
            }
            AltShortcut::FollowUpEnter if state.busy => {
                let input = state.composer.take_and_record();
                state.on_composer_edited();
                if !input.is_empty() {
                    state.queue_follow_up(&input);
                }
                return LoopEffect::None;
            }
            AltShortcut::FollowUpEnter => {
                state.composer.insert_char('\n');
                state.on_composer_edited();
                return LoopEffect::None;
            }
        }
    }

    // Global Ctrl shortcuts when composer is focused.
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('a') => {
                state.open_agents_overlay();
                return LoopEffect::None;
            }
            KeyCode::Char('g') => {
                return LoopEffect::OpenEditor;
            }
            KeyCode::Char('k') => {
                state.composer.kill_to_end();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            KeyCode::Char('o') => {
                return LoopEffect::CopyLastResponse;
            }
            KeyCode::Char('t') => {
                state.show_thinking = !state.show_thinking;
                return LoopEffect::None;
            }
            KeyCode::Char('e') => {
                if state.composer.text.is_empty() {
                    state.expand_tools = !state.expand_tools;
                } else {
                    state.composer.move_end();
                }
                return LoopEffect::None;
            }
            KeyCode::Char('s') => {
                state.open_sessions_overlay();
                return LoopEffect::None;
            }
            KeyCode::Char('u') => {
                state.scroll_up(10);
                return LoopEffect::None;
            }
            KeyCode::Char('d') => {
                state.scroll_down(10);
                return LoopEffect::None;
            }
            KeyCode::Char('p') => {
                if state.move_slash_selection(-1) || state.move_at_selection(-1) {
                    return LoopEffect::None;
                }
            }
            KeyCode::Char('n') => {
                if state.move_slash_selection(1) || state.move_at_selection(1) {
                    return LoopEffect::None;
                }
            }
            KeyCode::Char('w') => {
                state.composer.delete_word_back();
                state.on_composer_edited();
                return LoopEffect::None;
            }
            _ => {}
        }
    }

    let has_slash_suggestions = !state.slash_suggestions().is_empty();
    let has_at_suggestions = !has_slash_suggestions && !state.at_suggestions().is_empty();

    match key.code {
        KeyCode::Esc => {
            if has_slash_suggestions {
                state.slash_dismissed = true;
                state.last_esc_tick = None;
            } else if has_at_suggestions {
                state.at_dismissed = true;
                state.last_esc_tick = None;
            } else if let Some(queued) = state.queued_prompt.take() {
                if state.composer.text.is_empty() {
                    state.composer.text = queued.text;
                    state.composer.cursor = state.composer.text.len();
                    state.on_composer_edited();
                }
                if state.pending_images.is_empty() {
                    state.pending_images = queued.images;
                }
                state.push_notice("Cancelled queued prompt and restored draft to composer.", false);
                state.last_esc_tick = None;
            } else if state.busy {
                state.sessions.stop(&state.chat.id);
                state.push_notice("Stopping current turn…", false);
                state.last_esc_tick = None;
            } else if !state.composer.text.is_empty() {
                state.composer.clear();
                state.on_composer_edited();
                state.last_esc_tick = None;
            } else {
                // `Esc Esc` double-tap opens the rewind/fork overlay.
                if let Some(prev) = state.last_esc_tick
                    && state.tick.saturating_sub(prev) <= 10
                {
                    state.last_esc_tick = None;
                    state.open_rewind_overlay();
                } else {
                    state.last_esc_tick = Some(state.tick);
                }
            }
        }
        KeyCode::Tab if has_slash_suggestions => {
            state.apply_slash_suggestion();
        }
        KeyCode::Tab if has_at_suggestions => {
            state.apply_at_suggestion();
        }
        KeyCode::BackTab if has_slash_suggestions => {
            state.move_slash_selection(-1);
        }
        KeyCode::BackTab if has_at_suggestions => {
            state.move_at_selection(-1);
        }
        KeyCode::BackTab => {
            state.toggle_plan_mode();
        }
        KeyCode::PageUp => state.scroll_up(10),
        KeyCode::PageDown => state.scroll_down(10),
        KeyCode::End if key.modifiers.contains(KeyModifiers::CONTROL) || state.composer.text.is_empty() => {
            state.scroll_to_bottom();
        }
        KeyCode::Enter
            if key.modifiers.contains(KeyModifiers::SHIFT)
                || key.modifiers.contains(KeyModifiers::ALT) =>
        {
            state.composer.insert_char('\n');
            state.on_composer_edited();
        }
        KeyCode::Enter => {
            state.last_esc_tick = None;
            if has_at_suggestions {
                state.apply_at_suggestion();
                return LoopEffect::None;
            }
            if has_slash_suggestions {
                let current_trimmed = state.composer.text.trim().to_string();
                let items = state.slash_suggestions();
                let chosen = items[state.slash_selected.min(items.len() - 1)].clone();
                if chosen.needs_more_input && current_trimmed != chosen.insert.trim() {
                    state.apply_slash_suggestion();
                    return LoopEffect::None;
                }
                if current_trimmed != chosen.insert.trim() {
                    state.composer.text = chosen.insert.trim().to_string();
                    state.composer.cursor = state.composer.text.len();
                }
            }
            let input = state.composer.take_and_record();
            state.on_composer_edited();
            if input.is_empty() && state.pending_images.is_empty() {
                return LoopEffect::None;
            }
            if let Some(shell_cmd) = input.strip_prefix('!')
                && !state.busy
            {
                let cmd = shell_cmd.trim().to_string();
                if cmd.is_empty() {
                    state.push_notice("Usage: `!<command>` runs a local shell command directly.", false);
                } else if !state.capabilities.bash {
                    state.push_notice("Shell execution is disabled (`--no-bash`).", true);
                } else {
                    spawn_quick_shell(&state.workspace_root, state.sandbox, cmd, tx);
                }
                return LoopEffect::None;
            }
            if input.starts_with('/') {
                let action = state.handle_slash_command(&input);
                return dispatch_action(state, action, tx);
            } else {
                submit_user_message(state, input, tx);
            }
        }
        KeyCode::Backspace => {
            state.composer.backspace();
            state.on_composer_edited();
        }
        KeyCode::Delete => {
            state.composer.delete();
            state.on_composer_edited();
        }
        KeyCode::Left => state.composer.move_left(),
        KeyCode::Right => state.composer.move_right(),
        KeyCode::Home => state.composer.move_home(),
        KeyCode::End => state.composer.move_end(),
        KeyCode::Up => {
            if has_slash_suggestions {
                state.move_slash_selection(-1);
            } else if has_at_suggestions {
                state.move_at_selection(-1);
            } else if key.modifiers.contains(KeyModifiers::SHIFT) {
                state.scroll_up(3);
            } else if !state.composer.move_up() {
                state.composer.history_prev();
            }
        }
        KeyCode::Down => {
            if has_slash_suggestions {
                state.move_slash_selection(1);
            } else if has_at_suggestions {
                state.move_at_selection(1);
            } else if key.modifiers.contains(KeyModifiers::SHIFT) {
                state.scroll_down(3);
            } else if !state.composer.move_down() {
                state.composer.history_next();
            }
        }
        KeyCode::F(1) => {
            state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
        }
        KeyCode::Char('?') if state.composer.text.is_empty() => {
            state.last_esc_tick = None;
            state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
        }
        KeyCode::Char(ch) => {
            state.last_esc_tick = None;
            state.composer.insert_char(ch);
            state.on_composer_edited();
        }
        _ => {}
    }
    LoopEffect::None
}

fn handle_overlay_key(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let Some(mut overlay) = state.overlay.take() else {
        return;
    };

    // Handle `Esc` carefully: inside AgentDetailView return to list; inside filterable modals clear filter first.
    if key.code == KeyCode::Esc {
        match &mut overlay {
            Overlay::Agents { selected, detail } if detail.is_some() => {
                if let Some(view) = detail.take() {
                    *selected = view.index.min(state.subagent_order.len().saturating_sub(1));
                }
                state.overlay = Some(overlay);
                return;
            }
            Overlay::Models { filter, selected, .. }
            | Overlay::Sessions { filter, selected, .. }
            | Overlay::Providers { filter, selected, .. }
                if !filter.is_empty() =>
            {
                filter.clear();
                *selected = 0;
                state.overlay = Some(overlay);
                return;
            }
            _ => return,
        }
    }

    match &mut overlay {
        Overlay::Help => match key.code {
            KeyCode::Enter | KeyCode::Char('q') => return,
            KeyCode::Char('?') | KeyCode::F(1) => {
                state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
                return;
            }
            _ => {}
        },
        Overlay::Mcp => {
            if matches!(key.code, KeyCode::Enter | KeyCode::Char('q')) {
                return;
            }
        }
        Overlay::Shortcuts { scroll } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *scroll = scroll.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                *scroll = scroll.saturating_add(1);
            }
            KeyCode::PageUp => {
                *scroll = scroll.saturating_sub(10);
            }
            KeyCode::PageDown => {
                *scroll = scroll.saturating_add(10);
            }
            KeyCode::Enter | KeyCode::Char('q') | KeyCode::Char('?') | KeyCode::F(1) => {
                return;
            }
            _ => {}
        },
        Overlay::Agents { selected, detail } => {
            let total = state.subagent_order.len();
            if let Some(view) = detail.as_mut() {
                let idx = view.index.min(total.saturating_sub(1));
                let step_count = state
                    .subagent_order
                    .get(idx)
                    .and_then(|id| state.active_subagents.get(id))
                    .map_or(0, |s| s.steps.len());

                // `Alt+←` / `Alt+→` (macOS `Opt+←` / `Opt+→`, or `[` / `]`) cycles between sibling sub-agents.
                if matches!(match_alt_shortcut(key), Some(AltShortcut::WordLeft))
                    || key.code == KeyCode::Char('[')
                {
                    if total > 1 {
                        view.index = if idx == 0 { total - 1 } else { idx - 1 };
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else if matches!(match_alt_shortcut(key), Some(AltShortcut::WordRight))
                    || key.code == KeyCode::Char(']')
                {
                    if total > 1 {
                        view.index = (idx + 1) % total;
                        view.scroll = 0;
                        view.focused_step = 0;
                        view.expanded_steps.clear();
                    }
                } else {
                    match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            view.scroll = view.scroll.saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            view.scroll = view.scroll.saturating_add(1);
                        }
                        KeyCode::PageUp => {
                            view.scroll = view.scroll.saturating_sub(12);
                        }
                        KeyCode::PageDown => {
                            view.scroll = view.scroll.saturating_add(12);
                        }
                        KeyCode::Tab | KeyCode::Char('n') => {
                            if step_count > 0 {
                                view.focused_step = (view.focused_step + 1) % step_count;
                            }
                        }
                        KeyCode::BackTab | KeyCode::Char('p') => {
                            if step_count > 0 {
                                view.focused_step = if view.focused_step == 0 {
                                    step_count - 1
                                } else {
                                    view.focused_step - 1
                                };
                            }
                        }
                        KeyCode::Enter | KeyCode::Char('e') | KeyCode::Char(' ') => {
                            if step_count > 0 {
                                let target = view.focused_step.min(step_count - 1);
                                if !view.expanded_steps.remove(&target) {
                                    view.expanded_steps.insert(target);
                                }
                            }
                        }
                        KeyCode::Char('a') => {
                            view.expand_all = !view.expand_all;
                        }
                        KeyCode::Char('x') => {
                            if let Some(sub_id) = state.subagent_order.get(idx).cloned()
                                && state.sessions.cancel_subagent(&sub_id)
                            {
                                state.push_notice("Cancelling selected sub-agent…", false);
                            }
                        }
                        KeyCode::Char('q') => {
                            return;
                        }
                        _ => {}
                    }
                }
            } else {
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if total > 0 {
                            *selected = (*selected + 1).min(total - 1);
                        }
                    }
                    KeyCode::Enter => {
                        if total > 0 {
                            let idx = (*selected).min(total - 1);
                            *detail = Some(AgentDetailView {
                                index: idx,
                                scroll: 0,
                                expanded_steps: HashSet::new(),
                                focused_step: 0,
                                expand_all: false,
                            });
                        }
                    }
                    KeyCode::Char('x') => {
                        if let Some(sub_id) = state.subagent_order.get(*selected).cloned()
                            && state.sessions.cancel_subagent(&sub_id)
                        {
                            state.push_notice("Cancelling selected sub-agent…", false);
                        }
                    }
                    KeyCode::Char('q') => {
                        return;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Diff { lines, scroll, .. } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *scroll = scroll.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                *scroll = scroll.saturating_add(1).min(lines.len());
            }
            KeyCode::PageUp => {
                *scroll = scroll.saturating_sub(15);
            }
            KeyCode::PageDown => {
                *scroll = scroll.saturating_add(15).min(lines.len());
            }
            KeyCode::Char('g') => {
                *scroll = 0;
            }
            KeyCode::Char('G') => {
                *scroll = lines.len();
            }
            KeyCode::Char('q') => {
                return;
            }
            _ => {}
        },
        Overlay::Rewind { turns, selected } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *selected = selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !turns.is_empty() {
                    *selected = (*selected + 1).min(turns.len() - 1);
                }
            }
            KeyCode::Enter => {
                if let Some(turn) = turns.get(*selected).cloned() {
                    state.rewind_to_turn(turn.message_index, false, true);
                }
                return;
            }
            KeyCode::Char('r') => {
                if let Some(turn) = turns.get(*selected).cloned() {
                    state.rewind_to_turn(turn.message_index, true, true);
                    spawn_git_probe(&state.workspace_root, tx);
                }
                return;
            }
            KeyCode::Char('f') => {
                if let Some(turn) = turns.get(*selected).cloned() {
                    state.rewind_to_turn(turn.message_index, false, false);
                }
                return;
            }
            KeyCode::Char('q') => {
                return;
            }
            _ => {}
        },
        Overlay::Sessions { items, filter, selected } => {
            let filtered_len = filtered_sessions(items, filter).len();
            if key.modifiers.contains(KeyModifiers::CONTROL) {
                match key.code {
                    KeyCode::Char('n') => {
                        state.start_new_chat();
                        return;
                    }
                    KeyCode::Char('d') => {
                        let chosen = filtered_sessions(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|c| (*c).clone());
                        if let Some(item) = chosen {
                            let _ = state.store.delete(&state.project_id, &item.id);
                            if item.id == state.chat.id {
                                state.start_new_chat();
                            }
                            *items = state.store.list(&state.project_id);
                            let new_len = filtered_sessions(items, filter).len();
                            if *selected >= new_len {
                                *selected = new_len.saturating_sub(1);
                            }
                        }
                    }
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if filtered_len > 0 {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        filter.pop();
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = filtered_sessions(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|c| c.id.clone());
                        if let Some(id) = chosen {
                            state.switch_to_session(&id);
                        }
                        return;
                    }
                    KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::ALT) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Models { items, filter, selected, loading, error } => {
            if matches!(match_alt_shortcut(key), Some(AltShortcut::Provider)) {
                state.open_providers_overlay();
                return;
            }
            let filtered_len = filtered_models(items, filter).len();
            if key.modifiers.contains(KeyModifiers::CONTROL) {
                match key.code {
                    KeyCode::Char('r') => {
                        *loading = true;
                        *error = None;
                        spawn_model_refresh(state, tx);
                    }
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if filtered_len > 0 {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        filter.pop();
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = filtered_models(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|m| (*m).clone());
                        if let Some(model) = chosen {
                            state.select_model(model);
                        }
                        return;
                    }
                    KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::ALT) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Providers { items, filter, selected } => {
            if matches!(match_alt_shortcut(key), Some(AltShortcut::Model)) {
                let action = state.open_models_overlay();
                let _ = dispatch_action(state, action, tx);
                return;
            }
            let filtered_len = filtered_providers(items, filter).len();
            if key.modifiers.contains(KeyModifiers::CONTROL) {
                match key.code {
                    KeyCode::Char('p') => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Char('n') if filtered_len > 0 => {
                        *selected = (*selected + 1).min(filtered_len - 1);
                    }
                    KeyCode::Char('s') => {
                        let chosen = filtered_providers(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|p| (*p).clone());
                        if let Some(opt) = chosen {
                            let spec = ConnectionSpec::from_connect_target(
                                &state.config,
                                Some(&opt.target),
                                None,
                            );
                            state.connection = Connection::pending(&spec);
                            state.save_project_config();
                            let _ = dispatch_action(state, CommandAction::Connect(spec), tx);
                        }
                        return;
                    }
                    _ => {}
                }
            } else {
                match key.code {
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                    }
                    KeyCode::Down => {
                        if filtered_len > 0 {
                            *selected = (*selected + 1).min(filtered_len - 1);
                        }
                    }
                    KeyCode::Backspace => {
                        filter.pop();
                        *selected = 0;
                    }
                    KeyCode::Enter => {
                        let chosen = filtered_providers(items, filter)
                            .get((*selected).min(filtered_len.saturating_sub(1)))
                            .map(|p| (*p).clone());
                        if let Some(opt) = chosen {
                            let spec = ConnectionSpec::from_connect_target(
                                &state.config,
                                Some(&opt.target),
                                None,
                            );
                            state.connection.connecting = true;
                            state.push_notice(format!("Switching to {}…", opt.label), false);
                            let _ = dispatch_action(state, CommandAction::Connect(spec), tx);
                        }
                        return;
                    }
                    KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::ALT) => {
                        filter.push(ch);
                        *selected = 0;
                    }
                    _ => {}
                }
            }
        }
        Overlay::Skills { items, selected } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *selected = selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !items.is_empty() {
                    *selected = (*selected + 1).min(items.len() - 1);
                }
            }
            KeyCode::Enter => {
                if let Some(skill) = items.get(*selected).cloned() {
                    state.composer.clear();
                    state.composer.insert_str(&format!("/{} ", skill.name));
                }
                return;
            }
            _ => {}
        },
    }

    state.overlay = Some(overlay);
}

fn dispatch_action(
    state: &mut AppState,
    action: CommandAction,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) -> LoopEffect {
    match action {
        CommandAction::None => {}
        CommandAction::Quit => state.should_quit = true,
        CommandAction::CopyLastResponse => return LoopEffect::CopyLastResponse,
        CommandAction::RefreshGit => spawn_git_probe(&state.workspace_root, tx),
        CommandAction::SendPrompt(prompt) => submit_user_message(state, prompt, tx),
        CommandAction::ContinueTurn => resume_interrupted_turn(state, tx),
        CommandAction::RefreshModels => spawn_model_refresh(state, tx),
        CommandAction::Connect(spec) => {
            let tx = tx.clone();
            tokio::spawn(async move {
                let conn = resolve_connection_spec(spec).await;
                let _ = tx.send(TuiEvent::Connected(conn));
            });
        }
        CommandAction::GitDiff { args } => {
            let root = state.workspace_root.clone();
            let title = if args.is_empty() {
                "git diff HEAD".to_string()
            } else {
                format!("git diff {}", args.join(" "))
            };
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = git::working_diff(&root, &args)
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::DiffLoaded { title, result: res });
            });
        }
        CommandAction::GitStatus => {
            let root = state.workspace_root.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let summary = git::status_summary(&root).await;
                let _ = tx.send(TuiEvent::GitUpdated(summary.clone()));
                let Some(st) = summary else {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        message: "This workspace is not a Git repository.".into(),
                        is_error: true,
                    });
                    return;
                };
                let files = git::status_short(&root).await.unwrap_or_default();
                let pr = git::current_pr(&root).await;
                let mut lines = vec![format!("Branch: {}", st.badge())];
                if let Some(pr) = pr {
                    lines.push(format!("PR #{}: {} ({}) — {}", pr.number, pr.title, pr.state, pr.url));
                }
                if files.is_empty() {
                    lines.push("Working tree clean.".into());
                } else {
                    lines.push(format!("Changes ({}):", files.len()));
                    for f in files.iter().take(15) {
                        lines.push(format!("  {f}"));
                    }
                    if files.len() > 15 {
                        lines.push(format!("  … and {} more", files.len() - 15));
                    }
                }
                let _ = tx.send(TuiEvent::GitActionFinished {
                    message: lines.join("\n"),
                    is_error: false,
                });
            });
        }
        CommandAction::GitCommit { message } => {
            let root = state.workspace_root.clone();
            let endpoint = state.connection.is_ready().then(|| state.connection.endpoint());
            let tx = tx.clone();
            tokio::spawn(async move {
                let msg = match message {
                    Some(m) => m,
                    None => {
                        let Some(ep) = endpoint else {
                            let _ = tx.send(TuiEvent::GitActionFinished {
                                message: "No model connected to draft a commit message. Pass one explicitly: `/commit <message>`.".into(),
                                is_error: true,
                            });
                            return;
                        };
                        match git::generate_commit_message(&ep, &root).await {
                            Ok(drafted) => drafted,
                            Err(e) => {
                                let _ = tx.send(TuiEvent::GitActionFinished {
                                    message: format!("{e:#}"),
                                    is_error: true,
                                });
                                return;
                            }
                        }
                    }
                };
                match git::commit(&root, &msg, true).await {
                    Ok(res) => {
                        let _ = tx.send(TuiEvent::GitUpdated(git::status_summary(&root).await));
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!("Committed {}: {}", res.hash, res.summary),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::GitPush => {
            let root = state.workspace_root.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                match git::push(&root).await {
                    Ok(res) => {
                        let _ = tx.send(TuiEvent::GitUpdated(git::status_summary(&root).await));
                        let upstream_note = if res.set_upstream {
                            format!(" (set upstream to {}/{})", res.remote, res.branch)
                        } else {
                            String::new()
                        };
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!("Pushed `{}` to `{}`{upstream_note}.", res.branch, res.remote),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::GitPr { title, draft } => {
            let root = state.workspace_root.clone();
            let endpoint = state.connection.is_ready().then(|| state.connection.endpoint());
            let tx = tx.clone();
            tokio::spawn(async move {
                if let Some(existing) = git::current_pr(&root).await {
                    let _ = tx.send(TuiEvent::GitActionFinished {
                        message: format!(
                            "PR #{} already open ({}): {} — {}",
                            existing.number, existing.state, existing.title, existing.url
                        ),
                        is_error: false,
                    });
                    return;
                }
                let pr_draft = git::generate_pr_draft(endpoint.as_ref(), &root).await;
                let final_title = title.unwrap_or(pr_draft.title);
                match git::create_pr(&root, &final_title, &pr_draft.body, draft).await {
                    Ok(pr) => {
                        let _ = tx.send(TuiEvent::GitUpdated(git::status_summary(&root).await));
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!(
                                "Opened PR #{} ({}): {} — {}",
                                pr.number, pr.state, pr.title, pr.url
                            ),
                            is_error: false,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(TuiEvent::GitActionFinished {
                            message: format!("{e:#}"),
                            is_error: true,
                        });
                    }
                }
            });
        }
        CommandAction::Compact { focus } => {
            let store = state.store.clone();
            let endpoint = state.connection.endpoint();
            let mut chat = state.chat.clone();
            let chat_id = chat.id.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = compact_chat_with_focus(&store, &endpoint, &mut chat, 4, focus.as_deref())
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::CompactFinished {
                    chat_id,
                    result: res,
                });
            });
        }
    }
    LoopEffect::None
}

fn spawn_quick_shell(
    workspace_root: &std::path::Path,
    sandbox: SandboxMode,
    command: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let root = workspace_root.to_path_buf();
    let tx = tx.clone();
    tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let result = if sandbox.is_enabled() {
            SandboxedShellRunner::new(&root, sandbox)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        } else {
            LocalShellRunner::new(&root)
                .run(&command, Duration::from_secs(60), cancel_rx)
                .await
        };
        match result {
            Ok(out) => {
                let is_error = out.exit_summary != "exit code 0";
                let formatted = entropy::clip(&out.format(), 8_000);
                let _ = tx.send(TuiEvent::ShellFinished {
                    command,
                    output: formatted,
                    is_error,
                });
            }
            Err(err) => {
                let _ = tx.send(TuiEvent::ShellFinished {
                    command,
                    output: err,
                    is_error: true,
                });
            }
        }
    });
}

fn spawn_git_probe(workspace_root: &std::path::Path, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let root = workspace_root.to_path_buf();
    let tx = tx.clone();
    tokio::task::spawn_blocking(move || {
        let summary = git::probe_summary(&root);
        let _ = tx.send(TuiEvent::GitUpdated(summary));
    });
}

fn spawn_model_refresh(state: &AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let base_url = state.connection.base_url.clone();
    let api_key = state.connection.api_key.clone();
    let tx = tx.clone();
    tokio::spawn(async move {
        let res = models::fetch_models(&base_url, &api_key)
            .await
            .map_err(|e| format!("{e:#}"));
        let _ = tx.send(TuiEvent::ModelsLoaded(res));
    });
}

/// Automatically sends a queued startup prompt once background backend discovery finishes,
/// or restores the draft cleanly back into the composer if no model became ready.
fn flush_queued_prompt(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
    let Some(queued) = state.queued_prompt.take() else {
        return;
    };
    if state.connection.is_ready() && !state.connection.missing_required_key() {
        if state.pending_images.is_empty() {
            state.pending_images = queued.images;
        }
        submit_user_message(state, queued.text, tx);
    } else {
        if state.composer.text.is_empty() {
            state.composer.text = queued.text;
            state.composer.cursor = state.composer.text.len();
            state.on_composer_edited();
        }
        if state.pending_images.is_empty() {
            state.pending_images = queued.images;
        }
        state.push_notice(
            "Backend isn't ready yet — your queued prompt was restored to the composer.",
            false,
        );
    }
}

fn submit_user_message(
    state: &mut AppState,
    text: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    if state.busy && state.steer_running_turn(&text) {
        return;
    }

    // If the user typed and submitted before background connection finished, queue the prompt
    // unless an explicit endpoint + model + key is already optimistically ready to fire right away!
    if state.connection.connecting
        && (!state.connection.is_ready() || state.connection.missing_required_key())
    {
        let images = std::mem::take(&mut state.pending_images);
        state.queued_prompt = Some(QueuedPrompt { text, images });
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
    if let Err(e) = state.store.save(&mut state.chat) {
        state.sessions.end_turn(&state.chat.id);
        state.pending_images = images;
        state.push_notice(format!("Couldn't save chat: {e:#}"), true);
        return;
    }

    launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx);
}

fn resume_interrupted_turn(state: &mut AppState, tx: &mpsc::UnboundedSender<TuiEvent>) {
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
    launch_turn_task(state, stopped, steer_rx, follow_up_rx, checkpoint, tx);
}

fn launch_turn_task(
    state: &mut AppState,
    stopped: tokio::sync::watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    follow_up_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    checkpoint: Arc<CheckpointRecorder>,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    let cfg = match build_turn_config(
        &state.project_name,
        &state.project_id,
        &state.workspace_root,
        state.store.clone(),
        &state.connection,
        &state.config,
        state.post_edit_check.as_deref(),
        state.mcp_manager.clone(),
        state.lsp_manager.clone(),
        state.approvals,
        state.sandbox,
        state.capabilities,
        Some(state.sessions.clone()),
        Some(checkpoint.clone()),
        Some(tx.clone()),
        false,
    ) {
        Ok(cfg) => cfg,
        Err(e) => {
            state.sessions.end_turn(&state.chat.id);
            state.push_notice(format!("Couldn't initialize workspace: {e:#}"), true);
            return;
        }
    };

    state.busy = true;
    state.turn_started_at = Some(Instant::now());
    state.streaming_content.clear();
    state.streaming_reasoning.clear();
    state.live_tool_outputs.clear();
    state.scroll_to_bottom();

    let sessions = state.sessions.clone();
    let mut chat_clone = state.chat.clone();
    let chat_id = chat_clone.id.clone();
    let tx = tx.clone();

    tokio::spawn(async move {
        let sink: Arc<dyn EventSink> = Arc::new(TuiEventSink { tx: tx.clone() });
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
        let _ = tx.send(TuiEvent::TurnFinished {
            chat_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: checkpoint.finish(),
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct SharedBuf(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn jsonl_sink_filters_deltas_and_emits_real_usage_summary() {
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let sink = JsonlSink::with_writer(Box::new(SharedBuf(buf.clone())));

        // Partial delta is skipped.
        sink.emit(HarnessEvent::Delta {
            chat: "c1".into(),
            content: "part".into(),
            reasoning: String::new(),
        });
        // Estimated pre-flight usage is emitted as an event, but NOT summed into real totals.
        sink.emit(HarnessEvent::Usage {
            chat: "c1".into(),
            used: 900,
            size: 65_536,
            prompt: 900,
            completion: 0,
            cached: 0,
            cache_write: 0,
            estimated: true,
        });
        // Real server usage for step 1 & step 2.
        sink.emit(HarnessEvent::Usage {
            chat: "c1".into(),
            used: 1_100,
            size: 65_536,
            prompt: 1_000,
            completion: 100,
            cached: 0,
            cache_write: 800,
            estimated: false,
        });
        sink.emit(HarnessEvent::Message {
            chat: "c1".into(),
            message: serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
            }),
        });
        sink.emit(HarnessEvent::Usage {
            chat: "c1".into(),
            used: 2_200,
            size: 65_536,
            prompt: 2_000,
            completion: 200,
            cached: 1_800,
            cache_write: 0,
            estimated: false,
        });
        sink.emit(HarnessEvent::Message {
            chat: "c1".into(),
            message: serde_json::json!({"role": "assistant", "content": "Done."}),
        });
        sink.emit(HarnessEvent::Metrics {
            chat: "c1".into(),
            metrics: entropy::TurnMetrics {
                steps: 2,
                tool_calls: 1,
                elapsed_ms: 420,
                llm_ms: 300,
                tool_ms: 120,
                prompt_tokens: 3_000,
                completion_tokens: 300,
                cached_tokens: 1_800,
                cache_write_tokens: 800,
                estimated_cost_usd: Some(0.0055),
            },
        });

        let conn = Connection::pending(&ConnectionSpec {
            model: Some("qwen3-coder".into()),
            context_window: Some(65_536),
            ..Default::default()
        });
        sink.emit_summary("c1", &conn, Duration::from_millis(420), None);

        let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        let lines: Vec<serde_json::Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // 3 usage events + 2 messages + 1 metrics + 1 summary = 7 lines (delta skipped).
        assert_eq!(lines.len(), 7);
        let summary = lines.last().unwrap();
        assert_eq!(summary["type"], "summary");
        assert_eq!(summary["steps"], 2);
        assert_eq!(summary["tool_calls"], 1);
        assert_eq!(summary["llm_ms"], 300);
        assert_eq!(summary["tool_ms"], 120);
        assert!((summary["estimated_cost_usd"].as_f64().unwrap() - 0.0055).abs() < 1e-6);
        assert_eq!(summary["first_prompt_tokens"], 1_000);
        assert_eq!(summary["peak_prompt_tokens"], 2_000);
        assert_eq!(summary["prompt_tokens"], 3_000);
        assert_eq!(summary["completion_tokens"], 300);
        assert_eq!(summary["cached_tokens"], 1_800);
        assert_eq!(summary["cache_write_tokens"], 800);
        assert_eq!(summary["cache_hit_pct"], 60);
        assert_eq!(summary["ok"], true);
    }

    #[test]
    fn alt_shortcuts_handle_alt_chords_and_macos_option_chars() {
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT)),
            Some(AltShortcut::Provider)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::ALT)),
            Some(AltShortcut::Model)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::ALT)),
            Some(AltShortcut::RawScrollback)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::ALT)),
            Some(AltShortcut::WordLeft)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::ALT)),
            Some(AltShortcut::WordRight)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT)),
            Some(AltShortcut::WordLeft)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT)),
            Some(AltShortcut::FollowUpEnter)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL)),
            None
        );

        #[cfg(target_os = "macos")]
        {
            assert_eq!(
                match_alt_shortcut(KeyEvent::new(KeyCode::Char('π'), KeyModifiers::NONE)),
                Some(AltShortcut::Provider)
            );
            assert_eq!(
                match_alt_shortcut(KeyEvent::new(KeyCode::Char('µ'), KeyModifiers::NONE)),
                Some(AltShortcut::Model)
            );
            assert_eq!(
                match_alt_shortcut(KeyEvent::new(KeyCode::Char('®'), KeyModifiers::NONE)),
                Some(AltShortcut::RawScrollback)
            );
        }
    }
}
