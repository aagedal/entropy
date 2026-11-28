//! Entropy TUI — standalone terminal frontend for the `entropy` coding agent harness.

mod connect;
mod highlight;
mod state;
mod ui;

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use clap::{Parser, ValueEnum};
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CommandRunner, CustomToolRegistry, DefaultSubagentHandler,
    EntropyConfig, EventSink, HarnessEvent, ImageAttachment, LocalShellRunner, MAX_STEPS,
    McpManager, PromptConfig, SessionManager, SubagentHandler, ToolProvider, TurnConfig, Workspace,
    WorkspaceFolder, build_user_message, compact_chat, files, git, models, project_id_for_path,
    run_turn,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::connect::resolve_connection;
use crate::state::{
    AppState, CommandAction, Overlay, TuiEvent, TuiEventSink, TuiSubagentObserver,
    WorkspaceCapabilities,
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

    /// OpenAI-compatible API base URL (e.g. http://127.0.0.1:8787/v1 or http://127.0.0.1:8080/v1).
    #[arg(long, env = "ENTROPY_BASE_URL")]
    url: Option<String>,

    /// API key for the model server (optional for local servers).
    #[arg(long, env = "ENTROPY_API_KEY")]
    api_key: Option<String>,

    /// Model ID to use (auto-selected from /v1/models when omitted).
    #[arg(short, long, env = "ENTROPY_MODEL")]
    model: Option<String>,

    /// Context window in tokens (auto-detected when the server reports it, else 65536).
    #[arg(long, env = "ENTROPY_CONTEXT_WINDOW")]
    context: Option<u64>,

    /// Tool approval policy: ask before shell commands, everything, or never.
    #[arg(long, value_enum)]
    approvals: Option<ApprovalArg>,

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

    /// Disable file write/edit tools (read-only mode).
    #[arg(long)]
    no_edits: bool,

    /// Disable shell command execution (`bash` tool).
    #[arg(long)]
    no_bash: bool,

    /// Disable read-only `subagent` delegation tool.
    #[arg(long)]
    no_subagents: bool,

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

    let config = EntropyConfig::load(Some(&workspace_root));

    let url = cli
        .url
        .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
        .or_else(|| config.base_url.clone());
    let api_key = cli
        .api_key
        .or_else(|| std::env::var("OPENAI_API_KEY").ok())
        .or_else(|| config.api_key.clone());
    let model = cli.model.or_else(|| config.model.clone());
    let context = cli.context.or(config.context_window);
    let approvals: ApprovalPolicy = cli
        .approvals
        .map(Into::into)
        .or_else(|| config.approval_policy())
        .unwrap_or(ApprovalPolicy::Commands);

    let connection = resolve_connection(url, api_key, model, context).await;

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
        edits: !cli.no_edits,
        bash: !cli.no_bash,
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

    if let Some(prompt_text) = cli.prompt {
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
        )
        .await;
    }

    run_tui(
        workspace_root,
        store,
        connection,
        config,
        approvals,
        capabilities,
        initial_chat,
        initial_images,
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
) -> anyhow::Result<()> {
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

    let sessions = SessionManager::new();
    let (stopped, steer_rx) = sessions.begin_turn(&chat.id, &chat.project)?;
    chat.messages
        .push(build_user_message(&prompt_text, &images, None));
    store.save(&mut chat)?;

    let project_name = workspace_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace")
        .to_string();
    let cfg = build_turn_config(
        &project_name,
        &workspace_root,
        store,
        &connection,
        &config,
        mcp,
        approvals,
        capabilities,
        None,
    )?;

    let res = run_turn(&sessions, Arc::new(StdoutSink), cfg, &mut chat, stopped, steer_rx).await;
    sessions.end_turn(&chat.id);
    io::stdout().flush().ok();
    res
}

#[allow(clippy::too_many_arguments)]
fn build_turn_config(
    project_name: &str,
    workspace_root: &PathBuf,
    store: ChatStore,
    connection: &connect::Connection,
    config: &EntropyConfig,
    mcp: Option<Arc<McpManager>>,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    subagent_tx: Option<mpsc::UnboundedSender<TuiEvent>>,
) -> anyhow::Result<TurnConfig> {
    let folders = vec![WorkspaceFolder {
        path: workspace_root.clone(),
        writable: capabilities.edits,
    }];
    let local_runner = Arc::new(LocalShellRunner::new(workspace_root));
    let shell_label = local_runner.shell_label().to_string();
    let runner: Option<Arc<dyn CommandRunner>> = capabilities
        .bash
        .then(|| local_runner.clone() as Arc<dyn CommandRunner>);

    let mut prompt_cfg = PromptConfig::local(project_name, workspace_root.clone(), shell_label);
    prompt_cfg.commands = capabilities.bash;
    prompt_cfg.edits = capabilities.edits;
    prompt_cfg.subagents = capabilities.subagents;

    let workspace = Workspace::new(&folders, runner, capabilities.edits)?;
    let endpoint = connection.endpoint();
    let subagents: Option<Arc<dyn SubagentHandler>> = capabilities.subagents.then(|| {
        Arc::new(DefaultSubagentHandler {
            project_name: project_name.to_string(),
            folders,
            endpoint: endpoint.clone(),
            observer: subagent_tx.map(|tx| {
                Arc::new(TuiSubagentObserver { tx }) as Arc<dyn entropy::SubagentObserver>
            }),
        }) as Arc<dyn SubagentHandler>
    });

    let mut extra_tools: Vec<Arc<dyn ToolProvider>> = Vec::new();
    if !config.tools.is_empty() && capabilities.bash {
        extra_tools.push(Arc::new(CustomToolRegistry::new(
            config.tools.clone(),
            local_runner,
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
        subagents,
        extra_tools,
        max_steps: MAX_STEPS,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_tui(
    workspace_root: PathBuf,
    store: ChatStore,
    connection: connect::Connection,
    config: EntropyConfig,
    approvals: ApprovalPolicy,
    capabilities: WorkspaceCapabilities,
    initial_chat: Chat,
    initial_images: Vec<ImageAttachment>,
) -> anyhow::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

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

    // Ensure terminal is always restored even on error.
    let result = tui_event_loop(&mut terminal, app_state).await;

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )?;
    terminal.show_cursor()?;
    result
}

async fn tui_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    mut state: AppState,
) -> anyhow::Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<TuiEvent>();
    let mut term_events = EventStream::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(80));

    // Kick off non-blocking startup probes for `@file` indexing, Git status, and configured MCP servers.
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
        terminal.draw(|f| ui::draw(f, &state))?;

        tokio::select! {
            _ = ticker.tick() => {
                state.tick = state.tick.wrapping_add(1);
            }
            Some(ev) = rx.recv() => {
                let mut refresh_git = matches!(&ev, TuiEvent::TurnFinished { .. });
                state.apply_event(ev);
                while let Ok(next) = rx.try_recv() {
                    if matches!(&next, TuiEvent::TurnFinished { .. }) {
                        refresh_git = true;
                    }
                    state.apply_event(next);
                }
                if refresh_git {
                    spawn_git_probe(&state.workspace_root, &tx);
                }
            }
            maybe_ev = term_events.next() => {
                let Some(Ok(ev)) = maybe_ev else {
                    break;
                };
                match ev {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        handle_key_event(&mut state, key, &tx);
                    }
                    Event::Mouse(mouse) => match mouse.kind {
                        MouseEventKind::ScrollUp => state.scroll_up(3),
                        MouseEventKind::ScrollDown => state.scroll_down(3),
                        _ => {}
                    },
                    Event::Paste(pasted) => {
                        if state.overlay.is_none() && state.pending_approval.is_none() {
                            state.composer.insert_str(&pasted);
                            state.on_composer_edited();
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    state.sessions.stop_all();
    Ok(())
}

fn handle_key_event(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    // Global quit shortcut.
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('q') {
        state.should_quit = true;
        return;
    }

    // Ctrl+C: stop running turn if busy; otherwise require double-tap within ~1.5s to quit.
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
        if state.busy {
            state.sessions.stop(&state.chat.id);
            state.push_notice("Stopping current turn…", false);
            return;
        }
        if let Some(prev) = state.last_ctrl_c_tick
            && state.tick.saturating_sub(prev) < 20
        {
            state.should_quit = true;
            return;
        }
        state.last_ctrl_c_tick = Some(state.tick);
        state.push_notice("Press Ctrl+C again (or Ctrl+Q) to quit.", false);
        return;
    }

    // Overlay navigation takes precedence.
    if state.overlay.is_some() {
        handle_overlay_key(state, key, tx);
        return;
    }

    // Pending approval prompt takes precedence over typing.
    if state.pending_approval.is_some() {
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                state.answer_approval(true, false);
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                state.answer_approval(true, true);
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                state.answer_approval(false, false);
            }
            _ => {}
        }
        return;
    }

    // Global shortcuts when composer is focused.
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('t') => {
                state.show_thinking = !state.show_thinking;
                return;
            }
            KeyCode::Char('e') => {
                if state.composer.text.is_empty() {
                    state.expand_tools = !state.expand_tools;
                } else {
                    state.composer.move_end();
                }
                return;
            }
            KeyCode::Char('s') => {
                state.open_sessions_overlay();
                return;
            }
            KeyCode::Char('o') => {
                let action = state.open_models_overlay();
                dispatch_action(state, action, tx);
                return;
            }
            KeyCode::Char('u') => {
                state.scroll_up(10);
                return;
            }
            KeyCode::Char('d') => {
                state.scroll_down(10);
                return;
            }
            KeyCode::Char('p') => {
                if state.move_slash_selection(-1) || state.move_at_selection(-1) {
                    return;
                }
            }
            KeyCode::Char('n') => {
                if state.move_slash_selection(1) || state.move_at_selection(1) {
                    return;
                }
            }
            KeyCode::Char('w') => {
                state.composer.delete_word_back();
                state.on_composer_edited();
                return;
            }
            KeyCode::Char('a') => {
                state.composer.move_home();
                return;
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
            } else if has_at_suggestions {
                state.at_dismissed = true;
            } else if state.busy {
                state.sessions.stop(&state.chat.id);
                state.push_notice("Stopping current turn…", false);
            } else if !state.composer.text.is_empty() {
                state.composer.clear();
                state.on_composer_edited();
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
            if has_at_suggestions {
                state.apply_at_suggestion();
                return;
            }
            if has_slash_suggestions {
                let current_trimmed = state.composer.text.trim().to_string();
                let items = state.slash_suggestions();
                let chosen = items[state.slash_selected.min(items.len() - 1)].clone();
                if chosen.needs_more_input && current_trimmed != chosen.insert.trim() {
                    state.apply_slash_suggestion();
                    return;
                }
                if current_trimmed != chosen.insert.trim() {
                    state.composer.text = chosen.insert.trim().to_string();
                    state.composer.cursor = state.composer.text.len();
                }
            }
            let input = state.composer.take_and_record();
            state.on_composer_edited();
            if input.is_empty() && state.pending_images.is_empty() {
                return;
            }
            if input.starts_with('/') {
                let action = state.handle_slash_command(&input);
                dispatch_action(state, action, tx);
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
            } else if !state.composer.is_multiline() {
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
            } else if !state.composer.is_multiline() {
                state.composer.history_next();
            }
        }
        KeyCode::Char(ch) => {
            state.composer.insert_char(ch);
            state.on_composer_edited();
        }
        _ => {}
    }
}

fn handle_overlay_key(
    state: &mut AppState,
    key: KeyEvent,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    match key.code {
        KeyCode::Esc => {
            state.overlay = None;
            return;
        }
        _ => {}
    }

    let Some(mut overlay) = state.overlay.take() else {
        return;
    };

    match &mut overlay {
        Overlay::Help | Overlay::Mcp => {
            if matches!(key.code, KeyCode::Enter | KeyCode::Char('q')) {
                return;
            }
        }
        Overlay::Sessions { items, selected } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *selected = selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !items.is_empty() {
                    *selected = (*selected + 1).min(items.len() - 1);
                }
            }
            KeyCode::Char('n') => {
                state.start_new_chat();
                return;
            }
            KeyCode::Char('d') => {
                if let Some(item) = items.get(*selected).cloned() {
                    let _ = state.store.delete(&state.project_id, &item.id);
                    if item.id == state.chat.id {
                        state.start_new_chat();
                    }
                    *items = state.store.list(&state.project_id);
                    if *selected >= items.len() {
                        *selected = items.len().saturating_sub(1);
                    }
                }
            }
            KeyCode::Enter => {
                if let Some(item) = items.get(*selected).cloned() {
                    state.switch_to_session(&item.id);
                }
                return;
            }
            _ => {}
        },
        Overlay::Models { items, selected, loading, error } => match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                *selected = selected.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !items.is_empty() {
                    *selected = (*selected + 1).min(items.len() - 1);
                }
            }
            KeyCode::Char('r') => {
                *loading = true;
                *error = None;
                spawn_model_refresh(state, tx);
            }
            KeyCode::Enter => {
                if let Some(model) = items.get(*selected).cloned() {
                    state.select_model(model);
                }
                return;
            }
            _ => {}
        },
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
) {
    match action {
        CommandAction::None => {}
        CommandAction::Quit => state.should_quit = true,
        CommandAction::SendPrompt(prompt) => submit_user_message(state, prompt, tx),
        CommandAction::RefreshModels => spawn_model_refresh(state, tx),
        CommandAction::Connect { url, api_key } => {
            let tx = tx.clone();
            tokio::spawn(async move {
                let conn = resolve_connection(url, api_key, None, None).await;
                let _ = tx.send(TuiEvent::Connected(conn));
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
        CommandAction::Compact => {
            let store = state.store.clone();
            let endpoint = state.connection.endpoint();
            let mut chat = state.chat.clone();
            let chat_id = chat.id.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let res = compact_chat(&store, &endpoint, &mut chat, 4)
                    .await
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(TuiEvent::CompactFinished {
                    chat_id,
                    result: res,
                });
            });
        }
    }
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

fn submit_user_message(
    state: &mut AppState,
    text: String,
    tx: &mpsc::UnboundedSender<TuiEvent>,
) {
    if state.busy {
        if state.steer_running_turn(&text) {
            return;
        }
    }

    if !state.connection.is_ready() {
        state.push_notice(
            "No model selected yet. Run `/model` (or Ctrl+O) to pick a model from your server.",
            true,
        );
        return;
    }

    let (stopped, steer_rx) = match state.sessions.begin_turn(&state.chat.id, &state.project_id) {
        Ok(pair) => pair,
        Err(e) => {
            state.push_notice(format!("{e:#}"), true);
            return;
        }
    };

    let images = std::mem::take(&mut state.pending_images);
    let user_msg = build_user_message(&text, &images, None);
    state.chat.messages.push(user_msg);
    if let Err(e) = state.store.save(&mut state.chat) {
        state.sessions.end_turn(&state.chat.id);
        state.pending_images = images;
        state.push_notice(format!("Couldn't save chat: {e:#}"), true);
        return;
    }

    let cfg = match build_turn_config(
        &state.project_name,
        &state.workspace_root,
        state.store.clone(),
        &state.connection,
        &state.config,
        state.mcp_manager.clone(),
        state.approvals,
        state.capabilities,
        Some(tx.clone()),
    ) {
        Ok(cfg) => cfg,
        Err(e) => {
            state.sessions.end_turn(&state.chat.id);
            state.push_notice(format!("Couldn't initialize workspace: {e:#}"), true);
            return;
        }
    };

    state.busy = true;
    state.streaming_content.clear();
    state.streaming_reasoning.clear();
    state.live_tool_outputs.clear();
    state.active_subagents.clear();
    state.subagent_order.clear();
    state.scroll_to_bottom();

    let sessions = state.sessions.clone();
    let mut chat_clone = state.chat.clone();
    let chat_id = chat_clone.id.clone();
    let tx = tx.clone();

    tokio::spawn(async move {
        let sink: Arc<dyn EventSink> = Arc::new(TuiEventSink { tx: tx.clone() });
        let res = run_turn(&sessions, sink, cfg, &mut chat_clone, stopped, steer_rx).await;
        sessions.end_turn(&chat_id);
        let _ = tx.send(TuiEvent::TurnFinished {
            chat_id,
            error: res.err().map(|e| format!("{e:#}")),
        });
    });
}
