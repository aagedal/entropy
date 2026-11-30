//! Bidirectional JSON-lines RPC mode (`entropy --rpc`) backed by [`entropy::EventLog`].
//!
//! Protocol (line-delimited JSON on stdin → line-delimited JSON on stdout):
//! - Startup emits a `{"type":"ready","protocol":1,...}` handshake.
//! - Live turn events are emitted as flat [`entropy::SequencedEvent`] objects (`seq`, `timestamp_ms`, `type`, ...).
//! - Every incoming command accepts an optional `"id"` echoed back on its `{"type":"response",...}` line.
//! - Supports mid-turn `steer` / `follow_up` (plus `when_busy` on `prompt`), interactive `approve`,
//!   cursor-based `replay`, crash-resume `continue`, `state`, `sessions`, `switch`, `new`, `undo`,
//!   `compact`, `stop`, and `quit`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, DEFAULT_EVENT_LOG_CAPACITY, EntropyConfig,
    EventLog, EventSink, HarnessEvent, ImageAttachment, LspManager, MAX_STEPS, McpManager,
    SandboxMode, SessionManager, TurnCheckpoint, TurnMetrics, build_user_message,
    compact_chat_with_focus, project_id_for_path, run_turn,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;

use crate::connect::Connection;
use crate::state::WorkspaceCapabilities;

const RPC_PROTOCOL_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WhenBusy {
    #[default]
    Reject,
    Steer,
    FollowUp,
}

#[derive(Debug, Deserialize)]
struct RpcEnvelope {
    #[serde(default)]
    id: Option<Value>,
    #[serde(flatten)]
    command: RpcCommand,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum RpcCommand {
    Prompt {
        text: String,
        #[serde(default)]
        images: Vec<String>,
        #[serde(default)]
        when_busy: WhenBusy,
    },
    Steer {
        text: String,
        #[serde(default)]
        images: Vec<String>,
    },
    FollowUp {
        text: String,
        #[serde(default)]
        images: Vec<String>,
    },
    Continue,
    Approve {
        call: String,
        allow: bool,
        #[serde(default)]
        allow_prefix: Option<String>,
        #[serde(default)]
        allow_tool: Option<String>,
        #[serde(default)]
        auto_allow_session: bool,
    },
    Stop {
        #[serde(default)]
        subagent: Option<String>,
    },
    Replay {
        #[serde(default)]
        after_seq: u64,
    },
    State,
    Sessions,
    Switch {
        session: String,
    },
    New,
    Undo,
    Compact {
        #[serde(default)]
        focus: Option<String>,
    },
    Config {
        #[serde(default)]
        include_deltas: Option<bool>,
    },
    Quit,
}

enum InternalEvent {
    TurnFinished {
        chat_id: String,
        error: Option<String>,
        checkpoint: Option<TurnCheckpoint>,
    },
}

/// Configuration for running an RPC session.
pub struct RpcConfig {
    pub workspace_root: PathBuf,
    pub store: ChatStore,
    pub connection: Connection,
    pub config: EntropyConfig,
    pub approvals: ApprovalPolicy,
    pub sandbox: SandboxMode,
    pub capabilities: WorkspaceCapabilities,
    pub initial_chat: Chat,
    pub max_steps: usize,
    pub include_deltas: bool,
}

/// Runs bidirectional JSONL RPC over process stdin/stdout.
pub async fn run_rpc_stdio(cfg: RpcConfig) -> anyhow::Result<()> {
    let reader = BufReader::new(tokio::io::stdin());
    let writer: Box<dyn Write + Send> = Box::new(std::io::stdout());
    run_rpc_io(cfg, reader, writer).await
}

/// Runs bidirectional JSONL RPC over arbitrary async reader + writer (used by both CLI and tests).
pub async fn run_rpc_io<R>(
    cfg: RpcConfig,
    reader: R,
    writer: Box<dyn Write + Send>,
) -> anyhow::Result<()>
where
    R: AsyncBufRead + Unpin,
{
    let project_name = cfg
        .workspace_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string();
    let project_id = project_id_for_path(&cfg.workspace_root);
    let post_edit_check = cfg.config.post_edit_check.clone();

    let mcp_manager = if !cfg.config.mcp.is_empty() {
        Some(Arc::new(
            McpManager::connect_all(&cfg.config.mcp, &cfg.workspace_root).await,
        ))
    } else {
        None
    };
    let lsp_auto = entropy::is_lsp_post_edit_mode(post_edit_check.as_deref());
    let lsp_manager = if lsp_auto || !cfg.config.lsp.is_empty() {
        let mgr = LspManager::new(&cfg.workspace_root, cfg.config.lsp.clone(), lsp_auto);
        mgr.is_active().then(|| Arc::new(mgr))
    } else {
        None
    };

    let sessions = Arc::new(SessionManager::new());
    let event_log = Arc::new(EventLog::new(DEFAULT_EVENT_LOG_CAPACITY));
    let writer = Arc::new(Mutex::new(writer));
    let include_deltas = Arc::new(AtomicBool::new(cfg.include_deltas));

    let mut chat = cfg.initial_chat.clone();
    let _ = cfg.store.reconcile_orphaned_subagents(&project_id, &chat.id);
    let mut checkpoints = cfg.store.load_checkpoints(&project_id, &chat.id);

    // Forward every sequenced event emitted into `event_log` to stdout (filtering high-frequency
    // deltas only when `include_deltas` is false) while tracking per-turn & session metrics.
    let mut event_rx = event_log.subscribe();
    let event_log_weak = Arc::downgrade(&event_log);
    let writer_for_events = writer.clone();
    let deltas_flag = include_deltas.clone();
    let metrics_state: Arc<Mutex<(Option<TurnMetrics>, TurnMetrics)>> =
        Arc::new(Mutex::new((None, TurnMetrics::default())));
    let metrics_for_pump = metrics_state.clone();
    let event_pump = tokio::spawn(async move {
        let mut last_sent_seq = 0u64;
        let emit_one = |ev: &entropy::SequencedEvent, last_seq: &mut u64| {
            if ev.seq <= *last_seq {
                return;
            }
            *last_seq = ev.seq;
            if let HarnessEvent::Metrics { metrics, .. } = &ev.event
                && let Ok(mut guard) = metrics_for_pump.lock()
            {
                guard.1.accumulate(metrics);
                guard.0 = Some(metrics.clone());
            }
            if matches!(ev.event, HarnessEvent::Delta { .. })
                && !deltas_flag.load(Ordering::Relaxed)
            {
                return;
            }
            if let Ok(val) = serde_json::to_value(ev) {
                write_json_line(&writer_for_events, &val);
            }
        };
        loop {
            match event_rx.recv().await {
                Ok(ev) => emit_one(&ev, &mut last_sent_seq),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    // Recover any missed durable events (Approval, State, Message, Metrics)
                    // from the ring buffer so RPC clients never deadlock on a dropped event.
                    if let Some(log) = event_log_weak.upgrade() {
                        for missed in log.since(last_sent_seq) {
                            emit_one(&missed, &mut last_sent_seq);
                        }
                    } else {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    // Emit startup handshake.
    write_json_line(
        &writer,
        &json!({
            "type": "ready",
            "protocol": RPC_PROTOCOL_VERSION,
            "chat": chat.id,
            "title": chat.title,
            "project": project_id,
            "model": cfg.connection.model,
            "wire": cfg.connection.wire.label(),
            "context_window": cfg.connection.context_window,
            "busy": false,
            "message_count": chat.messages.len(),
            "dangling_tool_calls": chat.dangling_tool_calls().len(),
            "checkpoints": checkpoints.len(),
            "seq": event_log.latest_seq(),
        }),
    );

    let (internal_tx, mut internal_rx) = mpsc::unbounded_channel::<InternalEvent>();
    let mut lines = reader.lines();
    let mut stdin_closed = false;
    let mut active_turn = false;

    loop {
        if stdin_closed && !active_turn {
            break;
        }

        tokio::select! {
            biased;

            Some(ev) = internal_rx.recv() => {
                match ev {
                    InternalEvent::TurnFinished { chat_id, error, checkpoint } => {
                        active_turn = false;
                        if chat_id == chat.id {
                            if let Some(ckpt) = checkpoint {
                                checkpoints.push(ckpt);
                                let _ = cfg.store.save_checkpoints(&project_id, &chat.id, &checkpoints);
                            }
                            if let Ok(reloaded) = cfg.store.load(&project_id, &chat_id) {
                                chat = reloaded;
                            }
                        }
                        event_log.emit(HarnessEvent::State {
                            chat: chat_id,
                            busy: false,
                            error,
                        });
                    }
                }
            }

            line_res = lines.next_line(), if !stdin_closed => {
                let line = match line_res {
                    Ok(Some(l)) => l,
                    Ok(None) => {
                        stdin_closed = true;
                        // Abort any in-flight turn (especially one blocked on wait_approval)
                        // so `--rpc` never deadlocks on stdin EOF.
                        sessions.stop_all();
                        continue;
                    }
                    Err(e) => {
                        write_json_line(&writer, &json!({
                            "type": "response",
                            "ok": false,
                            "error": format!("stdin read error: {e}")
                        }));
                        stdin_closed = true;
                        sessions.stop_all();
                        continue;
                    }
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let raw_val: Value = match serde_json::from_str(trimmed) {
                    Ok(v) => v,
                    Err(e) => {
                        write_json_line(&writer, &json!({
                            "type": "response",
                            "ok": false,
                            "error": format!("invalid command JSON: {e}")
                        }));
                        continue;
                    }
                };
                let fallback_id = raw_val.get("id").cloned();
                let envelope: RpcEnvelope = match serde_json::from_value(raw_val) {
                    Ok(env) => env,
                    Err(e) => {
                        write_err(&writer, fallback_id, format!("invalid command JSON: {e}"));
                        continue;
                    }
                };
                let req_id = envelope.id;
                match envelope.command {
                    RpcCommand::Prompt { text, images, when_busy } => {
                        if active_turn {
                            match when_busy {
                                WhenBusy::Reject => {
                                    write_err(&writer, req_id, "busy: turn already running (use when_busy: \"steer\" or \"follow_up\")");
                                }
                                WhenBusy::Steer => {
                                    match load_rpc_images(&cfg.workspace_root, &images) {
                                        Ok(loaded_imgs) => {
                                            let msg = build_user_message(&text, &loaded_imgs, None);
                                            if sessions.steer(&chat.id, msg) {
                                                write_ok(&writer, req_id, json!({"queued": "steer", "chat": chat.id}));
                                            } else {
                                                write_err(&writer, req_id, "failed to enqueue steer");
                                            }
                                        }
                                        Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                                    }
                                }
                                WhenBusy::FollowUp => {
                                    match load_rpc_images(&cfg.workspace_root, &images) {
                                        Ok(loaded_imgs) => {
                                            let msg = build_user_message(&text, &loaded_imgs, None);
                                            if sessions.follow_up(&chat.id, msg) {
                                                write_ok(&writer, req_id, json!({"queued": "follow_up", "chat": chat.id}));
                                            } else {
                                                write_err(&writer, req_id, "failed to enqueue follow_up");
                                            }
                                        }
                                        Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                                    }
                                }
                            }
                            continue;
                        }
                        if !cfg.connection.is_ready() {
                            write_err(&writer, req_id, "no model connected");
                            continue;
                        }
                        let loaded_imgs = match load_rpc_images(&cfg.workspace_root, &images) {
                            Ok(v) => v,
                            Err(e) => {
                                write_err(&writer, req_id, format!("{e:#}"));
                                continue;
                            }
                        };
                        let turn_message_index = chat.messages.len();
                        let user_msg = build_user_message(&text, &loaded_imgs, None);
                        chat.messages.push(user_msg);
                        if let Err(e) = cfg.store.save(&mut chat) {
                            chat.messages.pop();
                            write_err(&writer, req_id, format!("couldn't save chat: {e:#}"));
                            continue;
                        }
                        match spawn_rpc_turn(
                            &project_name,
                            &project_id,
                            &cfg,
                            post_edit_check.as_deref(),
                            mcp_manager.clone(),
                            lsp_manager.clone(),
                            sessions.clone(),
                            event_log.clone(),
                            &chat,
                            turn_message_index,
                            &text,
                            internal_tx.clone(),
                        ) {
                            Ok(()) => {
                                active_turn = true;
                                write_ok(&writer, req_id, json!({"started": true, "chat": chat.id}));
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                        }
                    }

                    RpcCommand::Steer { text, images } => {
                        if !active_turn {
                            write_err(&writer, req_id, "no active turn to steer");
                            continue;
                        }
                        match load_rpc_images(&cfg.workspace_root, &images) {
                            Ok(loaded_imgs) => {
                                let msg = build_user_message(&text, &loaded_imgs, None);
                                if sessions.steer(&chat.id, msg) {
                                    write_ok(&writer, req_id, json!({"queued": "steer", "chat": chat.id}));
                                } else {
                                    write_err(&writer, req_id, "failed to enqueue steer");
                                }
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                        }
                    }

                    RpcCommand::FollowUp { text, images } => {
                        if !active_turn {
                            write_err(&writer, req_id, "no active turn for follow_up");
                            continue;
                        }
                        match load_rpc_images(&cfg.workspace_root, &images) {
                            Ok(loaded_imgs) => {
                                let msg = build_user_message(&text, &loaded_imgs, None);
                                if sessions.follow_up(&chat.id, msg) {
                                    write_ok(&writer, req_id, json!({"queued": "follow_up", "chat": chat.id}));
                                } else {
                                    write_err(&writer, req_id, "failed to enqueue follow_up");
                                }
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                        }
                    }

                    RpcCommand::Continue => {
                        if active_turn {
                            write_err(&writer, req_id, "turn already running");
                            continue;
                        }
                        if chat.messages.is_empty() {
                            write_err(&writer, req_id, "nothing to continue");
                            continue;
                        }
                        if !cfg.connection.is_ready() {
                            write_err(&writer, req_id, "no model connected");
                            continue;
                        }
                        let turn_message_index = chat.messages.len();
                        match spawn_rpc_turn(
                            &project_name,
                            &project_id,
                            &cfg,
                            post_edit_check.as_deref(),
                            mcp_manager.clone(),
                            lsp_manager.clone(),
                            sessions.clone(),
                            event_log.clone(),
                            &chat,
                            turn_message_index,
                            "Resumed turn",
                            internal_tx.clone(),
                        ) {
                            Ok(()) => {
                                active_turn = true;
                                write_ok(&writer, req_id, json!({"continued": true, "chat": chat.id}));
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")),
                        }
                    }

                    RpcCommand::Approve {
                        call,
                        allow,
                        allow_prefix,
                        allow_tool,
                        auto_allow_session,
                    } => {
                        if allow {
                            if let Some(prefix) = allow_prefix {
                                sessions.allow_command_prefix(prefix);
                            }
                            if let Some(tool) = allow_tool {
                                sessions.allow_tool(tool);
                            }
                            if auto_allow_session {
                                sessions.set_auto_allow_session(true);
                            }
                        }
                        let answered = sessions.answer_checked(&chat.id, &call, allow);
                        write_ok(&writer, req_id, json!({"answered": answered, "call": call, "allow": allow}));
                    }

                    RpcCommand::Stop { subagent } => {
                        if let Some(sub_id) = subagent {
                            let cancelled = sessions.cancel_subagent(&sub_id);
                            write_ok(&writer, req_id, json!({"cancelled": cancelled, "subagent": sub_id}));
                        } else {
                            sessions.stop(&chat.id);
                            write_ok(&writer, req_id, json!({"stopping": active_turn, "chat": chat.id}));
                        }
                    }

                    RpcCommand::Replay { after_seq } => {
                        let events = event_log.since(after_seq);
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "latest_seq": event_log.latest_seq(),
                                "oldest_buffered_seq": event_log.oldest_buffered_seq(),
                                "events": events,
                            }),
                        );
                    }

                    RpcCommand::State => {
                        let (last_metrics, session_metrics) = metrics_state.lock().unwrap().clone();
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "chat": chat.id,
                                "title": chat.title,
                                "project": project_id,
                                "model": cfg.connection.model,
                                "wire": cfg.connection.wire.label(),
                                "context_window": cfg.connection.context_window,
                                "busy": active_turn,
                                "message_count": chat.messages.len(),
                                "checkpoints": checkpoints.len(),
                                "dangling_tool_calls": chat.dangling_tool_calls().len(),
                                "pending_approvals": sessions.pending_approvals(&chat.id),
                                "last_turn_metrics": last_metrics,
                                "session_metrics": session_metrics,
                                "latest_seq": event_log.latest_seq(),
                            }),
                        );
                    }

                    RpcCommand::Sessions => {
                        let list = cfg.store.list(&project_id);
                        write_ok(&writer, req_id, json!({"sessions": list}));
                    }

                    RpcCommand::Switch { session } => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before switching sessions");
                            continue;
                        }
                        match cfg.store.load(&project_id, &session) {
                            Ok(loaded) => {
                                chat = loaded;
                                let orphaned = cfg.store.reconcile_orphaned_subagents(&project_id, &chat.id);
                                checkpoints = cfg.store.load_checkpoints(&project_id, &chat.id);
                                sessions.file_tracker().clear();
                                *metrics_state.lock().unwrap() = (None, TurnMetrics::default());
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "chat": chat.id,
                                        "title": chat.title,
                                        "message_count": chat.messages.len(),
                                        "checkpoints": checkpoints.len(),
                                        "dangling_tool_calls": chat.dangling_tool_calls().len(),
                                        "orphaned_subagents": orphaned,
                                    }),
                                );
                            }
                            Err(e) => write_err(&writer, req_id, format!("couldn't load session: {e:#}")),
                        }
                    }

                    RpcCommand::New => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before starting a new session");
                            continue;
                        }
                        chat = Chat::new(&project_id);
                        checkpoints.clear();
                        sessions.file_tracker().clear();
                        *metrics_state.lock().unwrap() = (None, TurnMetrics::default());
                        write_ok(&writer, req_id, json!({"chat": chat.id}));
                    }

                    RpcCommand::Undo => {
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before running undo");
                            continue;
                        }
                        let Some(ckpt) = checkpoints.pop() else {
                            write_err(&writer, req_id, "no turn checkpoints to undo");
                            continue;
                        };
                        match ckpt.restore() {
                            Ok(report) => {
                                let _ = cfg.store.save_checkpoints(&project_id, &chat.id, &checkpoints);
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "undone": true,
                                        "label": ckpt.label,
                                        "restored": report.restored.len(),
                                        "removed": report.removed.len(),
                                        "remaining_checkpoints": checkpoints.len(),
                                    }),
                                );
                            }
                            Err(e) => {
                                checkpoints.push(ckpt);
                                write_err(&writer, req_id, format!("undo failed: {e:#}"));
                            }
                        }
                    }

                    RpcCommand::Compact { focus } => {
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before compacting");
                            continue;
                        }
                        if !cfg.connection.is_ready() {
                            write_err(&writer, req_id, "no model connected");
                            continue;
                        }
                        let endpoint = cfg.connection.endpoint();
                        match compact_chat_with_focus(&cfg.store, &endpoint, &mut chat, 4, focus.as_deref()).await {
                            Ok(Some(summary)) => {
                                sessions.file_tracker().clear_read_ranges();
                                write_ok(&writer, req_id, json!({"compacted": true, "summary": summary}));
                            }
                            Ok(None) => write_ok(&writer, req_id, json!({"compacted": false})),
                            Err(e) => write_err(&writer, req_id, format!("compaction failed: {e:#}")),
                        }
                    }

                    RpcCommand::Config { include_deltas: flag } => {
                        if let Some(v) = flag {
                            include_deltas.store(v, Ordering::Relaxed);
                        }
                        write_ok(
                            &writer,
                            req_id,
                            json!({"include_deltas": include_deltas.load(Ordering::Relaxed)}),
                        );
                    }

                    RpcCommand::Quit => {
                        sessions.stop_all();
                        write_ok(&writer, req_id, json!({"quitting": true}));
                        break;
                    }
                }
            }
        }
    }

    drop(event_log);
    let _ = event_pump.await;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn spawn_rpc_turn(
    project_name: &str,
    project_id: &str,
    cfg: &RpcConfig,
    post_edit_check: Option<&str>,
    mcp: Option<Arc<McpManager>>,
    lsp: Option<Arc<LspManager>>,
    sessions: Arc<SessionManager>,
    event_log: Arc<EventLog>,
    chat: &Chat,
    turn_message_index: usize,
    checkpoint_label: &str,
    internal_tx: mpsc::UnboundedSender<InternalEvent>,
) -> anyhow::Result<()> {
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, project_id)?;
    let checkpoint = Arc::new(CheckpointRecorder::new(turn_message_index, checkpoint_label));
    let discovered_skills = entropy::skills::discover_in(
        Some(&cfg.workspace_root),
        &entropy::skills::default_global_dirs(),
    );
    let mut turn_cfg = match crate::build_turn_config(
        project_name,
        project_id,
        &cfg.workspace_root,
        cfg.store.clone(),
        &cfg.connection,
        &cfg.config,
        post_edit_check,
        mcp,
        lsp,
        &discovered_skills,
        cfg.approvals,
        cfg.sandbox,
        cfg.capabilities,
        Some(sessions.clone()),
        Some(checkpoint.clone()),
        None,
        false,
    ) {
        Ok(c) => c,
        Err(e) => {
            sessions.end_turn(&chat.id);
            return Err(e);
        }
    };
    turn_cfg.max_steps = cfg.max_steps.clamp(1, MAX_STEPS * 4);

    let mut chat_clone = chat.clone();
    let chat_id = chat_clone.id.clone();
    event_log.emit(HarnessEvent::State {
        chat: chat_id.clone(),
        busy: true,
        error: None,
    });

    tokio::spawn(async move {
        let sink: Arc<dyn EventSink> = event_log;
        let res = run_turn(
            &sessions,
            sink,
            turn_cfg,
            &mut chat_clone,
            stopped,
            steer_rx,
            follow_up_rx,
        )
        .await;
        sessions.end_turn(&chat_id);
        let _ = internal_tx.send(InternalEvent::TurnFinished {
            chat_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: checkpoint.finish(),
        });
    });

    Ok(())
}

fn load_rpc_images(workspace_root: &Path, paths: &[String]) -> anyhow::Result<Vec<ImageAttachment>> {
    if paths.len() > entropy::attachments::MAX_IMAGES_PER_MESSAGE {
        anyhow::bail!(
            "too many images ({}; max {} per message)",
            paths.len(),
            entropy::attachments::MAX_IMAGES_PER_MESSAGE
        );
    }
    let mut out = Vec::with_capacity(paths.len());
    for raw in paths {
        let p = PathBuf::from(raw);
        let resolved = if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        };
        out.push(
            ImageAttachment::from_path(&resolved)
                .with_context(|| format!("failed to load image {}", resolved.display()))?,
        );
    }
    Ok(out)
}

fn write_ok(writer: &Arc<Mutex<Box<dyn Write + Send>>>, id: Option<Value>, mut payload: Value) {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("type".into(), json!("response"));
        obj.insert("ok".into(), json!(true));
        if let Some(id) = id {
            obj.insert("id".into(), id);
        }
    }
    write_json_line(writer, &payload);
}

fn write_err(
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
    id: Option<Value>,
    error: impl Into<String>,
) {
    let mut obj = json!({
        "type": "response",
        "ok": false,
        "error": error.into(),
    });
    if let Some(id) = id {
        obj["id"] = id;
    }
    write_json_line(writer, &obj);
}

fn write_json_line(writer: &Arc<Mutex<Box<dyn Write + Send>>>, val: &Value) {
    if let Ok(line) = serde_json::to_string(val)
        && let Ok(mut w) = writer.lock()
    {
        let _ = writeln!(w, "{line}");
        let _ = w.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use tokio::io::{AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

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

    async fn spawn_mock_sse(responses: Vec<String>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(responses)));
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let queue = queue.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 64 * 1024];
                    let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await;
                    let body = queue.lock().unwrap().pop_front().unwrap_or_default();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        format!("http://{addr}/v1")
    }

    fn parsed_lines(buf: &Arc<Mutex<Vec<u8>>>) -> Vec<Value> {
        let raw = String::from_utf8_lossy(&buf.lock().unwrap()).to_string();
        raw.lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .collect()
    }

    async fn wait_for_event(
        buf: &Arc<Mutex<Vec<u8>>>,
        pred: impl Fn(&Value) -> bool,
    ) -> Value {
        for _ in 0..200 {
            if let Some(found) = parsed_lines(buf).into_iter().find(&pred) {
                return found;
            }
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }
        panic!(
            "timed out waiting for RPC event; captured lines:\n{}",
            String::from_utf8_lossy(&buf.lock().unwrap())
        );
    }

    #[tokio::test]
    async fn rpc_handles_prompt_interactive_approval_replay_and_state() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-rpc-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Step 1: model requests a mutating `bash` call requiring interactive approval.
        // Step 2: after approval + execution, model replies with final answer.
        let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"mkdir -p rpc_approved_dir\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
        let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Command ran cleanly.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
        let base_url = spawn_mock_sse(vec![step1, step2]).await;

        let store = ChatStore::at(dir.join("chats"));
        let project_id = project_id_for_path(&dir);
        let chat = Chat::new(&project_id);
        let conn = Connection {
            base_url,
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
            startup_warning: None,
        };

        let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let out_buf = Arc::new(Mutex::new(Vec::new()));
        let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));

        let rpc_cfg = RpcConfig {
            workspace_root: dir.clone(),
            store,
            connection: conn,
            config: EntropyConfig::default(),
            approvals: ApprovalPolicy::Everything,
            sandbox: SandboxMode::Off,
            capabilities: WorkspaceCapabilities {
                edits: true,
                bash: true,
                subagents: false,
            },
            initial_chat: chat,
            max_steps: 4,
            include_deltas: false,
        };

        let server = tokio::spawn(async move {
            run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
                .await
                .unwrap();
        });

        // 1. Handshake arrives immediately.
        let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
        assert_eq!(ready["protocol"], 1);
        assert_eq!(ready["busy"], false);

        // 2. Submit prompt.
        client_tx
            .write_all(b"{\"id\":\"p1\",\"cmd\":\"prompt\",\"text\":\"run echo\"}\n")
            .await
            .unwrap();
        let started = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "p1").await;
        assert_eq!(started["ok"], true);

        // 3. Engine pauses and emits sequenced `approval` event.
        let approval_ev = wait_for_event(&out_buf, |v| v["type"] == "approval").await;
        assert_eq!(approval_ev["call"], "c_bash");
        let approval_seq = approval_ev["seq"].as_u64().unwrap();
        assert!(approval_seq >= 2);

        // 4. `state` shows the pending approval while paused.
        client_tx
            .write_all(b"{\"id\":\"s1\",\"cmd\":\"state\"}\n")
            .await
            .unwrap();
        let st = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "s1").await;
        assert_eq!(st["busy"], true);
        assert_eq!(st["pending_approvals"][0]["id"], "c_bash");

        // 5. Approve the tool call over RPC; turn completes.
        client_tx
            .write_all(b"{\"id\":\"a1\",\"cmd\":\"approve\",\"call\":\"c_bash\",\"allow\":true}\n")
            .await
            .unwrap();
        let done_state = wait_for_event(&out_buf, |v| {
            v["type"] == "state" && v["busy"] == false
        })
        .await;
        assert!(done_state["error"].is_null());

        // 6. Cursor-based `replay` returns events strictly after `approval_seq`.
        client_tx
            .write_all(format!("{{\"id\":\"r1\",\"cmd\":\"replay\",\"after_seq\":{approval_seq}}}\n").as_bytes())
            .await
            .unwrap();
        let replay = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "r1").await;
        let replayed = replay["events"].as_array().unwrap();
        assert!(!replayed.is_empty());
        assert!(replayed.iter().all(|e| e["seq"].as_u64().unwrap() > approval_seq));
        assert!(replayed.iter().any(|e| {
            e["type"] == "message"
                && e["message"]["content"].as_str() == Some("Command ran cleanly.")
        }));

        // 7. Quit cleanly.
        client_tx
            .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
            .await
            .unwrap();
        server.await.unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn rpc_continue_resumes_interrupted_turn_and_undo_restores_checkpoint() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-rpc-continue-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("note.txt");
        std::fs::write(&target, "original\n").unwrap();

        let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_write\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\",\\\"content\\\":\\\"updated\\\\n\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
        let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Updated note.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
        let base_url = spawn_mock_sse(vec![step1, step2]).await;

        let store = ChatStore::at(dir.join("chats"));
        let project_id = project_id_for_path(&dir);
        let mut chat = Chat::new(&project_id);
        chat.messages = vec![
            json!({"role": "user", "content": "read and update note.txt"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c_read", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"note.txt"}"#}}
                ]
            }),
        ];
        store.save(&mut chat).unwrap();

        let conn = Connection {
            base_url,
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
            startup_warning: None,
        };

        let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let out_buf = Arc::new(Mutex::new(Vec::new()));
        let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));

        let rpc_cfg = RpcConfig {
            workspace_root: dir.clone(),
            store,
            connection: conn,
            config: EntropyConfig::default(),
            approvals: ApprovalPolicy::Never,
            sandbox: SandboxMode::Off,
            capabilities: WorkspaceCapabilities {
                edits: true,
                bash: false,
                subagents: false,
            },
            initial_chat: chat,
            max_steps: 4,
            include_deltas: false,
        };

        let server = tokio::spawn(async move {
            run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
                .await
                .unwrap();
        });

        let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
        assert_eq!(ready["dangling_tool_calls"], 1);

        // Resume interrupted turn via `continue`: replays safe `read`, then writes `note.txt`.
        client_tx
            .write_all(b"{\"id\":\"c1\",\"cmd\":\"continue\"}\n")
            .await
            .unwrap();
        let done = wait_for_event(&out_buf, |v| v["type"] == "state" && v["busy"] == false).await;
        assert!(done["error"].is_null());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "updated\n");

        // `undo` reverts `note.txt` using the persisted TurnCheckpoint!
        client_tx
            .write_all(b"{\"id\":\"u1\",\"cmd\":\"undo\"}\n")
            .await
            .unwrap();
        let undone = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "u1").await;
        assert_eq!(undone["ok"], true);
        assert_eq!(undone["restored"], 1);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");

        client_tx
            .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
            .await
            .unwrap();
        server.await.unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
