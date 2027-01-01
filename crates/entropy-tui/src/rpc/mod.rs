//! Bidirectional JSON-lines RPC mode (`entropy --rpc`) backed by [`entropy::EventLog`].
//!
//! Protocol (line-delimited JSON on stdin → line-delimited JSON on stdout):
//! - Startup emits a `{"type":"ready","protocol":1,...}` handshake.
//! - Live turn events are emitted as flat [`entropy::SequencedEvent`] objects (`seq`, `timestamp_ms`, `type`, ...).
//! - Every incoming command accepts an optional `"id"` echoed back on its `{"type":"response",...}` line.
//! - Supports mid-turn `steer` / `follow_up` (plus `when_busy` on `prompt`), interactive `approve`,
//!   cursor-based `replay`, crash-resume `continue`, `state`, `context`, `messages`, `sessions`,
//!   `switch`, `new`, `fork`, `delete_session`, `undo`, `rewind`, `compact`, `set_mode`,
//!   `set_model`, `set_approvals`, `set_sandbox`, `skills`, `mcp_status`, `mcp_resources`,
//!   `mcp_read_resource`, `mcp_prompts`, `mcp_get_prompt`, `config`, `stop`, and `quit`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, ContextBudget, DEFAULT_EVENT_LOG_CAPACITY,
    EntropyConfig, EventLog, EventSink, HarnessEvent, ImageAttachment, LspManager, MAX_STEPS,
    McpManager, ReasoningEffort, SandboxMode, SessionManager, TurnCheckpoint, TurnMetrics,
    build_user_message, compact_chat_with_config, context,
    discard_worktree_patch, git, infer_context_window, list_worktree_patches,
    project_id_for_path, run_turn,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, BufReader};
use tokio::sync::{mpsc, watch};

use crate::connect::Connection;
use crate::state::WorkspaceCapabilities;
use crate::stdio_writer::{
    AsyncFrameWriter, DEFAULT_WRITER_QUEUE_CAPACITY, wait_transport_closed,
};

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
    AnswerQuestion {
        request_id: String,
        #[serde(default)]
        answers: Option<Value>,
        #[serde(default)]
        skipped: bool,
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
    Context,
    Messages {
        #[serde(default)]
        offset: Option<usize>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Sessions,
    Switch {
        session: String,
    },
    New,
    ClearContext,
    SideChat {
        question: String,
        #[serde(default)]
        history: Vec<(String, String)>,
    },
    Fork {
        #[serde(default)]
        at: Option<usize>,
    },
    DeleteSession {
        session: String,
    },
    Undo,
    Redo,
    Rewind {
        turn_index: usize,
        #[serde(default)]
        restore_files: bool,
    },
    Compact {
        #[serde(default)]
        focus: Option<String>,
    },
    SetMode {
        mode: String,
    },
    SetModel {
        model: String,
        #[serde(default)]
        context_window: Option<u64>,
        #[serde(default)]
        think: Option<String>,
    },
    SetApprovals {
        policy: String,
    },
    SetSandbox {
        mode: String,
    },
    Skills,
    McpStatus,
    McpResources {
        #[serde(default)]
        server: Option<String>,
    },
    McpReadResource {
        #[serde(default)]
        server: Option<String>,
        uri: String,
    },
    McpPrompts {
        #[serde(default)]
        server: Option<String>,
    },
    McpGetPrompt {
        #[serde(default)]
        server: Option<String>,
        name: String,
        #[serde(default)]
        arguments: Value,
    },
    Patches,
    ApplyPatch {
        #[serde(default)]
        target: Option<String>,
        #[serde(default)]
        three_way: bool,
    },
    DiscardPatch {
        #[serde(default)]
        target: Option<String>,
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
    CompactFinished {
        chat_id: String,
        req_id: Option<Value>,
        updated_chat: Option<Box<Chat>>,
        result: Result<Option<String>, String>,
    },
    McpReady {
        generation: u64,
        manager: Option<Arc<McpManager>>,
    },
    AsyncOpDone,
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
    pub start_in_plan_mode: bool,
    pub initial_chat: Chat,
    pub max_steps: usize,
    pub include_deltas: bool,
    pub workspace_trusted: bool,
    pub persistent: bool,
    pub ssh_target: Option<entropy::SshTarget>,
}

/// Runs bidirectional JSONL RPC over process stdin/stdout.
pub async fn run_rpc_stdio(cfg: RpcConfig) -> anyhow::Result<()> {
    let reader = BufReader::new(tokio::io::stdin());
    let writer: Box<dyn Write + Send> = Box::new(std::io::stdout());
    Box::pin(run_rpc_io(cfg, reader, writer)).await
}

/// Runs bidirectional JSONL RPC over arbitrary async reader + writer (used by both CLI and tests).
pub async fn run_rpc_io<R>(
    mut cfg: RpcConfig,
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
    // Preserve CLI capability restrictions (`--no-edits`, `--no-bash`) in `build_capabilities`
    // so `set_mode: "build"` can never re-enable capabilities forbidden at launch.
    let build_capabilities = cfg.capabilities;
    let mut plan_mode =
        cfg.start_in_plan_mode || (!build_capabilities.edits && !build_capabilities.bash);
    if plan_mode {
        cfg.capabilities = WorkspaceCapabilities {
            edits: false,
            bash: false,
            subagents: build_capabilities.subagents,
        };
    }

    let initial_ts = rpc_effective_toolset(&cfg, plan_mode);
    let initial_minimal = rpc_minimal_context(&cfg, plan_mode);
    let mut mcp_active_configs: std::collections::BTreeMap<String, entropy::McpServerConfig> =
        std::collections::BTreeMap::new();
    let mut mcp_manager: Option<Arc<McpManager>> = None;
    let mut mcp_pending: Option<Arc<entropy::PendingMcpProvider>> = None;
    let lsp_auto = entropy::is_lsp_post_edit_mode(post_edit_check.as_deref());
    let rpc_stripped_env = entropy::collect_config_secret_env_vars(&cfg.config);
    entropy::register_process_stripped_env_vars(&rpc_stripped_env);
    let lsp_manager = if initial_minimal || !initial_ts.lsp || !cfg.workspace_trusted {
        None
    } else if lsp_auto || !cfg.config.lsp.is_empty() {
        let mgr = LspManager::new(&cfg.workspace_root, cfg.config.lsp.clone(), lsp_auto)
            .with_stripped_env(rpc_stripped_env);
        mgr.is_active().then(|| Arc::new(mgr))
    } else {
        None
    };

    let sessions = Arc::new(SessionManager::new());
    // Process-wide `[budget]` / `--max-cost` spending tracker shared by every RPC turn.
    let spend = Arc::new(entropy::SpendTracker::from_config(&cfg.config));
    let event_log = Arc::new(EventLog::new(DEFAULT_EVENT_LOG_CAPACITY));
    let (transport_closed_tx, _transport_closed_rx) = watch::channel(false);
    let (writer, mut writer_closed_rx, writer_task) =
        AsyncFrameWriter::spawn(writer, DEFAULT_WRITER_QUEUE_CAPACITY, transport_closed_tx);
    let include_deltas = Arc::new(AtomicBool::new(cfg.include_deltas));

    let mut chat = cfg.initial_chat.clone();
    let _ = cfg
        .store
        .reconcile_orphaned_subagents_async(&project_id, &chat.id)
        .await;
    let mut checkpoints = cfg.store.load_checkpoints(&project_id, &chat.id);
    let mut redo_checkpoints: Vec<TurnCheckpoint> = Vec::new();
    let mut persistent_runner: Option<(SandboxMode, Arc<entropy::PersistentShellRunner>)> = None;

    // Forward every sequenced event emitted into `event_log` to stdout (filtering high-frequency
    // deltas only when `include_deltas` is false) while tracking per-turn & session metrics.
    let mut event_rx = event_log.subscribe();
    let event_log_for_pump = event_log.clone();
    let (pump_shutdown_tx, mut pump_shutdown_rx) = tokio::sync::watch::channel(false);
    let writer_for_events = writer.clone();
    let deltas_flag = include_deltas.clone();
    let metrics_state: Arc<Mutex<(String, Option<TurnMetrics>, TurnMetrics)>> =
        Arc::new(Mutex::new((chat.id.clone(), None, TurnMetrics::default())));
    let metrics_for_pump = metrics_state.clone();
    let mut event_pump = tokio::spawn(async move {
        let mut last_sent_seq = 0u64;
        loop {
            tokio::select! {
                biased;
                recv = event_rx.recv() => {
                    match recv {
                        Ok(ev) => {
                            if !emit_rpc_event(
                                &ev,
                                &mut last_sent_seq,
                                &metrics_for_pump,
                                &deltas_flag,
                                &writer_for_events,
                            )
                            .await
                            {
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            // Recover any missed durable events (Approval, State, Message, Metrics)
                            // from the ring buffer so RPC clients never deadlock on a dropped event.
                            for missed in event_log_for_pump.since(last_sent_seq) {
                                if !emit_rpc_event(
                                    &missed,
                                    &mut last_sent_seq,
                                    &metrics_for_pump,
                                    &deltas_flag,
                                    &writer_for_events,
                                )
                                .await
                                {
                                    return;
                                }
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = pump_shutdown_rx.changed() => {
                    if *pump_shutdown_rx.borrow() {
                        // Drain any remaining buffered/lagged durable events before exiting.
                        loop {
                            match event_rx.try_recv() {
                                Ok(ev) => {
                                    if !emit_rpc_event(
                                        &ev,
                                        &mut last_sent_seq,
                                        &metrics_for_pump,
                                        &deltas_flag,
                                        &writer_for_events,
                                    )
                                    .await
                                    {
                                        return;
                                    }
                                }
                                Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {
                                    for missed in event_log_for_pump.since(last_sent_seq) {
                                        if !emit_rpc_event(
                                            &missed,
                                            &mut last_sent_seq,
                                            &metrics_for_pump,
                                            &deltas_flag,
                                            &writer_for_events,
                                        )
                                        .await
                                        {
                                            return;
                                        }
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        for missed in event_log_for_pump.since(last_sent_seq) {
                            if !emit_rpc_event(
                                &missed,
                                &mut last_sent_seq,
                                &metrics_for_pump,
                                &deltas_flag,
                                &writer_for_events,
                            )
                            .await
                            {
                                return;
                            }
                        }
                        break;
                    }
                }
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
            "mode": if initial_minimal { "minimal" } else if plan_mode { "plan" } else { "build" },
            "minimal_context": initial_minimal,
            "approvals": approval_policy_label(if sessions.is_auto_allow_session_for_chat(&chat.id) { ApprovalPolicy::Never } else { cfg.approvals }),
            "sandbox": cfg.sandbox.config_value(),
            "think": cfg.connection.reasoning_effort.config_value(),
            "mcp_servers": mcp_manager.as_ref().map_or(0, |m| m.statuses().len()),
            "busy": false,
            "message_count": chat.messages.len(),
            "dangling_tool_calls": chat.active_dangling_tool_calls().len(),
            "checkpoints": checkpoints.len(),
            "seq": event_log.latest_seq(),
        }),
    )
    .await;

    const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;
    let (internal_tx, mut internal_rx) = mpsc::unbounded_channel::<InternalEvent>();
    let mcp_sync_gen = Arc::new(AtomicU64::new(0));
    // Connect configured MCP servers asynchronously with a 20s timeout and `PendingMcpProvider`
    // so slow/hung MCP servers never block `ready` emission or stdin command handling.
    sync_rpc_mcp_manager(
        &cfg,
        plan_mode,
        rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
        &mut mcp_active_configs,
        &mut mcp_manager,
        &mut mcp_pending,
        &mcp_sync_gen,
        &internal_tx,
    );
    let mut line_reader = crate::acp::LimitedLineReader::new(reader, MAX_RPC_LINE_BYTES);
    let mut stdin_closed = false;
    let mut active_turn = false;
    let mut pending_async_ops = 0usize;
    let (async_cancel_tx, async_cancel_rx) = watch::channel(false);

    loop {
        if stdin_closed && !active_turn && pending_async_ops == 0 {
            break;
        }

        tokio::select! {
            biased;

            _ = wait_transport_closed(&mut writer_closed_rx) => {
                let _ = async_cancel_tx.send(true);
                sessions.stop_all();
                break;
            }

            Some(ev) = internal_rx.recv() => {
                match ev {
                    InternalEvent::TurnFinished { chat_id, error, checkpoint } => {
                        active_turn = false;
                        if chat_id == chat.id {
                            if let Some(ckpt) = checkpoint {
                                checkpoints.push(ckpt);
                                if checkpoints.len() > crate::state::MAX_PERSISTED_CHECKPOINTS {
                                    let excess =
                                        checkpoints.len() - crate::state::MAX_PERSISTED_CHECKPOINTS;
                                    checkpoints.drain(..excess);
                                }
                                redo_checkpoints.clear();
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
                    InternalEvent::CompactFinished {
                        chat_id,
                        req_id,
                        updated_chat,
                        result,
                    } => {
                        active_turn = false;
                        match result {
                            Ok(Some(summary)) => {
                                if chat_id == chat.id {
                                    if let Some(updated) = updated_chat {
                                        chat = *updated;
                                    } else if let Ok(reloaded) = cfg.store.load(&project_id, &chat_id) {
                                        chat = reloaded;
                                    }
                                    sessions.clear_file_tracker_caches_for_chat(&chat_id);
                                }
                                write_ok(&writer, req_id, json!({"compacted": true, "summary": summary})).await;
                            }
                            Ok(None) => {
                                write_ok(&writer, req_id, json!({"compacted": false})).await;
                            }
                            Err(e) => {
                                write_err(&writer, req_id, format!("compaction failed: {e}")).await;
                            }
                        }
                    }
                    InternalEvent::McpReady { generation, manager } => {
                        if mcp_sync_gen.load(Ordering::Acquire) == generation {
                            mcp_manager = manager;
                            mcp_pending = None;
                        }
                    }
                    InternalEvent::AsyncOpDone => {
                        pending_async_ops = pending_async_ops.saturating_sub(1);
                    }
                }
            }

            line_res = line_reader.next_line(), if !stdin_closed => {
                let line = match line_res {
                    Ok(Some(l)) => l,
                    Ok(None) => {
                        stdin_closed = true;
                        // Abort any in-flight turn or side-chat op so `--rpc` never deadlocks on stdin EOF.
                        let _ = async_cancel_tx.send(true);
                        sessions.stop_all();
                        continue;
                    }
                    Err(crate::acp::ReadLineError::TooLong) => {
                        write_json_line(&writer, &json!({
                            "type": "response",
                            "ok": false,
                            "error": "RPC line exceeded maximum size limit"
                        }))
                        .await;
                        continue;
                    }
                    Err(crate::acp::ReadLineError::InvalidUtf8) => {
                        write_json_line(&writer, &json!({
                            "type": "response",
                            "ok": false,
                            "error": "invalid UTF-8 in RPC command"
                        }))
                        .await;
                        continue;
                    }
                    Err(crate::acp::ReadLineError::Io(e)) => {
                        write_json_line(&writer, &json!({
                            "type": "response",
                            "ok": false,
                            "error": format!("stdin read error: {e}")
                        }))
                        .await;
                        stdin_closed = true;
                        let _ = async_cancel_tx.send(true);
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
                        }))
                        .await;
                        continue;
                    }
                };
                let fallback_id = raw_val.get("id").cloned();
                let envelope: RpcEnvelope = match serde_json::from_value(raw_val) {
                    Ok(env) => env,
                    Err(e) => {
                        write_err(&writer, fallback_id, format!("invalid command JSON: {e}")).await;
                        continue;
                    }
                };
                let req_id = envelope.id;
                match envelope.command {
                    RpcCommand::Prompt { text, images, when_busy } => {
                        if active_turn {
                            match when_busy {
                                WhenBusy::Reject => {
                                    write_err(&writer, req_id, "busy: turn already running (use when_busy: \"steer\" or \"follow_up\")").await;
                                }
                                WhenBusy::Steer => {
                                    match load_rpc_images_async(
                                        &cfg.workspace_root,
                                        &images,
                                        cfg.config.effective_image_max_dimension(),
                                    )
                                    .await
                                    {
                                        Ok(loaded_imgs) => {
                                            let msg = build_user_message(&text, &loaded_imgs, None);
                                            if sessions.steer(&chat.id, msg) {
                                                write_ok(&writer, req_id, json!({"queued": "steer", "chat": chat.id})).await;
                                            } else {
                                                write_err(&writer, req_id, "failed to enqueue steer").await;
                                            }
                                        }
                                        Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                                    }
                                }
                                WhenBusy::FollowUp => {
                                    match load_rpc_images_async(
                                        &cfg.workspace_root,
                                        &images,
                                        cfg.config.effective_image_max_dimension(),
                                    )
                                    .await
                                    {
                                        Ok(loaded_imgs) => {
                                            let msg = build_user_message(&text, &loaded_imgs, None);
                                            if sessions.follow_up(&chat.id, msg) {
                                                write_ok(&writer, req_id, json!({"queued": "follow_up", "chat": chat.id})).await;
                                            } else {
                                                write_err(&writer, req_id, "failed to enqueue follow_up").await;
                                            }
                                        }
                                        Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                                    }
                                }
                            }
                            continue;
                        }
                        if !cfg.connection.has_native_endpoint() {
                            write_err(&writer, req_id, "no model connected").await;
                            continue;
                        }
                        let loaded_imgs = match load_rpc_images_async(
                            &cfg.workspace_root,
                            &images,
                            cfg.config.effective_image_max_dimension(),
                        )
                        .await
                        {
                            Ok(v) => v,
                            Err(e) => {
                                write_err(&writer, req_id, format!("{e:#}")).await;
                                continue;
                            }
                        };
                        let expanded_text = if entropy::has_special_at_mentions(&text) {
                            let raw = text.clone();
                            let ws_root = cfg.workspace_root.clone();
                            let lsp_opt = lsp_manager.clone();
                            let path_rules = cfg.config.permissions.path_boundary_rules();
                            let ep_opt = cfg
                                .connection
                                .is_ready()
                                .then(|| cfg.connection.endpoint_for_config(&cfg.config));
                            let masker =
                                crate::build_config_secret_masker(&cfg.config, ep_opt.as_ref());
                            tokio::task::spawn_blocking(move || {
                                entropy::expand_special_at_mentions_with_rules_and_masker(
                                    &raw,
                                    &ws_root,
                                    lsp_opt.as_deref(),
                                    &path_rules,
                                    Some(&masker),
                                )
                            })
                            .await
                            .unwrap_or(text)
                        } else {
                            text
                        };
                        let turn_message_index = chat.messages.len();
                        let user_msg = build_user_message(&expanded_text, &loaded_imgs, None);
                        chat.messages.push(user_msg);
                        if let Err(e) = cfg.store.save(&mut chat) {
                            chat.messages.pop();
                            write_err(&writer, req_id, format!("couldn't save chat: {e:#}")).await;
                            continue;
                        }
                        let host_runner = rpc_persistent_runner(
                            &mut persistent_runner,
                            &cfg.workspace_root,
                            &cfg.config,
                            cfg.sandbox,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities).bash,
                        );
                        match spawn_rpc_turn(
                            &project_name,
                            &project_id,
                            &cfg,
                            plan_mode,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                            post_edit_check.as_deref(),
                            mcp_manager.clone(),
                            mcp_pending.clone(),
                            lsp_manager.clone(),
                            sessions.clone(),
                            event_log.clone(),
                            &chat,
                            turn_message_index,
                            &expanded_text,
                            internal_tx.clone(),
                            host_runner,
                            spend.clone(),
                        ) {
                            Ok(()) => {
                                active_turn = true;
                                write_ok(&writer, req_id, json!({"started": true, "chat": chat.id})).await;
                            }
                            Err(e) => {
                                chat.messages.pop();
                                let _ = cfg.store.save(&mut chat);
                                write_err(&writer, req_id, format!("{e:#}")).await;
                            }
                        }
                    }

                    RpcCommand::Steer { text, images } => {
                        if !active_turn {
                            write_err(&writer, req_id, "no active turn to steer").await;
                            continue;
                        }
                        match load_rpc_images_async(
                            &cfg.workspace_root,
                            &images,
                            cfg.config.effective_image_max_dimension(),
                        )
                        .await
                        {
                            Ok(loaded_imgs) => {
                                let msg = build_user_message(&text, &loaded_imgs, None);
                                if sessions.steer(&chat.id, msg) {
                                    write_ok(&writer, req_id, json!({"queued": "steer", "chat": chat.id})).await;
                                } else {
                                    write_err(&writer, req_id, "failed to enqueue steer").await;
                                }
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                        }
                    }

                    RpcCommand::FollowUp { text, images } => {
                        if !active_turn {
                            write_err(&writer, req_id, "no active turn for follow_up").await;
                            continue;
                        }
                        match load_rpc_images_async(
                            &cfg.workspace_root,
                            &images,
                            cfg.config.effective_image_max_dimension(),
                        )
                        .await
                        {
                            Ok(loaded_imgs) => {
                                let msg = build_user_message(&text, &loaded_imgs, None);
                                if sessions.follow_up(&chat.id, msg) {
                                    write_ok(&writer, req_id, json!({"queued": "follow_up", "chat": chat.id})).await;
                                } else {
                                    write_err(&writer, req_id, "failed to enqueue follow_up").await;
                                }
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                        }
                    }

                    RpcCommand::Continue => {
                        if active_turn {
                            write_err(&writer, req_id, "turn already running").await;
                            continue;
                        }
                        if chat.messages.is_empty() {
                            write_err(&writer, req_id, "nothing to continue").await;
                            continue;
                        }
                        if !cfg.connection.has_native_endpoint() {
                            write_err(&writer, req_id, "no model connected").await;
                            continue;
                        }
                        let turn_message_index = chat.messages.len();
                        let host_runner = rpc_persistent_runner(
                            &mut persistent_runner,
                            &cfg.workspace_root,
                            &cfg.config,
                            cfg.sandbox,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities).bash,
                        );
                        match spawn_rpc_turn(
                            &project_name,
                            &project_id,
                            &cfg,
                            plan_mode,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                            post_edit_check.as_deref(),
                            mcp_manager.clone(),
                            mcp_pending.clone(),
                            lsp_manager.clone(),
                            sessions.clone(),
                            event_log.clone(),
                            &chat,
                            turn_message_index,
                            "Resumed turn",
                            internal_tx.clone(),
                            host_runner,
                            spend.clone(),
                        ) {
                            Ok(()) => {
                                active_turn = true;
                                write_ok(&writer, req_id, json!({"continued": true, "chat": chat.id})).await;
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                        }
                    }

                    RpcCommand::Approve {
                        call,
                        allow,
                        allow_prefix,
                        allow_tool,
                        auto_allow_session,
                    } => {
                        let answered = sessions.answer_checked_with_overrides(
                            &chat.id,
                            &call,
                            allow,
                            allow_prefix,
                            allow_tool,
                            auto_allow_session,
                        );
                        write_ok(&writer, req_id, json!({"answered": answered, "call": call, "allow": allow})).await;
                    }

                    RpcCommand::AnswerQuestion {
                        request_id,
                        answers,
                        skipped,
                    } => {
                        let answered = if skipped {
                            sessions.skip_user_question(&request_id)
                        } else {
                            let payload = match answers {
                                Some(v) => json!({ "answers": v }).to_string(),
                                None => r#"{"skipped":true}"#.to_string(),
                            };
                            sessions.answer_user_question(&request_id, payload)
                        };
                        write_ok(
                            &writer,
                            req_id,
                            json!({"answered": answered, "request_id": request_id, "skipped": skipped}),
                        )
                        .await;
                    }

                    RpcCommand::Stop { subagent } => {
                        if let Some(sub_id) = subagent {
                            let cancelled = sessions.cancel_subagent(&sub_id);
                            write_ok(&writer, req_id, json!({"cancelled": cancelled, "subagent": sub_id})).await;
                        } else {
                            sessions.stop(&chat.id);
                            write_ok(&writer, req_id, json!({"stopping": active_turn, "chat": chat.id})).await;
                        }
                    }

                    RpcCommand::Replay { after_seq } => {
                        let (events, latest_seq, oldest_buffered_seq) =
                            event_log.replay_since(after_seq);
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "latest_seq": latest_seq,
                                "oldest_buffered_seq": oldest_buffered_seq,
                                "events": events,
                            }),
                        )
                        .await;
                    }

                    RpcCommand::State => {
                        let (_, last_metrics, session_metrics) =
                            metrics_state.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        let minimal_context = rpc_minimal_context(&cfg, plan_mode);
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
                                "mode": if minimal_context { "minimal" } else if plan_mode { "plan" } else { "build" },
                                "minimal_context": minimal_context,
                                "approvals": approval_policy_label(if sessions.is_auto_allow_session_for_chat(&chat.id) { ApprovalPolicy::Never } else { cfg.approvals }),
                                "sandbox": cfg.sandbox.config_value(),
                                "think": cfg.connection.reasoning_effort.config_value(),
                                "mcp_servers": mcp_manager.as_ref().map_or(0, |m| m.statuses().len()),
                                "busy": active_turn,
                                "message_count": chat.messages.len(),
                                "checkpoints": checkpoints.len(),
                                "dangling_tool_calls": chat.active_dangling_tool_calls().len(),
                                "pending_approvals": sessions.pending_approvals(&chat.id),
                                "pending_questions": sessions.pending_user_questions(&chat.id),
                                "tasks": chat.tasks,
                                "last_turn_metrics": last_metrics,
                                "session_metrics": session_metrics,
                                "latest_seq": event_log.latest_seq(),
                            }),
                        )
                        .await;
                    }

                    RpcCommand::Context => {
                        let eff_comp = cfg.connection.effective_compaction(&cfg.config);
                        let budget = ContextBudget::for_window_and_wire(
                            cfg.connection.context_window,
                            cfg.connection.wire,
                        )
                        .with_compaction_config(&eff_comp);
                        let mut active = context::active_messages(&chat);
                        context::reapply_existing_pruning_stubs(
                            &mut active,
                            &budget,
                            &chat.prune_state,
                        );
                        let eff_toolset = rpc_effective_toolset(&cfg, plan_mode);
                        let minimal_context = rpc_minimal_context(&cfg, plan_mode);
                        let discovered_skills = if minimal_context {
                            Vec::new()
                        } else {
                            entropy::skills::discover_in_with_trust(
                                Some(&cfg.workspace_root),
                                &entropy::skills::default_global_dirs(),
                                cfg.workspace_trusted,
                            )
                        };
                        let mut prompt_cfg = entropy::PromptConfig::local(
                            &project_name,
                            cfg.workspace_root.clone(),
                            "shell",
                        );
                        prompt_cfg.edits = cfg.capabilities.edits;
                        prompt_cfg.commands = cfg.capabilities.bash;
                        prompt_cfg.subagents = if minimal_context {
                            false
                        } else {
                            cfg.capabilities.subagents && eff_toolset.subagent
                        };
                        prompt_cfg.skills = if minimal_context || !cfg.config.auto_load_skills_enabled() {
                            Vec::new()
                        } else {
                            discovered_skills
                        };
                        prompt_cfg.minimal_context = minimal_context;
                        prompt_cfg.toolset = Some(eff_toolset);
                        if minimal_context && !cfg.sandbox.is_enabled() {
                            prompt_cfg.environment_note = None;
                        }
                        prompt_cfg.idle_background_secs = cfg
                            .config
                            .effective_idle_background_timeout_for_mode(minimal_context)
                            .map(|d| d.as_secs());
                        prompt_cfg.foreground_background_secs = cfg
                            .config
                            .effective_foreground_background_timeout_for_mode(minimal_context)
                            .map(|d| d.as_secs());
                        prompt_cfg.resource_meter = cfg.config.resource_meter_enabled();
                        prompt_cfg.goal = chat.goal.clone();
                        prompt_cfg.trust_project_prompts = cfg.workspace_trusted;
                        prompt_cfg.path_rules = cfg.config.permissions.path_boundary_rules();
                        prompt_cfg.model =
                            (!cfg.connection.model.is_empty()).then(|| cfg.connection.model.clone());
                        let system_val = json!({
                            "role": "system",
                            "content": entropy::prompt::build(&prompt_cfg)
                        });
                        let system_tokens = context::estimate_value_tokens(&system_val);
                        let message_tokens: u64 =
                            active.iter().map(context::estimate_value_tokens).sum();
                        let mcp_tokens: u64 = if minimal_context || !eff_toolset.mcp {
                            0
                        } else {
                            mcp_manager.as_ref().map_or(0, |m| {
                                let n = m.tool_count();
                                if n > entropy::LAZY_MCP_THRESHOLD {
                                    120
                                } else {
                                    (n as u64) * 90
                                }
                            })
                        };
                        let tool_tokens: u64 = eff_toolset.estimated_schema_tokens(
                            cfg.config.edit_mode.unwrap_or_default(),
                            lsp_manager.is_some(),
                        ) as u64
                            + mcp_tokens;
                        let estimated_total = system_tokens + message_tokens + tool_tokens;
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "context_window": budget.context_window,
                                "estimated_total": estimated_total,
                                "system_tokens": system_tokens,
                                "tool_tokens": tool_tokens,
                                "message_tokens": message_tokens,
                                "active_messages": active.len(),
                                "total_messages": chat.messages.len(),
                                "prune_threshold": budget.prune_threshold(),
                                "compact_threshold": budget.compact_threshold(),
                                "pruned_tools": chat.prune_state.pruned_count(),
                                "prune_epoch": chat.prune_state.epoch,
                                "compacted_before_index": chat.compaction.as_ref().map(|c| c.before_index),
                                "mode": if minimal_context { "minimal" } else if plan_mode { "plan" } else { "build" },
                                "minimal_context": minimal_context,
                                "goal": chat.goal,
                                "approvals": approval_policy_label(if sessions.is_auto_allow_session_for_chat(&chat.id) { ApprovalPolicy::Never } else { cfg.approvals }),
                                "sandbox": cfg.sandbox.config_value(),
                            }),
                        )
                        .await;
                    }

                    RpcCommand::Messages { offset, limit } => {
                        let total = chat.messages.len();
                        let start = offset.unwrap_or(0).min(total);
                        let end = limit
                            .map(|l| start.saturating_add(l).min(total))
                            .unwrap_or(total);
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "chat": chat.id,
                                "total": total,
                                "offset": start,
                                "messages": &chat.messages[start..end],
                            }),
                        )
                        .await;
                    }

                    RpcCommand::Sessions => {
                        let list = cfg.store.list(&project_id);
                        write_ok(&writer, req_id, json!({"sessions": list})).await;
                    }

                    RpcCommand::Switch { session } => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before switching sessions").await;
                            continue;
                        }
                        match cfg.store.load(&project_id, &session) {
                            Ok(loaded) => {
                                chat = loaded;
                                let orphaned = cfg
                                    .store
                                    .reconcile_orphaned_subagents_async(&project_id, &chat.id)
                                    .await;
                                checkpoints = cfg.store.load_checkpoints(&project_id, &chat.id);
                                redo_checkpoints.clear();
                                persistent_runner = None;
                                sessions.clear_all_file_trackers();
                                sessions.clear_session_approvals();
                                *metrics_state.lock().unwrap_or_else(|e| e.into_inner()) =
                                    (chat.id.clone(), None, TurnMetrics::default());
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "chat": chat.id,
                                        "title": chat.title,
                                        "message_count": chat.messages.len(),
                                        "checkpoints": checkpoints.len(),
                                        "dangling_tool_calls": chat.active_dangling_tool_calls().len(),
                                        "orphaned_subagents": orphaned,
                                    }),
                                )
                                .await;
                            }
                            Err(e) => write_err(&writer, req_id, format!("couldn't load session: {e:#}")).await,
                        }
                    }

                    RpcCommand::New => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before starting a new session").await;
                            continue;
                        }
                        chat = Chat::new(&project_id);
                        checkpoints.clear();
                        redo_checkpoints.clear();
                        persistent_runner = None;
                        sessions.clear_all_file_trackers();
                        sessions.clear_session_approvals();
                        *metrics_state.lock().unwrap_or_else(|e| e.into_inner()) =
                            (chat.id.clone(), None, TurnMetrics::default());
                        write_ok(&writer, req_id, json!({"chat": chat.id})).await;
                    }

                    RpcCommand::ClearContext => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before clearing context").await;
                            continue;
                        }
                        chat.clear_context();
                        let _ = cfg.store.save(&mut chat);
                        sessions.clear_file_tracker_for_chat(&chat.id);
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "chat": chat.id,
                                "cleared": true,
                                "clear_before_index": chat.clear_before_index,
                                "total_messages": chat.messages.len(),
                            }),
                        )
                        .await;
                    }

                    RpcCommand::SideChat { question, history } => {
                        let q = question.trim().to_string();
                        if q.is_empty() {
                            write_err(&writer, req_id, "`question` cannot be empty").await;
                            continue;
                        }
                        if cfg.connection.missing_required_key()
                            || !cfg.connection.has_native_endpoint()
                        {
                            write_err(&writer, req_id, "model connection is not ready").await;
                            continue;
                        }
                        if spend.is_exhausted() {
                            write_err(&writer, req_id, spend.halt_message()).await;
                            continue;
                        }
                        pending_async_ops += 1;
                        let spend = spend.clone();
                        let endpoint = cfg.connection.endpoint_for_config(&cfg.config);
                        let masker = crate::build_secret_masker(&cfg.config, &endpoint);
                        let chat_snapshot = chat.clone();
                        let writer_side = writer.clone();
                        let done_tx = internal_tx.clone();
                        let chat_id = chat.id.clone();
                        let mut cancel_rx = async_cancel_rx.clone();
                        tokio::spawn(async move {
                            struct SideChatGuard {
                                done_tx: mpsc::UnboundedSender<InternalEvent>,
                                writer: AsyncFrameWriter,
                                req_id: Option<Option<Value>>,
                            }
                            impl Drop for SideChatGuard {
                                fn drop(&mut self) {
                                    if let Some(req_id) = self.req_id.take() {
                                        let w = self.writer.clone();
                                        let done_tx = self.done_tx.clone();
                                        if let Ok(h) = tokio::runtime::Handle::try_current() {
                                            h.spawn(async move {
                                                write_err(
                                                    &w,
                                                    req_id,
                                                    "side_chat task terminated unexpectedly",
                                                )
                                                .await;
                                                let _ = done_tx.send(InternalEvent::AsyncOpDone);
                                            });
                                            return;
                                        }
                                    }
                                    let _ = self.done_tx.send(InternalEvent::AsyncOpDone);
                                }
                            }
                            let mut guard = SideChatGuard {
                                done_tx,
                                writer: writer_side.clone(),
                                req_id: Some(req_id.clone()),
                            };
                            let res = tokio::select! {
                                r = entropy::side_chat_reply_with_usage(&endpoint, &chat_snapshot, &history, &q, Some(&masker)) => Some(r.map(|(answer, usage)| {
                                    spend.record_usage(&endpoint.model, &endpoint.completions_url, Some(usage));
                                    answer
                                })),
                                _ = async {
                                    while !*cancel_rx.borrow() {
                                        if cancel_rx.changed().await.is_err() {
                                            break;
                                        }
                                    }
                                } => None,
                            };
                            guard.req_id = None;
                            match res {
                                None => {
                                    write_err(&writer_side, req_id, "side_chat cancelled").await;
                                }
                                Some(Ok(answer)) => {
                                    write_ok(
                                        &writer_side,
                                        req_id,
                                        json!({
                                            "chat": chat_id,
                                            "answer": answer,
                                        }),
                                    )
                                    .await;
                                }
                                Some(Err(err)) => {
                                    write_err(
                                        &writer_side,
                                        req_id,
                                        format!("side_chat failed: {err:#}"),
                                    )
                                    .await;
                                }
                            }
                        });
                    }

                    RpcCommand::Fork { at } => {
                        if active_turn {
                            write_err(&writer, req_id, "stop the active turn before forking").await;
                            continue;
                        }
                        if chat.messages.is_empty() {
                            write_err(&writer, req_id, "nothing to fork yet").await;
                            continue;
                        }
                        let count = at.unwrap_or(chat.messages.len()).min(chat.messages.len());
                        let mut forked = chat.fork(count);
                        match cfg.store.save(&mut forked) {
                            Ok(()) => {
                                chat = forked;
                                checkpoints.clear();
                                redo_checkpoints.clear();
                                persistent_runner = None;
                                sessions.clear_all_file_trackers();
                                sessions.clear_session_approvals();
                                *metrics_state.lock().unwrap_or_else(|e| e.into_inner()) =
                                    (chat.id.clone(), None, TurnMetrics::default());
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "chat": chat.id,
                                        "title": chat.title,
                                        "parent_id": chat.parent_id,
                                        "forked_at": chat.forked_at,
                                        "message_count": chat.messages.len(),
                                    }),
                                )
                                .await;
                            }
                            Err(e) => write_err(&writer, req_id, format!("fork failed: {e:#}")).await,
                        }
                    }

                    RpcCommand::DeleteSession { session } => {
                        if active_turn && session == chat.id {
                            write_err(&writer, req_id, "stop the active turn before deleting the active session").await;
                            continue;
                        }
                        sessions.stop_and_delete(&session);
                        match cfg.store.delete(&project_id, &session) {
                            Ok(()) => {
                                if session == chat.id {
                                    chat = Chat::new(&project_id);
                                    checkpoints.clear();
                                    redo_checkpoints.clear();
                                    persistent_runner = None;
                                    sessions.clear_all_file_trackers();
                                    sessions.clear_session_approvals();
                                    *metrics_state.lock().unwrap_or_else(|e| e.into_inner()) =
                                        (chat.id.clone(), None, TurnMetrics::default());
                                }
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "deleted": true,
                                        "session": session,
                                        "active_chat": chat.id,
                                    }),
                                )
                                .await;
                            }
                            Err(e) => write_err(&writer, req_id, format!("delete failed: {e:#}")).await,
                        }
                    }

                    RpcCommand::Undo => {
                        if !cfg.capabilities.edits {
                            write_err(&writer, req_id, "undo is disabled when file edits are off (`--no-edits`)").await;
                            continue;
                        }
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before running undo").await;
                            continue;
                        }
                        let Some(ckpt) = checkpoints.pop() else {
                            write_err(&writer, req_id, "no turn checkpoints to undo").await;
                            continue;
                        };
                        match ckpt.restore_with_redo_in(std::slice::from_ref(&cfg.workspace_root)) {
                            Ok((report, redo)) => {
                                redo_checkpoints.push(redo);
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
                                        "redo_available": redo_checkpoints.len(),
                                    }),
                                )
                                .await;
                            }
                            Err(e) => {
                                checkpoints.push(ckpt);
                                write_err(&writer, req_id, format!("undo failed: {e:#}")).await;
                            }
                        }
                    }

                    RpcCommand::Redo => {
                        if !cfg.capabilities.edits {
                            write_err(&writer, req_id, "redo is disabled when file edits are off (`--no-edits`)").await;
                            continue;
                        }
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before running redo").await;
                            continue;
                        }
                        let Some(redo) = redo_checkpoints.pop() else {
                            write_err(&writer, req_id, "no undone turn checkpoints to redo").await;
                            continue;
                        };
                        match redo.restore_with_redo_in(std::slice::from_ref(&cfg.workspace_root)) {
                            Ok((report, undo)) => {
                                checkpoints.push(undo);
                                if checkpoints.len() > crate::state::MAX_PERSISTED_CHECKPOINTS {
                                    let excess =
                                        checkpoints.len() - crate::state::MAX_PERSISTED_CHECKPOINTS;
                                    checkpoints.drain(..excess);
                                }
                                let _ = cfg.store.save_checkpoints(&project_id, &chat.id, &checkpoints);
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "redone": true,
                                        "label": redo.label,
                                        "restored": report.restored.len(),
                                        "removed": report.removed.len(),
                                        "remaining_checkpoints": checkpoints.len(),
                                        "redo_available": redo_checkpoints.len(),
                                    }),
                                )
                                .await;
                            }
                            Err(e) => {
                                redo_checkpoints.push(redo);
                                write_err(&writer, req_id, format!("redo failed: {e:#}")).await;
                            }
                        }
                    }

                    RpcCommand::Rewind { turn_index, restore_files } => {
                        if restore_files && !cfg.capabilities.edits {
                            write_err(&writer, req_id, "rewind with `restore_files` is disabled when file edits are off (`--no-edits`)").await;
                            continue;
                        }
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before rewinding").await;
                            continue;
                        }
                        let target = turn_index.min(chat.messages.len());
                        let mut restored_files = 0usize;
                        let mut removed_files = 0usize;
                        let mut restore_err: Option<String> = None;
                        if restore_files {
                            while checkpoints
                                .last()
                                .is_some_and(|c| c.turn_message_index >= target)
                            {
                                let ckpt = checkpoints.pop().unwrap();
                                match ckpt.restore_in(std::slice::from_ref(&cfg.workspace_root)) {
                                    Ok(rep) => {
                                        restored_files += rep.restored.len();
                                        removed_files += rep.removed.len();
                                    }
                                    Err(e) => {
                                        checkpoints.push(ckpt);
                                        restore_err = Some(format!("rewind restore failed: {e:#}"));
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(err) = restore_err {
                            // Persist remaining checkpoints so disk stays consistent with partial restore.
                            let _ = cfg.store.save_checkpoints(&project_id, &chat.id, &checkpoints);
                            write_err(&writer, req_id, err).await;
                            continue;
                        }
                        let prev_messages = chat.messages.clone();
                        let prev_compaction = chat.compaction.clone();
                        let prev_clear_before = chat.clear_before_index;
                        let prev_prune_state = chat.prune_state.clone();
                        let prev_frozen_prompt = chat.frozen_system_prompt.clone();
                        let prev_last_prompt = chat.last_system_prompt.clone();
                        chat.messages.truncate(target);
                        if chat
                            .compaction
                            .as_ref()
                            .is_some_and(|c| c.before_index > target)
                        {
                            chat.compaction = None;
                        }
                        if chat
                            .clear_before_index
                            .is_some_and(|c| c > target || target == 0)
                        {
                            chat.clear_before_index = None;
                        }
                        chat.prune_state = Default::default();
                        chat.frozen_system_prompt = None;
                        chat.last_system_prompt = None;
                        if let Err(e) = cfg.store.save(&mut chat) {
                            chat.messages = prev_messages;
                            chat.compaction = prev_compaction;
                            chat.clear_before_index = prev_clear_before;
                            chat.prune_state = prev_prune_state;
                            chat.frozen_system_prompt = prev_frozen_prompt;
                            chat.last_system_prompt = prev_last_prompt;
                            if restore_files {
                                let _ = cfg
                                    .store
                                    .save_checkpoints(&project_id, &chat.id, &checkpoints);
                            }
                            write_err(&writer, req_id, format!("rewind save failed: {e:#}")).await;
                            continue;
                        }
                        if !restore_files {
                            checkpoints.retain(|c| c.turn_message_index < target);
                        }
                        redo_checkpoints.clear();
                        persistent_runner = None;
                        sessions.clear_file_tracker_for_chat(&chat.id);
                        let _ = cfg.store.save_checkpoints(&project_id, &chat.id, &checkpoints);
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "rewound": true,
                                "message_count": chat.messages.len(),
                                "restored_files": restored_files,
                                "removed_files": removed_files,
                                "remaining_checkpoints": checkpoints.len(),
                            }),
                        )
                        .await;
                    }

                    RpcCommand::Compact { focus } => {
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before compacting").await;
                            continue;
                        }
                        if !cfg.connection.has_native_endpoint() {
                            write_err(&writer, req_id, "no model connected").await;
                            continue;
                        }
                        let (mut stopped, _steer_rx, _follow_up_rx) =
                            match sessions.begin_turn(&chat.id, &project_id) {
                                Ok(t) => t,
                                Err(e) => {
                                    write_err(&writer, req_id, format!("cannot compact right now: {e:#}")).await;
                                    continue;
                                }
                            };
                        active_turn = true;
                        let store = cfg.store.clone();
                        let endpoint = cfg.connection.endpoint();
                        let compaction_cfg = cfg.connection.effective_compaction(&cfg.config);
                        let mut chat_clone = chat.clone();
                        let chat_id = chat_clone.id.clone();
                        let sessions_for_task = sessions.clone();
                        let internal_tx_for_task = internal_tx.clone();
                        tokio::spawn(async move {
                            struct RpcCompactGuard {
                                sessions: Arc<SessionManager>,
                                chat_id: String,
                                req_id: Option<Value>,
                                internal_tx: Option<mpsc::UnboundedSender<InternalEvent>>,
                            }
                            impl Drop for RpcCompactGuard {
                                fn drop(&mut self) {
                                    if let Some(tx) = self.internal_tx.take() {
                                        self.sessions.end_turn(&self.chat_id);
                                        let _ = tx.send(InternalEvent::CompactFinished {
                                            chat_id: self.chat_id.clone(),
                                            req_id: self.req_id.take(),
                                            updated_chat: None,
                                            result: Err("compaction task terminated unexpectedly".into()),
                                        });
                                    }
                                }
                            }
                            let mut guard = RpcCompactGuard {
                                sessions: sessions_for_task.clone(),
                                chat_id: chat_id.clone(),
                                req_id: req_id.clone(),
                                internal_tx: Some(internal_tx_for_task.clone()),
                            };
                            let compaction_cfg = compaction_cfg.clone();
                            let res = tokio::select! {
                                r = compact_chat_with_config(&store, &endpoint, &mut chat_clone, 4, focus.as_deref(), &compaction_cfg) => {
                                    r.map_err(|e| format!("{e:#}"))
                                }
                                _ = stopped.wait_for(|s| *s) => Err("cancelled".into()),
                            };
                            sessions_for_task.end_turn(&chat_id);
                            guard.internal_tx = None;
                            let updated_chat = res.is_ok().then(|| Box::new(chat_clone));
                            let _ = internal_tx_for_task.send(InternalEvent::CompactFinished {
                                chat_id,
                                req_id,
                                updated_chat,
                                result: res,
                            });
                        });
                    }

                    RpcCommand::SetMode { mode } => {
                        match mode.trim().to_ascii_lowercase().as_str() {
                            "plan" | "read_only" | "readonly" => {
                                plan_mode = true;
                                cfg.capabilities.edits = false;
                                cfg.capabilities.bash = false;
                                sync_rpc_mcp_manager(
                                    &cfg,
                                    plan_mode,
                                    rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                                    &mut mcp_active_configs,
                                    &mut mcp_manager,
                                    &mut mcp_pending,
                                    &mcp_sync_gen,
                                    &internal_tx,
                                );
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "mode": "plan",
                                        "edits": cfg.capabilities.edits,
                                        "bash": cfg.capabilities.bash,
                                    }),
                                )
                                .await;
                            }
                            "build" | "default" => {
                                if !build_capabilities.edits && !build_capabilities.bash {
                                    write_err(
                                        &writer,
                                        req_id,
                                        "cannot switch to `build` mode when edits and bash are both disabled by CLI flags",
                                    )
                                    .await;
                                    continue;
                                }
                                plan_mode = false;
                                cfg.capabilities = build_capabilities;
                                sync_rpc_mcp_manager(
                                    &cfg,
                                    plan_mode,
                                    rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                                    &mut mcp_active_configs,
                                    &mut mcp_manager,
                                    &mut mcp_pending,
                                    &mcp_sync_gen,
                                    &internal_tx,
                                );
                                let minimal_context = rpc_minimal_context(&cfg, plan_mode);
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "mode": if minimal_context { "minimal" } else { "build" },
                                        "minimal_context": minimal_context,
                                        "edits": cfg.capabilities.edits,
                                        "bash": cfg.capabilities.bash,
                                    }),
                                )
                                .await;
                            }
                            other => {
                                write_err(&writer, req_id, format!("unknown mode `{other}` (use `build` or `plan`)")).await;
                            }
                        }
                    }

                    RpcCommand::SetModel { model, context_window, think } => {
                        let trimmed = model.trim();
                        if trimmed.is_empty() {
                            write_err(&writer, req_id, "model cannot be empty").await;
                            continue;
                        }
                        if let Some(t) = think.as_deref() {
                            let Some(parsed) = ReasoningEffort::parse(t) else {
                                write_err(
                                    &writer,
                                    req_id,
                                    format!("unknown think level `{t}` (use auto|off|low|medium|high|xhigh)"),
                                )
                                .await;
                                continue;
                            };
                            cfg.connection.reasoning_effort = parsed;
                        }
                        cfg.connection.model = trimmed.to_string();
                        cfg.connection.context_window = context_window
                            .or_else(|| {
                                cfg.connection
                                    .available_models
                                    .iter()
                                    .find(|m| m.id == trimmed)
                                    .and_then(|m| m.context_window)
                            })
                            .or_else(|| infer_context_window(trimmed))
                            .unwrap_or(cfg.connection.context_window);
                        sync_rpc_mcp_manager(
                            &cfg,
                            plan_mode,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                            &mut mcp_active_configs,
                            &mut mcp_manager,
                            &mut mcp_pending,
                            &mcp_sync_gen,
                            &internal_tx,
                        );
                        write_ok(
                            &writer,
                            req_id,
                            json!({
                                "model": cfg.connection.model,
                                "context_window": cfg.connection.context_window,
                                "think": cfg.connection.reasoning_effort.config_value(),
                            }),
                        )
                        .await;
                    }

                    RpcCommand::SetApprovals { policy } => {
                        match policy.trim().to_ascii_lowercase().as_str() {
                            "commands" => {
                                cfg.approvals = ApprovalPolicy::Commands;
                                sessions.clear_session_approvals();
                            }
                            "everything" => {
                                cfg.approvals = ApprovalPolicy::Everything;
                                sessions.clear_session_approvals();
                            }
                            "never" => {
                                cfg.approvals = ApprovalPolicy::Never;
                                sessions.set_auto_allow_session(true);
                            }
                            other => {
                                write_err(
                                    &writer,
                                    req_id,
                                    format!("unknown approval policy `{other}` (use commands|everything|never)"),
                                )
                                .await;
                                continue;
                            }
                        }
                        write_ok(
                            &writer,
                            req_id,
                            json!({ "approvals": approval_policy_label(cfg.approvals) }),
                        )
                        .await;
                    }

                    RpcCommand::SetSandbox { mode } => {
                        let Some(parsed) = SandboxMode::parse(&mode) else {
                            write_err(
                                &writer,
                                req_id,
                                format!("unknown sandbox mode `{mode}` (use workspace|workspace-net|off)"),
                            )
                            .await;
                            continue;
                        };
                        if parsed.is_enabled()
                            && let Err(err) = entropy::SandboxedShellRunner::check_available_for_mode(parsed)
                        {
                            write_err(&writer, req_id, err).await;
                            continue;
                        }
                        cfg.sandbox = parsed;
                        sync_rpc_mcp_manager(
                            &cfg,
                            plan_mode,
                            rpc_turn_capabilities(&cfg, plan_mode, build_capabilities),
                            &mut mcp_active_configs,
                            &mut mcp_manager,
                            &mut mcp_pending,
                            &mcp_sync_gen,
                            &internal_tx,
                        );
                        write_ok(
                            &writer,
                            req_id,
                            json!({ "sandbox": cfg.sandbox.config_value() }),
                        )
                        .await;
                    }

                    RpcCommand::Skills => {
                        let discovered = entropy::skills::discover_in_with_trust(
                            Some(&cfg.workspace_root),
                            &entropy::skills::default_global_dirs(),
                            cfg.workspace_trusted,
                        );
                        let list: Vec<Value> = discovered
                            .into_iter()
                            .map(|s| {
                                json!({
                                    "name": s.name,
                                    "description": s.description,
                                    "scope": s.scope.label(),
                                    "path": s.path.display().to_string(),
                                })
                            })
                            .collect();
                        write_ok(&writer, req_id, json!({ "skills": list })).await;
                    }

                    RpcCommand::McpStatus => {
                        let resolved = mcp_manager
                            .clone()
                            .or_else(|| mcp_pending.as_ref().and_then(|p| p.ready_manager()));
                        if let Some(mcp) = resolved {
                            write_ok(
                                &writer,
                                req_id,
                                json!({
                                    "servers": mcp.live_statuses(),
                                    "tool_count": mcp.tool_count(),
                                    "resource_count": mcp.resource_count(),
                                    "prompt_count": mcp.prompt_count(),
                                }),
                            )
                            .await;
                        } else {
                            write_ok(
                                &writer,
                                req_id,
                                json!({
                                    "servers": [],
                                    "tool_count": 0,
                                    "resource_count": 0,
                                    "prompt_count": 0,
                                }),
                            )
                            .await;
                        }
                    }

                    RpcCommand::McpResources { server } => {
                        let filter = server.as_deref().map(str::trim).filter(|s| !s.is_empty());
                        let resolved = mcp_manager
                            .clone()
                            .or_else(|| mcp_pending.as_ref().and_then(|p| p.ready_manager()));
                        let resources: Vec<_> = resolved
                            .as_ref()
                            .map(|m| {
                                m.live_resources()
                                    .into_iter()
                                    .filter(|r| filter.is_none_or(|f| r.server == f))
                                    .collect()
                            })
                            .unwrap_or_default();
                        write_ok(&writer, req_id, json!({ "resources": resources })).await;
                    }

                    RpcCommand::McpReadResource { server, uri } => {
                        let mcp_now = mcp_manager.clone();
                        let pending_now = mcp_pending.clone();
                        if mcp_now.is_none() && pending_now.is_none() {
                            write_err(&writer, req_id, "no MCP servers connected").await;
                            continue;
                        }
                        let allowed_servers = crate::filter_allowed_mcp_servers(
                            &cfg.config.mcp,
                            cfg.capabilities,
                            cfg.sandbox,
                        );
                        pending_async_ops += 1;
                        let writer = writer.clone();
                        let done_tx = internal_tx.clone();
                        let mut cancel_rx = async_cancel_rx.clone();
                        tokio::spawn(async move {
                            struct McpAsyncGuard {
                                done_tx: mpsc::UnboundedSender<InternalEvent>,
                                writer: AsyncFrameWriter,
                                req_id: Option<Option<Value>>,
                                op_name: &'static str,
                            }
                            impl Drop for McpAsyncGuard {
                                fn drop(&mut self) {
                                    if let Some(req_id) = self.req_id.take() {
                                        let w = self.writer.clone();
                                        let done_tx = self.done_tx.clone();
                                        let op_name = self.op_name;
                                        if let Ok(h) = tokio::runtime::Handle::try_current() {
                                            h.spawn(async move {
                                                write_err(
                                                    &w,
                                                    req_id,
                                                    format!("{op_name} task terminated unexpectedly"),
                                                )
                                                .await;
                                                let _ = done_tx.send(InternalEvent::AsyncOpDone);
                                            });
                                            return;
                                        }
                                    }
                                    let _ = self.done_tx.send(InternalEvent::AsyncOpDone);
                                }
                            }
                            let mut guard = McpAsyncGuard {
                                done_tx,
                                writer: writer.clone(),
                                req_id: Some(req_id.clone()),
                                op_name: "mcp_read_resource",
                            };
                            let mcp = match mcp_now {
                                Some(m) => Some(m),
                                None => match pending_now {
                                    Some(p) => tokio::select! {
                                        m = p.wait_ready() => m,
                                        _ = async {
                                            while !*cancel_rx.borrow() {
                                                if cancel_rx.changed().await.is_err() {
                                                    break;
                                                }
                                            }
                                        } => {
                                            guard.req_id = None;
                                            write_err(&writer, req_id, "mcp_read_resource cancelled").await;
                                            return;
                                        }
                                    },
                                    None => None,
                                },
                            };
                            let Some(mcp) = mcp else {
                                guard.req_id = None;
                                write_err(&writer, req_id, "no MCP servers connected").await;
                                return;
                            };
                            let live_resources = mcp.live_resources();
                            let matched: Vec<&str> = live_resources
                                .iter()
                                .filter(|r| r.uri == uri)
                                .map(|r| r.server.as_str())
                                .collect();
                            if let Err(err) = check_rpc_mcp_allowed_map(
                                &allowed_servers,
                                &mcp,
                                server.as_deref(),
                                &matched,
                            ) {
                                guard.req_id = None;
                                write_err(&writer, req_id, err).await;
                                return;
                            }
                            let res = tokio::select! {
                                r = mcp.read_resource(server.as_deref(), &uri) => Some(r),
                                _ = async {
                                    while !*cancel_rx.borrow() {
                                        if cancel_rx.changed().await.is_err() {
                                            break;
                                        }
                                    }
                                } => None,
                            };
                            guard.req_id = None;
                            match res {
                                None => write_err(&writer, req_id, "mcp_read_resource cancelled").await,
                                Some(Ok(content)) => {
                                    write_ok(&writer, req_id, json!({ "uri": uri, "content": content })).await
                                }
                                Some(Err(e)) => write_err(&writer, req_id, format!("{e:#}")).await,
                            }
                        });
                    }

                    RpcCommand::McpPrompts { server } => {
                        let filter = server.as_deref().map(str::trim).filter(|s| !s.is_empty());
                        let resolved = mcp_manager
                            .clone()
                            .or_else(|| mcp_pending.as_ref().and_then(|p| p.ready_manager()));
                        let prompts: Vec<_> = resolved
                            .as_ref()
                            .map(|m| {
                                m.live_prompts()
                                    .into_iter()
                                    .filter(|p| filter.is_none_or(|f| p.server == f))
                                    .collect()
                            })
                            .unwrap_or_default();
                        write_ok(&writer, req_id, json!({ "prompts": prompts })).await;
                    }

                    RpcCommand::McpGetPrompt { server, name, arguments } => {
                        let mcp_now = mcp_manager.clone();
                        let pending_now = mcp_pending.clone();
                        if mcp_now.is_none() && pending_now.is_none() {
                            write_err(&writer, req_id, "no MCP servers connected").await;
                            continue;
                        }
                        let allowed_servers = crate::filter_allowed_mcp_servers(
                            &cfg.config.mcp,
                            cfg.capabilities,
                            cfg.sandbox,
                        );
                        let args_obj = if arguments.is_object() { arguments } else { json!({}) };
                        pending_async_ops += 1;
                        let writer = writer.clone();
                        let done_tx = internal_tx.clone();
                        let mut cancel_rx = async_cancel_rx.clone();
                        tokio::spawn(async move {
                            struct McpAsyncGuard {
                                done_tx: mpsc::UnboundedSender<InternalEvent>,
                                writer: AsyncFrameWriter,
                                req_id: Option<Option<Value>>,
                                op_name: &'static str,
                            }
                            impl Drop for McpAsyncGuard {
                                fn drop(&mut self) {
                                    if let Some(req_id) = self.req_id.take() {
                                        let w = self.writer.clone();
                                        let done_tx = self.done_tx.clone();
                                        let op_name = self.op_name;
                                        if let Ok(h) = tokio::runtime::Handle::try_current() {
                                            h.spawn(async move {
                                                write_err(
                                                    &w,
                                                    req_id,
                                                    format!("{op_name} task terminated unexpectedly"),
                                                )
                                                .await;
                                                let _ = done_tx.send(InternalEvent::AsyncOpDone);
                                            });
                                            return;
                                        }
                                    }
                                    let _ = self.done_tx.send(InternalEvent::AsyncOpDone);
                                }
                            }
                            let mut guard = McpAsyncGuard {
                                done_tx,
                                writer: writer.clone(),
                                req_id: Some(req_id.clone()),
                                op_name: "mcp_get_prompt",
                            };
                            let mcp = match mcp_now {
                                Some(m) => Some(m),
                                None => match pending_now {
                                    Some(p) => tokio::select! {
                                        m = p.wait_ready() => m,
                                        _ = async {
                                            while !*cancel_rx.borrow() {
                                                if cancel_rx.changed().await.is_err() {
                                                    break;
                                                }
                                            }
                                        } => {
                                            guard.req_id = None;
                                            write_err(&writer, req_id, "mcp_get_prompt cancelled").await;
                                            return;
                                        }
                                    },
                                    None => None,
                                },
                            };
                            let Some(mcp) = mcp else {
                                guard.req_id = None;
                                write_err(&writer, req_id, "no MCP servers connected").await;
                                return;
                            };
                            let live_prompts = mcp.live_prompts();
                            let matched: Vec<&str> = live_prompts
                                .iter()
                                .filter(|p| p.name == name)
                                .map(|p| p.server.as_str())
                                .collect();
                            if let Err(err) = check_rpc_mcp_allowed_map(
                                &allowed_servers,
                                &mcp,
                                server.as_deref(),
                                &matched,
                            ) {
                                guard.req_id = None;
                                write_err(&writer, req_id, err).await;
                                return;
                            }
                            let res = tokio::select! {
                                r = mcp.get_prompt(server.as_deref(), &name, args_obj) => Some(r),
                                _ = async {
                                    while !*cancel_rx.borrow() {
                                        if cancel_rx.changed().await.is_err() {
                                            break;
                                        }
                                    }
                                } => None,
                            };
                            guard.req_id = None;
                            match res {
                                None => write_err(&writer, req_id, "mcp_get_prompt cancelled").await,
                                Some(Ok(messages)) => {
                                    write_ok(&writer, req_id, json!({ "name": name, "messages": messages })).await
                                }
                                Some(Err(e)) => write_err(&writer, req_id, format!("{e:#}")).await,
                            }
                        });
                    }

                    RpcCommand::Patches => {
                        let patches = list_worktree_patches(&cfg.store, &project_id, &chat.id);
                        write_ok(&writer, req_id, json!({ "patches": patches })).await;
                    }

                    RpcCommand::ApplyPatch { target, three_way } => {
                        if !cfg.capabilities.edits {
                            write_err(&writer, req_id, "apply_patch is disabled when file edits are off (`--no-edits`)").await;
                            continue;
                        }
                        if active_turn {
                            write_err(&writer, req_id, "wait for the active turn before applying a patch").await;
                            continue;
                        }
                        let patches = list_worktree_patches(&cfg.store, &project_id, &chat.id);
                        let target_str = target.as_deref().map(str::trim).unwrap_or("");
                        let Some(chosen) = entropy::resolve_worktree_patch(&patches, target_str) else {
                            write_err(&writer, req_id, "no matching worktree patch found").await;
                            continue;
                        };
                        let path_rules = cfg.config.permissions.path_boundary_rules();
                        match git::apply_patch_file_with_rules(
                            &cfg.workspace_root,
                            &chosen.patch_path,
                            three_way,
                            Some(&path_rules),
                        )
                        .await
                        {
                            Ok(summary) => {
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "applied": true,
                                        "subagent_id": chosen.subagent_id,
                                        "patch_path": chosen.patch_path.display().to_string(),
                                        "three_way": three_way,
                                        "summary": summary,
                                    }),
                                )
                                .await
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
                        }
                    }

                    RpcCommand::DiscardPatch { target } => {
                        let patches = list_worktree_patches(&cfg.store, &project_id, &chat.id);
                        let target_str = target.as_deref().map(str::trim).unwrap_or("");
                        let Some(chosen) = entropy::resolve_worktree_patch(&patches, target_str) else {
                            write_err(&writer, req_id, "no matching worktree patch found").await;
                            continue;
                        };
                        match discard_worktree_patch(&chosen.patch_path) {
                            Ok(removed) => {
                                write_ok(
                                    &writer,
                                    req_id,
                                    json!({
                                        "discarded": removed,
                                        "subagent_id": chosen.subagent_id,
                                        "patch_path": chosen.patch_path.display().to_string(),
                                    }),
                                )
                                .await
                            }
                            Err(e) => write_err(&writer, req_id, format!("{e:#}")).await,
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
                        )
                        .await;
                    }

                    RpcCommand::Quit => {
                        let _ = async_cancel_tx.send(true);
                        sessions.stop_all();
                        write_ok(&writer, req_id, json!({"quitting": true})).await;
                        event_pump.abort();
                        break;
                    }
                }
            }
        }
    }

    sessions.stop_all();
    sessions
        .background_processes()
        .stop_all_and_wait(std::time::Duration::from_secs(2))
        .await;
    let _ = pump_shutdown_tx.send(true);
    if tokio::time::timeout(std::time::Duration::from_millis(200), &mut event_pump)
        .await
        .is_err()
    {
        event_pump.abort();
    }
    drop(event_log);
    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_task).await;
    Ok(())
}

async fn emit_rpc_event(
    ev: &entropy::SequencedEvent,
    last_seq: &mut u64,
    metrics_for_pump: &Arc<Mutex<(String, Option<TurnMetrics>, TurnMetrics)>>,
    deltas_flag: &Arc<AtomicBool>,
    writer: &AsyncFrameWriter,
) -> bool {
    if ev.seq <= *last_seq {
        return true;
    }
    *last_seq = ev.seq;
    if let HarnessEvent::Metrics { chat, metrics } = &ev.event
        && let Ok(mut guard) = metrics_for_pump.lock()
        && guard.0 == *chat
    {
        guard.2.accumulate(metrics);
        guard.1 = Some(metrics.clone());
    }
    if matches!(ev.event, HarnessEvent::Delta { .. }) && !deltas_flag.load(Ordering::Relaxed) {
        return true;
    }
    write_json_line(writer, ev).await || !writer.is_closed()
}

fn rpc_persistent_runner(
    slot: &mut Option<(SandboxMode, Arc<entropy::PersistentShellRunner>)>,
    workspace_root: &Path,
    config: &EntropyConfig,
    sandbox: SandboxMode,
    bash_enabled: bool,
) -> Option<Arc<dyn entropy::CommandRunner>> {
    if !bash_enabled || config.persistent_shell != Some(true) {
        return None;
    }
    if let Some((mode, runner)) = slot
        && *mode == sandbox
    {
        return Some(runner.clone());
    }
    let wrapped = crate::build_persistent_shell_runner(workspace_root, sandbox, config);
    *slot = Some((sandbox, wrapped.clone()));
    Some(wrapped)
}

#[allow(clippy::too_many_arguments)]
fn spawn_rpc_turn(
    project_name: &str,
    project_id: &str,
    cfg: &RpcConfig,
    plan_mode: bool,
    turn_caps: WorkspaceCapabilities,
    post_edit_check: Option<&str>,
    mcp: Option<Arc<McpManager>>,
    pending_mcp: Option<Arc<entropy::PendingMcpProvider>>,
    lsp: Option<Arc<LspManager>>,
    sessions: Arc<SessionManager>,
    event_log: Arc<EventLog>,
    chat: &Chat,
    turn_message_index: usize,
    checkpoint_label: &str,
    internal_tx: mpsc::UnboundedSender<InternalEvent>,
    host_runner: Option<Arc<dyn entropy::CommandRunner>>,
    spend: Arc<entropy::SpendTracker>,
) -> anyhow::Result<()> {
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, project_id)?;
    let checkpoint = Arc::new(CheckpointRecorder::new(
        turn_message_index,
        checkpoint_label,
    ));
    let git_checkpoints_enabled = cfg.config.git_checkpoints_enabled();
    let workspace_root_for_ckpt = cfg.workspace_root.clone();
    let eff_toolset = rpc_toolset_for(cfg, turn_caps, plan_mode);
    let minimal_context =
        !plan_mode && turn_caps.bash && turn_caps.edits && eff_toolset.is_bash_only();
    let discovered_skills = if minimal_context {
        Vec::new()
    } else {
        entropy::skills::discover_in_with_trust(
            Some(&cfg.workspace_root),
            &entropy::skills::default_global_dirs(),
            cfg.workspace_trusted,
        )
    };
    let (ssh_runner, ssh_fs) = match cfg.ssh_target.clone() {
        Some(target) => (
            Some(Arc::new(entropy::SshCommandRunner::new(target.clone()))
                as Arc<dyn entropy::CommandRunner>),
            Some(Arc::new(entropy::SshHostFileSystem::new(
                target,
                cfg.workspace_root.clone(),
            )) as Arc<dyn entropy::HostFileSystem>),
        ),
        None => (None, None),
    };
    let host_overrides = crate::TurnHostOverrides {
        host_fs: ssh_fs,
        runner: ssh_runner.clone().or(host_runner),
        external_runner: ssh_runner.is_some(),
        workspace_trusted: cfg.workspace_trusted,
        goal: chat.goal.clone(),
        pending_mcp,
        minimal_context,
        toolset: Some(eff_toolset),
        chat_id: Some(chat.id.clone()),
        spend: Some(spend),
        plan_mode,
    };
    let mut turn_cfg = match crate::build_turn_config_with_host(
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
        turn_caps,
        Some(sessions.clone()),
        Some(checkpoint.clone()),
        None,
        false,
        host_overrides,
    ) {
        Ok(c) => c,
        Err(e) => {
            sessions.end_turn(&chat.id);
            return Err(e);
        }
    };
    turn_cfg.max_steps = cfg.max_steps.clamp(1, MAX_STEPS * 4);
    turn_cfg.ask_user = eff_toolset.ask_user && !turn_cfg.minimal_context;
    turn_cfg.persistent = cfg.persistent;

    let mut chat_clone = chat.clone();
    let chat_id = chat_clone.id.clone();
    event_log.emit(HarnessEvent::State {
        chat: chat_id.clone(),
        busy: true,
        error: None,
    });

    tokio::spawn(async move {
        struct RpcTurnGuard {
            sessions: Arc<SessionManager>,
            chat_id: String,
            internal_tx: Option<mpsc::UnboundedSender<InternalEvent>>,
        }
        impl Drop for RpcTurnGuard {
            fn drop(&mut self) {
                if let Some(tx) = self.internal_tx.take() {
                    self.sessions.end_turn(&self.chat_id);
                    let _ = tx.send(InternalEvent::TurnFinished {
                        chat_id: self.chat_id.clone(),
                        error: Some("internal error: turn task panicked".into()),
                        checkpoint: None,
                    });
                }
            }
        }
        let mut guard = RpcTurnGuard {
            sessions: sessions.clone(),
            chat_id: chat_id.clone(),
            internal_tx: Some(internal_tx.clone()),
        };
        if git_checkpoints_enabled {
            let ckpt_for_git = Arc::clone(&checkpoint);
            let _ = tokio::task::spawn_blocking(move || {
                ckpt_for_git.capture_git_baseline_in_workspace(&workspace_root_for_ckpt);
            })
            .await;
        }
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
        let finished_ckpt = tokio::task::spawn_blocking(move || checkpoint.take_finish())
            .await
            .ok()
            .flatten();
        guard.internal_tx = None;
        let _ = internal_tx.send(InternalEvent::TurnFinished {
            chat_id,
            error: res.err().map(|e| format!("{e:#}")),
            checkpoint: finished_ckpt,
        });
    });

    Ok(())
}

/// Capabilities RPC turns are built with. Plan mode keeps the Build capabilities so the tool
/// list stays byte-identical across `set_mode` switches (prompt caches survive) and the turn
/// refuses edits, commands and side-effecting calls at call time. `cfg.capabilities` keeps the
/// effective (read-only) view reported to clients and used to gate RPC commands.
fn rpc_turn_capabilities(
    cfg: &RpcConfig,
    plan_mode: bool,
    build_capabilities: WorkspaceCapabilities,
) -> WorkspaceCapabilities {
    if plan_mode {
        WorkspaceCapabilities {
            edits: build_capabilities.edits,
            bash: build_capabilities.bash,
            subagents: cfg.capabilities.subagents,
        }
    } else {
        cfg.capabilities
    }
}

fn rpc_effective_toolset(cfg: &RpcConfig, plan_mode: bool) -> entropy::ToolSet {
    rpc_toolset_for(cfg, cfg.capabilities, plan_mode)
}

/// Toolset for a turn built with `caps`. In Plan mode the base toolset is kept (calls are refused
/// at call time) unless it is bash-only or `caps` is fixed read-only, which narrow to read-only.
fn rpc_toolset_for(
    cfg: &RpcConfig,
    caps: WorkspaceCapabilities,
    plan_mode: bool,
) -> entropy::ToolSet {
    let model = (!cfg.connection.model.trim().is_empty()).then_some(cfg.connection.model.as_str());
    let base = cfg
        .config
        .effective_toolset(cfg.connection.profile.as_deref(), model);
    let mut ts = if plan_mode && (base.is_bash_only() || (!caps.edits && !caps.bash)) {
        base.for_plan_mode()
    } else {
        base
    };
    if !caps.edits {
        ts.write = false;
        ts.edit = false;
        ts.apply_patch = false;
    }
    if !caps.bash {
        ts.bash = false;
    }
    if !caps.subagents {
        ts.subagent = false;
        ts.swarm = false;
    }
    ts
}

fn rpc_minimal_context(cfg: &RpcConfig, plan_mode: bool) -> bool {
    !plan_mode
        && cfg.capabilities.bash
        && cfg.capabilities.edits
        && rpc_effective_toolset(cfg, false).is_bash_only()
}

#[allow(clippy::too_many_arguments)]
fn sync_rpc_mcp_manager(
    cfg: &RpcConfig,
    plan_mode: bool,
    turn_caps: WorkspaceCapabilities,
    active_configs: &mut std::collections::BTreeMap<String, entropy::McpServerConfig>,
    mcp_manager: &mut Option<Arc<McpManager>>,
    mcp_pending: &mut Option<Arc<entropy::PendingMcpProvider>>,
    mcp_sync_gen: &Arc<AtomicU64>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) {
    // Turns use the Build capabilities even in Plan mode (see `rpc_turn_capabilities`), so MCP
    // stays connected across Plan <-> Build; side-effecting MCP calls are refused at call time.
    let eff_toolset = rpc_toolset_for(cfg, turn_caps, plan_mode);
    let minimal_context = rpc_minimal_context(cfg, plan_mode);
    let next = if minimal_context || !eff_toolset.mcp {
        std::collections::BTreeMap::new()
    } else {
        crate::filter_allowed_mcp_servers(&cfg.config.mcp, turn_caps, cfg.sandbox)
    };
    if next == *active_configs {
        return;
    }
    let generation = mcp_sync_gen.fetch_add(1, Ordering::AcqRel) + 1;
    *mcp_manager = None;
    *mcp_pending = None;
    *active_configs = next.clone();
    if !next.is_empty() {
        let workspace_root = cfg.workspace_root.clone();
        let sync_gen = mcp_sync_gen.clone();
        let server_names: Vec<String> = next.keys().cloned().collect();
        let all_http = next.values().all(entropy::McpServerConfig::is_http);
        let (mcp_watch_tx, mcp_watch_rx) = tokio::sync::watch::channel(None);
        *mcp_pending = Some(Arc::new(
            entropy::PendingMcpProvider::new(server_names, mcp_watch_rx).with_all_http(all_http),
        ));
        let stripped_env = entropy::collect_config_secret_env_vars(&cfg.config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let tx = internal_tx.clone();
        tokio::spawn(async move {
            let mgr = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                McpManager::connect_all_with_stripped_env(&next, &workspace_root, &stripped_env),
            )
            .await
            .ok()
            .map(Arc::new);
            if sync_gen.load(Ordering::Acquire) == generation {
                let _ = mcp_watch_tx.send(mgr.clone());
                let _ = tx.send(InternalEvent::McpReady {
                    generation,
                    manager: mgr,
                });
            }
        });
    }
}

#[cfg(test)]
fn check_rpc_mcp_allowed(
    cfg: &RpcConfig,
    mcp: &McpManager,
    explicit_server: Option<&str>,
    matched_servers: &[&str],
) -> Result<(), String> {
    let allowed = crate::filter_allowed_mcp_servers(&cfg.config.mcp, cfg.capabilities, cfg.sandbox);
    check_rpc_mcp_allowed_map(&allowed, mcp, explicit_server, matched_servers)
}

fn check_rpc_mcp_allowed_map(
    allowed: &std::collections::BTreeMap<String, entropy::McpServerConfig>,
    mcp: &McpManager,
    explicit_server: Option<&str>,
    matched_servers: &[&str],
) -> Result<(), String> {
    if allowed.is_empty() {
        return Err("MCP access is disabled by the active mode or sandbox".into());
    }
    let target: Option<String> =
        if let Some(s) = explicit_server.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s.to_string())
        } else {
            match matched_servers {
                [only] => Some((*only).to_string()),
                [] => {
                    let live_statuses = mcp.live_statuses();
                    let enabled: Vec<&str> = live_statuses
                        .iter()
                        .filter(|s| s.error.as_deref() != Some("disabled"))
                        .map(|s| s.name.as_str())
                        .collect();
                    match enabled.as_slice() {
                        [only] => Some((*only).to_string()),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
    if let Some(ref srv) = target
        && !allowed.contains_key(srv)
    {
        return Err(format!(
            "MCP server `{srv}` is disallowed by the active mode or sandbox"
        ));
    }
    Ok(())
}

fn approval_policy_label(policy: ApprovalPolicy) -> &'static str {
    policy.as_str()
}

async fn load_rpc_images_async(
    workspace_root: &Path,
    paths: &[String],
    max_dim: Option<u32>,
) -> anyhow::Result<Vec<ImageAttachment>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let root = workspace_root.to_path_buf();
    let paths_owned = paths.to_vec();
    tokio::task::spawn_blocking(move || load_rpc_images(&root, &paths_owned, max_dim))
        .await
        .map_err(|e| anyhow::anyhow!("image load task failed: {e}"))?
}

fn load_rpc_images(
    workspace_root: &Path,
    paths: &[String],
    max_dim: Option<u32>,
) -> anyhow::Result<Vec<ImageAttachment>> {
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
            ImageAttachment::from_path_with_max_dim(&resolved, max_dim)
                .with_context(|| format!("failed to load image {}", resolved.display()))?,
        );
    }
    Ok(out)
}

async fn write_ok(writer: &AsyncFrameWriter, id: Option<Value>, mut payload: Value) {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("type".into(), json!("response"));
        obj.insert("ok".into(), json!(true));
        if let Some(ref id_val) = id {
            obj.insert("id".into(), id_val.clone());
        }
    }
    if !write_json_line(writer, &payload).await && !writer.is_closed() {
        write_err(writer, id, "internal error: failed to serialize response").await;
    }
}

async fn write_err(writer: &AsyncFrameWriter, id: Option<Value>, error: impl Into<String>) {
    let mut obj = json!({
        "type": "response",
        "ok": false,
        "error": error.into(),
    });
    if let Some(id) = id {
        obj["id"] = id;
    }
    write_json_line(writer, &obj).await;
}

async fn write_json_line<T: serde::Serialize + ?Sized>(
    writer: &AsyncFrameWriter,
    val: &T,
) -> bool {
    writer.send_json(val).await
}

#[cfg(test)]
mod tests;
