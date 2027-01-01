//! Agent Client Protocol (ACP v1) stdio JSON-RPC 2.0 server (`entropy --acp`).
//!
//! Enables editors and orchestrators (Zed, T3 Code, Neovim, JetBrains, etc.) to drive Entropy as
//! a native local-model-first coding agent over newline-delimited JSON-RPC 2.0 on stdin/stdout.
//!
//! Supported client → agent methods:
//! - `initialize` (protocol v1 capability & `agentInfo` handshake, parses `clientCapabilities`)
//! - `authenticate` (no-op; credentials come from local discovery / env / `config.toml`)
//! - `session/new` (creates session with `modes`, `models`, `configOptions`, and optional MCP servers)
//! - `session/load` (restores persisted `Chat` and replays full history including tool calls)
//! - `session/resume` (attaches to a persisted `Chat` without replaying history)
//! - `session/list` (lists persisted sessions for a workspace directory)
//! - `session/fork` (branches an existing session into a new persisted session)
//! - `session/set_mode` (`build` ↔ `plan` with `current_mode_update` + `config_option_update`)
//! - `session/set_model` (switches model & updates inferred context window + `config_option_update`)
//! - `session/set_config_option` (`mode`, `model`, `thought_level`, `approvals`, `sandbox`)
//! - `session/prompt` (text, embedded `resource`, `resource_link`, and base64 `image` blocks;
//!   handles `/plan`, `/build`, `/compact`, `/review`, `/context`, `/undo`, `/continue`, and skills)
//! - `session/cancel` (cancels active turn with `stopReason: "cancelled"`)
//!
//! Supported agent → client messages:
//! - `session/update` notifications (`agent_thought_chunk`, `agent_message_chunk`,
//!   `user_message_chunk`, `tool_call` with `locations`, `tool_call_update` with `diff` blocks,
//!   `usage_update`, `current_mode_update`, `config_option_update`, `session_info_update`,
//!   `available_commands_update`)
//! - `session/request_permission` reverse requests (`allow_once`, `allow_always`, `reject_once`,
//!   with structured `diff` previews for `edit`/`write`)
//! - `fs/read_text_file` & `fs/write_text_file` reverse requests when advertised by `clientCapabilities.fs`
//! - `terminal/create`, `terminal/wait_for_exit`, `terminal/output`, `terminal/kill`, `terminal/release`
//!   reverse requests when advertised by `clientCapabilities.terminal` (and `sandbox == off`)

mod commands;
mod host;
mod sink;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, EntropyConfig, LspManager, MAX_STEPS,
    McpManager, McpServerConfig, ReasoningEffort, SandboxMode, SessionManager, Skill,
    WorkspaceTrustStore, build_user_message, infer_context_window, project_id_for_path, run_turn,
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::sync::{mpsc, oneshot, watch};

use crate::connect::Connection;
use crate::state::WorkspaceCapabilities;
use crate::stdio_writer::{
    AsyncFrameWriter, DEFAULT_WRITER_QUEUE_CAPACITY, wait_transport_closed,
};

use commands::{
    emit_available_commands, expand_acp_init_prompt, expand_acp_skill_prompt,
    parse_acp_prompt_blocks_with_max_dim, try_handle_acp_slash_command,
};
#[cfg(test)]
use commands::parse_acp_prompt_blocks;
use host::{AcpHostFileSystem, AcpTerminalRunner};
use sink::{AcpEventSink, emit_plan_update, replay_chat_history};

const ACP_PROTOCOL_VERSION: u32 = 1;

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const JSONRPC_INTERNAL_ERROR: i64 = -32603;

/// Configuration for running an ACP stdio server.
pub struct AcpConfig {
    pub workspace_root: PathBuf,
    pub store: ChatStore,
    pub connection: Connection,
    pub config: EntropyConfig,
    pub approvals: ApprovalPolicy,
    pub sandbox: SandboxMode,
    pub capabilities: WorkspaceCapabilities,
    pub start_in_plan_mode: bool,
    pub max_steps: usize,
    pub workspace_trusted: bool,
    pub cli_overrides: crate::state::CliConfigOverrides,
}

/// Capabilities advertised by the ACP host client during `initialize`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AcpClientCapabilities {
    pub fs_read_text_file: bool,
    pub fs_write_text_file: bool,
    pub terminal: bool,
}

impl AcpClientCapabilities {
    fn from_params(params: &Value) -> Self {
        let caps = params.get("clientCapabilities");
        let fs = caps.and_then(|c| c.get("fs"));
        Self {
            fs_read_text_file: fs
                .and_then(|f| f.get("readTextFile"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            fs_write_text_file: fs
                .and_then(|f| f.get("writeTextFile"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            terminal: caps
                .and_then(|c| c.get("terminal"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }
}

pub(super) struct AcpSession {
    pub(super) chat: Chat,
    pub(super) cwd: PathBuf,
    pub(super) project_id: String,
    pub(super) project_name: String,
    pub(super) mode: String,
    pub(super) config: EntropyConfig,
    pub(super) connection: Connection,
    pub(super) approvals: ApprovalPolicy,
    pub(super) sandbox: SandboxMode,
    pub(super) base_capabilities: WorkspaceCapabilities,
    pub(super) capabilities: WorkspaceCapabilities,
    /// Per-session `SessionManager` isolating approvals, file tracker, and background processes.
    pub(super) sessions: Arc<SessionManager>,
    pub(super) mcp_candidates: BTreeMap<String, McpServerConfig>,
    pub(super) mcp_active_configs: BTreeMap<String, McpServerConfig>,
    pub(super) mcp_manager: Option<Arc<McpManager>>,
    pub(super) mcp_pending: Option<Arc<entropy::PendingMcpProvider>>,
    pub(super) mcp_seq: u64,
    pub(super) lsp_manager: Option<Arc<LspManager>>,
    pub(super) skills: Vec<Skill>,
    pub(super) client_caps: AcpClientCapabilities,
    pub(super) transport_closed: watch::Receiver<bool>,
    pub(super) redo_checkpoints: Vec<entropy::TurnCheckpoint>,
    pub(super) persistent_runner: Option<(SandboxMode, Arc<entropy::PersistentShellRunner>)>,
    pub(super) active_prompt: Option<ActivePrompt>,
    pub(super) workspace_trusted: bool,
    pub(super) last_used: std::time::Instant,
    /// Per-ACP-session spending tracker (`[budget]` / `--max-cost`) shared with its sub-agents.
    pub(super) spend: Arc<entropy::SpendTracker>,
}

/// Cap on concurrently cached idle ACP sessions to bound LSP/MCP/shell child processes and RAM
/// in long-lived editor integrations.
const MAX_ACP_SESSIONS: usize = 16;

fn spawn_acp_session_cleanup(sess: AcpSession) {
    sess.sessions.stop_all();
    tokio::spawn(async move {
        sess.sessions
            .background_processes()
            .stop_all_and_wait(std::time::Duration::from_secs(2))
            .await;
        drop(sess);
    });
}

fn evict_idle_acp_sessions(acp_sessions: &mut HashMap<String, AcpSession>, keep_id: Option<&str>) {
    while acp_sessions.len() > MAX_ACP_SESSIONS {
        let candidate = acp_sessions
            .iter()
            .filter(|(id, s)| s.active_prompt.is_none() && keep_id != Some(id.as_str()))
            .min_by_key(|(_, s)| s.last_used)
            .map(|(id, _)| id.clone());
        let Some(evict_id) = candidate else {
            break;
        };
        if let Some(old_sess) = acp_sessions.remove(&evict_id) {
            spawn_acp_session_cleanup(old_sess);
        }
    }
}

struct SessionOverrides {
    mode: String,
    connection: Connection,
    approvals: ApprovalPolicy,
    sandbox: SandboxMode,
}

pub(super) fn next_acp_prompt_seq() -> u64 {
    static NEXT_PROMPT_SEQ: AtomicU64 = AtomicU64::new(1);
    NEXT_PROMPT_SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(super) struct ActivePrompt {
    pub(super) seq: u64,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) cancel_tx: watch::Sender<bool>,
}

pub(super) enum InternalEvent {
    PromptFinished {
        session_id: String,
        prompt_seq: u64,
        request_id: Value,
        stop_reason: &'static str,
        error: Option<String>,
        updated_chat: Option<Box<Chat>>,
    },
    McpReady {
        session_id: String,
        seq: u64,
        manager: Option<Arc<McpManager>>,
    },
}

pub(super) type CancelledResultHook = Box<dyn FnOnce(Value) + Send>;
pub(super) type SharedCancelledResultHook = Arc<Mutex<Option<CancelledResultHook>>>;

pub(super) fn invoke_cancelled_result_hook(hook: &SharedCancelledResultHook, val: Value) {
    if let Some(cb) = hook.lock().unwrap_or_else(|e| e.into_inner()).take() {
        cb(val);
    }
}

pub(super) struct PendingClientRequest {
    pub(super) session_id: String,
    pub(super) tx: Option<oneshot::Sender<Result<Value, Value>>>,
    /// Optional cleanup hook invoked when a cancelled in-flight request later receives a
    /// successful host response (e.g. killing a leaked terminal from `terminal/create`).
    pub(super) on_cancelled_result: Option<SharedCancelledResultHook>,
    pub(super) created_at: std::time::Instant,
}

pub(super) type PendingClientRequests = Arc<Mutex<HashMap<u64, PendingClientRequest>>>;

fn cancel_pending_client_requests(pending: &PendingClientRequests, session_id: &str) {
    let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    guard.retain(|_, req| {
        if req.session_id != session_id {
            return req.tx.is_some()
                || now.saturating_duration_since(req.created_at) < host::CANCELLED_HOOK_TTL;
        }
        req.tx.take();
        req.on_cancelled_result.is_some()
            && now.saturating_duration_since(req.created_at) < host::CANCELLED_HOOK_TTL
    });
}

/// Runs the ACP v1 JSON-RPC 2.0 server over process stdin/stdout.
pub async fn run_acp_stdio(cfg: AcpConfig) -> anyhow::Result<()> {
    let reader = BufReader::new(tokio::io::stdin());
    let writer: Box<dyn Write + Send> = Box::new(std::io::stdout());
    Box::pin(run_acp_io(cfg, reader, writer)).await
}

/// Runs the ACP v1 JSON-RPC 2.0 server over arbitrary async reader + writer (used by CLI & tests).
pub async fn run_acp_io<R>(
    cfg: AcpConfig,
    reader: R,
    writer: Box<dyn Write + Send>,
) -> anyhow::Result<()>
where
    R: AsyncBufRead + Unpin,
{
    let pending_client_reqs: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_client_req_id = Arc::new(AtomicU64::new(1));
    let mut client_caps = AcpClientCapabilities::default();

    let mut acp_sessions: HashMap<String, AcpSession> = HashMap::new();
    let (internal_tx, mut internal_rx) = mpsc::unbounded_channel::<InternalEvent>();
    let (transport_closed_tx, transport_closed_rx) = watch::channel(false);
    let (writer, mut writer_closed_rx, writer_task) =
        AsyncFrameWriter::spawn(writer, DEFAULT_WRITER_QUEUE_CAPACITY, transport_closed_tx.clone());

    const MAX_ACP_LINE_BYTES: usize = 96 * 1024 * 1024;
    const MAX_DEFERRED_MSGS_PER_SESSION: usize = 64;
    let mut line_reader = LimitedLineReader::new(reader, MAX_ACP_LINE_BYTES);
    let mut stdin_closed = false;
    // Prompt seq -> session id for every turn task that has not sent `PromptFinished` yet,
    // including turns still winding down after `session/close` removed their session.
    let mut in_flight_prompt_seqs: HashMap<u64, String> = HashMap::new();
    // Client messages for a session id that is being reopened (`session/load`/`resume`) while a
    // turn from before its `session/close` is still stopping. That turn still saves the chat and
    // checkpoints, so the reopen (and everything the client sends after it for that id) waits
    // until it finishes instead of racing it with a second `SessionManager`.
    let mut deferred_msgs: HashMap<String, Vec<(String, Option<Value>, Value)>> = HashMap::new();

    // Dispatches one client message, then records any prompt turn it started as in flight.
    macro_rules! dispatch_client_message {
        ($method:expr, $id:expr, $params:expr) => {{
            Box::pin(handle_client_message(
                $method,
                $id,
                $params,
                &cfg,
                &mut client_caps,
                &mut acp_sessions,
                &writer,
                &pending_client_reqs,
                &next_client_req_id,
                &transport_closed_rx,
                &internal_tx,
            ))
            .await;
            for (sid, sess) in &acp_sessions {
                if let Some(active) = &sess.active_prompt {
                    in_flight_prompt_seqs.insert(active.seq, sid.clone());
                }
            }
        }};
    }

    loop {
        if stdin_closed && in_flight_prompt_seqs.is_empty() {
            break;
        }

        tokio::select! {
            biased;

            _ = wait_transport_closed(&mut writer_closed_rx) => {
                pending_client_reqs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                for (sid, sess) in &acp_sessions {
                    if let Some(active) = &sess.active_prompt {
                        active.cancelled.store(true, Ordering::SeqCst);
                        let _ = active.cancel_tx.send(true);
                        sess.sessions.stop(sid);
                    }
                }
                break;
            }

            Some(ev) = internal_rx.recv() => {
                match ev {
                    InternalEvent::PromptFinished {
                        session_id,
                        prompt_seq,
                        request_id,
                        stop_reason,
                        error,
                        updated_chat,
                    } => {
                        in_flight_prompt_seqs.remove(&prompt_seq);
                        // Only mutate session state and cancel pending client requests if this
                        // completion belongs to the currently active prompt for `session_id`
                        // (a stale completion from a prompt cancelled by `session/close` before
                        // `session/load`/`session/resume` reopened the same ID must not clobber
                        // the new prompt or session chat).
                        let is_current = acp_sessions
                            .get(&session_id)
                            .and_then(|s| s.active_prompt.as_ref())
                            .is_some_and(|a| a.seq == prompt_seq);
                        if is_current {
                            cancel_pending_client_requests(&pending_client_reqs, &session_id);
                            if let Some(sess) = acp_sessions.get_mut(&session_id) {
                                sess.active_prompt = None;
                                if let Some(chat) = updated_chat {
                                    sess.chat = *chat;
                                } else if let Ok(reloaded) =
                                    cfg.store.load(&sess.project_id, &session_id)
                                {
                                    sess.chat = reloaded;
                                }
                            }
                        }
                        if let Some(err) = error {
                            write_rpc_error(&writer, Some(request_id), JSONRPC_INTERNAL_ERROR, &err).await;
                        } else {
                            write_rpc_result(
                                &writer,
                                request_id,
                                json!({ "stopReason": stop_reason }),
                            )
                            .await;
                        }
                        // The last stopping turn for this id is done: replay a deferred reopen
                        // and whatever the client queued behind it, in order.
                        if !in_flight_prompt_seqs.values().any(|sid| *sid == session_id)
                            && let Some(queued) = deferred_msgs.remove(&session_id)
                        {
                            for (method, id, params) in queued {
                                dispatch_client_message!(&method, id, params);
                            }
                        }
                    }
                    InternalEvent::McpReady {
                        session_id,
                        seq,
                        manager,
                    } => {
                        if let Some(sess) = acp_sessions.get_mut(&session_id)
                            && sess.mcp_seq == seq
                        {
                            sess.mcp_manager = manager;
                            sess.mcp_pending = None;
                        }
                    }
                }
            }

            line_res = line_reader.next_line(), if !stdin_closed => {
                match line_res {
                    Err(ReadLineError::Io(_)) | Ok(None) => {
                        stdin_closed = true;
                        // The client is gone; don't reopen sessions or start turns for it.
                        deferred_msgs.clear();
                        let _ = transport_closed_tx.send(true);
                        pending_client_reqs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                        for (sid, sess) in &acp_sessions {
                            if let Some(active) = &sess.active_prompt {
                                active.cancelled.store(true, Ordering::SeqCst);
                                let _ = active.cancel_tx.send(true);
                                sess.sessions.stop(sid);
                            }
                        }
                    }
                    Err(ReadLineError::TooLong) => {
                        write_rpc_error(
                            &writer,
                            None,
                            JSONRPC_PARSE_ERROR,
                            "JSON-RPC frame exceeded maximum size limit",
                        )
                        .await;
                    }
                    Err(ReadLineError::InvalidUtf8) => {
                        write_rpc_error(
                            &writer,
                            None,
                            JSONRPC_PARSE_ERROR,
                            "invalid UTF-8 in JSON-RPC frame",
                        )
                        .await;
                    }
                    Ok(Some(raw)) => {
                        let trimmed = raw.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let msg: Value = match serde_json::from_str(trimmed) {
                            Ok(v) => v,
                            Err(e) => {
                                write_rpc_error(
                                    &writer,
                                    None,
                                    JSONRPC_PARSE_ERROR,
                                    &format!("invalid JSON: {e}"),
                                )
                                .await;
                                continue;
                            }
                        };

                        // 1. Response to an agent-initiated reverse request (e.g. `session/request_permission`).
                        if msg.get("method").and_then(Value::as_str).is_none()
                            && (msg.get("result").is_some() || msg.get("error").is_some())
                        {
                            if let Some(req_id) = msg.get("id").and_then(Value::as_u64)
                                && let Some(pending) = pending_client_reqs
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&req_id)
                            {
                                let err_val = msg.get("error").filter(|v| !v.is_null());
                                if let Some(tx) = pending.tx {
                                    if let Some(err) = err_val {
                                        let _ = tx.send(Err(err.clone()));
                                    } else {
                                        let val = msg.get("result").cloned().unwrap_or(Value::Null);
                                        if let Err(Ok(dropped_val)) = tx.send(Ok(val))
                                            && let Some(ref cleanup) = pending.on_cancelled_result
                                        {
                                            // Caller dropped its receiver before the response arrived:
                                            // run the cancelled-result cleanup hook so host resources don't leak.
                                            invoke_cancelled_result_hook(cleanup, dropped_val);
                                        }
                                    }
                                } else if err_val.is_none()
                                    && let Some(ref cleanup) = pending.on_cancelled_result
                                {
                                    invoke_cancelled_result_hook(
                                        cleanup,
                                        msg.get("result").cloned().unwrap_or(Value::Null),
                                    );
                                }
                            }
                            continue;
                        }

                        // 2. Client request or notification.
                        let Some(method) = msg.get("method").and_then(Value::as_str) else {
                            write_rpc_error(
                                &writer,
                                msg.get("id").cloned(),
                                JSONRPC_INVALID_REQUEST,
                                "missing JSON-RPC `method`",
                            )
                            .await;
                            continue;
                        };
                        let id = msg.get("id").cloned();
                        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

                        if let Some(sid) = params.get("sessionId").and_then(Value::as_str) {
                            let reopening_stopping_session =
                                matches!(method, "session/load" | "session/resume")
                                    && !acp_sessions.contains_key(sid)
                                    && in_flight_prompt_seqs.values().any(|s| s == sid);
                            if reopening_stopping_session || deferred_msgs.contains_key(sid) {
                                let queue = deferred_msgs.entry(sid.to_string()).or_default();
                                if queue.len() >= MAX_DEFERRED_MSGS_PER_SESSION {
                                    write_rpc_error(
                                        &writer,
                                        id,
                                        JSONRPC_INVALID_REQUEST,
                                        "too many requests queued while the session's previous turn stops",
                                    )
                                    .await;
                                } else {
                                    queue.push((method.to_string(), id, params));
                                }
                                continue;
                            }
                        }

                        dispatch_client_message!(method, id, params);
                    }
                }
            }
        }
    }

    // Stop and reap any background child processes across all ACP sessions before exiting.
    for sess in acp_sessions.values() {
        sess.sessions.stop_all();
        sess.sessions
            .background_processes()
            .stop_all_and_wait(std::time::Duration::from_secs(2))
            .await;
    }

    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_task).await;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn handle_client_message(
    method: &str,
    id: Option<Value>,
    params: Value,
    cfg: &AcpConfig,
    client_caps: &mut AcpClientCapabilities,
    acp_sessions: &mut HashMap<String, AcpSession>,
    writer: &AsyncFrameWriter,
    pending_client_reqs: &PendingClientRequests,
    next_client_req_id: &Arc<AtomicU64>,
    transport_closed: &watch::Receiver<bool>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) {
    match method {
        "initialize" => {
            let Some(req_id) = id else { return };
            *client_caps = AcpClientCapabilities::from_params(&params);
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_u64)
                .unwrap_or(ACP_PROTOCOL_VERSION as u64);
            let negotiated = requested.min(ACP_PROTOCOL_VERSION as u64).max(1);
            write_rpc_result(
                writer,
                req_id,
                json!({
                    "protocolVersion": negotiated,
                    "agentCapabilities": {
                        "loadSession": true,
                        "sessionCapabilities": {
                            "list": {},
                            "fork": {},
                            "resume": {},
                            "close": {}
                        },
                        "promptCapabilities": {
                            "image": true,
                            "audio": false,
                            "embeddedContext": true
                        }
                    },
                    "agentInfo": {
                        "name": "entropy",
                        "title": "Entropy",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "authMethods": []
                }),
            )
            .await;
        }

        "authenticate" => {
            if let Some(req_id) = id {
                write_rpc_result(writer, req_id, json!({})).await;
            }
        }

        "session/new" => {
            let Some(req_id) = id else { return };
            let cwd = match resolve_session_cwd(&params, &cfg.workspace_root) {
                Ok(p) => p,
                Err(msg) => {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &msg).await;
                    return;
                }
            };
            let project_id = project_id_for_path(&cwd);
            let project_name = project_name_for(&cwd);
            let mut chat = Chat::new(&project_id);
            if let Err(e) = cfg.store.save(&mut chat) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    &format!("{e:#}"),
                )
                .await;
                return;
            }
            let session_id = chat.id.clone();
            let session = build_acp_session(
                chat,
                cwd,
                project_id,
                project_name,
                &params,
                cfg,
                *client_caps,
                transport_closed.clone(),
                None,
                internal_tx,
            );
            let modes = session_modes_payload(&session);
            let models = session_models_payload(&session);
            let config_options = session_config_options(&session);
            let skills = session.skills.clone();
            acp_sessions.insert(session_id.clone(), session);
            evict_idle_acp_sessions(acp_sessions, Some(&session_id));

            write_rpc_result(
                writer,
                req_id,
                json!({
                    "sessionId": session_id,
                    "modes": modes,
                    "models": models,
                    "configOptions": config_options
                }),
            )
            .await;
            emit_available_commands(writer, &session_id, &skills).await;
        }

        "session/list" => {
            let Some(req_id) = id else { return };
            let cwd = match resolve_session_cwd(&params, &cfg.workspace_root) {
                Ok(p) => p,
                Err(msg) => {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &msg).await;
                    return;
                }
            };
            let cwd_str = cwd.display().to_string();
            let project_id = project_id_for_path(&cwd);
            let sessions: Vec<Value> = cfg
                .store
                .list(&project_id)
                .into_iter()
                .map(|s| {
                    let mut entry = json!({
                        "sessionId": s.id,
                        "cwd": cwd_str,
                        "title": s.title,
                        "updatedAt": format_rfc3339_utc(s.updated),
                    });
                    if let Some(parent) = s.parent_id {
                        entry["_meta"] = json!({
                            "parentSessionId": parent,
                            "forkedAt": s.forked_at,
                            "messageCount": s.message_count
                        });
                    }
                    entry
                })
                .collect();
            write_rpc_result(writer, req_id, json!({ "sessions": sessions })).await;
        }

        "session/load" | "session/resume" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `sessionId`",
                )
                .await;
                return;
            };
            if acp_sessions
                .get(session_id)
                .is_some_and(|s| s.active_prompt.is_some())
            {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_REQUEST,
                    "cannot reload a session while a prompt turn is active",
                )
                .await;
                return;
            }
            let cwd = match resolve_session_cwd(&params, &cfg.workspace_root) {
                Ok(p) => p,
                Err(msg) => {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &msg).await;
                    return;
                }
            };
            let project_id = project_id_for_path(&cwd);
            let project_name = project_name_for(&cwd);
            let chat = match cfg.store.load(&project_id, session_id) {
                Ok(c) => c,
                Err(e) => {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        &format!("session `{session_id}` not found: {e:#}"),
                    )
                    .await;
                    return;
                }
            };
            let session = build_acp_session(
                chat,
                cwd.clone(),
                project_id,
                project_name,
                &params,
                cfg,
                *client_caps,
                transport_closed.clone(),
                None,
                internal_tx,
            );
            let modes = session_modes_payload(&session);
            let models = session_models_payload(&session);
            let config_options = session_config_options(&session);
            let skills = session.skills.clone();
            if method == "session/load" {
                // Replay persisted transcript chunks (including tool calls and tasks) before returning per ACP spec.
                replay_chat_history(writer, session_id, &cwd, &session.chat.messages).await;
                if !session.chat.tasks.is_empty() {
                    emit_plan_update(writer, session_id, &session.chat.tasks).await;
                }
            }
            if let Some(old_sess) = acp_sessions.insert(session_id.to_string(), session) {
                spawn_acp_session_cleanup(old_sess);
            }
            evict_idle_acp_sessions(acp_sessions, Some(session_id));
            emit_available_commands(writer, session_id, &skills).await;
            write_rpc_result(
                writer,
                req_id,
                json!({
                    "modes": modes,
                    "models": models,
                    "configOptions": config_options
                }),
            )
            .await;
        }

        "session/fork" => {
            let Some(req_id) = id else { return };
            let Some(source_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `sessionId`",
                )
                .await;
                return;
            };
            let cwd = if let Some(existing) = acp_sessions.get(source_id) {
                existing.cwd.clone()
            } else {
                match resolve_session_cwd(&params, &cfg.workspace_root) {
                    Ok(p) => p,
                    Err(msg) => {
                        write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &msg).await;
                        return;
                    }
                }
            };
            let project_id = project_id_for_path(&cwd);
            let project_name = project_name_for(&cwd);

            let (source_chat, inherited_state) = if let Some(existing) = acp_sessions.get(source_id) {
                if existing.active_prompt.is_some() {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_REQUEST,
                        "cannot fork session while a prompt turn is active",
                    )
                    .await;
                    return;
                }
                (
                    existing.chat.clone(),
                    Some(SessionOverrides {
                        mode: existing.mode.clone(),
                        connection: existing.connection.clone(),
                        approvals: existing.approvals,
                        sandbox: existing.sandbox,
                    }),
                )
            } else {
                match cfg.store.load(&project_id, source_id) {
                    Ok(c) => (c, None),
                    Err(e) => {
                        write_rpc_error(
                            writer,
                            Some(req_id),
                            JSONRPC_INVALID_PARAMS,
                            &format!("session `{source_id}` not found: {e:#}"),
                        )
                        .await;
                        return;
                    }
                }
            };

            let keep_count = match params.get("atMessageIndex").or_else(|| params.get("at")) {
                None | Some(Value::Null) => source_chat.messages.len(),
                Some(v) => match v.as_u64() {
                    Some(n) => (n as usize).min(source_chat.messages.len()),
                    None => {
                        write_rpc_error(
                            writer,
                            Some(req_id),
                            JSONRPC_INVALID_PARAMS,
                            "`atMessageIndex` must be a non-negative integer",
                        )
                        .await;
                        return;
                    }
                },
            };

            let mut forked_chat = source_chat.fork(keep_count);
            if let Err(e) = cfg.store.save(&mut forked_chat) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    &format!("{e:#}"),
                )
                .await;
                return;
            }
            let forked_id = forked_chat.id.clone();
            let session = build_acp_session(
                forked_chat,
                cwd,
                project_id,
                project_name,
                &params,
                cfg,
                *client_caps,
                transport_closed.clone(),
                inherited_state,
                internal_tx,
            );
            let modes = session_modes_payload(&session);
            let models = session_models_payload(&session);
            let config_options = session_config_options(&session);
            let skills = session.skills.clone();
            acp_sessions.insert(forked_id.clone(), session);
            evict_idle_acp_sessions(acp_sessions, Some(&forked_id));

            write_rpc_result(
                writer,
                req_id,
                json!({
                    "sessionId": forked_id,
                    "modes": modes,
                    "models": models,
                    "configOptions": config_options
                }),
            )
            .await;
            emit_available_commands(writer, &forked_id, &skills).await;
        }

        "session/close" | "session/unload" => {
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                if let Some(req_id) = id {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        "missing `sessionId`",
                    )
                    .await;
                }
                return;
            };
            if let Some(mut sess) = acp_sessions.remove(session_id) {
                if let Some(active) = sess.active_prompt.take() {
                    active.cancelled.store(true, Ordering::SeqCst);
                    let _ = active.cancel_tx.send(true);
                    sess.sessions.stop(session_id);
                }
                cancel_pending_client_requests(pending_client_reqs, session_id);
                spawn_acp_session_cleanup(sess);
            }
            if let Some(req_id) = id {
                write_rpc_result(writer, req_id, json!({})).await;
            }
        }

        "session/set_mode" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `sessionId`",
                )
                .await;
                return;
            };
            let Some(mode_id) = params.get("modeId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `modeId`",
                )
                .await;
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "unknown `sessionId`",
                )
                .await;
                return;
            };
            if !apply_session_mode(sess, mode_id) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    &format!("unsupported mode `{mode_id}` (expected `build` or `plan`)"),
                )
                .await;
                return;
            }
            refresh_acp_mcp(sess, internal_tx);
            emit_session_update(
                writer,
                session_id,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": sess.mode
                }),
            )
            .await;
            emit_config_options_update(writer, session_id, sess).await;
            write_rpc_result(writer, req_id, json!({})).await;
        }

        "session/set_model" | "session/set_config_option" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `sessionId`",
                )
                .await;
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "unknown `sessionId`",
                )
                .await;
                return;
            };
            if method == "session/set_config_option" {
                let Some(config_id) = params.get("configId").and_then(Value::as_str) else {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        "missing `configId`",
                    )
                    .await;
                    return;
                };
                let Some(value) = params.get("value").and_then(Value::as_str) else {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        "missing `value`",
                    )
                    .await;
                    return;
                };
                match config_id {
                    "mode" => {
                        if !apply_session_mode(sess, value) {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                &format!("unsupported mode `{value}`"),
                            )
                            .await;
                            return;
                        }
                        refresh_acp_mcp(sess, internal_tx);
                        emit_session_update(
                            writer,
                            session_id,
                            json!({
                                "sessionUpdate": "current_mode_update",
                                "currentModeId": sess.mode
                            }),
                        )
                        .await;
                    }
                    "model" => {
                        if value.trim().is_empty() {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                "empty `model` value",
                            )
                            .await;
                            return;
                        }
                        apply_session_model(sess, value);
                        refresh_acp_mcp(sess, internal_tx);
                    }
                    "thought_level" | "reasoning_effort" => {
                        let Some(effort) = ReasoningEffort::parse(value) else {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                &format!("unsupported thought_level `{value}` (expected auto|off|low|medium|high|xhigh)"),
                            )
                            .await;
                            return;
                        };
                        sess.connection.reasoning_effort = effort;
                    }
                    "approvals" => {
                        let Some(policy) = parse_approval_policy(value) else {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                &format!("unsupported approvals `{value}` (expected commands|everything|never)"),
                            )
                            .await;
                            return;
                        };
                        sess.approvals = policy;
                        match policy {
                            ApprovalPolicy::Commands | ApprovalPolicy::Everything => {
                                sess.sessions.clear_session_approvals();
                            }
                            ApprovalPolicy::Never => {
                                sess.sessions.set_auto_allow_session(true);
                            }
                        }
                    }
                    "sandbox" => {
                        let Some(mode) = SandboxMode::parse(value) else {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                &format!("unsupported sandbox `{value}` (expected off|workspace|workspace-net)"),
                            )
                            .await;
                            return;
                        };
                        if mode.is_enabled()
                            && let Err(err) = entropy::SandboxedShellRunner::check_available_for_mode(mode)
                        {
                            write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &err)
                                .await;
                            return;
                        }
                        sess.sandbox = mode;
                        refresh_acp_mcp(sess, internal_tx);
                    }
                    other => {
                        write_rpc_error(
                            writer,
                            Some(req_id),
                            JSONRPC_INVALID_PARAMS,
                            &format!("unsupported configId `{other}`"),
                        )
                        .await;
                        return;
                    }
                }
                let options = session_config_options(sess);
                emit_session_update(
                    writer,
                    session_id,
                    json!({
                        "sessionUpdate": "config_option_update",
                        "configOptions": options
                    }),
                )
                .await;
                write_rpc_result(writer, req_id, json!({ "configOptions": options })).await;
                return;
            }

            let Some(model_id) = params
                .get("modelId")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `modelId`",
                )
                .await;
                return;
            };
            apply_session_model(sess, model_id);
            refresh_acp_mcp(sess, internal_tx);
            emit_config_options_update(writer, session_id, sess).await;
            write_rpc_result(writer, req_id, json!({})).await;
        }

        "session/cancel" => {
            if let Some(session_id) = params.get("sessionId").and_then(Value::as_str)
                && let Some(sess) = acp_sessions.get(session_id)
                && let Some(active) = &sess.active_prompt
            {
                active.cancelled.store(true, Ordering::SeqCst);
                let _ = active.cancel_tx.send(true);
                sess.sessions.stop(session_id);
                cancel_pending_client_requests(pending_client_reqs, session_id);
            }
            if let Some(req_id) = id {
                write_rpc_result(writer, req_id, json!({})).await;
            }
        }

        "session/prompt" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `sessionId`",
                )
                .await;
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "unknown `sessionId`",
                )
                .await;
                return;
            };
            if sess.active_prompt.is_some() {
                let is_steer = params
                    .get("_meta")
                    .and_then(|m| m.get("steer"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if is_steer {
                    let Some(blocks) = params.get("prompt").and_then(Value::as_array) else {
                        write_rpc_error(
                            writer,
                            Some(req_id),
                            JSONRPC_INVALID_PARAMS,
                            "missing `prompt` array",
                        )
                        .await;
                        return;
                    };
                    let has_image_block = blocks
                        .iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("image"));
                    let parsed = if has_image_block {
                        let blocks_owned = blocks.to_vec();
                        let max_dim = sess.config.effective_image_max_dimension();
                        tokio::task::spawn_blocking(move || {
                            parse_acp_prompt_blocks_with_max_dim(&blocks_owned, max_dim)
                        })
                        .await
                        .unwrap_or_else(|e| Err(anyhow::anyhow!("image decode task failed: {e}")))
                    } else {
                        parse_acp_prompt_blocks_with_max_dim(
                            blocks,
                            sess.config.effective_image_max_dimension(),
                        )
                    };
                    let (steer_text, steer_images) = match parsed {
                        Ok(p) => p,
                        Err(e) => {
                            write_rpc_error(
                                writer,
                                Some(req_id),
                                JSONRPC_INVALID_PARAMS,
                                &format!("invalid steer prompt blocks: {e:#}"),
                            )
                            .await;
                            return;
                        }
                    };
                    if (!steer_text.trim().is_empty() || !steer_images.is_empty())
                        && sess.sessions.steer(
                            session_id,
                            build_user_message(&steer_text, &steer_images, None),
                        )
                    {
                        write_rpc_result(
                            writer,
                            req_id,
                            json!({
                                "stopReason": "end_turn",
                                "_meta": { "steered": true }
                            }),
                        )
                        .await;
                        return;
                    }
                }
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_REQUEST,
                    "a prompt turn is already running in this session",
                )
                .await;
                return;
            }
            let Some(blocks) = params.get("prompt").and_then(Value::as_array) else {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    "missing `prompt` array",
                )
                .await;
                return;
            };
            sess.last_used = std::time::Instant::now();
            let has_image_block = blocks
                .iter()
                .any(|b| b.get("type").and_then(Value::as_str) == Some("image"));
            let parsed_blocks = if has_image_block {
                let blocks_owned = blocks.to_vec();
                let max_dim = sess.config.effective_image_max_dimension();
                tokio::task::spawn_blocking(move || {
                    parse_acp_prompt_blocks_with_max_dim(&blocks_owned, max_dim)
                })
                .await
                .unwrap_or_else(|e| Err(anyhow::anyhow!("image decode task failed: {e}")))
            } else {
                parse_acp_prompt_blocks_with_max_dim(
                    blocks,
                    sess.config.effective_image_max_dimension(),
                )
            };
            let (mut prompt_text, images) = match parsed_blocks {
                Ok(parsed) => parsed,
                Err(e) => {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        &format!("{e:#}"),
                    )
                    .await;
                    return;
                }
            };
            if prompt_text.trim().is_empty() && images.is_empty() {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "empty prompt").await;
                return;
            }

            // Handle built-in ACP slash commands cleanly without polluting the main turn loop.
            if images.is_empty()
                && try_handle_acp_slash_command(
                    sess,
                    session_id,
                    req_id.clone(),
                    prompt_text.trim(),
                    cfg,
                    writer,
                    pending_client_reqs,
                    next_client_req_id,
                    internal_tx,
                )
                .await
            {
                return;
            }

            // Capture the user-visible prompt text before skill expansion so default session
            // titles reflect what the user asked rather than `<skill name=...>`.
            let raw_prompt_for_title = prompt_text.clone();

            // Expand built-in `/init [focus]` into its AGENTS.md generation prompt (takes precedence
            // over a same-named skill, matching the TUI), else `/skill_name [args]` from SKILL.md.
            let init_edits_allowed = sess.mode != "plan" && sess.capabilities.edits;
            if let Some(expanded) =
                expand_acp_init_prompt(prompt_text.trim(), &sess.cwd, init_edits_allowed)
            {
                match expanded {
                    Ok(expanded) => prompt_text = expanded,
                    Err(msg) => {
                        write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, msg).await;
                        return;
                    }
                }
            } else if let Some(expanded) = expand_acp_skill_prompt(prompt_text.trim(), &sess.skills)
            {
                prompt_text = expanded;
            }

            // Expand special `@` context mentions (`@diff`, `@staged`, `@problems`, `@git:<ref>`).
            if entropy::has_special_at_mentions(&prompt_text) {
                let raw = prompt_text.clone();
                let ws_root = sess.cwd.clone();
                let lsp_opt = sess.lsp_manager.clone();
                let path_rules = sess.config.permissions.path_boundary_rules();
                let ep_opt = sess
                    .connection
                    .is_ready()
                    .then(|| sess.connection.endpoint_for_config(&sess.config));
                let masker = crate::build_config_secret_masker(&sess.config, ep_opt.as_ref());
                if let Ok(expanded) = tokio::task::spawn_blocking(move || {
                    entropy::expand_special_at_mentions_with_rules_and_masker(
                        &raw,
                        &ws_root,
                        lsp_opt.as_deref(),
                        &path_rules,
                        Some(&masker),
                    )
                })
                .await
                {
                    prompt_text = expanded;
                }
            }

            if !sess.connection.is_ready() {
                let msg = sess
                    .connection
                    .startup_warning
                    .clone()
                    .unwrap_or_else(|| {
                        "No model configured. Pass --url/--model or configure a profile.".into()
                    });
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &msg).await;
                return;
            }

            let prev_title = sess.chat.title.clone();
            let title_was_default = prev_title.is_empty() || prev_title == "New chat";
            sess.chat
                .messages
                .push(build_user_message(&prompt_text, &images, None));
            let mut new_title: Option<String> = None;
            if title_was_default {
                let title: String = raw_prompt_for_title
                    .lines()
                    .next()
                    .unwrap_or("Chat")
                    .chars()
                    .take(60)
                    .collect();
                if !title.is_empty() {
                    sess.chat.title = title.clone();
                    new_title = Some(title);
                }
            }
            if let Err(e) = cfg.store.save(&mut sess.chat) {
                sess.chat.messages.pop();
                sess.chat.title = prev_title;
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    &format!("{e:#}"),
                )
                .await;
                return;
            }

            let turn_index = sess.chat.messages.len().saturating_sub(1);
            let launched = spawn_acp_turn(
                sess,
                session_id,
                req_id,
                turn_index,
                &raw_prompt_for_title,
                cfg,
                writer,
                pending_client_reqs,
                next_client_req_id,
                internal_tx,
            )
            .await;
            if !launched {
                sess.chat.messages.pop();
                sess.chat.title = prev_title;
                let _ = cfg.store.save(&mut sess.chat);
                return;
            }
            if let Some(title) = new_title {
                emit_session_update(
                    writer,
                    session_id,
                    json!({
                        "sessionUpdate": "session_info_update",
                        "title": title
                    }),
                )
                .await;
            }
        }

        other => {
            if let Some(req_id) = id {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_METHOD_NOT_FOUND,
                    &format!("method `{other}` not implemented"),
                )
                .await;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn spawn_acp_turn(
    sess: &mut AcpSession,
    session_id: &str,
    req_id: Value,
    turn_index: usize,
    checkpoint_label: &str,
    cfg: &AcpConfig,
    writer: &AsyncFrameWriter,
    pending_client_reqs: &PendingClientRequests,
    next_client_req_id: &Arc<AtomicU64>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) -> bool {
    let sessions_mgr = sess.sessions.clone();
    let (stopped, steer_rx, follow_up_rx) =
        match sessions_mgr.begin_turn(&sess.chat.id, &sess.project_id) {
            Ok(t) => t,
            Err(e) => {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INTERNAL_ERROR,
                    &format!("{e:#}"),
                )
                .await;
                return false;
            }
        };

    let checkpoint = Arc::new(if sess.config.git_checkpoints_enabled() {
        let cwd_for_ckpt = sess.cwd.clone();
        let label_owned = checkpoint_label.to_string();
        tokio::task::spawn_blocking(move || {
            CheckpointRecorder::new_in_workspace(turn_index, label_owned, &cwd_for_ckpt)
        })
        .await
        .unwrap_or_else(|_| CheckpointRecorder::new(turn_index, checkpoint_label))
    } else {
        CheckpointRecorder::new(turn_index, checkpoint_label)
    });
    let in_plan = sess.mode == "plan";
    let turn_caps = acp_turn_capabilities(sess);
    let turn_toolset = acp_effective_toolset(&sess.config, &sess.connection, turn_caps, in_plan);
    let use_acp_terminal =
        sess.client_caps.terminal && sess.sandbox == SandboxMode::Off && turn_caps.bash;
    let host_overrides = crate::TurnHostOverrides {
        host_fs: (sess.client_caps.fs_read_text_file || sess.client_caps.fs_write_text_file)
            .then(|| {
                Arc::new(AcpHostFileSystem::new(
                    session_id.to_string(),
                    sess.cwd.clone(),
                    writer.clone(),
                    pending_client_reqs.clone(),
                    next_client_req_id.clone(),
                    sess.transport_closed.clone(),
                    stopped.clone(),
                    sess.client_caps.fs_read_text_file,
                    sess.client_caps.fs_write_text_file,
                )) as Arc<dyn entropy::HostFileSystem>
            }),
        runner: if use_acp_terminal {
            Some(Arc::new(AcpTerminalRunner::new(
                session_id.to_string(),
                sess.cwd.clone(),
                writer.clone(),
                pending_client_reqs.clone(),
                next_client_req_id.clone(),
                sess.transport_closed.clone(),
            )) as Arc<dyn entropy::CommandRunner>)
        } else if sess.config.persistent_shell == Some(true) && turn_caps.bash {
            let runner = if let Some((mode, r)) = &sess.persistent_runner
                && *mode == sess.sandbox
            {
                r.clone()
            } else {
                let wrapped =
                    crate::build_persistent_shell_runner(&sess.cwd, sess.sandbox, &sess.config);
                sess.persistent_runner = Some((sess.sandbox, wrapped.clone()));
                wrapped
            };
            Some(runner as Arc<dyn entropy::CommandRunner>)
        } else {
            None
        },
        external_runner: use_acp_terminal,
        workspace_trusted: sess.workspace_trusted,
        goal: sess.chat.goal.clone(),
        pending_mcp: sess.mcp_pending.clone(),
        minimal_context: !in_plan
            && turn_toolset.is_bash_only()
            && turn_caps.bash
            && turn_caps.edits,
        toolset: Some(turn_toolset),
        chat_id: Some(sess.chat.id.clone()),
        spend: Some(sess.spend.clone()),
        plan_mode: in_plan,
    };
    let mut turn_cfg = match crate::build_turn_config_with_host(
        &sess.project_name,
        &sess.project_id,
        &sess.cwd,
        cfg.store.clone(),
        &sess.connection,
        &sess.config,
        sess.config.post_edit_check.as_deref(),
        sess.mcp_manager.clone(),
        sess.lsp_manager.clone(),
        &sess.skills,
        sess.approvals,
        sess.sandbox,
        turn_caps,
        Some(sessions_mgr.clone()),
        Some(checkpoint.clone()),
        None,
        false,
        host_overrides,
    ) {
        Ok(c) => c,
        Err(e) => {
            sessions_mgr.end_turn(&sess.chat.id);
            write_rpc_error(
                writer,
                Some(req_id),
                JSONRPC_INTERNAL_ERROR,
                &format!("{e:#}"),
            )
            .await;
            return false;
        }
    };
    turn_cfg.max_steps = cfg.max_steps.clamp(1, MAX_STEPS * 4);
    turn_cfg.persistent = cfg.cli_overrides.persistent;

    let prompt_seq = next_acp_prompt_seq();
    let cancelled = Arc::new(AtomicBool::new(false));
    let (cancel_tx, _cancel_rx) = watch::channel(false);
    // Starting a new turn invalidates any earlier undone checkpoints.
    sess.redo_checkpoints.clear();
    sess.active_prompt = Some(ActivePrompt {
        seq: prompt_seq,
        cancelled: cancelled.clone(),
        cancel_tx,
    });

    let (sink, sink_flusher) = AcpEventSink::new(
        session_id.to_string(),
        sess.cwd.clone(),
        writer.clone(),
        sessions_mgr.clone(),
        pending_client_reqs.clone(),
        next_client_req_id.clone(),
        cancelled.clone(),
    );
    let sink = Arc::new(sink.with_path_rules(sess.config.permissions.path_boundary_rules()));

    let mut chat_clone = sess.chat.clone();
    let sid = session_id.to_string();
    let store = cfg.store.clone();
    let project_id = sess.project_id.clone();
    let sessions_for_task = sessions_mgr.clone();
    let internal_tx = internal_tx.clone();
    let spend_for_task = sess.spend.clone();
    let halts_before = spend_for_task.halts();
    let budget_writer = writer.clone();

    tokio::spawn(async move {
        struct PanicCleanupGuard {
            sessions: Arc<SessionManager>,
            session_id: String,
            prompt_seq: u64,
            request_id: Option<Value>,
            internal_tx: mpsc::UnboundedSender<InternalEvent>,
        }
        impl Drop for PanicCleanupGuard {
            fn drop(&mut self) {
                if let Some(request_id) = self.request_id.take() {
                    self.sessions.end_turn(&self.session_id);
                    let _ = self.internal_tx.send(InternalEvent::PromptFinished {
                        session_id: self.session_id.clone(),
                        prompt_seq: self.prompt_seq,
                        request_id,
                        stop_reason: "end_turn",
                        error: Some("internal error: turn task panicked".into()),
                        updated_chat: None,
                    });
                }
            }
        }
        let mut panic_guard = PanicCleanupGuard {
            sessions: sessions_for_task.clone(),
            session_id: sid.clone(),
            prompt_seq,
            request_id: Some(req_id.clone()),
            internal_tx: internal_tx.clone(),
        };

        let res = run_turn(
            &sessions_for_task,
            sink,
            turn_cfg,
            &mut chat_clone,
            stopped,
            steer_rx,
            follow_up_rx,
        )
        .await;
        // `sink` has been moved into and dropped by `run_turn`; wait for all durable ACP
        // updates (`tool_call_update`, trailing chunks, `plan`) to flush in FIFO order before
        // returning `session/prompt`.
        let _ = sink_flusher.await;
        if spend_for_task.halts() > halts_before {
            // ACP hosts do not render engine notices; surface the spending-cap stop as text.
            let text = format!("\n\n{}", spend_for_task.halt_message());
            emit_text_chunk(&budget_writer, &sid, "agent_message_chunk", &text).await;
        }
        sessions_for_task.end_turn(&sid);
        let finished_ckpt = tokio::task::spawn_blocking(move || checkpoint.take_finish())
            .await
            .ok()
            .flatten();
        if let Some(ckpt) = finished_ckpt {
            let mut existing = store.load_checkpoints(&project_id, &sid);
            existing.push(ckpt);
            if existing.len() > crate::state::MAX_PERSISTED_CHECKPOINTS {
                let excess = existing.len() - crate::state::MAX_PERSISTED_CHECKPOINTS;
                existing.drain(..excess);
            }
            let _ = store.save_checkpoints(&project_id, &sid, &existing);
        }
        let was_cancelled = cancelled.load(Ordering::SeqCst);
        let (stop_reason, error) = match res {
            Ok(()) if was_cancelled => ("cancelled", None),
            Ok(()) => ("end_turn", None),
            Err(_) if was_cancelled => ("cancelled", None),
            Err(e) => {
                let msg = format!("{e:#}");
                if is_step_limit_error(&msg) {
                    ("max_turn_requests", None)
                } else {
                    ("end_turn", Some(msg))
                }
            }
        };
        panic_guard.request_id = None;
        let _ = internal_tx.send(InternalEvent::PromptFinished {
            session_id: sid,
            prompt_seq,
            request_id: req_id,
            stop_reason,
            error,
            updated_chat: Some(Box::new(chat_clone)),
        });
    });
    true
}

fn is_step_limit_error(msg: &str) -> bool {
    msg.contains("steps without finishing") || msg.contains("step limit reached")
}

fn stricter_approval_policy(a: ApprovalPolicy, b: ApprovalPolicy) -> ApprovalPolicy {
    let rank = |p: ApprovalPolicy| match p {
        ApprovalPolicy::Never => 0u8,
        ApprovalPolicy::Commands => 1,
        ApprovalPolicy::Everything => 2,
    };
    if rank(a) >= rank(b) { a } else { b }
}

fn stricter_sandbox_mode(a: SandboxMode, b: SandboxMode) -> SandboxMode {
    let rank = |s: SandboxMode| match s {
        SandboxMode::Off => 0u8,
        SandboxMode::WorkspaceNet => 1,
        SandboxMode::Workspace => 2,
    };
    if rank(a) >= rank(b) { a } else { b }
}

fn next_acp_mcp_seq() -> u64 {
    static ACP_MCP_SEQ: AtomicU64 = AtomicU64::new(1);
    ACP_MCP_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Capabilities a session's turns are built with. Plan mode keeps the Build capabilities so the
/// tool list stays byte-identical across Plan ↔ Build (prompt caches survive the switch) and the
/// turn refuses edits, commands and side-effecting calls at call time instead.
/// `sess.capabilities` keeps the effective (read-only) view used to gate slash commands.
pub(super) fn acp_turn_capabilities(sess: &AcpSession) -> WorkspaceCapabilities {
    if sess.mode == "plan" {
        WorkspaceCapabilities {
            edits: sess.base_capabilities.edits,
            bash: sess.base_capabilities.bash,
            subagents: sess.capabilities.subagents,
        }
    } else {
        sess.capabilities
    }
}

/// Toolset for a turn built with `caps`. In Plan mode the base toolset is kept as-is (calls are
/// refused at call time) unless it is bash-only or `caps` is fixed read-only, which narrow to
/// read-only tools.
pub(super) fn acp_effective_toolset(
    config: &EntropyConfig,
    connection: &Connection,
    caps: WorkspaceCapabilities,
    in_plan: bool,
) -> entropy::ToolSet {
    let model = (!connection.model.trim().is_empty()).then_some(connection.model.as_str());
    let base = config.effective_toolset(connection.profile.as_deref(), model);
    let mut ts = if in_plan && (base.is_bash_only() || (!caps.edits && !caps.bash)) {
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

pub(super) fn refresh_acp_mcp(
    sess: &mut AcpSession,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) {
    let in_plan = sess.mode == "plan";
    let caps = acp_turn_capabilities(sess);
    let eff_ts = acp_effective_toolset(&sess.config, &sess.connection, caps, in_plan);
    let minimal_context = !in_plan && caps.bash && caps.edits && eff_ts.is_bash_only();
    let next_allowed: BTreeMap<String, McpServerConfig> = if minimal_context || !eff_ts.mcp {
        BTreeMap::new()
    } else {
        sess.mcp_candidates
            .iter()
            .filter(|(_, srv)| {
                acp_mcp_server_allowed(srv, !caps.edits && !caps.bash, caps.bash, sess.sandbox)
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };
    if next_allowed == sess.mcp_active_configs {
        return;
    }
    sess.mcp_seq = next_acp_mcp_seq();
    sess.mcp_manager = None;
    sess.mcp_pending = None;
    sess.mcp_active_configs = next_allowed.clone();
    if !next_allowed.is_empty() {
        let sid = sess.chat.id.clone();
        let mcp_cwd = sess.cwd.clone();
        let seq = sess.mcp_seq;
        let server_names: Vec<String> = next_allowed.keys().cloned().collect();
        let all_http = next_allowed.values().all(McpServerConfig::is_http);
        let (mcp_watch_tx, mcp_watch_rx) = tokio::sync::watch::channel(None);
        sess.mcp_pending = Some(Arc::new(
            entropy::PendingMcpProvider::new(server_names, mcp_watch_rx).with_all_http(all_http),
        ));
        let stripped_env = entropy::collect_config_secret_env_vars(&sess.config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let tx = internal_tx.clone();
        tokio::spawn(async move {
            let mgr = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                McpManager::connect_all_with_stripped_env(&next_allowed, &mcp_cwd, &stripped_env),
            )
            .await
            .ok()
            .map(Arc::new);
            let _ = mcp_watch_tx.send(mgr.clone());
            let _ = tx.send(InternalEvent::McpReady {
                session_id: sid,
                seq,
                manager: mgr,
            });
        });
    }
}

/// `read_only` is a fixed read-only session (no edits and no bash): MCP tools may have side
/// effects, so none connect. Plan mode passes its Build capabilities and connects normally; its
/// side-effecting MCP calls are refused at call time.
fn acp_mcp_server_allowed(
    srv: &McpServerConfig,
    read_only: bool,
    bash_enabled: bool,
    sandbox: SandboxMode,
) -> bool {
    if read_only {
        return false;
    }
    if srv.is_http() {
        sandbox.allows_network()
    } else {
        bash_enabled && !sandbox.is_enabled()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_acp_session(
    chat: Chat,
    cwd: PathBuf,
    project_id: String,
    project_name: String,
    params: &Value,
    cfg: &AcpConfig,
    client_caps: AcpClientCapabilities,
    transport_closed: watch::Receiver<bool>,
    overrides: Option<SessionOverrides>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) -> AcpSession {
    let same_workspace = {
        let ws_canon = std::fs::canonicalize(&cfg.workspace_root)
            .unwrap_or_else(|_| cfg.workspace_root.clone());
        let cwd_canon = std::fs::canonicalize(&cwd).unwrap_or_else(|_| cwd.clone());
        cwd_canon == ws_canon
    };
    let (session_config, default_approvals, default_sandbox, workspace_trusted) = if same_workspace {
        (
            cfg.config.clone(),
            cfg.approvals,
            cfg.sandbox,
            cfg.workspace_trusted,
        )
    } else {
        // Reload config fail-closed for a different workspace cwd so trusted settings
        // from the startup workspace never bleed into an untrusted directory, while never
        // allowing a reloaded config to weaken stricter CLI `--approvals` or `--sandbox` flags.
        let trust_store_path = WorkspaceTrustStore::default_path();
        let loaded =
            EntropyConfig::load_with_trust(Some(&cwd), trust_store_path.as_deref(), false);
        let mut eff_cfg = loaded.config;
        cfg.cli_overrides.apply(&mut eff_cfg);
        let eff_model = (!cfg.connection.model.trim().is_empty())
            .then_some(cfg.connection.model.as_str());
        let eff_minimal = cfg.cli_overrides.minimal_context
            || eff_cfg
                .effective_toolset(cfg.connection.profile.as_deref(), eff_model)
                .is_bash_only();
        let eff_approvals = if let Some(cli_pol) = cfg.cli_overrides.approvals {
            cli_pol
        } else if eff_minimal {
            match eff_cfg.approval_policy() {
                Some(explicit) => stricter_approval_policy(explicit, cfg.approvals),
                None => cfg.approvals,
            }
        } else {
            stricter_approval_policy(
                eff_cfg.approval_policy().unwrap_or(ApprovalPolicy::Commands),
                cfg.approvals,
            )
        };
        let eff_sandbox = if let Some(cli_sb) = cfg.cli_overrides.sandbox {
            cli_sb
        } else {
            stricter_sandbox_mode(
                eff_cfg.sandbox_mode().unwrap_or(SandboxMode::Off),
                cfg.sandbox,
            )
        };
        let trusted = matches!(loaded.trust, entropy::WorkspaceTrustStatus::Trusted { .. });
        (eff_cfg, eff_approvals, eff_sandbox, trusted)
    };

    let (initial_mode, connection, approvals, sandbox) = match overrides {
        Some(ov) => {
            let mode = if ov.mode == "build" && (cfg.capabilities.edits || cfg.capabilities.bash) {
                "build".to_string()
            } else {
                "plan".to_string()
            };
            (mode, ov.connection, ov.approvals, ov.sandbox)
        }
        None => {
            let default_plan =
                cfg.start_in_plan_mode || (!cfg.capabilities.edits && !cfg.capabilities.bash);
            let mut conn = cfg.connection.clone();
            if !same_workspace {
                // Refresh endpoint override fields from the target workspace's reloaded config
                // so startup-workspace trusted overrides never bleed into another (possibly
                // untrusted) cwd, and safe/trusted target-cwd overrides take effect.
                conn.apply_config_overrides(
                    &session_config,
                    cfg.cli_overrides.stream_idle_timeout_secs,
                    false,
                    false,
                );
            }
            (
                if default_plan {
                    "plan".to_string()
                } else {
                    "build".to_string()
                },
                conn,
                default_approvals,
                default_sandbox,
            )
        }
    };
    let in_plan = initial_mode == "plan";
    let active_caps = if in_plan {
        WorkspaceCapabilities {
            edits: false,
            bash: false,
            subagents: cfg.capabilities.subagents,
        }
    } else {
        cfg.capabilities
    };

    let mut mcp_candidates: BTreeMap<String, McpServerConfig> = session_config.mcp.clone();
    if let Some(arr) = params.get("mcpServers").and_then(Value::as_array) {
        for (idx, item) in arr.iter().take(16).enumerate() {
            if let Some((name, srv)) = parse_acp_mcp_server(item, idx) {
                // Never let client-supplied `mcpServers` overwrite configured servers.
                if mcp_candidates.contains_key(&name) {
                    continue;
                }
                mcp_candidates.insert(name, srv);
            }
        }
    }
    // Turns (and therefore MCP) use the Build capabilities even in Plan mode; see
    // `acp_turn_capabilities`.
    let turn_caps = WorkspaceCapabilities {
        subagents: active_caps.subagents,
        ..cfg.capabilities
    };
    let initial_ts = acp_effective_toolset(&session_config, &connection, turn_caps, in_plan);
    let initial_minimal =
        !in_plan && turn_caps.bash && turn_caps.edits && initial_ts.is_bash_only();
    let read_only_caps = !turn_caps.edits && !turn_caps.bash;
    let mcp_configs: BTreeMap<String, McpServerConfig> = if initial_minimal || !initial_ts.mcp {
        BTreeMap::new()
    } else {
        mcp_candidates
            .iter()
            .filter(|(_, srv)| acp_mcp_server_allowed(srv, read_only_caps, turn_caps.bash, sandbox))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };
    let mcp_seq = next_acp_mcp_seq();
    let mcp_pending = if !mcp_configs.is_empty() {
        let sid = chat.id.clone();
        let mcp_cwd = cwd.clone();
        let tx = internal_tx.clone();
        let connect_configs = mcp_configs.clone();
        let server_names: Vec<String> = mcp_configs.keys().cloned().collect();
        let all_http = mcp_configs.values().all(McpServerConfig::is_http);
        let (mcp_watch_tx, mcp_watch_rx) = tokio::sync::watch::channel(None);
        let pending = Arc::new(
            entropy::PendingMcpProvider::new(server_names, mcp_watch_rx).with_all_http(all_http),
        );
        let stripped_env = entropy::collect_config_secret_env_vars(&session_config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        tokio::spawn(async move {
            let mgr = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                McpManager::connect_all_with_stripped_env(
                    &connect_configs,
                    &mcp_cwd,
                    &stripped_env,
                ),
            )
            .await
            .ok()
            .map(Arc::new);
            let _ = mcp_watch_tx.send(mgr.clone());
            let _ = tx.send(InternalEvent::McpReady {
                session_id: sid,
                seq: mcp_seq,
                manager: mgr,
            });
        });
        Some(pending)
    } else {
        None
    };

    let lsp_auto = entropy::is_lsp_post_edit_mode(session_config.post_edit_check.as_deref());
    let lsp_stripped_env = entropy::collect_config_secret_env_vars(&session_config);
    entropy::register_process_stripped_env_vars(&lsp_stripped_env);
    let lsp_manager = if initial_minimal || !initial_ts.lsp || !workspace_trusted {
        None
    } else if lsp_auto || !session_config.lsp.is_empty() {
        let mgr = LspManager::new(&cwd, session_config.lsp.clone(), lsp_auto)
            .with_stripped_env(lsp_stripped_env);
        mgr.is_active().then(|| Arc::new(mgr))
    } else {
        None
    };

    let skills = if initial_minimal {
        Vec::new()
    } else {
        entropy::skills::discover_in_with_trust(
            Some(&cwd),
            &entropy::skills::default_global_dirs(),
            workspace_trusted,
        )
    };

    let spend = Arc::new(entropy::SpendTracker::from_config(&session_config));
    AcpSession {
        spend,
        chat,
        cwd,
        project_id,
        project_name,
        mode: initial_mode,
        config: session_config,
        connection,
        approvals,
        sandbox,
        base_capabilities: cfg.capabilities,
        capabilities: active_caps,
        sessions: Arc::new(SessionManager::new()),
        mcp_candidates,
        mcp_active_configs: mcp_configs,
        mcp_manager: None,
        mcp_pending,
        mcp_seq,
        lsp_manager,
        skills,
        client_caps,
        transport_closed,
        redo_checkpoints: Vec::new(),
        persistent_runner: None,
        active_prompt: None,
        workspace_trusted,
        last_used: std::time::Instant::now(),
    }
}

fn parse_acp_mcp_server(item: &Value, idx: usize) -> Option<(String, McpServerConfig)> {
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("acp_mcp_{idx}"));

    if let Some(url) = item
        .get("url")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let mut headers = BTreeMap::new();
        if let Some(hdrs) = item.get("headers").and_then(Value::as_array) {
            for h in hdrs {
                if let (Some(k), Some(v)) = (h["name"].as_str(), h["value"].as_str()) {
                    headers.insert(k.to_string(), v.to_string());
                }
            }
        }
        return Some((
            name,
            McpServerConfig {
                command: String::new(),
                args: Vec::new(),
                env: BTreeMap::new(),
                url: Some(url.to_string()),
                headers,
                bearer_token: None,
                bearer_token_env: None,
                protocol: item
                    .get("protocol")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                oauth: None,
                trust_readonly_hints: false,
                disabled_tools: Vec::new(),
                enabled: true,
            },
        ));
    }

    let command = item.get("command").and_then(Value::as_str)?.trim();
    if command.is_empty() {
        return None;
    }
    let args = item
        .get("args")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut env = BTreeMap::new();
    if let Some(env_arr) = item.get("env").and_then(Value::as_array) {
        for e in env_arr {
            if let (Some(k), Some(v)) = (e["name"].as_str(), e["value"].as_str()) {
                env.insert(k.to_string(), v.to_string());
            }
        }
    }
    Some((
        name,
        McpServerConfig {
            command: command.to_string(),
            args,
            env,
            url: None,
            headers: BTreeMap::new(),
            bearer_token: None,
            bearer_token_env: None,
            protocol: None,
            oauth: None,
            trust_readonly_hints: false,
            disabled_tools: Vec::new(),
            enabled: true,
        },
    ))
}

pub(super) fn apply_session_mode(sess: &mut AcpSession, mode_id: &str) -> bool {
    match mode_id {
        "build" | "default" | "code" => {
            if !sess.base_capabilities.edits && !sess.base_capabilities.bash {
                return false;
            }
            sess.mode = "build".into();
            sess.capabilities = sess.base_capabilities;
            true
        }
        "plan" | "ask" | "read_only" => {
            sess.mode = "plan".into();
            sess.capabilities = WorkspaceCapabilities {
                edits: false,
                bash: false,
                subagents: sess.base_capabilities.subagents,
            };
            true
        }
        _ => false,
    }
}

fn apply_session_model(sess: &mut AcpSession, model_id: &str) {
    sess.connection.model = model_id.trim().to_string();
    if let Some(info) = sess
        .connection
        .available_models
        .iter()
        .find(|m| m.id == sess.connection.model)
        && let Some(ctx) = info.context_window
    {
        sess.connection.context_window = ctx;
    } else if let Some(inferred) = infer_context_window(&sess.connection.model) {
        sess.connection.context_window = inferred;
    }
}

pub(super) fn parse_approval_policy(raw: &str) -> Option<ApprovalPolicy> {
    ApprovalPolicy::parse(raw)
}

pub(super) fn approval_policy_value(policy: ApprovalPolicy) -> &'static str {
    policy.as_str()
}

pub(super) fn session_config_options(sess: &AcpSession) -> Value {
    let mut model_opts: Vec<Value> = sess
        .connection
        .available_models
        .iter()
        .map(|m| json!({ "value": m.id, "name": m.id }))
        .collect();
    if !sess.connection.model.is_empty()
        && !sess
            .connection
            .available_models
            .iter()
            .any(|m| m.id == sess.connection.model)
    {
        model_opts.insert(
            0,
            json!({ "value": sess.connection.model, "name": sess.connection.model }),
        );
    }
    let mut mode_opts = Vec::new();
    if sess.base_capabilities.edits || sess.base_capabilities.bash {
        mode_opts.push(json!({ "value": "build", "name": "Build" }));
    }
    mode_opts.push(json!({ "value": "plan", "name": "Plan" }));
    json!([
        {
            "id": "mode",
            "name": "Mode",
            "category": "mode",
            "type": "select",
            "currentValue": sess.mode,
            "options": mode_opts
        },
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": sess.connection.model,
            "options": model_opts
        },
        {
            "id": "thought_level",
            "name": "Thinking",
            "category": "thought_level",
            "type": "select",
            "currentValue": sess.connection.reasoning_effort.config_value(),
            "options": [
                { "value": "auto", "name": "Auto" },
                { "value": "off", "name": "Off" },
                { "value": "low", "name": "Low" },
                { "value": "medium", "name": "Medium" },
                { "value": "high", "name": "High" },
                { "value": "xhigh", "name": "Extra High" }
            ]
        },
        {
            "id": "approvals",
            "name": "Approvals",
            "type": "select",
            "currentValue": approval_policy_value(sess.approvals),
            "options": [
                { "value": "commands", "name": "Commands" },
                { "value": "everything", "name": "Everything" },
                { "value": "never", "name": "Never" }
            ]
        },
        {
            "id": "sandbox",
            "name": "Sandbox",
            "type": "select",
            "currentValue": sess.sandbox.config_value(),
            "options": [
                { "value": "off", "name": "Off" },
                { "value": "workspace", "name": "Workspace (offline)" },
                { "value": "workspace-net", "name": "Workspace (network)" }
            ]
        }
    ])
}

pub(super) async fn emit_config_options_update(
    writer: &AsyncFrameWriter,
    session_id: &str,
    sess: &AcpSession,
) {
    emit_session_update(
        writer,
        session_id,
        json!({
            "sessionUpdate": "config_option_update",
            "configOptions": session_config_options(sess)
        }),
    )
    .await;
}

fn session_modes_payload(sess: &AcpSession) -> Value {
    let mut available_modes = Vec::new();
    if sess.base_capabilities.edits || sess.base_capabilities.bash {
        available_modes.push(json!({
            "id": "build",
            "name": "Build",
            "description": "Full coding mode (read, glob, grep, edit, write, bash, subagent)"
        }));
    }
    available_modes.push(json!({
        "id": "plan",
        "name": "Plan",
        "description": "Read-only planning & exploration mode (no edits or shell commands)"
    }));
    json!({
        "currentModeId": sess.mode,
        "availableModes": available_modes
    })
}

fn session_models_payload(sess: &AcpSession) -> Value {
    let mut models: Vec<Value> = sess
        .connection
        .available_models
        .iter()
        .map(|m| json!({ "modelId": m.id, "name": m.id }))
        .collect();
    if !sess.connection.model.is_empty()
        && !sess
            .connection
            .available_models
            .iter()
            .any(|m| m.id == sess.connection.model)
    {
        models.insert(
            0,
            json!({
                "modelId": sess.connection.model,
                "name": sess.connection.model
            }),
        );
    }
    json!({
        "currentModelId": sess.connection.model,
        "availableModels": models
    })
}

fn resolve_session_cwd(params: &Value, default_cwd: &Path) -> Result<PathBuf, String> {
    let raw = match params.get("cwd") {
        None | Some(Value::Null) => return Ok(default_cwd.to_path_buf()),
        Some(v) => match v.as_str() {
            Some(s) if s.trim().is_empty() => return Ok(default_cwd.to_path_buf()),
            Some(s) => s.trim(),
            None => return Err("`cwd` must be a string path".into()),
        },
    };
    let path = PathBuf::from(raw);
    let candidate = if path.is_absolute() {
        path
    } else {
        default_cwd.join(path)
    };
    if !candidate.is_dir() {
        return Err(format!(
            "`cwd` directory does not exist: {}",
            candidate.display()
        ));
    }
    Ok(crate::state::canonicalize_workspace_path(&candidate).unwrap_or(candidate))
}

fn project_name_for(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string()
}

/// Formats a Unix timestamp (seconds since 1970-01-01T00:00:00Z) as RFC 3339 UTC without external crates.
pub(super) fn format_rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub(super) async fn emit_text_chunk(
    writer: &AsyncFrameWriter,
    session_id: &str,
    update_kind: &str,
    text: &str,
) {
    if text.is_empty() {
        return;
    }
    emit_session_update(
        writer,
        session_id,
        json!({
            "sessionUpdate": update_kind,
            "content": {
                "type": "text",
                "text": text
            }
        }),
    )
    .await;
}

pub(super) fn try_emit_text_chunk(
    writer: &AsyncFrameWriter,
    session_id: &str,
    update_kind: &str,
    text: &str,
) -> bool {
    if text.is_empty() {
        return true;
    }
    try_emit_session_update(
        writer,
        session_id,
        json!({
            "sessionUpdate": update_kind,
            "content": {
                "type": "text",
                "text": text
            }
        }),
    )
}

pub(super) async fn emit_session_update(
    writer: &AsyncFrameWriter,
    session_id: &str,
    update: Value,
) {
    write_json_line(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": update
            }
        }),
    )
    .await;
}

pub(super) fn try_emit_session_update(
    writer: &AsyncFrameWriter,
    session_id: &str,
    update: Value,
) -> bool {
    try_write_json_line(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": update
            }
        }),
    )
}

pub(super) async fn write_rpc_result(writer: &AsyncFrameWriter, id: Value, result: Value) {
    if !write_json_line(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "id": id.clone(),
            "result": result
        }),
    )
    .await
        && !writer.is_closed()
    {
        write_rpc_error(
            writer,
            Some(id),
            JSONRPC_INTERNAL_ERROR,
            "failed to serialize JSON-RPC response",
        )
        .await;
    }
}

pub(super) async fn write_rpc_error(
    writer: &AsyncFrameWriter,
    id: Option<Value>,
    code: i64,
    message: &str,
) {
    write_json_line(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "id": id.unwrap_or(Value::Null),
            "error": {
                "code": code,
                "message": message
            }
        }),
    )
    .await;
}

#[derive(Debug)]
pub(crate) enum ReadLineError {
    Io(std::io::Error),
    TooLong,
    InvalidUtf8,
}

/// Cancel-safe `\n`-delimited line reader capped at `max_bytes`.
///
/// Persists partial bytes and overflow state across `tokio::select!` cancellations so dropping
/// `next_line()` between `fill_buf().await` chunks never loses already-consumed bytes or resets
/// oversized-line draining.
pub(crate) struct LimitedLineReader<R> {
    reader: R,
    buf: Vec<u8>,
    overflowed: bool,
    max_bytes: usize,
}

impl<R: AsyncBufRead + Unpin> LimitedLineReader<R> {
    pub(crate) fn new(reader: R, max_bytes: usize) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(4096),
            overflowed: false,
            max_bytes,
        }
    }

    fn reset_line(&mut self) {
        self.buf.clear();
        if self.buf.capacity() > 64 * 1024 {
            self.buf.shrink_to(4096);
        }
        self.overflowed = false;
    }

    pub(crate) async fn next_line(&mut self) -> Result<Option<String>, ReadLineError> {
        loop {
            let available = self.reader.fill_buf().await.map_err(ReadLineError::Io)?;
            if available.is_empty() {
                if self.overflowed {
                    self.reset_line();
                    return Err(ReadLineError::TooLong);
                }
                if self.buf.is_empty() {
                    return Ok(None);
                }
                break;
            }
            if let Some(nl) = available.iter().position(|&b| b == b'\n') {
                if !self.overflowed {
                    if self.buf.len() + nl > self.max_bytes {
                        self.overflowed = true;
                        self.buf.clear();
                    } else {
                        self.buf.extend_from_slice(&available[..nl]);
                    }
                }
                self.reader.consume(nl + 1);
                if self.overflowed {
                    self.reset_line();
                    return Err(ReadLineError::TooLong);
                }
                break;
            }
            let len = available.len();
            if !self.overflowed {
                if self.buf.len() + len > self.max_bytes {
                    self.overflowed = true;
                    self.buf.clear();
                } else {
                    self.buf.extend_from_slice(available);
                }
            }
            self.reader.consume(len);
        }
        if self.buf.last() == Some(&b'\r') {
            self.buf.pop();
        }
        let raw = std::mem::take(&mut self.buf);
        self.reset_line();
        match String::from_utf8(raw) {
            Ok(out) => Ok(Some(out)),
            Err(_) => Err(ReadLineError::InvalidUtf8),
        }
    }
}

/// Reads a single `\n`-delimited UTF-8 line capped at `max_bytes`, draining any oversized line
/// through the next `\n` without allocating unbounded memory.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn read_line_limited<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<Option<String>, ReadLineError> {
    let mut lr = LimitedLineReader {
        reader,
        buf: std::mem::take(buf),
        overflowed: false,
        max_bytes,
    };
    lr.buf.clear();
    let res = lr.next_line().await;
    *buf = lr.buf;
    res
}

pub(super) async fn write_json_line(writer: &AsyncFrameWriter, val: &Value) -> bool {
    writer.send_json(val).await
}

pub(super) fn try_write_json_line(writer: &AsyncFrameWriter, val: &Value) -> bool {
    writer.try_send_json(val)
}
