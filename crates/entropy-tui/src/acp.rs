//! Agent Client Protocol (ACP v1) stdio JSON-RPC 2.0 server (`entropy --acp`).
//!
//! Enables editors and orchestrators (Zed, T3 Code, Neovim, JetBrains, etc.) to drive Entropy as
//! a native local-model-first coding agent over newline-delimited JSON-RPC 2.0 on stdin/stdout.
//!
//! Supported client → agent methods:
//! - `initialize` (protocol v1 capability & `agentInfo` handshake)
//! - `authenticate` (no-op; credentials come from local discovery / env / `config.toml`)
//! - `session/new` (creates session with `build`/`plan` modes, models, and optional MCP servers)
//! - `session/load` (restores persisted `Chat` and replays message history as `session/update`)
//! - `session/set_mode` (`build` ↔ `plan` with `current_mode_update` notification)
//! - `session/set_model` (switches model & updates inferred context window)
//! - `session/prompt` (text, embedded `resource`, `resource_link`, and base64 `image` blocks;
//!   handles `/compact`, `/plan`, `/build`, `/review` slash commands)
//! - `session/cancel` (notification cancelling the active turn with `stopReason: "cancelled"`)
//!
//! Supported agent → client messages:
//! - `session/update` notifications (`agent_thought_chunk`, `agent_message_chunk`,
//!   `user_message_chunk`, `tool_call`, `tool_call_update`, `current_mode_update`,
//!   `available_commands_update`)
//! - `session/request_permission` reverse requests (`allow_once`, `allow_always`, `reject_once`)

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use base64::Engine as _;
use entropy::{
    ApprovalPolicy, Chat, ChatStore, CheckpointRecorder, EntropyConfig, EventSink, HarnessEvent,
    ImageAttachment, LspManager, MAX_STEPS, McpManager, McpServerConfig, SandboxMode,
    SessionManager, SubagentBudget, SubagentPersistence, WorkspaceFolder, build_review_request,
    build_user_message, compact_chat_with_focus, extract_bash_command, git, infer_context_window,
    project_id_for_path, run_subagent_loop_with_budget, run_turn, suggest_command_prefix,
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::sync::{mpsc, oneshot, watch};

use crate::connect::Connection;
use crate::state::WorkspaceCapabilities;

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
}

struct AcpSession {
    chat: Chat,
    cwd: PathBuf,
    project_id: String,
    project_name: String,
    mode: String,
    connection: Connection,
    base_capabilities: WorkspaceCapabilities,
    capabilities: WorkspaceCapabilities,
    /// Per-session `SessionManager` isolating approvals, file tracker, and background processes.
    sessions: Arc<SessionManager>,
    mcp_manager: Option<Arc<McpManager>>,
    lsp_manager: Option<Arc<LspManager>>,
    active_prompt: Option<ActivePrompt>,
}

struct ActivePrompt {
    cancelled: Arc<AtomicBool>,
    cancel_tx: watch::Sender<bool>,
}

enum InternalEvent {
    PromptFinished {
        session_id: String,
        request_id: Value,
        stop_reason: &'static str,
        error: Option<String>,
        updated_chat: Option<Chat>,
    },
}

struct PendingClientRequest {
    session_id: String,
    tx: oneshot::Sender<Result<Value, Value>>,
}

type PendingClientRequests = Arc<Mutex<HashMap<u64, PendingClientRequest>>>;

fn cancel_pending_client_requests(pending: &PendingClientRequests, session_id: &str) {
    if let Ok(mut guard) = pending.lock() {
        guard.retain(|_, req| req.session_id != session_id);
    }
}

/// Runs the ACP v1 JSON-RPC 2.0 server over process stdin/stdout.
pub async fn run_acp_stdio(cfg: AcpConfig) -> anyhow::Result<()> {
    let reader = BufReader::new(tokio::io::stdin());
    let writer: Box<dyn Write + Send> = Box::new(std::io::stdout());
    run_acp_io(cfg, reader, writer).await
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
    let writer = Arc::new(Mutex::new(writer));
    let pending_client_reqs: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_client_req_id = Arc::new(AtomicU64::new(1));

    let mut acp_sessions: HashMap<String, AcpSession> = HashMap::new();
    let (internal_tx, mut internal_rx) = mpsc::unbounded_channel::<InternalEvent>();

    let mut lines = reader.lines();
    let mut stdin_closed = false;

    loop {
        let any_active = acp_sessions.values().any(|s| s.active_prompt.is_some());
        if stdin_closed && !any_active {
            break;
        }

        tokio::select! {
            biased;

            Some(ev) = internal_rx.recv() => {
                match ev {
                    InternalEvent::PromptFinished {
                        session_id,
                        request_id,
                        stop_reason,
                        error,
                        updated_chat,
                    } => {
                        cancel_pending_client_requests(&pending_client_reqs, &session_id);
                        if let Some(sess) = acp_sessions.get_mut(&session_id) {
                            sess.active_prompt = None;
                            if let Some(chat) = updated_chat {
                                sess.chat = chat;
                            } else if let Ok(reloaded) = cfg.store.load(&sess.project_id, &session_id) {
                                sess.chat = reloaded;
                            }
                        }
                        if let Some(err) = error {
                            write_rpc_error(&writer, Some(request_id), JSONRPC_INTERNAL_ERROR, &err);
                        } else {
                            write_rpc_result(
                                &writer,
                                request_id,
                                json!({ "stopReason": stop_reason }),
                            );
                        }
                    }
                }
            }

            line_res = lines.next_line(), if !stdin_closed => {
                match line_res.context("reading ACP stdin")? {
                    None => {
                        stdin_closed = true;
                        pending_client_reqs.lock().unwrap().clear();
                        for (sid, sess) in &acp_sessions {
                            if let Some(active) = &sess.active_prompt {
                                active.cancelled.store(true, Ordering::SeqCst);
                                let _ = active.cancel_tx.send(true);
                                sess.sessions.stop(sid);
                            }
                        }
                    }
                    Some(raw) => {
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
                                );
                                continue;
                            }
                        };

                        // 1. Response to an agent-initiated reverse request (e.g. `session/request_permission`).
                        if msg.get("method").is_none()
                            && (msg.get("result").is_some() || msg.get("error").is_some())
                        {
                            if let Some(req_id) = msg.get("id").and_then(Value::as_u64)
                                && let Some(pending) = pending_client_reqs.lock().unwrap().remove(&req_id)
                            {
                                if let Some(err) = msg.get("error") {
                                    let _ = pending.tx.send(Err(err.clone()));
                                } else {
                                    let _ = pending.tx.send(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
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
                            );
                            continue;
                        };
                        let id = msg.get("id").cloned();
                        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

                        handle_client_message(
                            method,
                            id,
                            params,
                            &cfg,
                            &mut acp_sessions,
                            &writer,
                            &pending_client_reqs,
                            &next_client_req_id,
                            &internal_tx,
                        )
                        .await;
                    }
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn handle_client_message(
    method: &str,
    id: Option<Value>,
    params: Value,
    cfg: &AcpConfig,
    acp_sessions: &mut HashMap<String, AcpSession>,
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
    pending_client_reqs: &PendingClientRequests,
    next_client_req_id: &Arc<AtomicU64>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) {
    match method {
        "initialize" => {
            let Some(req_id) = id else { return };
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
            );
        }

        "authenticate" => {
            if let Some(req_id) = id {
                write_rpc_result(writer, req_id, json!({}));
            }
        }

        "session/new" => {
            let Some(req_id) = id else { return };
            let cwd = resolve_session_cwd(&params, &cfg.workspace_root);
            let project_id = project_id_for_path(&cwd);
            let project_name = project_name_for(&cwd);
            let mut chat = Chat::new(&project_id);
            if let Err(e) = cfg.store.save(&mut chat) {
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &format!("{e:#}"));
                return;
            }
            let session_id = chat.id.clone();
            let session = build_acp_session(chat, cwd, project_id, project_name, &params, cfg).await;
            let modes = session_modes_payload(&session);
            let models = session_models_payload(&session);
            acp_sessions.insert(session_id.clone(), session);

            write_rpc_result(
                writer,
                req_id,
                json!({
                    "sessionId": session_id,
                    "modes": modes,
                    "models": models
                }),
            );
            emit_available_commands(writer, &session_id);
        }

        "session/load" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `sessionId`");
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
                );
                return;
            }
            let cwd = resolve_session_cwd(&params, &cfg.workspace_root);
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
                    );
                    return;
                }
            };
            let replay_messages = chat.messages.clone();
            let session = build_acp_session(chat, cwd, project_id, project_name, &params, cfg).await;
            let modes = session_modes_payload(&session);
            let models = session_models_payload(&session);
            acp_sessions.insert(session_id.to_string(), session);

            // Replay persisted transcript chunks before returning `session/load` result per ACP spec.
            replay_chat_history(writer, session_id, &replay_messages);
            emit_available_commands(writer, session_id);
            write_rpc_result(
                writer,
                req_id,
                json!({
                    "modes": modes,
                    "models": models
                }),
            );
        }

        "session/set_mode" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `sessionId`");
                return;
            };
            let Some(mode_id) = params.get("modeId").and_then(Value::as_str) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `modeId`");
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "unknown `sessionId`");
                return;
            };
            if !apply_session_mode(sess, mode_id) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    &format!("unsupported mode `{mode_id}` (expected `build` or `plan`)"),
                );
                return;
            }
            emit_session_update(
                writer,
                session_id,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": sess.mode
                }),
            );
            write_rpc_result(writer, req_id, json!({}));
        }

        "session/set_model" | "session/set_config_option" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `sessionId`");
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "unknown `sessionId`");
                return;
            };
            if method == "session/set_config_option"
                && params.get("configId").and_then(Value::as_str) == Some("mode")
            {
                let Some(mode_id) = params.get("value").and_then(Value::as_str) else {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `value`");
                    return;
                };
                if !apply_session_mode(sess, mode_id) {
                    write_rpc_error(
                        writer,
                        Some(req_id),
                        JSONRPC_INVALID_PARAMS,
                        &format!("unsupported mode `{mode_id}`"),
                    );
                    return;
                }
                emit_session_update(
                    writer,
                    session_id,
                    json!({
                        "sessionUpdate": "current_mode_update",
                        "currentModeId": sess.mode
                    }),
                );
                write_rpc_result(writer, req_id, json!({ "configOptions": session_config_options(sess) }));
                return;
            }
            let model_id = params
                .get("modelId")
                .and_then(Value::as_str)
                .or_else(|| {
                    (params.get("configId").and_then(Value::as_str) == Some("model"))
                        .then(|| params.get("value").and_then(Value::as_str))
                        .flatten()
                });
            let Some(model_id) = model_id.filter(|s| !s.trim().is_empty()) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `modelId`");
                return;
            };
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
            if method == "session/set_config_option" {
                write_rpc_result(writer, req_id, json!({ "configOptions": session_config_options(sess) }));
            } else {
                write_rpc_result(writer, req_id, json!({}));
            }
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
                write_rpc_result(writer, req_id, json!({}));
            }
        }

        "session/prompt" => {
            let Some(req_id) = id else { return };
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `sessionId`");
                return;
            };
            let Some(sess) = acp_sessions.get_mut(session_id) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "unknown `sessionId`");
                return;
            };
            if sess.active_prompt.is_some() {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_REQUEST,
                    "a prompt turn is already running in this session",
                );
                return;
            }
            let Some(blocks) = params.get("prompt").and_then(Value::as_array) else {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "missing `prompt` array");
                return;
            };
            let (prompt_text, images) = match parse_acp_prompt_blocks(blocks) {
                Ok(parsed) => parsed,
                Err(e) => {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, &format!("{e:#}"));
                    return;
                }
            };
            if prompt_text.trim().is_empty() && images.is_empty() {
                write_rpc_error(writer, Some(req_id), JSONRPC_INVALID_PARAMS, "empty prompt");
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
                    internal_tx,
                )
            {
                return;
            }

            if !sess.connection.is_ready() {
                let msg = sess
                    .connection
                    .startup_warning
                    .clone()
                    .unwrap_or_else(|| "No model configured. Pass --url/--model or configure a profile.".into());
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &msg);
                return;
            }

            let sessions_mgr = sess.sessions.clone();
            let (stopped, steer_rx, follow_up_rx) = match sessions_mgr.begin_turn(&sess.chat.id, &sess.project_id) {
                Ok(t) => t,
                Err(e) => {
                    write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &format!("{e:#}"));
                    return;
                }
            };

            let turn_index = sess.chat.messages.len();
            let discovered_skills =
                entropy::skills::discover_in(Some(&sess.cwd), &entropy::skills::default_global_dirs());
            let checkpoint = Arc::new(CheckpointRecorder::new(turn_index, &prompt_text));
            let mut turn_cfg = match crate::build_turn_config(
                &sess.project_name,
                &sess.project_id,
                &sess.cwd,
                cfg.store.clone(),
                &sess.connection,
                &cfg.config,
                cfg.config.post_edit_check.as_deref(),
                sess.mcp_manager.clone(),
                sess.lsp_manager.clone(),
                &discovered_skills,
                cfg.approvals,
                cfg.sandbox,
                sess.capabilities,
                Some(sessions_mgr.clone()),
                Some(checkpoint.clone()),
                None,
                false,
            ) {
                Ok(c) => c,
                Err(e) => {
                    sessions_mgr.end_turn(&sess.chat.id);
                    write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &format!("{e:#}"));
                    return;
                }
            };
            turn_cfg.max_steps = cfg.max_steps.clamp(1, MAX_STEPS * 4);

            let prev_title = sess.chat.title.clone();
            sess.chat
                .messages
                .push(build_user_message(&prompt_text, &images, None));
            if sess.chat.title.is_empty() || sess.chat.title == "New chat" {
                let title: String = prompt_text.lines().next().unwrap_or("Chat").chars().take(60).collect();
                if !title.is_empty() {
                    sess.chat.title = title;
                }
            }
            if let Err(e) = cfg.store.save(&mut sess.chat) {
                sess.chat.messages.pop();
                sess.chat.title = prev_title;
                sessions_mgr.end_turn(&sess.chat.id);
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, &format!("{e:#}"));
                return;
            }

            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, _cancel_rx) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                cancelled: cancelled.clone(),
                cancel_tx,
            });

            let sink = Arc::new(AcpEventSink::new(
                session_id.to_string(),
                writer.clone(),
                sessions_mgr.clone(),
                pending_client_reqs.clone(),
                next_client_req_id.clone(),
                cancelled.clone(),
            ));

            let mut chat_clone = sess.chat.clone();
            let sid = session_id.to_string();
            let store = cfg.store.clone();
            let project_id = sess.project_id.clone();
            let sessions_for_task = sessions_mgr.clone();
            let internal_tx = internal_tx.clone();

            tokio::spawn(async move {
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
                sessions_for_task.end_turn(&sid);
                if let Some(ckpt) = checkpoint.finish() {
                    let mut existing = store.load_checkpoints(&project_id, &sid);
                    existing.push(ckpt);
                    let _ = store.save_checkpoints(&project_id, &sid, &existing);
                }
                let was_cancelled = cancelled.load(Ordering::SeqCst);
                let (stop_reason, error) = match res {
                    Ok(()) if was_cancelled => ("cancelled", None),
                    Ok(()) => ("end_turn", None),
                    Err(_) if was_cancelled => ("cancelled", None),
                    Err(e) => {
                        let msg = format!("{e:#}");
                        if msg.contains("steps without finishing") {
                            ("max_turn_requests", None)
                        } else {
                            ("end_turn", Some(msg))
                        }
                    }
                };
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: Some(chat_clone),
                });
            });
        }

        other => {
            if let Some(req_id) = id {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_METHOD_NOT_FOUND,
                    &format!("method `{other}` not implemented"),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_handle_acp_slash_command(
    sess: &mut AcpSession,
    session_id: &str,
    req_id: Value,
    trimmed: &str,
    cfg: &AcpConfig,
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
    internal_tx: &mpsc::UnboundedSender<InternalEvent>,
) -> bool {
    let Some(without) = trimmed.strip_prefix('/') else {
        return false;
    };
    let (cmd, rest) = match without.split_once(char::is_whitespace) {
        Some((c, r)) => (c.trim(), r.trim()),
        None => (without.trim(), ""),
    };
    match cmd {
        "plan" | "build" => {
            if !apply_session_mode(sess, cmd) {
                write_rpc_error(
                    writer,
                    Some(req_id),
                    JSONRPC_INVALID_PARAMS,
                    &format!("mode `{cmd}` is disabled by CLI restrictions"),
                );
                return true;
            }
            emit_session_update(
                writer,
                session_id,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": sess.mode
                }),
            );
            emit_text_chunk(
                writer,
                session_id,
                "agent_message_chunk",
                &format!("Switched mode to `{}`.", sess.mode),
            );
            write_rpc_result(writer, req_id, json!({ "stopReason": "end_turn" }));
            true
        }
        "compact" => {
            if !sess.connection.is_ready() {
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, "No model configured.");
                return true;
            }
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, mut cancel_rx) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let mut chat_clone = sess.chat.clone();
            let endpoint = sess.connection.endpoint();
            let store = cfg.store.clone();
            let focus = (!rest.is_empty()).then(|| rest.to_string());
            let sid = session_id.to_string();
            let writer = writer.clone();
            let internal_tx = internal_tx.clone();
            tokio::spawn(async move {
                let res = tokio::select! {
                    r = compact_chat_with_focus(&store, &endpoint, &mut chat_clone, 6, focus.as_deref()) => Some(r),
                    _ = async {
                        while !*cancel_rx.borrow() {
                            if cancel_rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                    } => None,
                };
                let (stop_reason, error, updated) = match res {
                    None => ("cancelled", None, None),
                    Some(_) if cancelled.load(Ordering::SeqCst) => ("cancelled", None, None),
                    Some(Ok(Some(_))) => {
                        let _ = store.save(&mut chat_clone);
                        emit_text_chunk(
                            &writer,
                            &sid,
                            "agent_message_chunk",
                            "Compacted earlier turns into a summary checkpoint.",
                        );
                        ("end_turn", None, Some(chat_clone))
                    }
                    Some(Ok(None)) => {
                        emit_text_chunk(
                            &writer,
                            &sid,
                            "agent_message_chunk",
                            "Conversation is already compact enough.",
                        );
                        ("end_turn", None, Some(chat_clone))
                    }
                    Some(Err(e)) => ("end_turn", Some(format!("Compaction failed: {e:#}")), None),
                };
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: updated,
                });
            });
            true
        }
        "review" => {
            if !sess.connection.is_ready() {
                write_rpc_error(writer, Some(req_id), JSONRPC_INTERNAL_ERROR, "No model configured.");
                return true;
            }
            let cancelled = Arc::new(AtomicBool::new(false));
            let (cancel_tx, parent_cancel) = watch::channel(false);
            sess.active_prompt = Some(ActivePrompt {
                cancelled: cancelled.clone(),
                cancel_tx,
            });
            let root = sess.cwd.clone();
            let project_name = sess.project_name.clone();
            let project_id = sess.project_id.clone();
            let mut chat_clone = sess.chat.clone();
            let endpoint = sess.connection.endpoint();
            let store = cfg.store.clone();
            let lsp = sess.lsp_manager.clone();
            let sub_budget = SubagentBudget::for_endpoint(&endpoint).with_overrides(
                cfg.config.subagent.max_steps,
                cfg.config.subagent.max_tokens,
                cfg.config.subagent.max_duration_secs,
            );
            let args = rest.to_string();
            let sid = session_id.to_string();
            let writer = writer.clone();
            let sessions_mgr = sess.sessions.clone();
            let internal_tx = internal_tx.clone();
            tokio::spawn(async move {
                static REVIEW_SEQ: AtomicU64 = AtomicU64::new(1);
                let (review_diff, focus) = match git::collect_review_diff(&root, &args).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = internal_tx.send(InternalEvent::PromptFinished {
                            session_id: sid,
                            request_id: req_id,
                            stop_reason: "end_turn",
                            error: Some(format!("{e:#}")),
                            updated_chat: None,
                        });
                        return;
                    }
                };
                let label = review_diff.label.clone();
                let seq = REVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
                let call_id = format!("acp_review_{}_{seq}", std::process::id());
                let max_diff = (endpoint.context_window.saturating_mul(2)).clamp(12_000, 32_000) as usize;
                let req = build_review_request(&call_id, &review_diff, focus.as_deref(), max_diff);
                let sub_cancel = sessions_mgr.register_subagent_cancel(&req.id);
                let persistence = SubagentPersistence {
                    store: store.clone(),
                    project_id,
                };
                let folders = vec![WorkspaceFolder {
                    path: root,
                    writable: false,
                }];
                let out = run_subagent_loop_with_budget(
                    &project_name,
                    &sid,
                    &folders,
                    &endpoint,
                    &endpoint.model,
                    &req,
                    parent_cancel,
                    sub_cancel,
                    None,
                    Some(&persistence),
                    sub_budget,
                    lsp,
                )
                .await;
                sessions_mgr.unregister_subagent_cancel(&req.id);

                let (stop_reason, error, updated) = if cancelled.load(Ordering::SeqCst) {
                    ("cancelled", None, None)
                } else if let Some(err) = out.strip_prefix("Sub-agent error:") {
                    ("end_turn", Some(err.trim().to_string()), None)
                } else {
                    chat_clone
                        .messages
                        .push(json!({ "role": "user", "content": format!("/review ({label})") }));
                    chat_clone
                        .messages
                        .push(json!({ "role": "assistant", "content": out }));
                    let _ = store.save(&mut chat_clone);
                    emit_text_chunk(&writer, &sid, "agent_message_chunk", &out);
                    ("end_turn", None, Some(chat_clone))
                };
                let _ = internal_tx.send(InternalEvent::PromptFinished {
                    session_id: sid,
                    request_id: req_id,
                    stop_reason,
                    error,
                    updated_chat: updated,
                });
            });
            true
        }
        _ => false,
    }
}

async fn build_acp_session(
    chat: Chat,
    cwd: PathBuf,
    project_id: String,
    project_name: String,
    params: &Value,
    cfg: &AcpConfig,
) -> AcpSession {
    let mut mcp_configs = cfg.config.mcp.clone();
    if let Some(arr) = params.get("mcpServers").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            if let Some((name, srv)) = parse_acp_mcp_server(item, idx) {
                mcp_configs.insert(name, srv);
            }
        }
    }
    let mcp_manager = if !mcp_configs.is_empty() {
        Some(Arc::new(McpManager::connect_all(&mcp_configs, &cwd).await))
    } else {
        None
    };

    let lsp_auto = entropy::is_lsp_post_edit_mode(cfg.config.post_edit_check.as_deref());
    let lsp_manager = if lsp_auto || !cfg.config.lsp.is_empty() {
        let mgr = LspManager::new(&cwd, cfg.config.lsp.clone(), lsp_auto);
        mgr.is_active().then(|| Arc::new(mgr))
    } else {
        None
    };

    let in_plan = cfg.start_in_plan_mode || (!cfg.capabilities.edits && !cfg.capabilities.bash);
    let initial_mode = if in_plan {
        "plan".to_string()
    } else {
        "build".to_string()
    };
    let active_caps = if in_plan {
        WorkspaceCapabilities {
            edits: false,
            bash: false,
            subagents: cfg.capabilities.subagents,
        }
    } else {
        cfg.capabilities
    };

    AcpSession {
        chat,
        cwd,
        project_id,
        project_name,
        mode: initial_mode,
        connection: cfg.connection.clone(),
        base_capabilities: cfg.capabilities,
        capabilities: active_caps,
        sessions: Arc::new(SessionManager::new()),
        mcp_manager,
        lsp_manager,
        active_prompt: None,
    }
}

fn parse_acp_mcp_server(item: &Value, idx: usize) -> Option<(String, McpServerConfig)> {
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("acp_mcp_{idx}"));

    if let Some(url) = item.get("url").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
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
                oauth: None,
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
            oauth: None,
            enabled: true,
        },
    ))
}

fn apply_session_mode(sess: &mut AcpSession, mode_id: &str) -> bool {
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

fn session_config_options(sess: &AcpSession) -> Value {
    json!([
        {
            "id": "mode",
            "name": "Mode",
            "category": "mode",
            "type": "select",
            "currentValue": sess.mode,
            "options": [
                { "value": "build", "name": "Build" },
                { "value": "plan", "name": "Plan" }
            ]
        },
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": sess.connection.model,
            "options": [{ "value": sess.connection.model, "name": sess.connection.model }]
        }
    ])
}

fn session_modes_payload(sess: &AcpSession) -> Value {
    json!({
        "currentModeId": sess.mode,
        "availableModes": [
            {
                "id": "build",
                "name": "Build",
                "description": "Full coding mode (read, glob, grep, edit, write, bash, subagent)"
            },
            {
                "id": "plan",
                "name": "Plan",
                "description": "Read-only planning & exploration mode (no edits or shell commands)"
            }
        ]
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

fn emit_available_commands(writer: &Arc<Mutex<Box<dyn Write + Send>>>, session_id: &str) {
    emit_session_update(
        writer,
        session_id,
        json!({
            "sessionUpdate": "available_commands_update",
            "availableCommands": [
                { "name": "review", "description": "Run isolated read-only code review on git diff ([staged|base] [focus])" },
                { "name": "compact", "description": "Compact earlier turns into a summary checkpoint ([focus])" },
                { "name": "plan", "description": "Switch to read-only Plan mode" },
                { "name": "build", "description": "Switch to full Build mode" }
            ]
        }),
    );
}

fn replay_chat_history(
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
    session_id: &str,
    messages: &[Value],
) {
    for msg in messages {
        match msg.get("role").and_then(Value::as_str) {
            Some("user") => {
                let text = extract_message_text(&msg["content"]);
                if !text.is_empty() {
                    emit_text_chunk(writer, session_id, "user_message_chunk", &text);
                }
            }
            Some("assistant") => {
                if let Some(reasoning) = msg.get("reasoning").and_then(Value::as_str)
                    && !reasoning.is_empty()
                {
                    emit_text_chunk(writer, session_id, "agent_thought_chunk", reasoning);
                }
                let text = extract_message_text(&msg["content"]);
                if !text.is_empty() {
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &text);
                }
            }
            _ => {}
        }
    }
}

fn extract_message_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Parses ACP `prompt` content blocks (`text`, `resource`, `resource_link`, `image`) into
/// Entropy's `(text, images)` turn input.
fn parse_acp_prompt_blocks(blocks: &[Value]) -> anyhow::Result<(String, Vec<ImageAttachment>)> {
    let mut text_parts: Vec<String> = Vec::new();
    let mut images: Vec<ImageAttachment> = Vec::new();

    for (idx, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str).unwrap_or("text") {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    text_parts.push(t.to_string());
                }
            }
            "resource_link" => {
                let uri = block.get("uri").and_then(Value::as_str).unwrap_or("");
                let name = block
                    .get("name")
                    .or_else(|| block.get("title"))
                    .and_then(Value::as_str)
                    .unwrap_or(uri);
                if !uri.is_empty() {
                    text_parts.push(format!("[Referenced resource: {name} ({uri})]"));
                }
            }
            "resource" => {
                if let Some(res) = block.get("resource") {
                    let uri = res.get("uri").and_then(Value::as_str).unwrap_or("resource");
                    if let Some(body) = res.get("text").and_then(Value::as_str) {
                        text_parts.push(format!("<resource uri=\"{uri}\">\n{body}\n</resource>"));
                    }
                }
            }
            "image" => {
                if let Some(data) = block.get("data").and_then(Value::as_str) {
                    if images.len() >= entropy::attachments::MAX_IMAGES_PER_MESSAGE {
                        anyhow::bail!(
                            "too many images in ACP prompt (max {} per message)",
                            entropy::attachments::MAX_IMAGES_PER_MESSAGE
                        );
                    }
                    let trimmed_b64 = data.trim();
                    // Base64 expands 3 bytes -> 4 chars; fast-reject grossly oversized strings before decoding.
                    let max_b64_len = (entropy::attachments::MAX_IMAGE_BYTES / 3 + 2) * 4;
                    if trimmed_b64.len() > max_b64_len {
                        anyhow::bail!(
                            "ACP prompt image exceeds max size ({} MiB)",
                            entropy::attachments::MAX_IMAGE_BYTES / (1024 * 1024)
                        );
                    }
                    let decoded = base64::engine::general_purpose::STANDARD
                        .decode(trimmed_b64)
                        .context("invalid base64 image in ACP prompt")?;
                    if decoded.len() > entropy::attachments::MAX_IMAGE_BYTES {
                        anyhow::bail!(
                            "ACP prompt image exceeds max size ({} MiB)",
                            entropy::attachments::MAX_IMAGE_BYTES / (1024 * 1024)
                        );
                    }
                    let mime = entropy::attachments::detect_mime(&decoded)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "unsupported image format in ACP prompt (expected PNG, JPEG, WebP, or GIF)"
                            )
                        })?;
                    images.push(ImageAttachment {
                        name: format!("acp-image-{}", idx + 1),
                        mime: mime.to_string(),
                        base64: trimmed_b64.to_string(),
                        size_bytes: decoded.len(),
                        path: None,
                    });
                }
            }
            _ => {}
        }
    }

    Ok((text_parts.join("\n\n"), images))
}

struct DeltaCursor {
    sent_content: usize,
    sent_reasoning: usize,
}

/// Bridges `entropy::HarnessEvent`s into ACP `session/update` notifications and
/// `session/request_permission` reverse requests.
struct AcpEventSink {
    session_id: String,
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    sessions: Arc<SessionManager>,
    pending_client_reqs: PendingClientRequests,
    next_client_req_id: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
    cursor: Mutex<DeltaCursor>,
}

impl AcpEventSink {
    fn new(
        session_id: String,
        writer: Arc<Mutex<Box<dyn Write + Send>>>,
        sessions: Arc<SessionManager>,
        pending_client_reqs: PendingClientRequests,
        next_client_req_id: Arc<AtomicU64>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            session_id,
            writer,
            sessions,
            pending_client_reqs,
            next_client_req_id,
            cancelled,
            cursor: Mutex::new(DeltaCursor {
                sent_content: 0,
                sent_reasoning: 0,
            }),
        }
    }
}

impl EventSink for AcpEventSink {
    fn emit(&self, event: HarnessEvent) {
        match event {
            HarnessEvent::Delta {
                content, reasoning, ..
            } => {
                let mut cur = self.cursor.lock().unwrap();
                if reasoning.len() < cur.sent_reasoning
                    || !reasoning.is_char_boundary(cur.sent_reasoning)
                {
                    cur.sent_reasoning = 0;
                }
                if reasoning.len() > cur.sent_reasoning {
                    let chunk = &reasoning[cur.sent_reasoning..];
                    cur.sent_reasoning = reasoning.len();
                    emit_text_chunk(&self.writer, &self.session_id, "agent_thought_chunk", chunk);
                }
                if content.len() < cur.sent_content || !content.is_char_boundary(cur.sent_content) {
                    cur.sent_content = 0;
                }
                if content.len() > cur.sent_content {
                    let chunk = &content[cur.sent_content..];
                    cur.sent_content = content.len();
                    emit_text_chunk(&self.writer, &self.session_id, "agent_message_chunk", chunk);
                }
            }
            HarnessEvent::Message { message, .. } => {
                match message.get("role").and_then(Value::as_str) {
                    Some("assistant") => {
                        let mut cur = self.cursor.lock().unwrap();
                        if let Some(reasoning) = message.get("reasoning").and_then(Value::as_str) {
                            if reasoning.len() < cur.sent_reasoning
                                || !reasoning.is_char_boundary(cur.sent_reasoning)
                            {
                                cur.sent_reasoning = 0;
                            }
                            if reasoning.len() > cur.sent_reasoning {
                                emit_text_chunk(
                                    &self.writer,
                                    &self.session_id,
                                    "agent_thought_chunk",
                                    &reasoning[cur.sent_reasoning..],
                                );
                            }
                        }
                        if let Some(content) = message.get("content").and_then(Value::as_str) {
                            if content.len() < cur.sent_content
                                || !content.is_char_boundary(cur.sent_content)
                            {
                                cur.sent_content = 0;
                            }
                            if content.len() > cur.sent_content {
                                emit_text_chunk(
                                    &self.writer,
                                    &self.session_id,
                                    "agent_message_chunk",
                                    &content[cur.sent_content..],
                                );
                            }
                        }
                        cur.sent_content = 0;
                        cur.sent_reasoning = 0;
                        drop(cur);

                        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                            for call in calls {
                                let call_id = call["id"].as_str().unwrap_or("");
                                let name = call["function"]["name"].as_str().unwrap_or("tool");
                                let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                                let parsed_input: Value =
                                    serde_json::from_str(raw_args).unwrap_or_else(|_| json!({ "raw": raw_args }));
                                emit_session_update(
                                    &self.writer,
                                    &self.session_id,
                                    json!({
                                        "sessionUpdate": "tool_call",
                                        "toolCallId": call_id,
                                        "title": format_tool_title(name, raw_args),
                                        "kind": acp_tool_kind(name),
                                        "status": "in_progress",
                                        "rawInput": parsed_input
                                    }),
                                );
                            }
                        }
                    }
                    Some("tool") => {
                        let call_id = message["tool_call_id"].as_str().unwrap_or("");
                        let out = extract_message_text(&message["content"]);
                        let status = if out.starts_with("Error:") {
                            "failed"
                        } else {
                            "completed"
                        };
                        emit_session_update(
                            &self.writer,
                            &self.session_id,
                            json!({
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": call_id,
                                "status": status,
                                "content": [{
                                    "type": "content",
                                    "content": {
                                        "type": "text",
                                        "text": out
                                    }
                                }],
                                "rawOutput": out
                            }),
                        );
                    }
                    _ => {}
                }
            }
            HarnessEvent::ToolOutput { call, chunk, .. } => {
                if !chunk.is_empty() {
                    emit_session_update(
                        &self.writer,
                        &self.session_id,
                        json!({
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": call,
                            "status": "in_progress",
                            "content": [{
                                "type": "content",
                                "content": {
                                    "type": "text",
                                    "text": chunk
                                }
                            }]
                        }),
                    );
                }
            }
            HarnessEvent::Approval {
                chat,
                call,
                name,
                arguments,
            } => {
                let req_id = self.next_client_req_id.fetch_add(1, Ordering::Relaxed);
                let (tx, rx) = oneshot::channel();
                self.pending_client_reqs.lock().unwrap().insert(
                    req_id,
                    PendingClientRequest {
                        session_id: self.session_id.clone(),
                        tx,
                    },
                );

                let raw_input: Value =
                    serde_json::from_str(&arguments).unwrap_or_else(|_| json!({ "raw": arguments }));
                let perm_req = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": self.session_id,
                        "toolCall": {
                            "toolCallId": call,
                            "title": format_tool_title(&name, &arguments),
                            "kind": acp_tool_kind(&name),
                            "status": "pending",
                            "rawInput": raw_input
                        },
                        "options": [
                            { "optionId": "allow_once", "name": "Allow once", "kind": "allow_once" },
                            { "optionId": "allow_always", "name": "Allow for session", "kind": "allow_always" },
                            { "optionId": "reject_once", "name": "Reject", "kind": "reject_once" }
                        ]
                    }
                });
                write_json_line(&self.writer, &perm_req);

                let sessions = self.sessions.clone();
                let cancelled = self.cancelled.clone();
                tokio::spawn(async move {
                    let (allow, persist_allow) = match rx.await {
                        Ok(Ok(result)) => {
                            let outcome = result.get("outcome").unwrap_or(&result);
                            let kind = outcome
                                .get("outcome")
                                .and_then(Value::as_str)
                                .or_else(|| outcome.as_str())
                                .unwrap_or("cancelled");
                            let option_id = outcome
                                .get("optionId")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            match (kind, option_id) {
                                ("selected", "allow_once") | ("approved", _) => (true, false),
                                ("selected", "allow_always") => (true, true),
                                _ => (false, false),
                            }
                        }
                        _ => (false, false),
                    };
                    if !cancelled.load(Ordering::SeqCst) {
                        if persist_allow {
                            if name == "bash" {
                                let cmd = extract_bash_command(&arguments);
                                if let Some(prefix) = suggest_command_prefix(&cmd) {
                                    sessions.allow_command_prefix(prefix);
                                }
                            } else {
                                sessions.allow_tool(name);
                            }
                        }
                        sessions.answer(&chat, &call, allow);
                    }
                });
            }
            HarnessEvent::Notice { .. }
            | HarnessEvent::Usage { .. }
            | HarnessEvent::Metrics { .. }
            | HarnessEvent::State { .. } => {}
        }
    }
}

fn acp_tool_kind(name: &str) -> &'static str {
    match name {
        "read" => "read",
        "edit" | "write" => "edit",
        "glob" | "grep" => "search",
        "bash" => "execute",
        "subagent" => "think",
        _ => "other",
    }
}

fn format_tool_title(name: &str, raw_args: &str) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
    match name {
        "read" => {
            let p = args["path"].as_str().unwrap_or("");
            if args["outline"].as_bool().unwrap_or(false) {
                format!("Outline {p}")
            } else {
                format!("Read {p}")
            }
        }
        "edit" => format!("Edit {}", args["path"].as_str().unwrap_or("")),
        "write" => format!("Write {}", args["path"].as_str().unwrap_or("")),
        "glob" => format!("Glob {}", args["pattern"].as_str().unwrap_or("")),
        "grep" => format!("Search {}", args["pattern"].as_str().unwrap_or("")),
        "bash" => {
            if let Some(bg) = args["bg"].as_str().filter(|s| !s.trim().is_empty()) {
                format!("Background job `{bg}`")
            } else {
                let cmd = args["command"].as_str().unwrap_or("");
                let short: String = cmd.chars().take(72).collect();
                if args["background"].as_bool().unwrap_or(false) {
                    format!("Run background `{short}`")
                } else {
                    format!("Run `{short}`")
                }
            }
        }
        "subagent" => {
            let desc = args["description"].as_str().unwrap_or("Investigate codebase");
            match args["mode"].as_str() {
                Some(m) if !m.is_empty() && m != "read_only" => format!("Sub-agent ({m}): {desc}"),
                _ => format!("Sub-agent: {desc}"),
            }
        }
        other => other.to_string(),
    }
}

fn resolve_session_cwd(params: &Value, default_cwd: &Path) -> PathBuf {
    params
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .and_then(|p| std::fs::canonicalize(&p).ok().or(Some(p)))
        .unwrap_or_else(|| default_cwd.to_path_buf())
}

fn project_name_for(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string()
}

fn emit_text_chunk(
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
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
    );
}

fn emit_session_update(
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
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
    );
}

fn write_rpc_result(writer: &Arc<Mutex<Box<dyn Write + Send>>>, id: Value, result: Value) {
    write_json_line(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }),
    );
}

fn write_rpc_error(
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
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
    );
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
    use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader as TokioBufReader};
    use tokio::net::TcpListener;

    struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuffer {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    async fn spawn_mock_llm(responses: Vec<String>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for sse_body in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && raw.len() >= end + content_len
                    {
                        break;
                    }
                }
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse_body.len(),
                    sse_body
                );
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}/v1")
    }

    fn read_emitted_json(buf: &Arc<Mutex<Vec<u8>>>) -> Vec<Value> {
        let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn acp_lifecycle_streams_updates_permissions_mode_switch_and_load() {
        let root = std::env::temp_dir().join(format!("entropy-acp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("hello.txt"), "hello world\n").unwrap();

        // Turn 1: model emits reasoning + bash call (requires approval!) -> final text answer.
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking file.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf acp_ok\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let step2 = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Ran command: \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"acp_ok\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let base_url = spawn_mock_llm(vec![step1, step2]).await;

        let conn = Connection {
            base_url,
            api_key: String::new(),
            model: "local-test".into(),
            context_window: 32_768,
            available_models: vec![entropy::ModelInfo {
                id: "local-test".into(),
                context_window: Some(32_768),
            }],
            source_label: "mock".into(),
            profile: None,
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
            startup_warning: None,
        };

        let store = ChatStore::at(root.join("chats"));
        let cfg = AcpConfig {
            workspace_root: root.clone(),
            store,
            connection: conn,
            config: EntropyConfig::default(),
            approvals: ApprovalPolicy::Commands,
            sandbox: SandboxMode::Off,
            capabilities: WorkspaceCapabilities {
                edits: true,
                bash: true,
                subagents: false,
            },
            start_in_plan_mode: false,
            max_steps: 4,
        };

        let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
        let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));

        let server = tokio::spawn(async move {
            run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
                .await
                .unwrap();
        });

        // 1. Initialize
        client_tx
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n",
            )
            .await
            .unwrap();
        // 2. session/new
        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": root.display().to_string(), "mcpServers": [] }
        });
        client_tx
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();

        // Wait until `session/new` response arrives so we know the `sessionId`.
        let session_id = loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(2))) {
                break resp["result"]["sessionId"].as_str().unwrap().to_string();
            }
        };

        // 3. session/prompt triggering a reverse `session/request_permission` for `bash`.
        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "Run printf acp_ok" }]
            }
        });
        client_tx
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();

        // Wait for the agent's reverse `session/request_permission` request and approve it!
        let perm_req_id = loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if let Some(req) = msgs
                .iter()
                .find(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
            {
                break req["id"].as_u64().unwrap();
            }
        };
        let perm_resp = json!({
            "jsonrpc": "2.0",
            "id": perm_req_id,
            "result": {
                "outcome": {
                    "outcome": "selected",
                    "optionId": "allow_once"
                }
            }
        });
        client_tx
            .write_all(format!("{perm_resp}\n").as_bytes())
            .await
            .unwrap();

        // Wait for `session/prompt` response (id=3).
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if msgs.iter().any(|m| m.get("id") == Some(&json!(3))) {
                break;
            }
        }

        // 4. Switch mode to `plan` and verify `session/load` replays history.
        let mode_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/set_mode",
            "params": { "sessionId": session_id, "modeId": "plan" }
        });
        let load_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/load",
            "params": { "sessionId": session_id, "cwd": root.display().to_string() }
        });
        client_tx
            .write_all(format!("{mode_req}\n{load_req}\n").as_bytes())
            .await
            .unwrap();
        drop(client_tx);
        server.await.unwrap();

        let msgs = read_emitted_json(&out_buf);
        let init = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
        assert_eq!(init["result"]["protocolVersion"], 1);
        assert_eq!(init["result"]["agentInfo"]["name"], "entropy");
        assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);

        let prompt_res = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
        assert_eq!(prompt_res["result"]["stopReason"], "end_turn");

        let updates: Vec<&Value> = msgs
            .iter()
            .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
            .map(|m| &m["params"]["update"])
            .collect();
        assert!(updates.iter().any(|u| u["sessionUpdate"] == "agent_thought_chunk"));
        assert!(updates.iter().any(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "c_bash"));
        assert!(updates.iter().any(|u| {
            u["sessionUpdate"] == "tool_call_update"
                && u["toolCallId"] == "c_bash"
                && u["status"] == "completed"
        }));
        assert!(updates.iter().any(|u| u["sessionUpdate"] == "current_mode_update" && u["currentModeId"] == "plan"));
        assert!(updates.iter().any(|u| u["sessionUpdate"] == "user_message_chunk"));

        // Verify incremental message chunks reconstruct the exact text without duplication.
        let streamed: String = msgs
            .iter()
            .take_while(|m| m.get("id") != Some(&json!(3)))
            .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
            .filter_map(|m| {
                let u = &m["params"]["update"];
                (u["sessionUpdate"] == "agent_message_chunk")
                    .then(|| u["content"]["text"].as_str())
                    .flatten()
            })
            .collect();
        assert_eq!(streamed, "Ran command: acp_ok");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_acp_text_resource_link_embedded_resource_and_image_blocks() {
        let png_b64 = base64::engine::general_purpose::STANDARD
            .encode([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let blocks = vec![
            json!({ "type": "text", "text": "Inspect this file" }),
            json!({ "type": "resource_link", "uri": "file:///repo/src/lib.rs", "name": "lib.rs" }),
            json!({ "type": "resource", "resource": { "uri": "file:///repo/README.md", "text": "# Demo" } }),
            json!({ "type": "image", "data": png_b64, "mimeType": "image/png" }),
        ];
        let (text, images) = parse_acp_prompt_blocks(&blocks).unwrap();
        assert!(text.contains("Inspect this file"));
        assert!(text.contains("[Referenced resource: lib.rs (file:///repo/src/lib.rs)]"));
        assert!(text.contains("<resource uri=\"file:///repo/README.md\">\n# Demo\n</resource>"));
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].mime, "image/png");
        assert_eq!(images[0].size_bytes, 8);
    }

    #[tokio::test]
    async fn acp_session_cancel_aborts_inflight_turn_with_cancelled_stop_reason() {
        let root = std::env::temp_dir().join(format!("entropy-acp-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Model requests a non-safe bash command so the turn pauses waiting on `session/request_permission`.
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_wait\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf wait_cancel\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let base_url = spawn_mock_llm(vec![step1]).await;

        let conn = Connection {
            base_url,
            api_key: String::new(),
            model: "local-test".into(),
            context_window: 32_768,
            available_models: vec![],
            source_label: "mock".into(),
            profile: None,
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
            api_key_env: None,
            reachable: true,
            connecting: false,
            startup_warning: None,
        };
        let cfg = AcpConfig {
            workspace_root: root.clone(),
            store: ChatStore::at(root.join("chats")),
            connection: conn,
            config: EntropyConfig::default(),
            approvals: ApprovalPolicy::Commands,
            sandbox: SandboxMode::Off,
            capabilities: WorkspaceCapabilities {
                edits: true,
                bash: true,
                subagents: false,
            },
            start_in_plan_mode: false,
            max_steps: 4,
        };

        let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
        let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
        let server = tokio::spawn(async move {
            run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
                .await
                .unwrap();
        });

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": root.display().to_string() }
        });
        client_tx
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        let session_id = loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(1))) {
                break resp["result"]["sessionId"].as_str().unwrap().to_string();
            }
        };

        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "Run echo hi" }]
            }
        });
        client_tx
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();

        // Wait until permission request arrives, then cancel instead of approving!
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if msgs
                .iter()
                .any(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
            {
                break;
            }
        }
        let cancel_notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": session_id }
        });
        client_tx
            .write_all(format!("{cancel_notif}\n").as_bytes())
            .await
            .unwrap();

        loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if msgs.iter().any(|m| m.get("id") == Some(&json!(2))) {
                break;
            }
        }
        drop(client_tx);
        server.await.unwrap();

        let msgs = read_emitted_json(&out_buf);
        let prompt_res = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
        assert_eq!(prompt_res["result"]["stopReason"], "cancelled");

        let _ = std::fs::remove_dir_all(&root);
    }
}
