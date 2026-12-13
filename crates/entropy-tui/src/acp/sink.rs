//! ACP `session/update` streaming sink, tool metadata/locations, usage updates, and history replay.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use entropy::{
    EditSpec, EventSink, HarnessEvent, SessionManager, TaskItem, apply_edit, apply_multi_edit,
    extract_bash_command, suggest_command_prefix,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::stdio_writer::AsyncFrameWriter;

const MAX_DIFF_PREVIEW_BYTES: u64 = 256 * 1024;

use super::{
    PendingClientRequest, PendingClientRequests, emit_session_update, emit_text_chunk,
    try_emit_session_update, try_emit_text_chunk, write_json_line,
};

struct DeltaCursor {
    sent_content: usize,
    sent_content_text: String,
    sent_reasoning: usize,
    sent_reasoning_text: String,
    last_used: u64,
    last_size: u64,
}

enum DurableItem {
    SessionUpdate(Value),
    FlushBarrier(oneshot::Sender<()>),
}

/// Bridges `entropy::HarnessEvent`s into ACP `session/update` notifications and
/// `session/request_permission` reverse requests.
pub(super) struct AcpEventSink {
    session_id: String,
    cwd: PathBuf,
    writer: AsyncFrameWriter,
    durable_tx: mpsc::UnboundedSender<DurableItem>,
    pending_durable: Arc<AtomicUsize>,
    sessions: Arc<SessionManager>,
    pending_client_reqs: PendingClientRequests,
    next_client_req_id: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
    cursor: Mutex<DeltaCursor>,
    pending_diffs: Mutex<HashMap<String, Value>>,
}

impl AcpEventSink {
    /// Creates an [`AcpEventSink`] paired with a single ordered per-turn forwarder task handle.
    /// Drop the sink and `.await` the handle after `run_turn` completes so every durable update
    /// (`tool_call`, `tool_call_update`, trailing text chunks, `plan`) is flushed in strict FIFO
    /// order before `session/prompt` returns.
    pub(super) fn new(
        session_id: String,
        cwd: PathBuf,
        writer: AsyncFrameWriter,
        sessions: Arc<SessionManager>,
        pending_client_reqs: PendingClientRequests,
        next_client_req_id: Arc<AtomicU64>,
        cancelled: Arc<AtomicBool>,
    ) -> (Self, tokio::task::JoinHandle<()>) {
        let (durable_tx, mut durable_rx) = mpsc::unbounded_channel::<DurableItem>();
        let pending_durable = Arc::new(AtomicUsize::new(0));
        let pending_for_task = pending_durable.clone();
        let writer_for_task = writer.clone();
        let sid_for_task = session_id.clone();
        let flusher = tokio::spawn(async move {
            while let Some(item) = durable_rx.recv().await {
                match item {
                    DurableItem::SessionUpdate(update) => {
                        emit_session_update(&writer_for_task, &sid_for_task, update).await;
                        pending_for_task.fetch_sub(1, Ordering::Release);
                    }
                    DurableItem::FlushBarrier(tx) => {
                        let _ = tx.send(());
                    }
                }
            }
        });
        (
            Self {
                session_id,
                cwd,
                writer,
                durable_tx,
                pending_durable,
                sessions,
                pending_client_reqs,
                next_client_req_id,
                cancelled,
                cursor: Mutex::new(DeltaCursor {
                    sent_content: 0,
                    sent_content_text: String::new(),
                    sent_reasoning: 0,
                    sent_reasoning_text: String::new(),
                    last_used: 0,
                    last_size: 0,
                }),
                pending_diffs: Mutex::new(HashMap::new()),
            },
            flusher,
        )
    }

    fn enqueue_durable(&self, update: Value) {
        self.pending_durable.fetch_add(1, Ordering::AcqRel);
        if self.durable_tx.send(DurableItem::SessionUpdate(update)).is_err() {
            self.pending_durable.fetch_sub(1, Ordering::Release);
        }
    }

    fn enqueue_durable_text(&self, kind: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        self.enqueue_durable(json!({
            "sessionUpdate": kind,
            "content": {
                "type": "text",
                "text": text
            }
        }));
    }

    fn has_pending_durable(&self) -> bool {
        self.pending_durable.load(Ordering::Acquire) > 0
    }
}

impl EventSink for AcpEventSink {
    fn emit(&self, event: HarnessEvent) {
        match event {
            HarnessEvent::Delta {
                content, reasoning, ..
            } => {
                // Never jump ahead of queued durable updates; the finalized `Message` event will
                // emit any remaining tail in strict FIFO order.
                if self.has_pending_durable() {
                    return;
                }
                let mut cur = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
                if reasoning.len() < cur.sent_reasoning
                    || !reasoning.is_char_boundary(cur.sent_reasoning)
                {
                    cur.sent_reasoning = 0;
                    cur.sent_reasoning_text.clear();
                }
                if reasoning.len() > cur.sent_reasoning {
                    let chunk = &reasoning[cur.sent_reasoning..];
                    if try_emit_text_chunk(&self.writer, &self.session_id, "agent_thought_chunk", chunk) {
                        cur.sent_reasoning = reasoning.len();
                        cur.sent_reasoning_text.push_str(chunk);
                    }
                }
                if content.len() < cur.sent_content || !content.is_char_boundary(cur.sent_content) {
                    cur.sent_content = 0;
                    cur.sent_content_text.clear();
                }
                if content.len() > cur.sent_content {
                    let chunk = &content[cur.sent_content..];
                    if try_emit_text_chunk(&self.writer, &self.session_id, "agent_message_chunk", chunk) {
                        cur.sent_content = content.len();
                        cur.sent_content_text.push_str(chunk);
                    }
                }
            }
            HarnessEvent::Message { message, .. } => {
                match message.get("role").and_then(Value::as_str) {
                    Some("assistant") => {
                        let mut cur = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(reasoning) = message.get("reasoning").and_then(Value::as_str) {
                            let already_emitted = !cur.sent_reasoning_text.is_empty()
                                && (cur.sent_reasoning_text.ends_with(reasoning)
                                    || cur.sent_reasoning_text.starts_with(reasoning));
                            if !already_emitted {
                                if reasoning.len() < cur.sent_reasoning
                                    || !reasoning.is_char_boundary(cur.sent_reasoning)
                                {
                                    cur.sent_reasoning = 0;
                                }
                                if reasoning.len() > cur.sent_reasoning {
                                    let tail = &reasoning[cur.sent_reasoning..];
                                    self.enqueue_durable_text("agent_thought_chunk", tail);
                                }
                            }
                        }
                        if let Some(content) = message.get("content").and_then(Value::as_str) {
                            // Post-stream normalization (stripping inline `<think>`/`<tool_call>`
                            // tags or repetition-abort truncation) can shrink `content` below
                            // `cur.sent_content`; avoid re-emitting text already sent in deltas.
                            let already_emitted = !cur.sent_content_text.is_empty()
                                && (cur.sent_content_text.ends_with(content)
                                    || cur.sent_content_text.starts_with(content));
                            if !already_emitted {
                                if content.len() < cur.sent_content
                                    || !content.is_char_boundary(cur.sent_content)
                                {
                                    cur.sent_content = 0;
                                }
                                if content.len() > cur.sent_content {
                                    let tail = &content[cur.sent_content..];
                                    self.enqueue_durable_text("agent_message_chunk", tail);
                                }
                            }
                        }
                        cur.sent_content = 0;
                        cur.sent_content_text.clear();
                        cur.sent_reasoning = 0;
                        cur.sent_reasoning_text.clear();
                        drop(cur);

                        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                            let mut virtual_files: HashMap<PathBuf, String> = HashMap::new();
                            for call in calls {
                                let call_id = call["id"].as_str().unwrap_or("");
                                let name = call["function"]["name"].as_str().unwrap_or("tool");
                                let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                                let parsed_input: Value = serde_json::from_str(raw_args)
                                    .unwrap_or_else(|_| json!({ "raw": raw_args }));
                                if matches!(name, "edit" | "write")
                                    && !call_id.is_empty()
                                    && parsed_input.is_object()
                                    && let Some(diff_block) = build_acp_diff_content_with_cache(
                                        &self.cwd,
                                        name,
                                        &parsed_input,
                                        Some(&mut virtual_files),
                                    )
                                {
                                    self.pending_diffs
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .insert(call_id.to_string(), diff_block);
                                }
                                let update = build_tool_call_start_update(
                                    &self.cwd,
                                    call_id,
                                    name,
                                    parsed_input,
                                    "in_progress",
                                );
                                self.enqueue_durable(update);
                            }
                        }
                    }
                    Some("tool") => {
                        let call_id = message["tool_call_id"].as_str().unwrap_or("");
                        let diff_block = self
                            .pending_diffs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(call_id);
                        let update = build_tool_call_result_update(&message, diff_block);
                        self.enqueue_durable(update);
                    }
                    _ => {}
                }
            }
            HarnessEvent::ToolOutput { call, chunk, .. } => {
                if !chunk.is_empty() && !self.has_pending_durable() {
                    try_emit_session_update(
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
            HarnessEvent::Usage {
                used,
                size,
                estimated,
                ..
            } => {
                let mut cur = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
                cur.last_used = used;
                cur.last_size = size;
                drop(cur);
                if !estimated && size > 0 {
                    try_emit_session_update(
                        &self.writer,
                        &self.session_id,
                        json!({
                            "sessionUpdate": "usage_update",
                            "used": used,
                            "size": size
                        }),
                    );
                }
            }
            HarnessEvent::Metrics { metrics, .. } => {
                let (used, size) = {
                    let cur = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
                    (cur.last_used, cur.last_size)
                };
                if size > 0 || metrics.estimated_cost_usd.is_some() {
                    let mut payload = json!({
                        "sessionUpdate": "usage_update",
                        "used": used,
                        "size": size
                    });
                    if let Some(usd) = metrics.estimated_cost_usd {
                        payload["cost"] = json!({
                            "amount": usd,
                            "currency": "USD"
                        });
                    }
                    try_emit_session_update(&self.writer, &self.session_id, payload);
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
                self.pending_client_reqs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(
                        req_id,
                        PendingClientRequest {
                            session_id: self.session_id.clone(),
                            tx: Some(tx),
                            on_cancelled_result: None,
                            created_at: Instant::now(),
                        },
                    );

                let raw_input: Value =
                    serde_json::from_str(&arguments).unwrap_or_else(|_| json!({ "raw": arguments }));
                let locations = extract_tool_locations(&self.cwd, &name, &raw_input);
                let diff_block = build_acp_diff_content(&self.cwd, &name, &raw_input);
                let title = format_tool_title_value(&name, &raw_input);
                let mut tool_call_obj = json!({
                    "toolCallId": call,
                    "title": title,
                    "kind": acp_tool_kind_for_input(&name, &raw_input),
                    "status": "pending",
                    "rawInput": raw_input
                });
                if !locations.is_empty() {
                    tool_call_obj["locations"] = Value::Array(locations);
                }
                if let Some(diff) = diff_block {
                    tool_call_obj["content"] = json!([diff]);
                }
                let perm_req = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": self.session_id,
                        "toolCall": tool_call_obj,
                        "options": [
                            { "optionId": "allow_once", "name": "Allow once", "kind": "allow_once" },
                            { "optionId": "allow_always", "name": "Allow for session", "kind": "allow_always" },
                            { "optionId": "reject_once", "name": "Reject", "kind": "reject_once" }
                        ]
                    }
                });
                let writer = self.writer.clone();
                let pending_client_reqs = self.pending_client_reqs.clone();
                let sessions = self.sessions.clone();
                let cancelled = self.cancelled.clone();
                // Enqueue a flush barrier on `durable_tx` so all preceding assistant text chunks
                // and `tool_call` notifications are written to stdout strictly before
                // `session/request_permission`.
                let (barrier_tx, barrier_rx) = oneshot::channel();
                let _ = self.durable_tx.send(DurableItem::FlushBarrier(barrier_tx));
                tokio::spawn(async move {
                    let _ = barrier_rx.await;
                    if cancelled.load(Ordering::SeqCst) {
                        pending_client_reqs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&req_id);
                        return;
                    }
                    let still_pending = pending_client_reqs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&req_id)
                        .is_some_and(|r| r.tx.is_some());
                    if still_pending && !write_json_line(&writer, &perm_req).await {
                        pending_client_reqs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&req_id);
                        if !cancelled.load(Ordering::SeqCst) {
                            sessions.answer(&chat, &call, false);
                        }
                        return;
                    }
                    // Always await `rx` and resolve `sessions.answer` when not cancelled (even if
                    // an early client response already consumed `req_id` from `pending_client_reqs`)
                    // so `wait_approval` can never hang.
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
                                let key = entropy::session_tool_approval_key(&name, &arguments);
                                if !key.is_empty() {
                                    sessions.allow_tool(key);
                                }
                            }
                        }
                        sessions.answer(&chat, &call, allow);
                    }
                });
            }
            HarnessEvent::Tasks { tasks, .. } => {
                self.enqueue_durable(build_plan_update(&tasks));
            }
            HarnessEvent::Notice { .. } | HarnessEvent::State { .. } => {}
        }
    }
}

pub(super) fn build_plan_update(tasks: &[TaskItem]) -> Value {
    let entries: Vec<Value> = tasks
        .iter()
        .map(|t| {
            json!({
                "content": t.title,
                "priority": "medium",
                "status": t.status.acp_status()
            })
        })
        .collect();
    json!({
        "sessionUpdate": "plan",
        "entries": entries
    })
}

pub(super) async fn emit_plan_update(
    writer: &AsyncFrameWriter,
    session_id: &str,
    tasks: &[TaskItem],
) {
    emit_session_update(writer, session_id, build_plan_update(tasks)).await;
}

fn build_tool_call_start_update(
    cwd: &Path,
    call_id: &str,
    name: &str,
    parsed_input: Value,
    status: &str,
) -> Value {
    let locations = extract_tool_locations(cwd, name, &parsed_input);
    let title = format_tool_title_value(name, &parsed_input);
    let mut update = json!({
        "sessionUpdate": "tool_call",
        "toolCallId": call_id,
        "title": title,
        "kind": acp_tool_kind_for_input(name, &parsed_input),
        "status": status,
        "rawInput": parsed_input
    });
    if !locations.is_empty() {
        update["locations"] = Value::Array(locations);
    }
    update
}

async fn emit_tool_call_start(
    writer: &AsyncFrameWriter,
    session_id: &str,
    cwd: &Path,
    call: &Value,
    status: &str,
) {
    let call_id = call["id"].as_str().unwrap_or("");
    let name = call["function"]["name"].as_str().unwrap_or("tool");
    let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
    let parsed_input: Value =
        serde_json::from_str(raw_args).unwrap_or_else(|_| json!({ "raw": raw_args }));
    let update = build_tool_call_start_update(cwd, call_id, name, parsed_input, status);
    emit_session_update(writer, session_id, update).await;
}

pub(super) fn build_tool_call_result_update(message: &Value, diff_block: Option<Value>) -> Value {
    let call_id = message["tool_call_id"].as_str().unwrap_or("");
    let out = extract_message_text(&message["content"]);
    let status = if out.starts_with("Error:")
        || out.starts_with("Not run:")
        || out.starts_with("The user declined")
        || out.starts_with("Skipped:")
    {
        "failed"
    } else {
        "completed"
    };
    let mut content = Vec::new();
    let has_diff_block = status == "completed" && diff_block.is_some();
    if status == "completed"
        && let Some(diff) = diff_block
    {
        content.push(diff);
    }
    // When no structured ACP diff block is attached (e.g. `session/load` replay, `lsp` edits, or
    // edits over `MAX_DIFF_PREVIEW_BYTES`), prefer UI-only `entropy_display` so unified diffs stay visible.
    let display_text = if !has_diff_block {
        message["entropy_display"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| out.clone())
    } else {
        out.clone()
    };
    content.push(json!({
        "type": "content",
        "content": {
            "type": "text",
            "text": display_text
        }
    }));
    json!({
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "status": status,
        "content": content,
        "rawOutput": display_text
    })
}

async fn emit_tool_call_result(
    writer: &AsyncFrameWriter,
    session_id: &str,
    message: &Value,
    diff_block: Option<Value>,
) {
    let update = build_tool_call_result_update(message, diff_block);
    emit_session_update(writer, session_id, update).await;
}

/// Replays persisted chat history (user messages, reasoning, assistant text, tool calls, and tool
/// results) as ACP `session/update` notifications during `session/load`.
pub(super) async fn replay_chat_history(
    writer: &AsyncFrameWriter,
    session_id: &str,
    cwd: &Path,
    messages: &[Value],
) {
    for msg in messages {
        match msg.get("role").and_then(Value::as_str) {
            Some("user") => {
                let text = extract_message_text(&msg["content"]);
                if !text.is_empty() {
                    emit_text_chunk(writer, session_id, "user_message_chunk", &text).await;
                }
            }
            Some("assistant") => {
                if let Some(reasoning) = msg.get("reasoning").and_then(Value::as_str)
                    && !reasoning.is_empty()
                {
                    emit_text_chunk(writer, session_id, "agent_thought_chunk", reasoning).await;
                }
                let text = extract_message_text(&msg["content"]);
                if !text.is_empty() {
                    emit_text_chunk(writer, session_id, "agent_message_chunk", &text).await;
                }
                if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        emit_tool_call_start(writer, session_id, cwd, call, "in_progress").await;
                    }
                }
            }
            Some("tool") => {
                emit_tool_call_result(writer, session_id, msg, None).await;
            }
            _ => {}
        }
    }
}

pub(super) fn extract_message_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p
                        .get("superviser_meta")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Extracts ACP `ToolCallLocation` entries (`{ path, line? }`) so host editors can render
/// clickable file links and follow-along highlights for tool calls.
pub(super) fn extract_tool_locations(cwd: &Path, name: &str, args: &Value) -> Vec<Value> {
    let raw_path = match name {
        "read" | "edit" | "write" | "lsp" => args.get("path").and_then(Value::as_str),
        "grep" => args
            .get("path")
            .and_then(Value::as_str)
            .filter(|p| !p.trim().is_empty() && *p != "."),
        _ => None,
    };
    let Some(raw_path) = raw_path.map(str::trim).filter(|p| !p.is_empty()) else {
        return Vec::new();
    };
    let resolved = {
        let p = PathBuf::from(raw_path);
        if p.is_absolute() {
            p
        } else {
            cwd.join(p)
        }
    };
    let line = match name {
        "read" => args
            .get("offset")
            .or_else(|| args.get("start_line"))
            .and_then(Value::as_u64)
            .filter(|&l| l > 0),
        "lsp" => args.get("line").and_then(Value::as_u64).filter(|&l| l > 0),
        _ => None,
    };
    let mut loc = json!({ "path": resolved.display().to_string() });
    if let Some(l) = line {
        loc["line"] = json!(l);
    }
    vec![loc]
}

/// Builds an ACP v1 `diff` content block (`{ type: "diff", path, oldText, newText }`) for
/// `edit` and `write` tool calls so host editors can render rich inline diff previews during
/// `session/request_permission` and `tool_call_update`.
pub(super) fn build_acp_diff_content(cwd: &Path, name: &str, args: &Value) -> Option<Value> {
    build_acp_diff_content_with_cache(cwd, name, args, None)
}

fn build_acp_diff_content_with_cache(
    cwd: &Path,
    name: &str,
    args: &Value,
    virtual_files: Option<&mut HashMap<PathBuf, String>>,
) -> Option<Value> {
    if !matches!(name, "edit" | "write") {
        return None;
    }
    let raw_path = args.get("path").and_then(Value::as_str)?.trim();
    if raw_path.is_empty() {
        return None;
    }
    let resolved = {
        let p = PathBuf::from(raw_path);
        if p.is_absolute() { p } else { cwd.join(p) }
    };
    // Enforce workspace containment before reading disk so a prompt-injected tool call targeting
    // `/etc/passwd` or `~/.ssh/id_rsa` can never exfiltrate file contents in a permission preview.
    let ws_canon = std::fs::canonicalize(cwd).ok()?;
    let target_inside_ws = if let Ok(canon) = std::fs::canonicalize(&resolved) {
        canon.starts_with(&ws_canon)
    } else {
        // Non-existent file (e.g. `write` creating a new file): verify nearest existing ancestor
        // stays inside `ws_canon` and there is no `..` escape.
        let mut ancestor = resolved.clone();
        while !ancestor.exists() {
            if !ancestor.pop() {
                break;
            }
        }
        let has_parent_dir = Path::new(raw_path)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir));
        !has_parent_dir
            && std::fs::canonicalize(&ancestor).is_ok_and(|c| c.starts_with(&ws_canon))
    };
    if !target_inside_ws {
        return None;
    }
    let cache_key = std::fs::canonicalize(&resolved).unwrap_or_else(|_| resolved.clone());
    let existing = virtual_files
        .as_deref()
        .and_then(|cache| cache.get(&cache_key).cloned())
        .or_else(|| {
            std::fs::metadata(&resolved)
                .ok()
                .filter(|m| m.is_file() && m.len() <= MAX_DIFF_PREVIEW_BYTES)
                .and_then(|_| std::fs::read_to_string(&resolved).ok())
        });

    match name {
        "write" => {
            let new_text = args.get("content").and_then(Value::as_str)?;
            let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
            let final_text = if append {
                match &existing {
                    Some(prev) => format!("{prev}{new_text}"),
                    None => new_text.to_string(),
                }
            } else {
                new_text.to_string()
            };
            if let Some(cache) = virtual_files
                && (final_text.len() as u64) <= MAX_DIFF_PREVIEW_BYTES
            {
                cache.insert(cache_key, final_text.clone());
            }
            Some(json!({
                "type": "diff",
                "path": resolved.display().to_string(),
                "oldText": existing,
                "newText": final_text
            }))
        }
        "edit" => {
            if let Some(old_file) = existing {
                let updated = if let Some(raw_edits) = args.get("edits").filter(|v| !v.is_null()) {
                    serde_json::from_value::<Vec<EditSpec>>(raw_edits.clone())
                        .ok()
                        .and_then(|specs| apply_multi_edit(raw_path, &old_file, &specs).ok())
                        .map(|o| o.updated)
                } else if let (Some(old_s), Some(new_s)) = (
                    args.get("old_string").and_then(Value::as_str),
                    args.get("new_string").and_then(Value::as_str),
                ) {
                    let all = args
                        .get("replace_all")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    apply_edit(raw_path, &old_file, old_s, new_s, all)
                        .ok()
                        .map(|o| o.updated)
                } else {
                    None
                };
                if let Some(new_file) = updated {
                    if let Some(cache) = virtual_files
                        && (new_file.len() as u64) <= MAX_DIFF_PREVIEW_BYTES
                    {
                        cache.insert(cache_key, new_file.clone());
                    }
                    return Some(json!({
                        "type": "diff",
                        "path": resolved.display().to_string(),
                        "oldText": old_file,
                        "newText": new_file
                    }));
                }
            }
            let old_s = args.get("old_string").and_then(Value::as_str)?;
            let new_s = args.get("new_string").and_then(Value::as_str)?;
            Some(json!({
                "type": "diff",
                "path": resolved.display().to_string(),
                "oldText": old_s,
                "newText": new_s
            }))
        }
        _ => None,
    }
}

pub(super) fn acp_tool_kind(name: &str) -> &'static str {
    match name {
        "read" => "read",
        "edit" | "write" => "edit",
        "glob" | "grep" | "lsp" | "web_search" => "search",
        "bash" => "execute",
        "subagent" => "think",
        "web_fetch" => "fetch",
        _ => "other",
    }
}

pub(super) fn acp_tool_kind_for_input(name: &str, input: &Value) -> &'static str {
    if name == "lsp"
        && let Ok(serialized) = serde_json::to_string(input)
        && entropy::is_lsp_mutating_args(&serialized)
    {
        return "edit";
    }
    acp_tool_kind(name)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn format_tool_title(name: &str, raw_args: &str) -> String {
    let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
    format_tool_title_value(name, &args)
}

fn format_tool_title_value(name: &str, args: &Value) -> String {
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
        "lsp" => {
            let action = args["op"]
                .as_str()
                .or_else(|| args["action"].as_str())
                .unwrap_or("query");
            let path = args["path"].as_str().unwrap_or("");
            let rename_suffix = if action.eq_ignore_ascii_case("rename") {
                args["new_name"]
                    .as_str()
                    .or_else(|| args["newName"].as_str())
                    .map(|n| format!(" -> {n}"))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            if let Some(line) = args["line"].as_u64() {
                format!("LSP {action} {path}:{line}{rename_suffix}")
            } else if !path.is_empty() {
                format!("LSP {action} {path}{rename_suffix}")
            } else {
                format!("LSP {action}{rename_suffix}")
            }
        }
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
        "web_fetch" => format!("Fetch {}", args["url"].as_str().unwrap_or("")),
        "web_search" => format!("Web search {}", args["query"].as_str().unwrap_or("")),
        other => other.to_string(),
    }
}
