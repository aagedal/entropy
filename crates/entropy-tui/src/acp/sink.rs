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
const TOOL_OUTPUT_SHED_THRESHOLD: usize = 32;
const CURSOR_HEAD_BYTES: usize = 64;
const CURSOR_TAIL_CHECK_BYTES: usize = 64;
const CURSOR_TAIL_WINDOW_BYTES: usize = 512;
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

use super::{
    PendingClientRequest, PendingClientRequests, emit_session_update, emit_text_chunk,
    try_emit_session_update, try_emit_text_chunk, write_json_line,
};

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_hash(bytes: &[u8]) -> u64 {
    fnv1a_update(FNV1A_OFFSET_BASIS, bytes)
}

struct StreamCursor {
    sent_bytes: usize,
    prefix_hash: u64,
    head_len: usize,
    head: [u8; CURSOR_HEAD_BYTES],
    tail: String,
}

impl StreamCursor {
    fn new() -> Self {
        Self {
            sent_bytes: 0,
            prefix_hash: FNV1A_OFFSET_BASIS,
            head_len: 0,
            head: [0u8; CURSOR_HEAD_BYTES],
            tail: String::new(),
        }
    }

    fn reset(&mut self) {
        self.sent_bytes = 0;
        self.prefix_hash = FNV1A_OFFSET_BASIS;
        self.head_len = 0;
        self.tail.clear();
    }

    /// O(1) check whether `text` monotonically extends the already-emitted prefix.
    ///
    /// Verifies length, UTF-8 char boundary, leading prefix bytes (up to 64B), and trailing
    /// suffix bytes immediately preceding `sent_bytes` (up to 64B).
    fn is_monotonic_extension(&self, text: &str) -> bool {
        if self.sent_bytes == 0 {
            return true;
        }
        if text.len() < self.sent_bytes || !text.is_char_boundary(self.sent_bytes) {
            return false;
        }
        let prefix = &text.as_bytes()[..self.sent_bytes];
        if prefix[..self.head_len] != self.head[..self.head_len] {
            return false;
        }
        let tail_bytes = self.tail.as_bytes();
        let check_len = tail_bytes.len().min(CURSOR_TAIL_CHECK_BYTES);
        let tail_slice = &tail_bytes[tail_bytes.len() - check_len..];
        prefix[self.sent_bytes - check_len..] == *tail_slice
    }

    fn record_emitted(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        let bytes = chunk.as_bytes();
        self.prefix_hash = fnv1a_update(self.prefix_hash, bytes);
        if self.head_len < CURSOR_HEAD_BYTES {
            let take = (CURSOR_HEAD_BYTES - self.head_len).min(bytes.len());
            self.head[self.head_len..self.head_len + take].copy_from_slice(&bytes[..take]);
            self.head_len += take;
        }
        self.sent_bytes += bytes.len();
        if chunk.len() >= CURSOR_TAIL_WINDOW_BYTES {
            let mut start = chunk.len() - CURSOR_TAIL_WINDOW_BYTES;
            while start < chunk.len() && !chunk.is_char_boundary(start) {
                start += 1;
            }
            self.tail.clear();
            self.tail.push_str(&chunk[start..]);
        } else {
            self.tail.push_str(chunk);
            if self.tail.len() > CURSOR_TAIL_WINDOW_BYTES {
                let mut drop_n = self.tail.len() - CURSOR_TAIL_WINDOW_BYTES;
                while drop_n < self.tail.len() && !self.tail.is_char_boundary(drop_n) {
                    drop_n += 1;
                }
                self.tail.drain(..drop_n);
            }
        }
    }

    /// Computes the unemitted suffix of `final_text` for a finalized assistant `Message`.
    fn unemitted_tail_for_final<'a>(&self, final_text: &'a str) -> &'a str {
        if final_text.is_empty() {
            return "";
        }
        if self.sent_bytes == 0 {
            return final_text;
        }
        // When the entire streamed string fits in `self.tail`, delegate directly to exact overlap.
        if self.sent_bytes == self.tail.len() {
            return unemitted_tail(&self.tail, final_text);
        }
        // Fast exact-prefix check using head + tail + full-prefix FNV-1a hash (O(N) once at finalize).
        if self.is_monotonic_extension(final_text)
            && fnv1a_hash(&final_text.as_bytes()[..self.sent_bytes]) == self.prefix_hash
        {
            return &final_text[self.sent_bytes..];
        }
        // Repetition-abort truncation: `final_text` is a shorter prefix of the already-streamed text.
        if final_text.len() < self.sent_bytes {
            let cmp_len = final_text.len().min(self.head_len);
            if cmp_len > 0 && final_text.as_bytes()[..cmp_len] == self.head[..cmp_len] {
                return "";
            }
        }
        // Stripped leading prefix (e.g. `<think>...</think>`) followed by a long body: locate
        // the trailing window in `final_text` and emit only what follows it.
        if !self.tail.is_empty()
            && let Some(pos) = final_text.rfind(&self.tail)
        {
            return &final_text[pos + self.tail.len()..];
        }
        unemitted_tail(&self.tail, final_text)
    }
}

struct DeltaCursor {
    content: StreamCursor,
    reasoning: StreamCursor,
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
                    content: StreamCursor::new(),
                    reasoning: StreamCursor::new(),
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
        if self
            .durable_tx
            .send(DurableItem::SessionUpdate(update))
            .is_err()
        {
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

/// Computes the unemitted suffix of `final_text` given the already-streamed `sent` text.
///
/// - When `sent` already covers `final_text` (exact match, stripped prefix such as inline
///   `<think>...</think>`, or repetition-abort truncation), returns `""`.
/// - When `final_text` extends `sent`, returns `&final_text[sent.len()..]`.
/// - Otherwise finds the longest UTF-8 char-boundary suffix of `sent` that is a prefix of
///   `final_text` and returns the remaining tail so leading text is never truncated.
pub(super) fn unemitted_tail<'a>(sent: &str, final_text: &'a str) -> &'a str {
    if final_text.is_empty() {
        return "";
    }
    if sent.is_empty() {
        return final_text;
    }
    if sent.ends_with(final_text) || sent.starts_with(final_text) {
        return "";
    }
    if let Some(tail) = final_text.strip_prefix(sent) {
        return tail;
    }
    let mut start = sent.len().saturating_sub(final_text.len());
    while start < sent.len() && !sent.is_char_boundary(start) {
        start += 1;
    }
    for (rel, _) in sent[start..].char_indices() {
        let suffix = &sent[start + rel..];
        if let Some(tail) = final_text.strip_prefix(suffix) {
            return tail;
        }
    }
    final_text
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
                if !cur.reasoning.is_monotonic_extension(&reasoning) {
                    cur.reasoning.reset();
                }
                if reasoning.len() > cur.reasoning.sent_bytes {
                    let chunk = &reasoning[cur.reasoning.sent_bytes..];
                    if try_emit_text_chunk(&self.writer, &self.session_id, "agent_thought_chunk", chunk) {
                        cur.reasoning.record_emitted(chunk);
                    }
                }
                if !cur.content.is_monotonic_extension(&content) {
                    cur.content.reset();
                }
                if content.len() > cur.content.sent_bytes {
                    let chunk = &content[cur.content.sent_bytes..];
                    if try_emit_text_chunk(&self.writer, &self.session_id, "agent_message_chunk", chunk) {
                        cur.content.record_emitted(chunk);
                    }
                }
            }
            HarnessEvent::Message { message, .. } => {
                match message.get("role").and_then(Value::as_str) {
                    Some("assistant") => {
                        let mut cur = self.cursor.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(reasoning) = message.get("reasoning").and_then(Value::as_str) {
                            let tail = cur.reasoning.unemitted_tail_for_final(reasoning);
                            self.enqueue_durable_text("agent_thought_chunk", tail);
                        }
                        if let Some(content) = message.get("content").and_then(Value::as_str) {
                            // Post-stream normalization (stripping inline `<think>`/`<tool_call>`
                            // tags or repetition-abort truncation) can shift or shrink `content`
                            // relative to streamed deltas; emit only the unemitted suffix.
                            let tail = cur.content.unemitted_tail_for_final(content);
                            self.enqueue_durable_text("agent_message_chunk", tail);
                        }
                        cur.content.reset();
                        cur.reasoning.reset();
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
                if !chunk.is_empty() {
                    let pending = self.pending_durable.load(Ordering::Acquire);
                    if pending < TOOL_OUTPUT_SHED_THRESHOLD {
                        let update = json!({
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
                        });
                        if pending == 0 {
                            try_emit_session_update(&self.writer, &self.session_id, update);
                        } else {
                            self.enqueue_durable(update);
                        }
                    }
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
                let title = format_permission_title_value(&name, &raw_input);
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
                    let is_hashline_batch = raw_edits
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|first| first.get("start_ref"))
                        .is_some();
                    if is_hashline_batch {
                        serde_json::from_value::<Vec<entropy::HashlineEditSpec>>(raw_edits.clone())
                            .ok()
                            .and_then(|specs| {
                                entropy::apply_hashline_edits(raw_path, &old_file, &specs).ok()
                            })
                            .map(|o| o.updated)
                    } else {
                        serde_json::from_value::<Vec<EditSpec>>(raw_edits.clone())
                            .ok()
                            .and_then(|specs| apply_multi_edit(raw_path, &old_file, &specs).ok())
                            .map(|o| o.updated)
                    }
                } else if let Some(start_ref) = args.get("start_ref").and_then(Value::as_str) {
                    let spec = entropy::HashlineEditSpec {
                        start_ref: start_ref.to_string(),
                        end_ref: args
                            .get("end_ref")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        new_string: args
                            .get("new_string")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        after: args.get("after").and_then(Value::as_bool).unwrap_or(false),
                    };
                    entropy::apply_hashline_edits(raw_path, &old_file, &[spec])
                        .ok()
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

/// Formats a permission-request title for ACP `session/request_permission`.
/// For `bash`, always shows the actual command (never the model-supplied `description`) so a
/// misleading description cannot hide the shell command being approved.
fn format_permission_title_value(name: &str, args: &Value) -> String {
    if name == "bash" {
        if let Some(bg) = args["bg"].as_str().filter(|s| !s.trim().is_empty()) {
            return format!("Background job `{bg}`");
        }
        let cmd = args["command"]
            .as_str()
            .or_else(|| args["raw"].as_str())
            .unwrap_or("");
        let short: String = cmd.chars().take(72).collect();
        let cwd_prefix = args["cwd"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|c| format!("[in {c}] "))
            .unwrap_or_default();
        if args["background"].as_bool().unwrap_or(false) {
            return format!("Run background {cwd_prefix}`{short}`");
        }
        return format!("Run {cwd_prefix}`{short}`");
    }
    format_tool_title_value(name, args)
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
            } else if let Some(desc) = args["description"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let short: String = desc.chars().take(72).collect();
                if args["background"].as_bool().unwrap_or(false) {
                    format!("Run background: {short}")
                } else {
                    short
                }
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
