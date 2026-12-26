//! Generic Agent Client Protocol (ACP v1) stdio JSON-RPC 2.0 client driver.
//!
//! Spawns any ACP-compatible coding agent (such as `opencode acp`, `gemini --experimental-acp`,
//! `claude-code-acp`, `codex-acp`, `goose acp`, etc.) and bridges `session/update` notifications
//! and `session/request_permission` reverse requests into Entropy's [`HarnessEvent`] stream.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use entropy::{
    Chat, EventSink, ExternalHarnessKind, ExternalHarnessSpec, HarnessEvent, ModelInfo,
    SessionManager, TaskItem, TaskStatus,
};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{Mutex, mpsc, watch};

use super::{
    DEFAULT_EXTERNAL_CONTEXT_WINDOW, ExternalTurnRequest, build_harness_command,
    emit_assistant_text, emit_assistant_tool_call, emit_tool_result, emit_turn_metrics,
    format_stderr_tail, normalize_external_tool_call, persist_external_chat, read_bounded_line,
    request_external_approval, spawn_stderr_collector,
};

const ACP_PROTOCOL_VERSION: u32 = 1;

/// Probes an ACP v1 agent's advertised model list via `initialize` + `session/new`.
pub(crate) async fn probe_acp_models(
    spec: &ExternalHarnessSpec,
    workspace_root: &Path,
) -> anyhow::Result<(Vec<ModelInfo>, Option<String>)> {
    let mut proc = AcpClientProcess::spawn(spec, workspace_root).await?;
    let cwd = workspace_root.to_string_lossy().to_string();
    let res = proc
        .call_simple(
            "session/new",
            json!({
                "cwd": cwd,
                "mcpServers": [],
            }),
        )
        .await?;
    Ok(parse_acp_session_models(&res))
}

pub(crate) fn parse_acp_session_models(res: &Value) -> (Vec<ModelInfo>, Option<String>) {
    let mut out = Vec::new();
    let mut current = res["models"]["currentModelId"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);

    if let Some(arr) = res["models"]["availableModels"].as_array() {
        for m in arr {
            let Some(id) = m["modelId"]
                .as_str()
                .or_else(|| m["id"].as_str())
                .filter(|s| !s.trim().is_empty())
            else {
                continue;
            };
            let label = m["name"]
                .as_str()
                .filter(|n| !n.eq_ignore_ascii_case(id))
                .map(str::to_string);
            out.push(ModelInfo {
                id: id.to_string(),
                context_window: entropy::infer_context_window(id),
                max_context_window: None,
                label,
                load_status: None,
                rank: None,
            });
        }
    }

    // Fallback: also inspect ACP `configOptions` with `id == "model"` or `category == "model"`.
    if out.is_empty()
        && let Some(opts) = res["configOptions"].as_array()
    {
        for opt in opts {
            let is_model = opt["id"].as_str() == Some("model")
                || opt["category"].as_str() == Some("model");
            if !is_model {
                continue;
            }
            if current.is_none() {
                current = opt["currentValue"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string);
            }
            if let Some(values) = opt["options"].as_array() {
                for v in values {
                    let Some(id) = v["value"].as_str().filter(|s| !s.trim().is_empty()) else {
                        continue;
                    };
                    let label = v["name"]
                        .as_str()
                        .filter(|n| !n.eq_ignore_ascii_case(id))
                        .map(str::to_string);
                    out.push(ModelInfo {
                        id: id.to_string(),
                        context_window: entropy::infer_context_window(id),
                        max_context_window: None,
                        label,
                        load_status: None,
                        rank: None,
                    });
                }
            }
        }
    }

    if current.is_none() {
        current = out.first().map(|m| m.id.clone());
    }
    (out, current)
}

/// Live ACP v1 stdio child process with an initialized JSON-RPC session.
pub(crate) struct AcpClientProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    next_id: u64,
    active_session_id: Option<String>,
    applied_model: Option<String>,
    applied_mode: Option<String>,
    supports_load_session: bool,
    supports_resume_session: bool,
    line_buf: Vec<u8>,
}

struct TrackedAcpTool {
    name: String,
    completed: bool,
    output: String,
}

impl AcpClientProcess {
    pub(crate) async fn spawn(
        spec: &ExternalHarnessSpec,
        workspace_root: &Path,
    ) -> anyhow::Result<Self> {
        let mut cmd = build_harness_command(spec, &[], workspace_root);
        let mut child = cmd.spawn().with_context(|| {
            format!(
                "failed to spawn ACP harness `{}` (is it installed and on PATH?)",
                spec.command_display()
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .context("ACP harness child missing stdin pipe")?;
        let stdout = child
            .stdout
            .take()
            .context("ACP harness child missing stdout pipe")?;
        let stderr = child
            .stderr
            .take()
            .context("ACP harness child missing stderr pipe")?;
        let stderr_tail = spawn_stderr_collector(stderr);

        let mut proc = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            next_id: 1,
            active_session_id: None,
            applied_model: None,
            applied_mode: None,
            supports_load_session: false,
            supports_resume_session: false,
            line_buf: Vec::with_capacity(8192),
        };
        proc.initialize().await?;
        Ok(proc)
    }

    pub(crate) fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn send_json(&mut self, msg: &Value) -> anyhow::Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .context("writing JSON-RPC message to ACP harness")?;
        self.stdin
            .flush()
            .await
            .context("flushing ACP harness stdin")?;
        Ok(())
    }

    async fn call_simple(&mut self, method: &str, params: Value) -> anyhow::Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .await?;

        loop {
            let Some(line) = read_bounded_line(&mut self.stdout, &mut self.line_buf).await? else {
                let tail = format_stderr_tail(&self.stderr_tail).await;
                bail!("ACP harness closed stdout while waiting for `{method}`{tail}");
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if val.get("id").and_then(Value::as_u64) == Some(id) {
                if let Some(err) = val.get("error") {
                    let msg = err["message"].as_str().unwrap_or("ACP error");
                    bail!("ACP `{method}` failed: {msg}");
                }
                return Ok(val.get("result").cloned().unwrap_or(Value::Null));
            }
            // Reject unexpected reverse requests during setup cleanly.
            if let Some(req_id) = val.get("id").cloned()
                && val.get("method").is_some()
            {
                let _ = self
                    .send_json(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32601, "message": "method not supported during setup" }
                    }))
                    .await;
            }
        }
    }

    async fn initialize(&mut self) -> anyhow::Result<()> {
        let res = self
            .call_simple(
                "initialize",
                json!({
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "clientCapabilities": {},
                    "clientInfo": {
                        "name": "entropy-tui",
                        "title": "Entropy TUI",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await?;
        let caps = &res["agentCapabilities"];
        self.supports_load_session = caps["loadSession"].as_bool().unwrap_or(false);
        self.supports_resume_session = caps["sessionCapabilities"]["resume"].is_object()
            || caps["sessionCapabilities"]["resume"].as_bool().unwrap_or(false);
        Ok(())
    }

    async fn ensure_session(
        &mut self,
        req: &ExternalTurnRequest,
        chat: &Chat,
    ) -> anyhow::Result<String> {
        if let Some(sid) = self.active_session_id.clone() {
            return Ok(sid);
        }
        let cwd = req.workspace_root.to_string_lossy().to_string();

        // Attempt to resume a saved ACP session when available and supported.
        if let Some(saved) = chat
            .external_session
            .as_ref()
            .filter(|s| s.kind == ExternalHarnessKind::Acp && !s.session_id.trim().is_empty())
        {
            if self.supports_resume_session {
                if self
                    .call_simple(
                        "session/resume",
                        json!({
                            "sessionId": saved.session_id,
                            "cwd": cwd,
                            "mcpServers": [],
                        }),
                    )
                    .await
                    .is_ok()
                {
                    self.active_session_id = Some(saved.session_id.clone());
                    return Ok(saved.session_id.clone());
                }
            } else if self.supports_load_session
                && self
                    .call_simple(
                        "session/load",
                        json!({
                            "sessionId": saved.session_id,
                            "cwd": cwd,
                            "mcpServers": [],
                        }),
                    )
                    .await
                    .is_ok()
            {
                self.active_session_id = Some(saved.session_id.clone());
                return Ok(saved.session_id.clone());
            }
        }

        let res = self
            .call_simple(
                "session/new",
                json!({
                    "cwd": cwd,
                    "mcpServers": [],
                }),
            )
            .await?;
        let sid = res["sessionId"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .context("ACP `session/new` did not return a `sessionId`")?
            .to_string();
        self.active_session_id = Some(sid.clone());
        Ok(sid)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_turn(
        &mut self,
        sessions: &SessionManager,
        sink: &Arc<dyn EventSink>,
        req: &ExternalTurnRequest,
        chat: &mut Chat,
        mut stopped: watch::Receiver<bool>,
        mut steer_rx: mpsc::UnboundedReceiver<Value>,
        _follow_up_rx: mpsc::UnboundedReceiver<Value>,
    ) -> anyhow::Result<()> {
        let started = Instant::now();
        let session_id = self.ensure_session(req, chat).await?;

        // Apply optional model / plan-mode changes best-effort.
        if let Some(model) = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
            && self.applied_model.as_deref() != Some(model)
        {
            if self
                .call_simple(
                    "session/set_model",
                    json!({ "sessionId": session_id, "modelId": model }),
                )
                .await
                .is_ok()
            {
                self.applied_model = Some(model.to_string());
            }
        }
        let target_mode = if req.plan_mode { "plan" } else { "build" };
        if self.applied_mode.as_deref() != Some(target_mode) {
            if self
                .call_simple(
                    "session/set_mode",
                    json!({ "sessionId": session_id, "modeId": target_mode }),
                )
                .await
                .is_ok()
            {
                self.applied_mode = Some(target_mode.to_string());
            }
        }

        persist_external_chat(
            &req.store,
            chat,
            ExternalHarnessKind::Acp,
            req.provider_id.as_deref(),
            Some(&session_id),
        )
        .await;

        let prompt_id = self.next_id;
        self.next_id += 1;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "id": prompt_id,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": req.prompt }],
            }
        }))
        .await?;

        let mut streaming_text = String::new();
        let mut streaming_thought = String::new();
        let mut tracked_tools: HashMap<String, TrackedAcpTool> = HashMap::new();
        let mut tool_calls_count: usize = 0;
        let mut cancel_sent = false;
        let mut usage_used: u64 = 0;
        let mut usage_size: u64 = DEFAULT_EXTERNAL_CONTEXT_WINDOW;

        loop {
            let next_line = tokio::select! {
                biased;
                _ = super::wait_cancelled(&mut stopped), if !cancel_sent => {
                    cancel_sent = true;
                    let _ = self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": { "sessionId": session_id }
                    })).await;
                    continue;
                }
                Some(steer_msg) = steer_rx.recv() => {
                    let steer_text = super::extract_prompt_text_from_message(&steer_msg);
                    if !steer_text.trim().is_empty() {
                        let _ = self.send_json(&json!({
                            "jsonrpc": "2.0",
                            "method": "session/prompt",
                            "params": {
                                "sessionId": session_id,
                                "prompt": [{ "type": "text", "text": steer_text }],
                                "_meta": { "steer": true },
                            }
                        })).await;
                    }
                    continue;
                }
                line_res = read_bounded_line(&mut self.stdout, &mut self.line_buf) => line_res?,
            };

            let Some(line) = next_line else {
                let tail = format_stderr_tail(&self.stderr_tail).await;
                if cancel_sent {
                    break;
                }
                bail!("ACP harness process exited unexpectedly mid-turn{tail}");
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };

            // 1. Response to our `session/prompt` request -> turn finished.
            if msg.get("id").and_then(Value::as_u64) == Some(prompt_id) {
                if let Some(err) = msg.get("error") {
                    let emsg = err["message"].as_str().unwrap_or("ACP prompt error");
                    if !cancel_sent {
                        bail!("ACP prompt failed: {emsg}");
                    }
                }
                break;
            }

            // 2. Reverse request from the ACP agent (e.g. `session/request_permission`).
            if let Some(req_id) = msg.get("id").cloned()
                && let Some(method) = msg["method"].as_str()
            {
                let params = msg.get("params").cloned().unwrap_or(Value::Null);
                if method == "session/request_permission" {
                    let resp = handle_acp_permission_request(
                        sessions,
                        sink,
                        &chat.id,
                        &params,
                        req.approvals,
                        &mut stopped,
                    )
                    .await;
                    self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": resp,
                    }))
                    .await?;
                } else {
                    self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32601,
                            "message": format!("Entropy ACP client does not implement `{method}`")
                        }
                    }))
                    .await?;
                }
                continue;
            }

            // 3. `session/update` streaming notification.
            if msg["method"].as_str() == Some("session/update") {
                let update = &msg["params"]["update"];
                match update["sessionUpdate"].as_str().unwrap_or("") {
                    "agent_message_chunk" => {
                        if let Some(text) = extract_acp_chunk_text(update) {
                            streaming_text.push_str(&text);
                            sink.emit(HarnessEvent::Delta {
                                chat: chat.id.clone(),
                                content: streaming_text.clone(),
                                reasoning: streaming_thought.clone(),
                            });
                        }
                    }
                    "agent_thought_chunk" => {
                        if let Some(text) = extract_acp_chunk_text(update) {
                            streaming_thought.push_str(&text);
                            sink.emit(HarnessEvent::Delta {
                                chat: chat.id.clone(),
                                content: streaming_text.clone(),
                                reasoning: streaming_thought.clone(),
                            });
                        }
                    }
                    "tool_call" => {
                        let call_id = update["toolCallId"]
                            .as_str()
                            .unwrap_or("acp-tool")
                            .to_string();
                        let raw_title = update["title"]
                            .as_str()
                            .or_else(|| update["kind"].as_str())
                            .unwrap_or("tool");
                        let raw_input = update
                            .get("rawInput")
                            .filter(|v| !v.is_null())
                            .cloned()
                            .unwrap_or_else(|| json!({ "title": raw_title }));
                        let (tool_name, args_str) =
                            normalize_external_tool_call(raw_title, &raw_input);
                        let lead_text = (!streaming_text.is_empty()).then(|| streaming_text.clone());
                        let lead_thought =
                            (!streaming_thought.is_empty()).then(|| streaming_thought.clone());
                        streaming_text.clear();
                        streaming_thought.clear();
                        emit_assistant_tool_call(
                            sink,
                            chat,
                            &call_id,
                            &tool_name,
                            &args_str,
                            lead_text.as_deref(),
                            lead_thought.as_deref(),
                        );
                        tool_calls_count += 1;
                        let mut entry = TrackedAcpTool {
                            name: tool_name,
                            completed: false,
                            output: String::new(),
                        };
                        if let Some(chunk) = extract_acp_tool_content(update) {
                            entry.output.push_str(&chunk);
                            sink.emit(HarnessEvent::ToolOutput {
                                chat: chat.id.clone(),
                                call: call_id.clone(),
                                chunk,
                            });
                        }
                        if matches!(
                            update["status"].as_str(),
                            Some("completed" | "failed" | "cancelled")
                        ) {
                            entry.completed = true;
                            let body = if entry.output.trim().is_empty() {
                                format!("({})", update["status"].as_str().unwrap_or("completed"))
                            } else {
                                entry.output.clone()
                            };
                            emit_tool_result(sink, chat, &call_id, &entry.name, body);
                        }
                        tracked_tools.insert(call_id, entry);
                    }
                    "tool_call_update" => {
                        let call_id = update["toolCallId"]
                            .as_str()
                            .unwrap_or("acp-tool")
                            .to_string();
                        let entry = tracked_tools.entry(call_id.clone()).or_insert_with(|| {
                            let raw_title = update["title"].as_str().unwrap_or("tool");
                            let (name, args) = normalize_external_tool_call(
                                raw_title,
                                &update["rawInput"],
                            );
                            emit_assistant_tool_call(sink, chat, &call_id, &name, &args, None, None);
                            tool_calls_count += 1;
                            TrackedAcpTool {
                                name,
                                completed: false,
                                output: String::new(),
                            }
                        });
                        if let Some(chunk) = extract_acp_tool_content(update)
                            && !chunk.is_empty()
                        {
                            entry.output.push_str(&chunk);
                            sink.emit(HarnessEvent::ToolOutput {
                                chat: chat.id.clone(),
                                call: call_id.clone(),
                                chunk,
                            });
                        }
                        if let Some(raw_out) = update.get("rawOutput").and_then(Value::as_str)
                            && entry.output.is_empty()
                            && !raw_out.is_empty()
                        {
                            entry.output.push_str(raw_out);
                        }
                        if !entry.completed
                            && matches!(
                                update["status"].as_str(),
                                Some("completed" | "failed" | "cancelled")
                            )
                        {
                            entry.completed = true;
                            let status = update["status"].as_str().unwrap_or("completed");
                            let body = if entry.output.trim().is_empty() {
                                format!("({status})")
                            } else {
                                entry.output.clone()
                            };
                            emit_tool_result(sink, chat, &call_id, &entry.name, body);
                        }
                    }
                    "plan" => {
                        if let Some(entries) = update["entries"].as_array() {
                            let tasks: Vec<TaskItem> = entries
                                .iter()
                                .enumerate()
                                .filter_map(|(i, e)| {
                                    let title = e["content"].as_str()?.trim();
                                    if title.is_empty() {
                                        return None;
                                    }
                                    let status = match e["status"].as_str().unwrap_or("pending") {
                                        "completed" | "done" => TaskStatus::Done,
                                        "in_progress" => TaskStatus::InProgress,
                                        "failed" | "blocked" => TaskStatus::Blocked,
                                        _ => TaskStatus::Pending,
                                    };
                                    Some(TaskItem {
                                        id: format!("acp-{}", i + 1),
                                        title: title.to_string(),
                                        status,
                                    })
                                })
                                .collect();
                            chat.tasks = tasks.clone();
                            sink.emit(HarnessEvent::Tasks {
                                chat: chat.id.clone(),
                                tasks,
                            });
                        }
                    }
                    "usage_update" => {
                        let used = update["used"].as_u64().unwrap_or(0);
                        let size = update["size"]
                            .as_u64()
                            .filter(|&s| s > 0)
                            .unwrap_or(usage_size);
                        usage_used = used;
                        usage_size = size;
                        sink.emit(HarnessEvent::Usage {
                            chat: chat.id.clone(),
                            used,
                            size,
                            prompt: used,
                            completion: 0,
                            cached: 0,
                            cache_write: 0,
                            estimated: false,
                        });
                    }
                    _ => {}
                }
            }
        }

        // Flush any uncompleted tool calls so the transcript never has dangling tool_calls.
        for (call_id, entry) in tracked_tools {
            if !entry.completed {
                let body = if entry.output.trim().is_empty() {
                    if cancel_sent {
                        "(cancelled)".to_string()
                    } else {
                        "(completed)".to_string()
                    }
                } else {
                    entry.output
                };
                emit_tool_result(sink, chat, &call_id, &entry.name, body);
            }
        }

        // Finalize accumulated assistant text/reasoning.
        if !streaming_text.is_empty() || !streaming_thought.is_empty() {
            emit_assistant_text(
                sink,
                chat,
                &streaming_text,
                (!streaming_thought.is_empty()).then_some(streaming_thought.as_str()),
            );
        }

        emit_turn_metrics(
            sink,
            &chat.id,
            started.elapsed().as_millis() as u64,
            tool_calls_count,
            usage_used,
            0,
            0,
            0,
            None,
        );
        persist_external_chat(
            &req.store,
            chat,
            ExternalHarnessKind::Acp,
            req.provider_id.as_deref(),
            Some(&session_id),
        )
        .await;
        Ok(())
    }
}

fn extract_acp_chunk_text(update: &Value) -> Option<String> {
    if let Some(text) = update["content"]["text"].as_str() {
        return Some(text.to_string());
    }
    if let Some(text) = update["text"].as_str() {
        return Some(text.to_string());
    }
    None
}

fn extract_acp_tool_content(update: &Value) -> Option<String> {
    let items = update["content"].as_array()?;
    let mut out = String::new();
    for item in items {
        match item["type"].as_str().unwrap_or("") {
            "content" => {
                if let Some(t) = item["content"]["text"].as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            "diff" => {
                let path = item["path"].as_str().unwrap_or("file");
                let old_t = item["oldText"].as_str().unwrap_or("");
                let new_t = item["newText"].as_str().unwrap_or("");
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&entropy::unified_diff(path, old_t, new_t, 3, 200));
            }
            "text" => {
                if let Some(t) = item["text"].as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            _ => {}
        }
    }
    (!out.is_empty()).then_some(out)
}

async fn handle_acp_permission_request(
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    chat_id: &str,
    params: &Value,
    approvals: entropy::ApprovalPolicy,
    stopped: &mut watch::Receiver<bool>,
) -> Value {
    let tc = &params["toolCall"];
    let call_id = tc["toolCallId"]
        .as_str()
        .unwrap_or("acp-perm")
        .to_string();
    let title = tc["title"]
        .as_str()
        .or_else(|| tc["kind"].as_str())
        .unwrap_or("external_tool");
    let raw_in = tc
        .get("rawInput")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!({ "title": title }));
    let (tool_name, args_str) = normalize_external_tool_call(title, &raw_in);

    let allowed = request_external_approval(
        sessions,
        sink,
        chat_id,
        &call_id,
        &tool_name,
        &args_str,
        approvals,
        stopped,
    )
    .await;

    let options = params["options"].as_array();
    let pick = |kinds: &[&str]| -> Option<String> {
        let opts = options?;
        for want in kinds {
            if let Some(id) = opts.iter().find_map(|o| {
                let kind = o["kind"].as_str().unwrap_or("");
                (kind == *want)
                    .then(|| o["optionId"].as_str().map(str::to_string))
                    .flatten()
            }) {
                return Some(id);
            }
        }
        None
    };

    if allowed {
        let option_id = pick(&["allow_once", "allow_always"])
            .or_else(|| {
                options.and_then(|opts| {
                    opts.first()
                        .and_then(|o| o["optionId"].as_str().map(str::to_string))
                })
            })
            .unwrap_or_else(|| "allow_once".into());
        json!({ "outcome": { "outcome": "selected", "optionId": option_id } })
    } else if *stopped.borrow() {
        json!({ "outcome": { "outcome": "cancelled" } })
    } else {
        let option_id = pick(&["reject_once", "reject_always"]).unwrap_or_else(|| "reject_once".into());
        json!({ "outcome": { "outcome": "selected", "optionId": option_id } })
    }
}
