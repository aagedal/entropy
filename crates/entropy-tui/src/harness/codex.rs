//! Native OpenAI Codex CLI driver (`codex app-server --stdio`, protocol v2).
//!
//! Talks directly to `codex app-server` over newline-delimited JSON-RPC 2.0 on stdio:
//! - Preserves the user's ChatGPT Plus/Pro/Team or Codex CLI auth (`codex login`).
//! - Discovers live models via `model/list`.
//! - Persists & resumes Codex threads (`thread/start`, `thread/resume`, `thread/compact/start`).
//! - Streams text, reasoning, tool cards, live bash output, plan tasks, and token usage.
//! - Supports mid-turn steering (`turn/steer`), cancellation (`turn/interrupt`), interactive
//!   command/file-change approvals, and `item/tool/requestUserInput` questions.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use entropy::{
    ApprovalPolicy, Chat, EventSink, ExternalHarnessKind, ExternalHarnessSpec, HarnessEvent,
    ModelInfo, ReasoningEffort, ReasoningSummary, SandboxMode, SessionManager, TaskItem,
    TaskStatus, UserQuestionItem,
};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{Mutex, mpsc, watch};

use super::{
    BoundedLineReader, DEFAULT_EXTERNAL_CONTEXT_WINDOW, ExternalToolInfo, ExternalToolSource,
    ExternalTurnRequest, HARNESS_CANCEL_GRACE, HARNESS_RPC_TIMEOUT, MAX_HARNESS_LINE_BYTES,
    build_harness_command, emit_assistant_text, emit_assistant_tool_call, emit_tool_result,
    emit_turn_metrics, format_stderr_tail, harness_usage_model, HarnessTurnUsage, normalize_external_tool_call, persist_external_chat,
    request_external_approval, spawn_stderr_collector,
};

/// Returns Codex CLI app-server built-in tool/capability entries.
pub(crate) fn catalog_codex_tools(source: ExternalToolSource) -> Vec<ExternalToolInfo> {
    let items: &[(&str, &str, &str)] = &[
        (
            "commandExecution",
            "Run shell commands in the workspace",
            "Executes shell commands under Codex CLI's configured sandbox and approval policy (`item/commandExecution/requestApproval` bridged into Entropy's approval bar).\n\nNote: Codex `app-server` manages built-in tool system prompts internally and does not expose their verbatim instructions over JSON-RPC.",
        ),
        (
            "fileChange",
            "Apply unified patches / file edits",
            "Applies structured file edits/patches in the workspace (`item/fileChange/requestApproval` bridged into Entropy's approval bar).\n\nNote: Codex `app-server` manages built-in tool system prompts internally and does not expose their verbatim instructions over JSON-RPC.",
        ),
        (
            "webSearch",
            "Search the web via Codex built-in search",
            "Performs web searches when enabled in Codex CLI configuration.",
        ),
        (
            "requestUserInput",
            "Ask structured clarifying questions",
            "Prompts the user with multiple-choice or freeform clarification questions (`item/tool/requestUserInput` bridged into Entropy's clarification card).",
        ),
        (
            "plan",
            "Maintain step-by-step task plan",
            "Publishes structured plan/task progress updates (`turn/plan/updated` synced into Entropy's task strip).",
        ),
        (
            "mcpToolCall",
            "Invoke configured Codex MCP server tools",
            "Calls tools exposed by MCP servers configured in Codex CLI. Any live MCP tools discovered via `mcpServerStatus/list` are listed individually below with their verbatim instructions and JSON schemas.",
        ),
    ];
    items
        .iter()
        .map(|&(name, summary, instructions)| ExternalToolInfo {
            name: name.to_string(),
            category: "Built-in".to_string(),
            source,
            summary: summary.to_string(),
            instructions: Some(instructions.to_string()),
            instructions_from_harness: false,
            input_schema: None,
        })
        .collect()
}

/// Parses live MCP tool definitions (including verbatim descriptions & input schemas) from Codex
/// app-server's `mcpServerStatus/list` RPC response.
pub(crate) fn parse_codex_mcp_status_tools(res: &Value) -> Vec<ExternalToolInfo> {
    let mut out = Vec::new();
    let Some(servers) = res["data"].as_array() else {
        return out;
    };
    for srv in servers {
        let server_name = srv["name"].as_str().unwrap_or("mcp").trim();
        if server_name.is_empty() {
            continue;
        }
        let category = format!("MCP ({server_name})");
        if let Some(tools_map) = srv["tools"].as_object() {
            let mut keys: Vec<&String> = tools_map.keys().collect();
            keys.sort();
            for tool_key in keys {
                let tool_val = &tools_map[tool_key];
                let tool_name = tool_val["name"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(tool_key.as_str());
                let desc = tool_val["description"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let schema = tool_val
                    .get("inputSchema")
                    .or_else(|| tool_val.get("input_schema"))
                    .filter(|v| !v.is_null())
                    .cloned();
                let summary = desc
                    .and_then(|d| d.lines().next())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("MCP tool on `{server_name}`"));
                out.push(ExternalToolInfo {
                    name: format!("mcp__{server_name}__{tool_name}"),
                    category: category.clone(),
                    source: ExternalToolSource::Live,
                    summary,
                    instructions: desc.map(str::to_string),
                    instructions_from_harness: desc.is_some(),
                    input_schema: schema,
                });
            }
        }
    }
    out
}

pub(crate) fn fallback_codex_models() -> Vec<ModelInfo> {
    vec![ModelInfo {
        id: "default".into(),
        context_window: Some(400_000),
        max_context_window: None,
        label: Some("Codex CLI default".into()),
        load_status: None,
        rank: None,
    }]
}

fn codex_approval_policy(approvals: ApprovalPolicy) -> &'static str {
    match approvals {
        ApprovalPolicy::Never => "never",
        ApprovalPolicy::Commands | ApprovalPolicy::Everything => "on-request",
    }
}

fn codex_sandbox_mode(plan_mode: bool, sandbox: SandboxMode) -> &'static str {
    if plan_mode {
        "read-only"
    } else {
        match sandbox {
            SandboxMode::Off => "danger-full-access",
            SandboxMode::Workspace | SandboxMode::WorkspaceNet => "workspace-write",
        }
    }
}

fn codex_effort_value(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Auto => None,
        ReasoningEffort::Off => Some("none"),
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::XHigh => Some("xhigh"),
    }
}

fn codex_summary_value(summary: ReasoningSummary) -> Option<&'static str> {
    match summary {
        ReasoningSummary::Auto => Some("auto"),
        ReasoningSummary::Concise => Some("concise"),
        ReasoningSummary::Detailed => Some("detailed"),
        ReasoningSummary::None => Some("none"),
    }
}

/// Probes available models and live tools (including MCP schemas) from `codex app-server`.
pub(crate) async fn probe_codex(
    spec: &ExternalHarnessSpec,
    workspace_root: &Path,
) -> anyhow::Result<(Vec<ModelInfo>, Option<String>, Vec<ExternalToolInfo>)> {
    let mut proc = CodexClientProcess::spawn(spec, workspace_root).await?;
    let (models, default_model) = proc.list_models().await?;
    let tools = proc
        .list_tools()
        .await
        .unwrap_or_else(|_| catalog_codex_tools(ExternalToolSource::Catalog));
    Ok((models, default_model, tools))
}

#[cfg(test)]
pub(crate) async fn probe_codex_models(
    spec: &ExternalHarnessSpec,
    workspace_root: &Path,
) -> anyhow::Result<(Vec<ModelInfo>, Option<String>)> {
    let (models, default_model, _) = probe_codex(spec, workspace_root).await?;
    Ok((models, default_model))
}

/// Live `codex app-server --stdio` child process with an initialized JSON-RPC v2 connection.
pub(crate) struct CodexClientProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BoundedLineReader<BufReader<ChildStdout>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    next_id: u64,
    active_thread_id: Option<String>,
    applied_sandbox: Option<&'static str>,
    /// Model the active thread runs on, as reported by `thread/start` / `thread/resume`.
    active_model: Option<String>,
    /// Set once the transport is desynchronized (timeout, cancel mid-RPC, EOF, line overflow, or
    /// cancel-grace force-kill) so warm-pool callers evict the process immediately.
    tainted: bool,
}

impl Drop for CodexClientProcess {
    fn drop(&mut self) {
        entropy::tools::kill_process_group(self.child.id());
    }
}

struct TrackedCodexTool {
    name: String,
    completed: bool,
}

impl CodexClientProcess {
    pub(crate) async fn spawn(
        spec: &ExternalHarnessSpec,
        workspace_root: &Path,
    ) -> anyhow::Result<Self> {
        let extra: Vec<String> = if !super::codex_args_have_subcommand(&spec.args) {
            vec!["app-server".to_string(), "--stdio".to_string()]
        } else {
            Vec::new()
        };
        let mut cmd = build_harness_command(spec, &extra, workspace_root);
        let mut child = cmd.spawn().with_context(|| {
            format!(
                "failed to spawn Codex CLI `{}` (is `codex` installed and logged in?)",
                spec.command_display()
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .context("Codex app-server missing stdin pipe")?;
        let stdout = child
            .stdout
            .take()
            .context("Codex app-server missing stdout pipe")?;
        let stderr = child
            .stderr
            .take()
            .context("Codex app-server missing stderr pipe")?;
        let stderr_tail = spawn_stderr_collector(stderr);

        let mut proc = Self {
            child,
            stdin,
            stdout: BoundedLineReader::new(BufReader::new(stdout), MAX_HARNESS_LINE_BYTES),
            stderr_tail,
            next_id: 1,
            active_thread_id: None,
            applied_sandbox: None,
            active_model: None,
            tainted: false,
        };
        proc.initialize().await?;
        Ok(proc)
    }

    pub(crate) fn is_alive(&mut self) -> bool {
        !self.tainted && matches!(self.child.try_wait(), Ok(None))
    }

    async fn send_json(&mut self, msg: &Value) -> anyhow::Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .context("writing JSON-RPC message to Codex app-server")?;
        self.stdin
            .flush()
            .await
            .context("flushing Codex app-server stdin")?;
        Ok(())
    }

    async fn call_simple(&mut self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.call_simple_cancellable(method, params, None).await
    }

    async fn call_simple_cancellable(
        &mut self,
        method: &str,
        params: Value,
        mut stopped: Option<&mut watch::Receiver<bool>>,
    ) -> anyhow::Result<Value> {
        if stopped.as_ref().is_some_and(|s| *s.borrow()) {
            bail!("cancelled");
        }
        let id = self.next_id;
        self.next_id += 1;
        // Mark tainted before writing/awaiting so dropping this future mid-flight (e.g. via
        // `tokio::select!`) leaves the process tainted for pool eviction; cleared once the
        // matching response arrives and the stream is synchronized again.
        let prev_tainted = self.tainted;
        self.tainted = true;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .await?;

        let deadline = tokio::time::Instant::now() + HARNESS_RPC_TIMEOUT;
        loop {
            let line = tokio::select! {
                biased;
                _ = async {
                    if let Some(ref mut s) = stopped {
                        super::wait_cancelled(s).await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    self.tainted = true;
                    bail!("cancelled while waiting for Codex `{method}`");
                }
                _ = tokio::time::sleep_until(deadline) => {
                    self.tainted = true;
                    let tail = format_stderr_tail(&self.stderr_tail).await;
                    bail!("Codex app-server timed out waiting for `{method}`{tail}");
                }
                res = self.stdout.next_line() => {
                    match res {
                        Ok(Some(line)) => line,
                        Ok(None) => {
                            self.tainted = true;
                            let tail = format_stderr_tail(&self.stderr_tail).await;
                            bail!("Codex app-server closed stdout while waiting for `{method}`{tail}");
                        }
                        Err(e) => {
                            self.tainted = true;
                            return Err(e);
                        }
                    }
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            // Handle notifications and reverse requests BEFORE matching response IDs so a
            // server-initiated request sharing our numeric ID cannot be mistaken for our reply,
            // and reply `-32601` to reverse requests during setup to avoid deadlocks.
            if val.get("method").is_some() {
                if let Some(req_id) = val.get("id").cloned() {
                    let _ = self
                        .send_json(&json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": { "code": -32601, "message": "method not supported during setup" }
                        }))
                        .await;
                }
                continue;
            }
            if val.get("id").and_then(Value::as_u64) == Some(id) {
                self.tainted = prev_tainted;
                if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
                    let msg = err["message"].as_str().unwrap_or("Codex RPC error");
                    bail!("Codex `{method}` failed: {msg}");
                }
                return Ok(val.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }

    async fn initialize(&mut self) -> anyhow::Result<()> {
        let _ = self
            .call_simple(
                "initialize",
                json!({
                    "clientInfo": {
                        "name": "entropy-tui",
                        "title": "Entropy TUI",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "capabilities": {
                        "experimentalApi": true,
                    }
                }),
            )
            .await?;
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "method": "initialized",
            "params": {}
        }))
        .await?;
        Ok(())
    }

    pub(crate) async fn list_models(&mut self) -> anyhow::Result<(Vec<ModelInfo>, Option<String>)> {
        let res = self.call_simple("model/list", json!({})).await?;
        let mut out = Vec::new();
        let mut default_model = None;
        if let Some(arr) = res["data"].as_array() {
            for item in arr {
                if item["hidden"].as_bool().unwrap_or(false) {
                    continue;
                }
                let Some(id) = item["model"]
                    .as_str()
                    .or_else(|| item["id"].as_str())
                    .filter(|s| !s.trim().is_empty())
                else {
                    continue;
                };
                if item["isDefault"].as_bool().unwrap_or(false) && default_model.is_none() {
                    default_model = Some(id.to_string());
                }
                let label = item["displayName"]
                    .as_str()
                    .filter(|d| !d.eq_ignore_ascii_case(id))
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
        if default_model.is_none() {
            default_model = out.first().map(|m| m.id.clone());
        }
        Ok((out, default_model))
    }

    pub(crate) async fn list_tools(&mut self) -> anyhow::Result<Vec<ExternalToolInfo>> {
        let mut out = catalog_codex_tools(ExternalToolSource::Live);
        match tokio::time::timeout(
            std::time::Duration::from_secs(2),
            self.call_simple("mcpServerStatus/list", json!({})),
        )
        .await
        {
            Ok(Ok(res)) => {
                out.extend(parse_codex_mcp_status_tools(&res));
                Ok(out)
            }
            // Server replied cleanly with a JSON-RPC error (e.g. `-32601` MethodNotFound on older
            // Codex versions): stream stays synchronized and built-in live tools are authoritative.
            Ok(Err(_)) if !self.tainted => Ok(out),
            Ok(Err(e)) => Err(e),
            Err(_) => {
                // Dropping `call_simple` mid-flight leaves an unanswered RPC on stdout, so taint
                // the process for eviction and avoid suppressing future MCP discovery.
                self.tainted = true;
                bail!("Codex app-server timed out waiting for `mcpServerStatus/list`");
            }
        }
    }

    pub(crate) async fn compact_thread(
        &mut self,
        thread_id: &str,
        workspace_root: &Path,
        mut stopped: Option<&mut watch::Receiver<bool>>,
    ) -> anyhow::Result<()> {
        if self.active_thread_id.as_deref() != Some(thread_id) {
            let cwd = workspace_root.to_string_lossy().to_string();
            let _ = self
                .call_simple_cancellable(
                    "thread/resume",
                    json!({ "threadId": thread_id, "cwd": cwd }),
                    stopped.as_deref_mut(),
                )
                .await?;
            self.active_thread_id = Some(thread_id.to_string());
        }
        let _ = self
            .call_simple_cancellable(
                "thread/compact/start",
                json!({ "threadId": thread_id }),
                stopped,
            )
            .await?;
        Ok(())
    }

    /// Remembers the model a `thread/start` / `thread/resume` response says the thread runs on.
    fn note_thread_model(&mut self, res: &Value) {
        if let Some(model) = res["model"].as_str().map(str::trim).filter(|m| !m.is_empty()) {
            self.active_model = Some(model.to_string());
        }
    }

    async fn ensure_thread(
        &mut self,
        req: &ExternalTurnRequest,
        chat: &Chat,
        stopped: &mut watch::Receiver<bool>,
    ) -> anyhow::Result<String> {
        let sandbox = codex_sandbox_mode(req.plan_mode, req.sandbox);
        let cwd = req.workspace_root.to_string_lossy().to_string();
        let model = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"));
        let approval_policy = codex_approval_policy(req.approvals);

        if let Some(tid) = self.active_thread_id.clone() {
            if chat
                .external_session
                .as_ref()
                .is_some_and(|s| s.kind == ExternalHarnessKind::Codex && s.session_id == tid)
            {
                if self.applied_sandbox == Some(sandbox) {
                    return Ok(tid);
                }
                // Sandbox or plan-mode policy changed on a warm thread: re-apply via `thread/resume`
                // so switching into `/plan` (read-only) or `/sandbox workspace` takes effect.
                let mut params = json!({
                    "threadId": tid,
                    "cwd": cwd,
                    "approvalPolicy": approval_policy,
                    "sandbox": sandbox,
                });
                if let Some(m) = model {
                    params["model"] = Value::String(m.to_string());
                }
                let res = self
                    .call_simple_cancellable("thread/resume", params, Some(stopped))
                    .await?;
                self.note_thread_model(&res);
                self.applied_sandbox = Some(sandbox);
                return Ok(tid);
            }
            // Close the race between async `/clear` or in-place rewind invalidation and a new
            // turn starting on a still-warm process: drop cached thread state so we resume the
            // chat's current thread (if any) or start a fresh `thread/start`.
            self.active_thread_id = None;
            self.applied_sandbox = None;
            self.active_model = None;
        }

        if let Some(saved) = chat
            .external_session
            .as_ref()
            .filter(|s| s.kind == ExternalHarnessKind::Codex && !s.session_id.trim().is_empty())
        {
            let mut params = json!({
                "threadId": saved.session_id,
                "cwd": cwd,
                "approvalPolicy": approval_policy,
                "sandbox": sandbox,
            });
            if let Some(m) = model {
                params["model"] = Value::String(m.to_string());
            }
            match self
                .call_simple_cancellable("thread/resume", params, Some(stopped))
                .await
            {
                Ok(res) => {
                    self.note_thread_model(&res);
                    self.active_thread_id = Some(saved.session_id.clone());
                    self.applied_sandbox = Some(sandbox);
                    return Ok(saved.session_id.clone());
                }
                Err(e) if self.tainted => return Err(e),
                Err(_) => {}
            }
            if *stopped.borrow() {
                bail!("cancelled");
            }
        }

        let mut params = json!({
            "cwd": cwd,
            "approvalPolicy": approval_policy,
            "sandbox": sandbox,
        });
        if let Some(m) = model {
            params["model"] = Value::String(m.to_string());
        }
        let res = self
            .call_simple_cancellable("thread/start", params, Some(stopped))
            .await?;
        let tid = res["thread"]["id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .context("Codex `thread/start` did not return `thread.id`")?
            .to_string();
        self.note_thread_model(&res);
        self.active_thread_id = Some(tid.clone());
        self.applied_sandbox = Some(sandbox);
        Ok(tid)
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
        let thread_id = self.ensure_thread(req, chat, &mut stopped).await?;

        persist_external_chat(
            &req.store,
            chat,
            ExternalHarnessKind::Codex,
            req.provider_id.as_deref(),
            Some(&thread_id),
        )
        .await;

        let mut turn_params = json!({
            "threadId": thread_id,
            "input": [{ "type": "text", "text": req.prompt }],
            "cwd": req.workspace_root.to_string_lossy().to_string(),
            "approvalPolicy": codex_approval_policy(req.approvals),
        });
        if let Some(model) = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
        {
            turn_params["model"] = Value::String(model.to_string());
        }
        if let Some(effort) = codex_effort_value(req.reasoning_effort) {
            turn_params["effort"] = Value::String(effort.to_string());
        }
        if let Some(summary) = codex_summary_value(req.reasoning_summary) {
            turn_params["summary"] = Value::String(summary.to_string());
        }

        let start_res = self
            .call_simple_cancellable("turn/start", turn_params, Some(&mut stopped))
            .await?;
        let mut active_turn_id = start_res["turn"]["id"].as_str().map(str::to_string);

        let mut streaming_text = String::new();
        let mut streaming_reasoning = String::new();
        let mut tracked_tools: HashMap<String, TrackedCodexTool> = HashMap::new();
        let mut tool_calls_count: usize = 0;
        let mut prompt_tokens: u64 = 0;
        let mut completion_tokens: u64 = 0;
        let mut cached_tokens: u64 = 0;
        let mut cache_write_tokens: u64 = 0;
        let mut context_window: u64 = DEFAULT_EXTERNAL_CONTEXT_WINDOW;
        // Thread-cumulative `total.totalTokens` of the previous update, so a re-sent snapshot
        // (e.g. alongside a rate-limit refresh) is not summed into this turn's totals twice.
        let mut last_seen_total: Option<u64> = None;
        let mut cancel_sent = false;
        let mut interrupt_sent = false;
        let mut cancel_deadline: Option<tokio::time::Instant> = None;
        let mut turn_error: Option<String> = None;

        loop {
            let next_line = tokio::select! {
                biased;
                _ = super::wait_cancelled(&mut stopped), if !cancel_sent => {
                    cancel_sent = true;
                    cancel_deadline = Some(tokio::time::Instant::now() + HARNESS_CANCEL_GRACE);
                    if let Some(tid) = active_turn_id.as_deref() {
                        interrupt_sent = true;
                        let req_id = self.next_id;
                        self.next_id += 1;
                        let _ = self.send_json(&json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "method": "turn/interrupt",
                            "params": {
                                "threadId": thread_id,
                                "turnId": tid,
                            }
                        })).await;
                    }
                    continue;
                }
                _ = async {
                    if let Some(dl) = cancel_deadline {
                        tokio::time::sleep_until(dl).await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                }, if cancel_deadline.is_some() => {
                    self.tainted = true;
                    entropy::tools::kill_process_group(self.child.id());
                    let _ = self.child.start_kill();
                    break;
                }
                Some(steer_msg) = steer_rx.recv() => {
                    let steer_text = super::extract_prompt_text_from_message(&steer_msg);
                    if !steer_text.trim().is_empty()
                        && let Some(tid) = active_turn_id.as_deref()
                    {
                        chat.messages.push(steer_msg.clone());
                        sink.emit(HarnessEvent::Message {
                            chat: chat.id.clone(),
                            message: steer_msg,
                        });
                        let req_id = self.next_id;
                        self.next_id += 1;
                        let _ = self.send_json(&json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "method": "turn/steer",
                            "params": {
                                "threadId": thread_id,
                                "expectedTurnId": tid,
                                "input": [{ "type": "text", "text": steer_text }],
                            }
                        })).await;
                    }
                    continue;
                }
                line_res = self.stdout.next_line() => match line_res {
                    Ok(line) => line,
                    Err(e) => {
                        self.tainted = true;
                        turn_error = Some(format!("reading Codex app-server stdout: {e}"));
                        break;
                    }
                },
            };

            let Some(line) = next_line else {
                let tail = format_stderr_tail(&self.stderr_tail).await;
                if cancel_sent {
                    break;
                }
                self.tainted = true;
                turn_error = Some(format!(
                    "Codex app-server exited unexpectedly mid-turn{tail}"
                ));
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };

            // 1. Server-initiated reverse requests (approvals & user questions).
            if let Some(req_id) = msg.get("id").cloned()
                && let Some(method) = msg["method"].as_str()
            {
                let params = msg.get("params").cloned().unwrap_or(Value::Null);
                let response_result = match method {
                    "item/commandExecution/requestApproval" => {
                        let call_id = params["itemId"].as_str().unwrap_or("codex-cmd");
                        let command = params["command"].as_str().unwrap_or("command");
                        let mut args_obj = json!({ "command": command });
                        if let Some(cwd) = params["cwd"].as_str() {
                            args_obj["cwd"] = Value::String(cwd.to_string());
                        }
                        if let Some(reason) = params["reason"].as_str() {
                            args_obj["description"] = Value::String(reason.to_string());
                        }
                        let args_str = serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".into());
                        let allowed = request_external_approval(
                            sessions,
                            sink,
                            &chat.id,
                            call_id,
                            "bash",
                            &args_str,
                            req.approvals,
                            &mut stopped,
                        )
                        .await;
                        let decision = if allowed {
                            "accept"
                        } else if *stopped.borrow() {
                            "cancel"
                        } else {
                            "decline"
                        };
                        Some(json!({ "decision": decision }))
                    }
                    "item/fileChange/requestApproval" => {
                        let call_id = params["itemId"].as_str().unwrap_or("codex-edit");
                        let reason = params["reason"].as_str().unwrap_or("Apply file changes");
                        let args_str = json!({
                            "path": params["grantRoot"].as_str().unwrap_or("workspace"),
                            "description": reason,
                        })
                        .to_string();
                        let allowed = request_external_approval(
                            sessions,
                            sink,
                            &chat.id,
                            call_id,
                            "edit",
                            &args_str,
                            req.approvals,
                            &mut stopped,
                        )
                        .await;
                        let decision = if allowed {
                            "accept"
                        } else if *stopped.borrow() {
                            "cancel"
                        } else {
                            "decline"
                        };
                        Some(json!({ "decision": decision }))
                    }
                    "item/tool/requestUserInput" => {
                        let resp = handle_codex_user_input(
                            sessions,
                            sink,
                            &chat.id,
                            &params,
                            &mut stopped,
                        )
                        .await;
                        Some(resp)
                    }
                    _ => None,
                };

                if let Some(res) = response_result {
                    self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": res,
                    }))
                    .await?;
                } else {
                    self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32601,
                            "message": format!("Entropy Codex driver does not handle `{method}`")
                        }
                    }))
                    .await?;
                }
                continue;
            }

            // 2. Ignore responses to fire-and-forget requests (`turn/steer`, `turn/interrupt`).
            if msg.get("method").is_none() {
                continue;
            }

            let method = msg["method"].as_str().unwrap_or("");
            let params = &msg["params"];

            match method {
                "turn/started" => {
                    if let Some(tid) = params["turn"]["id"].as_str() {
                        active_turn_id = Some(tid.to_string());
                        if cancel_sent && !interrupt_sent {
                            interrupt_sent = true;
                            let req_id = self.next_id;
                            self.next_id += 1;
                            let _ = self
                                .send_json(&json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "method": "turn/interrupt",
                                    "params": {
                                        "threadId": thread_id,
                                        "turnId": tid,
                                    }
                                }))
                                .await;
                        }
                    }
                }
                "item/agentMessage/delta" | "item/plan/delta" => {
                    if let Some(delta) = params["delta"].as_str() {
                        streaming_text.push_str(delta);
                        sink.emit(HarnessEvent::Delta {
                            chat: chat.id.clone(),
                            content: streaming_text.clone(),
                            reasoning: streaming_reasoning.clone(),
                        });
                    }
                }
                "item/reasoning/textDelta" | "item/reasoning/summaryTextDelta" => {
                    if let Some(delta) = params["delta"].as_str() {
                        streaming_reasoning.push_str(delta);
                        sink.emit(HarnessEvent::Delta {
                            chat: chat.id.clone(),
                            content: streaming_text.clone(),
                            reasoning: streaming_reasoning.clone(),
                        });
                    }
                }
                "item/commandExecution/outputDelta" | "item/fileChange/outputDelta" => {
                    if let Some(delta) = params["delta"].as_str()
                        && !delta.is_empty()
                    {
                        let call = params["itemId"].as_str().unwrap_or("codex-item").to_string();
                        sink.emit(HarnessEvent::ToolOutput {
                            chat: chat.id.clone(),
                            call,
                            chunk: delta.to_string(),
                        });
                    }
                }
                "item/started" => {
                    let item = &params["item"];
                    if let Some((call_id, tool_name, args_str)) = codex_item_to_tool_call(item)
                        && !tracked_tools.contains_key(&call_id)
                    {
                        let lead_t = (!streaming_text.is_empty()).then(|| streaming_text.clone());
                        let lead_r =
                            (!streaming_reasoning.is_empty()).then(|| streaming_reasoning.clone());
                        streaming_text.clear();
                        streaming_reasoning.clear();
                        emit_assistant_tool_call(
                            sink,
                            chat,
                            &call_id,
                            &tool_name,
                            &args_str,
                            lead_t.as_deref(),
                            lead_r.as_deref(),
                        );
                        tracked_tools.insert(
                            call_id,
                            TrackedCodexTool {
                                name: tool_name,
                                completed: false,
                            },
                        );
                        tool_calls_count += 1;
                    }
                }
                "item/completed" => {
                    let item = &params["item"];
                    match item["type"].as_str().unwrap_or("") {
                        "agentMessage" | "plan" => {
                            let text = item["text"]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .unwrap_or(streaming_text.as_str());
                            emit_assistant_text(
                                sink,
                                chat,
                                text,
                                (!streaming_reasoning.is_empty())
                                    .then_some(streaming_reasoning.as_str()),
                            );
                            streaming_text.clear();
                            streaming_reasoning.clear();
                        }
                        "reasoning" => {
                            if streaming_reasoning.is_empty() {
                                let parts: Vec<&str> = item["summary"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .filter_map(Value::as_str)
                                    .collect();
                                if !parts.is_empty() {
                                    streaming_reasoning = parts.join("\n");
                                }
                            }
                        }
                        _ => {
                            if let Some((call_id, tool_name, args_str)) =
                                codex_item_to_tool_call(item)
                            {
                                let entry =
                                    tracked_tools.entry(call_id.clone()).or_insert_with(|| {
                                        emit_assistant_tool_call(
                                            sink, chat, &call_id, &tool_name, &args_str, None, None,
                                        );
                                        tool_calls_count += 1;
                                        TrackedCodexTool {
                                            name: tool_name.clone(),
                                            completed: false,
                                        }
                                    });
                                if !entry.completed {
                                    entry.completed = true;
                                    let output = codex_item_result_text(item);
                                    emit_tool_result(sink, chat, &call_id, &entry.name, output);
                                }
                            }
                        }
                    }
                }
                "thread/tokenUsage/updated" => {
                    let tu = &params["tokenUsage"];
                    let last = &tu["last"];
                    let inp = last["inputTokens"].as_u64().unwrap_or(0);
                    let out = last["outputTokens"].as_u64().unwrap_or(0);
                    let cached = last["cachedInputTokens"].as_u64().unwrap_or(0);
                    let cw = last["cacheWriteInputTokens"].as_u64().unwrap_or(0);
                    if let Some(win) = tu["modelContextWindow"].as_u64().filter(|&w| w > 0) {
                        context_window = win;
                    }
                    let used = last["totalTokens"]
                        .as_u64()
                        .filter(|&t| t > 0)
                        .unwrap_or_else(|| inp.saturating_add(out));
                    // `last` covers one model call; a turn with tool use makes several, so the
                    // turn's billing totals are the sum over distinct updates.
                    let total = tu["total"]["totalTokens"].as_u64();
                    if total.is_none() || total != last_seen_total {
                        last_seen_total = total;
                        prompt_tokens = prompt_tokens.saturating_add(inp);
                        completion_tokens = completion_tokens.saturating_add(out);
                        cached_tokens = cached_tokens.saturating_add(cached);
                        cache_write_tokens = cache_write_tokens.saturating_add(cw);
                    }
                    sink.emit(HarnessEvent::Usage {
                        chat: chat.id.clone(),
                        used,
                        size: context_window,
                        prompt: inp,
                        completion: out,
                        cached,
                        cache_write: cw,
                        estimated: false,
                    });
                }
                "turn/plan/updated" => {
                    if let Some(plan) = params["plan"].as_array() {
                        let tasks: Vec<TaskItem> = plan
                            .iter()
                            .enumerate()
                            .filter_map(|(i, p)| {
                                let title = p["step"].as_str()?.trim();
                                if title.is_empty() {
                                    return None;
                                }
                                let status = match p["status"].as_str().unwrap_or("pending") {
                                    "completed" | "done" => TaskStatus::Done,
                                    "inProgress" | "in_progress" => TaskStatus::InProgress,
                                    _ => TaskStatus::Pending,
                                };
                                Some(TaskItem {
                                    id: format!("codex-{}", i + 1),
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
                "warning" | "configWarning" => {
                    if let Some(text) = params["message"].as_str() {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: format!("[codex] {text}"),
                        });
                    }
                }
                "error" => {
                    if let Some(text) = params["error"]["message"]
                        .as_str()
                        .or_else(|| params["message"].as_str())
                    {
                        if params["willRetry"].as_bool() == Some(true) {
                            sink.emit(HarnessEvent::Notice {
                                chat: chat.id.clone(),
                                text: format!("[codex] {text} (retrying…)"),
                            });
                        } else {
                            turn_error = Some(text.to_string());
                        }
                    }
                }
                "turn/completed" => {
                    if let (Some(expected), Some(actual)) = (
                        active_turn_id.as_deref(),
                        params["turn"]["id"].as_str(),
                    ) && actual != expected
                    {
                        continue;
                    }
                    let status = params["turn"]["status"].as_str().unwrap_or("completed");
                    if status == "failed" {
                        let msg = params["turn"]["error"]["message"]
                            .as_str()
                            .unwrap_or("Codex turn failed");
                        turn_error = Some(msg.to_string());
                    } else if status == "completed" {
                        turn_error = None;
                    }
                    break;
                }
                _ => {}
            }
        }

        // Flush any uncompleted tools & streaming text.
        for (call_id, entry) in tracked_tools {
            if !entry.completed {
                emit_tool_result(
                    sink,
                    chat,
                    &call_id,
                    &entry.name,
                    if cancel_sent {
                        "(cancelled)".into()
                    } else if turn_error.is_some() {
                        "(error)".into()
                    } else {
                        "(completed)".into()
                    },
                );
            }
        }
        if !streaming_text.is_empty() || !streaming_reasoning.is_empty() {
            emit_assistant_text(
                sink,
                chat,
                &streaming_text,
                (!streaming_reasoning.is_empty()).then_some(streaming_reasoning.as_str()),
            );
        }

        let chat_id = chat.id.clone();
        emit_turn_metrics(
            sink,
            &req.store,
            &chat_id,
            HarnessTurnUsage {
                harness: entropy::harness_label(ExternalHarnessKind::Codex, None),
                model: harness_usage_model(
                    self.active_model.as_deref(),
                    req.model.as_deref(),
                    "codex",
                ),
                elapsed_ms: started.elapsed().as_millis() as u64,
                tool_calls: tool_calls_count,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                cache_write_tokens,
                reported_cost_usd: None,
            },
        )
        .await;
        persist_external_chat(
            &req.store,
            chat,
            ExternalHarnessKind::Codex,
            req.provider_id.as_deref(),
            Some(&thread_id),
        )
        .await;

        if let Some(err) = turn_error
            && !cancel_sent
        {
            bail!("Codex CLI error: {err}");
        }
        Ok(())
    }
}

fn codex_item_to_tool_call(item: &Value) -> Option<(String, String, String)> {
    let call_id = item["id"].as_str()?.to_string();
    match item["type"].as_str().unwrap_or("") {
        "commandExecution" => {
            let mut obj = json!({
                "command": item["command"].as_str().unwrap_or(""),
            });
            if let Some(cwd) = item["cwd"].as_str() {
                obj["cwd"] = Value::String(cwd.to_string());
            }
            let (name, args) = normalize_external_tool_call("commandExecution", &obj);
            Some((call_id, name, args))
        }
        "fileChange" => {
            let first_path = item["changes"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|c| c["path"].as_str())
                .unwrap_or("files");
            let count = item["changes"].as_array().map_or(0, Vec::len);
            let obj = json!({
                "path": first_path,
                "changes": count,
            });
            Some((call_id, "edit".into(), obj.to_string()))
        }
        "mcpToolCall" => {
            let server = item["server"].as_str().unwrap_or("mcp");
            let tool = item["tool"].as_str().unwrap_or("call");
            let name = format!("mcp__{server}__{tool}");
            let args = item
                .get("arguments")
                .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".into()))
                .unwrap_or_else(|| "{}".into());
            Some((call_id, name, args))
        }
        "dynamicToolCall" => {
            let tool = item["tool"].as_str().unwrap_or("tool");
            let (name, args) = normalize_external_tool_call(tool, &item["arguments"]);
            Some((call_id, name, args))
        }
        "webSearch" => {
            let obj = json!({ "query": item["query"].as_str().unwrap_or("") });
            Some((call_id, "web_search".into(), obj.to_string()))
        }
        "collabAgentToolCall" => {
            let obj = json!({
                "tool": item["tool"].as_str().unwrap_or("subagent"),
                "prompt": item["prompt"].as_str().unwrap_or(""),
            });
            Some((call_id, "subagent".into(), obj.to_string()))
        }
        _ => None,
    }
}

fn codex_item_result_text(item: &Value) -> String {
    match item["type"].as_str().unwrap_or("") {
        "commandExecution" => {
            let out = item["aggregatedOutput"].as_str().unwrap_or("").trim_end();
            let exit = item["exitCode"].as_i64();
            match (out.is_empty(), exit) {
                (false, Some(code)) => format!("{out}\n(exit code {code})"),
                (false, None) => out.to_string(),
                (true, Some(code)) => format!("(no output, exit code {code})"),
                (true, None) => format!("({})", item["status"].as_str().unwrap_or("completed")),
            }
        }
        "fileChange" => {
            let mut lines = Vec::new();
            if let Some(changes) = item["changes"].as_array() {
                for ch in changes {
                    let path = ch["path"].as_str().unwrap_or("file");
                    let diff = ch["diff"].as_str().unwrap_or("");
                    if !diff.trim().is_empty() {
                        lines.push(diff.to_string());
                    } else {
                        lines.push(format!("Updated {path}"));
                    }
                }
            }
            if lines.is_empty() {
                format!("({})", item["status"].as_str().unwrap_or("completed"))
            } else {
                lines.join("\n")
            }
        }
        "mcpToolCall" => {
            if let Some(err) = item.get("error").filter(|v| !v.is_null()) {
                format!("Error: {err}")
            } else if let Some(res) = item.get("result").filter(|v| !v.is_null()) {
                serde_json::to_string_pretty(res).unwrap_or_else(|_| res.to_string())
            } else {
                format!("({})", item["status"].as_str().unwrap_or("completed"))
            }
        }
        "webSearch" => item
            .get("results")
            .and_then(|r| serde_json::to_string_pretty(r).ok())
            .unwrap_or_else(|| "(completed)".into()),
        _ => format!("({})", item["status"].as_str().unwrap_or("completed")),
    }
}

async fn handle_codex_user_input(
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    chat_id: &str,
    params: &Value,
    stopped: &mut watch::Receiver<bool>,
) -> Value {
    let raw_questions = params["questions"].as_array().cloned().unwrap_or_default();
    let mut ids = Vec::new();
    let mut entropy_questions = Vec::new();
    for q in &raw_questions {
        let qid = q["id"].as_str().unwrap_or("").to_string();
        let prompt = q["question"].as_str().unwrap_or("").to_string();
        let options: Vec<String> = q["options"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|o| {
                let lbl = o["label"].as_str()?;
                let desc = o["description"].as_str().unwrap_or("");
                if desc.is_empty() {
                    Some(lbl.to_string())
                } else {
                    Some(format!("{lbl} — {desc}"))
                }
            })
            .collect();
        ids.push((qid, prompt.clone()));
        entropy_questions.push(UserQuestionItem {
            question: prompt,
            options: if options.len() >= 2 {
                options
            } else {
                vec!["Yes".into(), "No".into()]
            },
            multi_select: false,
        });
    }

    if entropy_questions.is_empty() {
        return json!({ "answers": {} });
    }

    let raw_answer = sessions
        .wait_user_question(sink.as_ref(), chat_id, entropy_questions, stopped)
        .await;
    let parsed: Value = serde_json::from_str(&raw_answer).unwrap_or(Value::Null);
    let mut answers_map = serde_json::Map::new();
    if let Some(arr) = parsed["answers"].as_array() {
        for (idx, (qid, _)) in ids.iter().enumerate() {
            if let Some(a) = arr.get(idx) {
                let mut vals = Vec::new();
                if let Some(sel) = a["selected"].as_array() {
                    for s in sel {
                        if let Some(text) = s.as_str() {
                            let label = text.split(" — ").next().unwrap_or(text);
                            vals.push(Value::String(label.to_string()));
                        }
                    }
                }
                if let Some(custom) = a["custom"].as_str().filter(|s| !s.trim().is_empty()) {
                    vals.push(Value::String(custom.to_string()));
                }
                answers_map.insert(qid.clone(), json!({ "answers": vals }));
            }
        }
    }
    json!({ "answers": answers_map })
}
