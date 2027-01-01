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
    BoundedLineReader, DEFAULT_EXTERNAL_CONTEXT_WINDOW, ExternalToolInfo, ExternalToolSource,
    ExternalTurnRequest, HARNESS_CANCEL_GRACE, HARNESS_RPC_TIMEOUT, MAX_HARNESS_LINE_BYTES,
    build_harness_command, emit_assistant_text, emit_assistant_tool_call, emit_tool_result,
    emit_turn_metrics, format_stderr_tail, harness_usage_model, HarnessTurnUsage, normalize_external_tool_call, persist_external_chat,
    request_external_approval, spawn_stderr_collector,
};

const ACP_PROTOCOL_VERSION: u32 = 1;

/// Fallback catalog shown for an ACP v1 harness before `initialize` / `session/new` completes.
pub(crate) fn catalog_acp_tools(spec: &ExternalHarnessSpec) -> Vec<ExternalToolInfo> {
    vec![ExternalToolInfo {
        name: "acp-agent-tools".to_string(),
        category: "Capabilities".to_string(),
        source: ExternalToolSource::Catalog,
        summary: format!("Managed remotely by `{}` (ACP v1)", spec.command_display()),
        instructions: Some(format!(
            "ACP v1 (`{}`) delegates tool execution to the external agent process and does not define a standard `tools/list` RPC.\n\nPress `r` to probe live agent capabilities & advertised commands, or send a prompt to inspect every tool invoked during the session.",
            spec.command_display()
        )),
        instructions_from_harness: false,
        input_schema: None,
    }]
}

/// Extracts advertised tools (if provided via extension/`_meta`), agent slash commands, and
/// protocol capabilities from ACP `initialize` + `session/new` + `available_commands_update`.
pub(crate) fn parse_acp_discovered_tools(
    init_res: &Value,
    session_res: &Value,
    commands: &[Value],
) -> Vec<ExternalToolInfo> {
    let mut out = Vec::new();

    // 1. Explicit tool declarations if an ACP agent exposes them in `tools` or `_meta.tools`.
    let tool_arrays = [
        session_res.get("tools").and_then(Value::as_array),
        session_res
            .get("_meta")
            .and_then(|m| m.get("tools"))
            .and_then(Value::as_array),
        init_res.get("tools").and_then(Value::as_array),
        init_res
            .get("_meta")
            .and_then(|m| m.get("tools"))
            .and_then(Value::as_array),
    ];
    for arr in tool_arrays.into_iter().flatten() {
        for item in arr {
            let Some(name) = item["name"]
                .as_str()
                .or_else(|| item.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let desc = item["description"]
                .as_str()
                .or_else(|| item["instructions"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let schema = item
                .get("inputSchema")
                .or_else(|| item.get("input_schema"))
                .or_else(|| item.get("parameters"))
                .filter(|v| !v.is_null())
                .cloned();
            let summary = desc
                .and_then(|d| d.lines().next())
                .map(str::to_string)
                .unwrap_or_else(|| "ACP agent tool".to_string());
            out.push(ExternalToolInfo {
                name: name.to_string(),
                category: "Agent Tools".to_string(),
                source: ExternalToolSource::Live,
                summary,
                instructions: desc.map(str::to_string),
                instructions_from_harness: desc.is_some(),
                input_schema: schema,
            });
        }
    }

    // 2. Live advertised agent commands (`available_commands_update`).
    for cmd in commands {
        let Some(raw_name) = cmd["name"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let display = if raw_name.starts_with('/') {
            raw_name.to_string()
        } else {
            format!("/{raw_name}")
        };
        let desc = cmd["description"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let hint = cmd["input"]["hint"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let instructions = match (desc, hint) {
            (Some(d), Some(h)) => Some(format!("{d}\n\nInput hint: {h}")),
            (Some(d), None) => Some(d.to_string()),
            (None, Some(h)) => Some(format!("Input hint: {h}")),
            (None, None) => None,
        };
        let summary = desc
            .and_then(|d| d.lines().next())
            .map(str::to_string)
            .unwrap_or_else(|| "ACP agent command".to_string());
        out.push(ExternalToolInfo {
            name: display,
            category: "Agent Commands".to_string(),
            source: ExternalToolSource::Live,
            summary,
            instructions,
            instructions_from_harness: desc.is_some() || hint.is_some(),
            input_schema: None,
        });
    }

    // 3. Advertised ACP `agentCapabilities` + `modes`.
    let caps = &init_res["agentCapabilities"];
    if caps.is_object() {
        let agent_title = init_res["agentInfo"]["title"]
            .as_str()
            .or_else(|| init_res["agentInfo"]["name"].as_str())
            .unwrap_or("ACP Agent");
        let agent_ver = init_res["agentInfo"]["version"].as_str().unwrap_or("");
        let mut cap_bullets = Vec::new();
        if caps["loadSession"].as_bool().unwrap_or(false) {
            cap_bullets.push("• session/load: supported".to_string());
        }
        if caps["sessionCapabilities"]["resume"].is_object()
            || caps["sessionCapabilities"]["resume"].as_bool().unwrap_or(false)
        {
            cap_bullets.push("• session/resume: supported".to_string());
        }
        if let Some(pc) = caps["promptCapabilities"].as_object() {
            let flags: Vec<&str> = pc
                .iter()
                .filter_map(|(k, v)| v.as_bool().filter(|&b| b).map(|_| k.as_str()))
                .collect();
            if !flags.is_empty() {
                cap_bullets.push(format!("• promptCapabilities: {}", flags.join(", ")));
            }
        }
        if let Some(mc) = caps["mcpCapabilities"].as_object() {
            let flags: Vec<&str> = mc
                .iter()
                .filter_map(|(k, v)| v.as_bool().filter(|&b| b).map(|_| k.as_str()))
                .collect();
            if !flags.is_empty() {
                cap_bullets.push(format!("• mcpCapabilities: {}", flags.join(", ")));
            }
        }
        if let Some(modes) = session_res["modes"]["availableModes"].as_array() {
            let names: Vec<&str> = modes
                .iter()
                .filter_map(|m| m["name"].as_str().or_else(|| m["id"].as_str()))
                .collect();
            if !names.is_empty() {
                cap_bullets.push(format!("• modes: {}", names.join(", ")));
            }
        }
        let header = if agent_ver.is_empty() {
            format!("Advertised by {agent_title} (ACP v1)")
        } else {
            format!("Advertised by {agent_title} v{agent_ver} (ACP v1)")
        };
        let body = if cap_bullets.is_empty() {
            format!(
                "{header}.\n\nACP v1 does not define a standard `tools/list` RPC; tools invoked during turns will also appear below under Observed."
            )
        } else {
            format!(
                "{header}:\n{}\n\nACP v1 does not define a standard `tools/list` RPC; tools invoked during turns will also appear below under Observed.",
                cap_bullets.join("\n")
            )
        };
        out.push(ExternalToolInfo {
            name: "agentCapabilities".to_string(),
            category: "Capabilities".to_string(),
            source: ExternalToolSource::Live,
            summary: header,
            instructions: Some(body),
            instructions_from_harness: true,
            input_schema: Some(caps.clone()),
        });
    }

    out
}

/// Probes an ACP v1 agent's advertised model list and capabilities/commands via `initialize` + `session/new`.
pub(crate) async fn probe_acp(
    spec: &ExternalHarnessSpec,
    workspace_root: &Path,
) -> anyhow::Result<(Vec<ModelInfo>, Option<String>, Vec<ExternalToolInfo>)> {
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
    proc.session_result = res.clone();
    let (models, default_model) = parse_acp_session_models(&res);
    let tools = proc.discovered_tools();
    Ok((models, default_model, tools))
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) async fn probe_acp_models(
    spec: &ExternalHarnessSpec,
    workspace_root: &Path,
) -> anyhow::Result<(Vec<ModelInfo>, Option<String>)> {
    let (models, default_model, _) = probe_acp(spec, workspace_root).await?;
    Ok((models, default_model))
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
    stdout: BoundedLineReader<BufReader<ChildStdout>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    next_id: u64,
    active_session_id: Option<String>,
    applied_model: Option<String>,
    applied_mode: Option<String>,
    supports_load_session: bool,
    supports_resume_session: bool,
    init_result: Value,
    session_result: Value,
    advertised_commands: Vec<Value>,
    /// Set once the transport is desynchronized (timeout, cancel mid-RPC, EOF, line overflow, or
    /// cancel-grace force-kill) so warm-pool callers evict the process immediately.
    tainted: bool,
    /// Last cumulative `usage_update.cost.amount` seen per session, so each turn reports only
    /// its own cost delta.
    last_session_cost: Option<(String, f64)>,
}

impl Drop for AcpClientProcess {
    fn drop(&mut self) {
        entropy::tools::kill_process_group(self.child.id());
    }
}

struct TrackedAcpTool {
    name: String,
    completed: bool,
    output: String,
}

const MAX_ACP_TOOL_OUTPUT_BYTES: usize = 64 * 1024;

fn append_bounded_acp_output(dst: &mut String, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    dst.push_str(chunk);
    if dst.len() > MAX_ACP_TOOL_OUTPUT_BYTES {
        let mut cut = dst.len() - MAX_ACP_TOOL_OUTPUT_BYTES;
        while cut < dst.len() && !dst.is_char_boundary(cut) {
            cut += 1;
        }
        dst.drain(..cut);
    }
}

fn truncate_bounded_acp_output(s: &str) -> String {
    if s.len() <= MAX_ACP_TOOL_OUTPUT_BYTES {
        return s.to_string();
    }
    let mut end = MAX_ACP_TOOL_OUTPUT_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n… (truncated)", &s[..end])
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
            stdout: BoundedLineReader::new(BufReader::new(stdout), MAX_HARNESS_LINE_BYTES),
            stderr_tail,
            next_id: 1,
            active_session_id: None,
            applied_model: None,
            applied_mode: None,
            supports_load_session: false,
            supports_resume_session: false,
            init_result: Value::Null,
            session_result: Value::Null,
            advertised_commands: Vec::new(),
            tainted: false,
            last_session_cost: None,
        };
        proc.initialize().await?;
        Ok(proc)
    }

    pub(crate) fn discovered_tools(&self) -> Vec<ExternalToolInfo> {
        parse_acp_discovered_tools(&self.init_result, &self.session_result, &self.advertised_commands)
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
            .context("writing JSON-RPC message to ACP harness")?;
        self.stdin
            .flush()
            .await
            .context("flushing ACP harness stdin")?;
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
                    bail!("cancelled while waiting for ACP `{method}`");
                }
                _ = tokio::time::sleep_until(deadline) => {
                    self.tainted = true;
                    let tail = format_stderr_tail(&self.stderr_tail).await;
                    bail!("ACP harness timed out waiting for `{method}`{tail}");
                }
                res = self.stdout.next_line() => {
                    match res {
                        Ok(Some(line)) => line,
                        Ok(None) => {
                            self.tainted = true;
                            let tail = format_stderr_tail(&self.stderr_tail).await;
                            bail!("ACP harness closed stdout while waiting for `{method}`{tail}");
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
            // server-initiated request sharing our numeric ID cannot be mistaken for our reply.
            if val.get("method").is_some() {
                if val["method"].as_str() == Some("session/update") {
                    let upd = &val["params"]["update"];
                    if upd["sessionUpdate"].as_str() == Some("available_commands_update")
                        && let Some(cmds) = upd["availableCommands"].as_array()
                    {
                        self.advertised_commands = cmds.clone();
                    }
                }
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
                    let msg = err["message"].as_str().unwrap_or("ACP error");
                    bail!("ACP `{method}` failed: {msg}");
                }
                return Ok(val.get("result").cloned().unwrap_or(Value::Null));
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
        self.init_result = res;
        Ok(())
    }

    async fn ensure_session(
        &mut self,
        req: &ExternalTurnRequest,
        chat: &Chat,
        stopped: &mut watch::Receiver<bool>,
    ) -> anyhow::Result<String> {
        if let Some(sid) = self.active_session_id.clone() {
            if chat
                .external_session
                .as_ref()
                .is_some_and(|s| s.kind == ExternalHarnessKind::Acp && s.session_id == sid)
            {
                return Ok(sid);
            }
            // Close the race between async `/clear` or in-place rewind invalidation and a new
            // turn starting on a still-warm process: drop cached session state so we resume the
            // chat's current session (if any) or start a fresh `session/new`.
            self.active_session_id = None;
            self.applied_model = None;
            self.applied_mode = None;
        }
        let cwd = req.workspace_root.to_string_lossy().to_string();

        // Attempt to resume a saved ACP session when available and supported.
        if let Some(saved) = chat
            .external_session
            .as_ref()
            .filter(|s| s.kind == ExternalHarnessKind::Acp && !s.session_id.trim().is_empty())
        {
            if self.supports_resume_session {
                match self
                    .call_simple_cancellable(
                        "session/resume",
                        json!({
                            "sessionId": saved.session_id,
                            "cwd": cwd,
                            "mcpServers": [],
                        }),
                        Some(stopped),
                    )
                    .await
                {
                    Ok(_) => {
                        self.active_session_id = Some(saved.session_id.clone());
                        return Ok(saved.session_id.clone());
                    }
                    Err(e) if self.tainted => return Err(e),
                    Err(_) => {}
                }
            } else if self.supports_load_session {
                match self
                    .call_simple_cancellable(
                        "session/load",
                        json!({
                            "sessionId": saved.session_id,
                            "cwd": cwd,
                            "mcpServers": [],
                        }),
                        Some(stopped),
                    )
                    .await
                {
                    Ok(_) => {
                        self.active_session_id = Some(saved.session_id.clone());
                        return Ok(saved.session_id.clone());
                    }
                    Err(e) if self.tainted => return Err(e),
                    Err(_) => {}
                }
            }
            if *stopped.borrow() {
                bail!("cancelled");
            }
        }

        let res = self
            .call_simple_cancellable(
                "session/new",
                json!({
                    "cwd": cwd,
                    "mcpServers": [],
                }),
                Some(stopped),
            )
            .await?;
        self.session_result = res.clone();
        let sid = res["sessionId"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .context("ACP `session/new` did not return a `sessionId`")?
            .to_string();
        self.active_session_id = Some(sid.clone());
        Ok(sid)
    }

    /// `/stats` label for this agent: its advertised `agentInfo` title/name, else the configured
    /// provider/profile id, else the command name.
    fn agent_label(&self, req: &ExternalTurnRequest) -> String {
        let advertised = self.init_result["agentInfo"]["title"]
            .as_str()
            .or_else(|| self.init_result["agentInfo"]["name"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let command = Path::new(&req.spec.command)
            .file_stem()
            .and_then(|s| s.to_str());
        entropy::harness_label(
            ExternalHarnessKind::Acp,
            advertised.or(req.provider_id.as_deref()).or(command),
        )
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
        let prior_session = chat
            .external_session
            .as_ref()
            .filter(|s| s.kind == ExternalHarnessKind::Acp)
            .map(|s| s.session_id.clone());
        let session_id = self.ensure_session(req, chat, &mut stopped).await?;

        // Apply optional model / plan-mode changes best-effort; still propagate transport/timeout
        // failures and honour cancellation (leaving `self.tainted = true` so the pool evicts).
        if let Some(model) = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
            && self.applied_model.as_deref() != Some(model)
        {
            match self
                .call_simple_cancellable(
                    "session/set_model",
                    json!({ "sessionId": session_id, "modelId": model }),
                    Some(&mut stopped),
                )
                .await
            {
                Ok(_) => self.applied_model = Some(model.to_string()),
                Err(e) if self.tainted => {
                    if *stopped.borrow() {
                        return Ok(());
                    }
                    return Err(e);
                }
                Err(_) => {}
            }
        }
        let target_mode = if req.plan_mode { "plan" } else { "build" };
        if self.applied_mode.as_deref() != Some(target_mode) {
            match self
                .call_simple_cancellable(
                    "session/set_mode",
                    json!({ "sessionId": session_id, "modeId": target_mode }),
                    Some(&mut stopped),
                )
                .await
            {
                Ok(_) => {
                    self.applied_mode = Some(target_mode.to_string());
                }
                Err(e) if self.tainted => {
                    if *stopped.borrow() {
                        return Ok(());
                    }
                    return Err(e);
                }
                Err(_) if req.plan_mode && !*stopped.borrow() => {
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: format!(
                            "External ACP harness `{}` did not accept `plan` mode; read-only enforcement depends on the external agent.",
                            req.spec.command_display()
                        ),
                    });
                }
                Err(_) => {}
            }
        }
        if *stopped.borrow() {
            return Ok(());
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
        let mut pending_steer_ids: std::collections::HashSet<u64> =
            std::collections::HashSet::new();
        let mut cancel_sent = false;
        let mut cancel_deadline: Option<tokio::time::Instant> = None;
        let mut usage_size: u64 = DEFAULT_EXTERNAL_CONTEXT_WINDOW;
        // Billing totals from the (optional) `usage` field of the `session/prompt` response;
        // `usage_update.used` is context occupancy and must not be booked as billed tokens.
        let mut turn_usage: Option<Value> = None;
        let cost_baseline = self
            .last_session_cost
            .as_ref()
            .filter(|(sid, _)| *sid == session_id)
            .map(|(_, c)| *c)
            // A brand-new session starts at zero; a resumed one on a fresh process has an
            // unknown baseline, so its first turn's cost delta is not reported.
            .or_else(|| (prior_session.as_deref() != Some(session_id.as_str())).then_some(0.0));
        let mut session_cost: Option<f64> = None;

        let mut turn_error: Option<String> = None;

        loop {
            let next_line = tokio::select! {
                biased;
                _ = super::wait_cancelled(&mut stopped), if !cancel_sent => {
                    cancel_sent = true;
                    cancel_deadline = Some(tokio::time::Instant::now() + HARNESS_CANCEL_GRACE);
                    let _ = self.send_json(&json!({
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": { "sessionId": session_id }
                    })).await;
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
                    if !steer_text.trim().is_empty() {
                        chat.messages.push(steer_msg.clone());
                        sink.emit(HarnessEvent::Message {
                            chat: chat.id.clone(),
                            message: steer_msg,
                        });
                        let steer_id = self.next_id;
                        self.next_id += 1;
                        pending_steer_ids.insert(steer_id);
                        let _ = self.send_json(&json!({
                            "jsonrpc": "2.0",
                            "id": steer_id,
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
                line_res = self.stdout.next_line() => match line_res {
                    Ok(line) => line,
                    Err(e) => {
                        self.tainted = true;
                        turn_error = Some(format!("reading ACP harness stdout: {e}"));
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
                    "ACP harness process exited unexpectedly mid-turn{tail}"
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

            // 1. Response to our `session/prompt` request -> turn finished (or steer response).
            // Check `method.is_none()` first so a server-initiated reverse request sharing
            // `prompt_id` in its own ID namespace cannot prematurely end the turn.
            if msg.get("method").is_none()
                && let Some(resp_id) = msg.get("id").and_then(Value::as_u64)
            {
                if pending_steer_ids.remove(&resp_id) {
                    if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                        let emsg = err["message"]
                            .as_str()
                            .unwrap_or("mid-turn steer rejected");
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: format!(
                                "External ACP harness rejected mid-turn steer: {emsg}"
                            ),
                        });
                    }
                    continue;
                }
                if resp_id == prompt_id {
                    // Any unanswered steer RPC leaves an unread reply on stdout; taint the
                    // warm process so the pool evicts it instead of desynchronizing next turn.
                    if !pending_steer_ids.is_empty() {
                        self.tainted = true;
                    }
                    if let Some(u) = msg["result"].get("usage").filter(|u| u.is_object()) {
                        turn_usage = Some(u.clone());
                    }
                    if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                        let emsg = err["message"].as_str().unwrap_or("ACP prompt error");
                        if !cancel_sent {
                            turn_error = Some(format!("ACP prompt failed: {emsg}"));
                        }
                    }
                    break;
                }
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
                        req.plan_mode,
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
                            append_bounded_acp_output(&mut entry.output, &chunk);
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
                                truncate_bounded_acp_output(&entry.output)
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
                        let is_terminal = matches!(
                            update["status"].as_str(),
                            Some("completed" | "failed" | "cancelled")
                        );
                        let content_chunk = extract_acp_tool_content(update)
                            .filter(|s| !s.is_empty());
                        let raw_out = update
                            .get("rawOutput")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        if is_terminal {
                            // Terminal `tool_call_update` payloads typically carry the complete
                            // final tool result; replace accumulated chunks rather than appending
                            // (falling back to streamed chunks only when no terminal content was
                            // provided).
                            if !entry.completed {
                                entry.completed = true;
                                let status = update["status"].as_str().unwrap_or("completed");
                                let final_text = content_chunk
                                    .as_deref()
                                    .or(raw_out)
                                    .filter(|s| !s.trim().is_empty())
                                    .map(truncate_bounded_acp_output)
                                    .unwrap_or_else(|| {
                                        if entry.output.trim().is_empty() {
                                            format!("({status})")
                                        } else {
                                            truncate_bounded_acp_output(&entry.output)
                                        }
                                    });
                                emit_tool_result(sink, chat, &call_id, &entry.name, final_text);
                            }
                        } else {
                            if let Some(chunk) = content_chunk {
                                append_bounded_acp_output(&mut entry.output, &chunk);
                                sink.emit(HarnessEvent::ToolOutput {
                                    chat: chat.id.clone(),
                                    call: call_id.clone(),
                                    chunk,
                                });
                            } else if let Some(raw_s) = raw_out
                                && entry.output.is_empty()
                            {
                                append_bounded_acp_output(&mut entry.output, raw_s);
                            }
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
                    "available_commands_update" => {
                        if let Some(cmds) = update["availableCommands"].as_array() {
                            self.advertised_commands = cmds.clone();
                        }
                    }
                    "usage_update" => {
                        let used = update["used"].as_u64().unwrap_or(0);
                        let size = update["size"]
                            .as_u64()
                            .filter(|&s| s > 0)
                            .unwrap_or(usage_size);
                        usage_size = size;
                        if let Some(amount) = update["cost"]["amount"].as_f64() {
                            session_cost = Some(amount);
                        }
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
                    } else if turn_error.is_some() {
                        "(error)".to_string()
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

        let get = |k: &str| {
            turn_usage
                .as_ref()
                .and_then(|u| u[k].as_u64())
                .unwrap_or(0)
        };
        let turn_cost = session_cost
            .zip(cost_baseline)
            .map(|(c, base)| (c - base).max(0.0));
        if let Some(c) = session_cost {
            self.last_session_cost = Some((session_id.clone(), c));
        }
        let chat_id = chat.id.clone();
        let session_model = parse_acp_session_models(&self.session_result).1;
        let agent = self.agent_label(req);
        emit_turn_metrics(
            sink,
            &req.store,
            &chat_id,
            HarnessTurnUsage {
                model: harness_usage_model(
                    self.applied_model.as_deref().or(session_model.as_deref()),
                    req.model.as_deref(),
                    &agent,
                ),
                harness: agent,
                elapsed_ms: started.elapsed().as_millis() as u64,
                tool_calls: tool_calls_count,
                prompt_tokens: get("inputTokens"),
                completion_tokens: get("outputTokens").saturating_add(get("thoughtTokens")),
                cached_tokens: get("cachedReadTokens"),
                cache_write_tokens: get("cachedWriteTokens"),
                reported_cost_usd: turn_cost,
            },
        )
        .await;
        persist_external_chat(
            &req.store,
            chat,
            ExternalHarnessKind::Acp,
            req.provider_id.as_deref(),
            Some(&session_id),
        )
        .await;
        if let Some(err) = turn_error
            && !cancel_sent
        {
            bail!("{err}");
        }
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

/// Whether Plan mode must refuse an ACP permission request outright. ACP mode ids are chosen by
/// each agent, so `session/set_mode {"modeId":"plan"}` may be rejected or ignored; Entropy then
/// is the only thing standing between Plan mode and a file edit or shell command, and must not
/// let `approvals = never` (or an auto-allow session) wave those through.
pub(super) fn acp_permission_blocked_by_plan_mode(plan_mode: bool, tool_call: &Value) -> bool {
    plan_mode
        && matches!(
            tool_call["kind"].as_str(),
            Some("edit" | "delete" | "move" | "execute")
        )
}

async fn handle_acp_permission_request(
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    chat_id: &str,
    params: &Value,
    approvals: entropy::ApprovalPolicy,
    plan_mode: bool,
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

    let allowed = !acp_permission_blocked_by_plan_mode(plan_mode, tc)
        && request_external_approval(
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
