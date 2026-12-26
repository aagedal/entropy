//! Lightweight Model Context Protocol (MCP) JSON-RPC 2.0 client supporting both:
//!
//! - **Stdio transport** (`[mcp.<name>]` with `command`, `args`, `env`) — spawns local MCP server
//!   processes with automatic restart on EOF/broken pipe.
//! - **Streamable HTTP transport** (`[mcp.<name>]` with `url`, optional `headers`, `bearer_token`
//!   / `bearer_token_env`) — spec `2025-03-26` JSON-RPC POST supporting both `application/json`
//!   and `text/event-stream` (SSE) responses, `Mcp-Session-Id` tracking, and automatic re-init on
//!   `404` session expiry.
//!
//! All configured MCP servers connect **in parallel** during startup (preserving deterministic
//! ordering), paginate `tools/list` via `nextCursor`, and expose discovered tools through
//! [`ToolProvider`] (`mcp__<server>__<tool>` or deferred `mcp_discover`/`mcp_call` when >5 tools).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt as _;
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Notify, RwLock, mpsc, oneshot, watch};

use crate::config::{McpOAuthConfig, McpServerConfig};
use crate::engine::ApprovalPolicy;
use crate::tools::{OutputCallback, ToolProvider, clip};

pub mod oauth;
pub use oauth::{
    McpAuthOutcome, McpOAuthTokenRecord, McpTokenStore, OAuthMetadata, PkcePair, RegisteredClient,
    authorize_mcp_oauth, discover_oauth_metadata, generate_pkce_pair, load_or_refresh_stored_token,
    pkce_challenge_s256, refresh_oauth_token, register_oauth_client, sha256,
};

const MCP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Upper bound for long-running `tools/call` executions that stream `notifications/progress`.
const MCP_TOOL_CALL_TIMEOUT: Duration = Duration::from_secs(300);
/// Minimum cooldown between automatic turn-start retries of transiently failed HTTP MCP servers.
const HTTP_TURN_RETRY_COOLDOWN: Duration = Duration::from_secs(15);
const MCP_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MCP_MAX_TOOL_OUTPUT_CHARS: usize = 128_000;
const MCP_MAX_TOOL_DESC_CHARS: usize = 1_024;
const MCP_MAX_TOOL_SCHEMA_BYTES: usize = 16 * 1024;
const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
/// Stateless MCP Streamable HTTP revision (no `initialize` handshake or `Mcp-Session-Id`).
pub const MCP_STATELESS_PROTOCOL_VERSION: &str = "2026-07-28";
const MAX_LIST_PAGES: usize = 20;
const OAUTH_EXPIRY_SKEW: Duration = Duration::from_secs(30);
/// When more than this many MCP tools are configured, expose deferred `mcp_discover` + `mcp_call`
/// (~120 tokens) instead of injecting every MCP tool schema into the base request.
pub const LAZY_MCP_THRESHOLD: usize = 5;

/// Metadata for a single discovered MCP tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    /// Namespaced tool name exposed to the model: `mcp__<server>__<tool>`.
    pub qualified_name: String,
    pub server: String,
    pub remote_name: String,
    pub description: String,
    pub input_schema: Value,
    /// Optional MCP `annotations.readOnlyHint` (when `true` and not destructive, treated as read-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    /// Optional MCP `annotations.destructiveHint`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
}

/// Metadata for a single discovered MCP resource (`resources/list`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceInfo {
    pub server: String,
    pub uri: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

/// One declared argument on an MCP prompt (`prompts/list`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptArgument {
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default)]
    pub required: bool,
}

/// Metadata for a single discovered MCP prompt (`prompts/list`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptInfo {
    pub server: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<McpPromptArgument>,
}

/// One message returned by an MCP `prompts/get` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptMessage {
    pub role: String,
    pub content: String,
}

/// Status summary for one configured MCP server (for UI inspection like `/mcp` and `--rpc`).
#[derive(Debug, Clone, Serialize)]
pub struct McpServerStatus {
    pub name: String,
    /// Display target (executable command for stdio, or endpoint URL for Streamable HTTP).
    pub command: String,
    pub connected: bool,
    pub tools: Vec<String>,
    pub resources: usize,
    pub prompts: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct ServerCapabilities {
    tools: bool,
    resources: bool,
    prompts: bool,
}

impl Default for ServerCapabilities {
    fn default() -> Self {
        Self {
            tools: true,
            resources: false,
            prompts: false,
        }
    }
}

impl ServerCapabilities {
    fn from_init_result(result: &Value) -> Self {
        let Some(caps) = result.get("capabilities").and_then(Value::as_object) else {
            return Self::default();
        };
        let enabled = |key: &str| {
            caps.get(key)
                .is_some_and(|v| !v.is_null() && *v != Value::Bool(false))
        };
        let resources = enabled("resources");
        let prompts = enabled("prompts");
        let tools = enabled("tools") || (!resources && !prompts);
        Self {
            tools,
            resources,
            prompts,
        }
    }
}

// ---------------------------------------------------------------------------
// Stdio MCP client (with transparent auto-restart on EOF / broken pipe)
// ---------------------------------------------------------------------------

const MAX_STDERR_TAIL_BYTES: usize = 4_096;
const STDIO_WRITER_QUEUE_CAPACITY: usize = 128;

enum StdioWriteAckError {
    Io(String),
    Timeout,
}

impl std::fmt::Display for StdioWriteAckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(msg) => f.write_str(msg),
            Self::Timeout => f.write_str("MCP stdin write timed out"),
        }
    }
}

struct StdioWriteItem {
    line: String,
    ack: Option<oneshot::Sender<Result<(), StdioWriteAckError>>>,
}

enum StdioDeadReason {
    Eof,
    ReadIo(String),
    WriteIo(String),
    WriteTimeout,
    FrameTooLarge(String),
    Closed,
}

impl StdioDeadReason {
    /// Builds the error delivered to already-dispatched pending requests when the transport dies.
    /// Requests whose writes were already flushed before a later write error must observe
    /// `TransportRead` (not `TransportWrite`) so side-effecting `tools/call` calls never replay.
    fn to_pending_error(&self, server_name: &str) -> StdioError {
        match self {
            Self::Eof => StdioError::TransportRead(anyhow::anyhow!(
                "MCP server `{server_name}` closed stdout"
            )),
            Self::ReadIo(msg) => StdioError::TransportRead(anyhow::anyhow!("{msg}")),
            Self::WriteIo(msg) => StdioError::TransportRead(anyhow::anyhow!(
                "MCP server `{server_name}` stdin write failed: {msg}"
            )),
            Self::WriteTimeout => StdioError::TransportRead(anyhow::anyhow!(
                "MCP server `{server_name}` stdin write timed out"
            )),
            Self::FrameTooLarge(msg) => StdioError::FrameTooLarge(msg.clone()),
            Self::Closed => StdioError::TransportRead(anyhow::anyhow!(
                "MCP server `{server_name}` transport closed"
            )),
        }
    }
}

/// Formats an incoming JSON-RPC 2.0 `notifications/progress` frame into `(progress_token, line)`.
/// Returns `None` if `val` is not a progress notification or has no displayable progress data.
pub(crate) fn format_mcp_progress_notification(val: &Value) -> Option<(Option<String>, String)> {
    if val.get("method").and_then(Value::as_str) != Some("notifications/progress") {
        return None;
    }
    let params = val.get("params")?;
    let token = params.get("progressToken").and_then(|v| {
        v.as_str()
            .map(str::to_string)
            .or_else(|| v.as_i64().map(|n| n.to_string()))
            .or_else(|| v.as_u64().map(|n| n.to_string()))
    });
    let progress = params.get("progress").and_then(Value::as_f64);
    let total = params
        .get("total")
        .and_then(Value::as_f64)
        .filter(|&t| t > 0.0);
    let msg = params
        .get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if progress.is_none() && msg.is_none() {
        return None;
    }

    let fmt_num = |n: f64| -> String {
        if (n - n.round()).abs() < 1e-6 {
            format!("{}", n.round() as i64)
        } else {
            format!("{n:.1}")
        }
    };

    let header = match (progress, total) {
        (Some(p), Some(t)) => {
            let pct = ((p / t) * 100.0).clamp(0.0, 100.0).round() as u64;
            format!("[progress {}/{} ({pct}%)]", fmt_num(p), fmt_num(t))
        }
        (Some(p), None) => format!("[progress {}]", fmt_num(p)),
        (None, _) => "[progress]".to_string(),
    };

    let line = match msg {
        Some(m) => format!("{header} {}\n", clip(m, 240)),
        None => format!("{header}\n"),
    };
    Some((token, line))
}

struct StdioShared {
    server_name: String,
    pending: std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<Value, StdioError>>>>,
    progress_callbacks: std::sync::Mutex<HashMap<String, (OutputCallback, Arc<Notify>)>>,
    alive: AtomicBool,
    killed: AtomicBool,
    dead_notify: Notify,
    child: std::sync::Mutex<Option<Child>>,
    pid: Option<u32>,
    stderr_tail: std::sync::Mutex<String>,
}

impl StdioShared {
    fn stderr_snippet(&self) -> Option<String> {
        let guard = self.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        let trimmed = guard.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }
}

fn mark_stdio_dead(shared: &StdioShared, reason: StdioDeadReason) {
    // Flip `alive` while holding `pending` so `request()` cannot race and insert a pending waiter
    // after `drain()` has already run.
    {
        let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
        shared.alive.store(false, Ordering::Release);
        for (_, tx) in pending.drain() {
            let _ = tx.send(Err(reason.to_pending_error(&shared.server_name)));
        }
    }
    if !shared.killed.swap(true, Ordering::AcqRel) {
        let mut child_opt = shared.child.lock().unwrap_or_else(|e| e.into_inner()).take();
        #[cfg(unix)]
        {
            crate::tools::kill_process_group(shared.pid);
            if let Some(ref mut child) = child_opt {
                let _ = child.start_kill();
            }
            drop(child_opt);
        }
        #[cfg(windows)]
        {
            let pid = shared.pid;
            if let Some(ref mut child) = child_opt {
                let _ = child.start_kill();
            }
            if pid.is_some_and(|p| p > 0) {
                let _ = std::thread::Builder::new()
                    .name("entropy-mcp-kill".into())
                    .spawn(move || {
                        crate::tools::kill_process_group(pid);
                        drop(child_opt);
                    });
            } else {
                drop(child_opt);
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            if let Some(ref mut child) = child_opt {
                let _ = child.start_kill();
            }
            drop(child_opt);
        }
    }
    shared.dead_notify.notify_waiters();
}

struct StdioProcess {
    writer_tx: mpsc::Sender<StdioWriteItem>,
    shared: Arc<StdioShared>,
    reader_task: tokio::task::JoinHandle<()>,
    writer_task: tokio::task::JoinHandle<()>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
}

impl StdioProcess {
    fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    fn stderr_snippet(&self) -> Option<String> {
        self.shared.stderr_snippet()
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        let deadline = tokio::time::Instant::now() + MCP_REQUEST_TIMEOUT;
        let (ack_tx, ack_rx) = oneshot::channel();
        tokio::time::timeout_at(
            deadline,
            self.writer_tx.send(StdioWriteItem {
                line,
                ack: Some(ack_tx),
            }),
        )
        .await
        .with_context(|| format!("MCP notify `{method}` timed out"))?
        .map_err(|_| anyhow::anyhow!("MCP server `{}` writer closed", self.shared.server_name))?;
        tokio::time::timeout_at(deadline, ack_rx)
            .await
            .with_context(|| format!("MCP notify `{method}` timed out"))?
            .map_err(|_| {
                anyhow::anyhow!("MCP server `{}` writer stopped", self.shared.server_name)
            })?
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(())
    }

    async fn request(&self, id: u64, method: &str, params: Value) -> Result<Value, StdioError> {
        self.request_with_progress(id, method, params, None, None)
            .await
    }

    async fn request_with_progress(
        &self,
        id: u64,
        method: &str,
        params: Value,
        progress_token: Option<&str>,
        on_progress: Option<OutputCallback>,
    ) -> Result<Value, StdioError> {
        struct PendingGuard<'a> {
            shared: &'a StdioShared,
            writer_tx: &'a mpsc::Sender<StdioWriteItem>,
            id: u64,
            progress_token: Option<String>,
            send_cancel_on_drop: bool,
        }
        impl Drop for PendingGuard<'_> {
            fn drop(&mut self) {
                self.shared
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.id);
                if let Some(ref tok) = self.progress_token {
                    self.shared
                        .progress_callbacks
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(tok);
                }
                if self.send_cancel_on_drop && self.shared.alive.load(Ordering::Acquire) {
                    let cancel = json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/cancelled",
                        "params": { "requestId": self.id }
                    });
                    if let Ok(mut line) = serde_json::to_string(&cancel) {
                        line.push('\n');
                        let _ = self.writer_tx.try_send(StdioWriteItem { line, ack: None });
                    }
                }
            }
        }

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)
            .map_err(|e| StdioError::TransportWrite(e.into()))?;
        line.push('\n');

        let progress_notify = match (progress_token, on_progress) {
            (Some(tok), Some(cb)) => {
                let notify = Arc::new(Notify::new());
                self.shared
                    .progress_callbacks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(tok.to_string(), (cb, Arc::clone(&notify)));
                Some((tok.to_string(), notify))
            }
            _ => None,
        };

        let (tx, mut rx) = oneshot::channel();
        {
            let mut pending = self.shared.pending.lock().unwrap_or_else(|e| e.into_inner());
            if !self.shared.alive.load(Ordering::Acquire) {
                if let Some((ref tok, _)) = progress_notify {
                    self.shared
                        .progress_callbacks
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(tok);
                }
                return Err(StdioError::TransportWrite(anyhow::anyhow!(
                    "MCP server `{}` is not running",
                    self.shared.server_name
                )));
            }
            pending.insert(id, tx);
        }
        let mut guard = PendingGuard {
            shared: &self.shared,
            writer_tx: &self.writer_tx,
            id,
            progress_token: progress_notify.as_ref().map(|(tok, _)| tok.clone()),
            send_cancel_on_drop: false,
        };

        let write_deadline = tokio::time::Instant::now() + MCP_REQUEST_TIMEOUT;
        let (ack_tx, ack_rx) = oneshot::channel();
        let enqueue_res = tokio::time::timeout_at(
            write_deadline,
            self.writer_tx.send(StdioWriteItem {
                line,
                ack: Some(ack_tx),
            }),
        )
        .await;
        match enqueue_res {
            Ok(Ok(())) => {
                // Once queued for delivery, dropping this future should send `notifications/cancelled`.
                guard.send_cancel_on_drop = true;
            }
            Ok(Err(_)) => {
                return Err(StdioError::TransportWrite(anyhow::anyhow!(
                    "MCP server `{}` stdin writer closed",
                    self.shared.server_name
                )));
            }
            Err(_) => {
                return Err(StdioError::Timeout(anyhow::anyhow!(
                    "MCP request `{method}` write timed out"
                )));
            }
        }

        match tokio::time::timeout_at(write_deadline, ack_rx).await {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(StdioWriteAckError::Io(err)))) => {
                guard.send_cancel_on_drop = false;
                return Err(StdioError::TransportWrite(anyhow::anyhow!("{err}")));
            }
            Ok(Ok(Err(StdioWriteAckError::Timeout))) => {
                return Err(StdioError::Timeout(anyhow::anyhow!(
                    "MCP request `{method}` write timed out"
                )));
            }
            Ok(Err(_)) => {
                guard.send_cancel_on_drop = false;
                return Err(StdioError::TransportWrite(anyhow::anyhow!(
                    "MCP server `{}` stopped before request `{method}` was written",
                    self.shared.server_name
                )));
            }
            Err(_) => {
                return Err(StdioError::Timeout(anyhow::anyhow!(
                    "MCP request `{method}` write timed out"
                )));
            }
        }

        // Long-running `tools/call` requests reset their idle deadline on each
        // `notifications/progress` frame, bounded overall by `MCP_TOOL_CALL_TIMEOUT`.
        if let Some((_, notify)) = progress_notify {
            let hard_deadline = tokio::time::Instant::now() + MCP_TOOL_CALL_TIMEOUT;
            loop {
                let step_deadline = (tokio::time::Instant::now() + MCP_REQUEST_TIMEOUT).min(hard_deadline);
                tokio::select! {
                    biased;
                    res = &mut rx => {
                        return match res {
                            Ok(val) => {
                                guard.send_cancel_on_drop = false;
                                val
                            }
                            Err(_) => {
                                guard.send_cancel_on_drop = false;
                                Err(StdioError::TransportRead(anyhow::anyhow!(
                                    "MCP server `{}` closed stdout",
                                    self.shared.server_name
                                )))
                            }
                        };
                    }
                    _ = notify.notified() => {
                        if tokio::time::Instant::now() >= hard_deadline {
                            return Err(StdioError::Timeout(anyhow::anyhow!(
                                "MCP request `{method}` exceeded {}s maximum duration",
                                MCP_TOOL_CALL_TIMEOUT.as_secs()
                            )));
                        }
                    }
                    _ = tokio::time::sleep_until(step_deadline) => {
                        return Err(StdioError::Timeout(anyhow::anyhow!(
                            "MCP request `{method}` timed out"
                        )));
                    }
                }
            }
        }

        match tokio::time::timeout_at(write_deadline, rx).await {
            Ok(Ok(res)) => {
                guard.send_cancel_on_drop = false;
                res
            }
            Ok(Err(_)) => {
                guard.send_cancel_on_drop = false;
                Err(StdioError::TransportRead(anyhow::anyhow!(
                    "MCP server `{}` closed stdout",
                    self.shared.server_name
                )))
            }
            Err(_) => Err(StdioError::Timeout(anyhow::anyhow!(
                "MCP request `{method}` timed out"
            ))),
        }
    }
}

impl Drop for StdioProcess {
    fn drop(&mut self) {
        self.reader_task.abort();
        self.writer_task.abort();
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
        mark_stdio_dead(&self.shared, StdioDeadReason::Closed);
    }
}

fn spawn_stderr_drain(
    stderr: tokio::process::ChildStderr,
    shared: Arc<StdioShared>,
) -> tokio::task::JoinHandle<()> {
    use tokio::io::AsyncReadExt as _;
    tokio::spawn(async move {
        let mut reader = stderr;
        let mut chunk = [0u8; 1024];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&chunk[..n]);
                    let mut guard = shared.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
                    guard.push_str(&text);
                    if guard.len() > MAX_STDERR_TAIL_BYTES {
                        let mut cut = guard.len() - MAX_STDERR_TAIL_BYTES;
                        while cut < guard.len() && !guard.is_char_boundary(cut) {
                            cut += 1;
                        }
                        guard.drain(..cut);
                    }
                }
            }
        }
    })
}

fn handle_stdio_incoming_value(
    val: &Value,
    shared: &Arc<StdioShared>,
    writer_tx: &mpsc::Sender<StdioWriteItem>,
    overflow_sem: &Arc<tokio::sync::Semaphore>,
) -> bool {
    if let Some(arr) = val.as_array() {
        for item in arr {
            if !handle_stdio_incoming_value(item, shared, writer_tx, overflow_sem) {
                return false;
            }
        }
        return true;
    }

    // Server-to-client request or notification.
    if let Some(req_method) = val.get("method").and_then(Value::as_str) {
        if req_method == "notifications/progress"
            && let Some((tok, line)) = format_mcp_progress_notification(val)
        {
            let target = {
                let guard = shared
                    .progress_callbacks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                tok.as_deref()
                    .and_then(|t| guard.get(t))
                    .or_else(|| (guard.len() == 1).then(|| guard.values().next()).flatten())
                    .map(|(cb, notify)| (Arc::clone(cb), Arc::clone(notify)))
            };
            if let Some((cb, notify)) = target {
                cb(&line);
                notify.notify_one();
            }
            return true;
        }
        if let Some(req_id) = val.get("id").filter(|v| !v.is_null()) {
            let reply = if req_method == "ping" {
                json!({ "jsonrpc": "2.0", "id": req_id, "result": {} })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32601, "message": format!("Method not found: {req_method}") }
                })
            };
            if let Ok(mut line) = serde_json::to_string(&reply) {
                line.push('\n');
                let item = StdioWriteItem { line, ack: None };
                match writer_tx.try_send(item) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(item)) => {
                        let Ok(permit) = overflow_sem.clone().try_acquire_owned() else {
                            mark_stdio_dead(
                                shared,
                                StdioDeadReason::WriteIo(
                                    "server-to-client reply queue saturated".into(),
                                ),
                            );
                            return false;
                        };
                        let tx = writer_tx.clone();
                        let shared_clone = Arc::clone(shared);
                        tokio::spawn(async move {
                            let _permit = permit;
                            match tokio::time::timeout(MCP_REQUEST_TIMEOUT, tx.send(item)).await {
                                Ok(Ok(())) => {}
                                Ok(Err(_)) => {
                                    mark_stdio_dead(
                                        &shared_clone,
                                        StdioDeadReason::WriteIo(
                                            "writer channel closed replying to server request"
                                                .into(),
                                        ),
                                    );
                                }
                                Err(_) => {
                                    mark_stdio_dead(&shared_clone, StdioDeadReason::WriteTimeout);
                                }
                            }
                        });
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        mark_stdio_dead(
                            shared,
                            StdioDeadReason::WriteIo(
                                "writer channel closed replying to server request".into(),
                            ),
                        );
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Handle JSON-RPC 2.0 `id: null` (or omitted `id`) error responses so a single in-flight
    // request fails promptly rather than stalling until the 30s timeout.
    if val.get("method").is_none()
        && val.get("id").is_none_or(Value::is_null)
        && let Some(err) = val.get("error").filter(|v| !v.is_null())
    {
        let err_obj = format_jsonrpc_error(err);
        let sole_tx = {
            let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
            if pending.len() == 1 {
                let only_id = *pending.keys().next().unwrap();
                pending.remove(&only_id)
            } else {
                if !pending.is_empty() {
                    tracing::warn!(
                        server = %shared.server_name,
                        in_flight = pending.len(),
                        error = %err_obj,
                        "received JSON-RPC id:null error with multiple in-flight requests"
                    );
                }
                None
            }
        };
        if let Some(tx) = sole_tx {
            let _ = tx.send(Err(StdioError::JsonRpc(err_obj)));
        }
        return true;
    }

    // Normal JSON-RPC response matched by numeric (or numeric-string) `id`.
    let req_id = val.get("id").and_then(Value::as_u64).or_else(|| {
        val.get("id")
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<u64>().ok())
    });
    if let Some(req_id) = req_id
        && let Some(res) = extract_jsonrpc_response(val, req_id)
    {
        let waiter = shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&req_id);
        if let Some(tx) = waiter {
            let _ = tx.send(res.map_err(StdioError::JsonRpc));
        }
    }
    true
}

struct StdioMcpClient {
    name: String,
    cfg: McpServerConfig,
    cwd: PathBuf,
    extra_stripped_env: Arc<[String]>,
    /// Active multiplexed stdio transport session (swapped on respawn without holding a lock across I/O).
    session: RwLock<Option<Arc<StdioProcess>>>,
    /// Serializes spawning/restarting the child process so concurrent callers don't double-spawn.
    spawn_lock: Mutex<()>,
    capabilities: Mutex<ServerCapabilities>,
    next_id: AtomicU64,
}

impl StdioMcpClient {
    async fn connect(
        name: &str,
        cfg: McpServerConfig,
        cwd: PathBuf,
        extra_stripped_env: Arc<[String]>,
    ) -> anyhow::Result<Self> {
        if cfg.command.trim().is_empty() {
            bail!("MCP server `{name}` has neither `command` nor `url` configured");
        }
        let client = Self {
            name: name.to_string(),
            cfg,
            cwd,
            extra_stripped_env,
            session: RwLock::new(None),
            spawn_lock: Mutex::new(()),
            capabilities: Mutex::new(ServerCapabilities::default()),
            next_id: AtomicU64::new(1),
        };
        client.get_or_spawn_session().await?;
        Ok(client)
    }

    async fn capabilities(&self) -> ServerCapabilities {
        *self.capabilities.lock().await
    }

    async fn spawn_and_handshake(&self) -> anyhow::Result<StdioProcess> {
        let mut cmd = Command::new(&self.cfg.command);
        cmd.args(&self.cfg.args)
            .current_dir(&self.cwd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        // Strip terminal Program Resume Protocol token and provider/configured secret keys before
        // applying explicit user-configured `[mcp.<name>.env]` overrides.
        cmd.env_remove("OSC7577_TOKEN");
        crate::secrets::strip_provider_env(cmd.as_std_mut(), &self.extra_stripped_env);
        for (k, v) in &self.cfg.env {
            cmd.env(k, v);
        }
        let mut child = crate::tools::spawn_tokio_command(&mut cmd)
            .with_context(|| format!("spawning MCP server `{}` ({})", self.name, self.cfg.command))?;
        let pid = child.id();
        let mut stdin = child.stdin.take().context("MCP stdin not piped")?;
        let stdout = child.stdout.take().context("MCP stdout not piped")?;
        let stderr = child.stderr.take();

        let shared = Arc::new(StdioShared {
            server_name: self.name.clone(),
            pending: std::sync::Mutex::new(HashMap::new()),
            progress_callbacks: std::sync::Mutex::new(HashMap::new()),
            alive: AtomicBool::new(true),
            killed: AtomicBool::new(false),
            dead_notify: Notify::new(),
            child: std::sync::Mutex::new(Some(child)),
            pid,
            stderr_tail: std::sync::Mutex::new(String::new()),
        });

        let stderr_task = stderr.map(|s| spawn_stderr_drain(s, Arc::clone(&shared)));
        let (writer_tx, mut writer_rx) = mpsc::channel::<StdioWriteItem>(STDIO_WRITER_QUEUE_CAPACITY);

        let writer_shared = Arc::clone(&shared);
        let writer_task = tokio::spawn(async move {
            loop {
                let dead = writer_shared.dead_notify.notified();
                tokio::pin!(dead);
                dead.as_mut().enable();
                if !writer_shared.alive.load(Ordering::Acquire) {
                    break;
                }
                let item = tokio::select! {
                    maybe_item = writer_rx.recv() => match maybe_item {
                        Some(item) => item,
                        None => break,
                    },
                    _ = &mut dead => break,
                };
                let write_res = tokio::time::timeout(MCP_REQUEST_TIMEOUT, async {
                    stdin.write_all(item.line.as_bytes()).await?;
                    stdin.flush().await?;
                    Ok::<(), std::io::Error>(())
                })
                .await;
                match write_res {
                    Ok(Ok(())) => {
                        if let Some(ack) = item.ack {
                            let _ = ack.send(Ok(()));
                        }
                    }
                    Ok(Err(err)) => {
                        let msg = err.to_string();
                        if let Some(ack) = item.ack {
                            let _ = ack.send(Err(StdioWriteAckError::Io(msg.clone())));
                        }
                        tracing::debug!(
                            server = %writer_shared.server_name,
                            error = %msg,
                            "MCP stdio stdin write failed"
                        );
                        mark_stdio_dead(&writer_shared, StdioDeadReason::WriteIo(msg));
                        break;
                    }
                    Err(_) => {
                        if let Some(ack) = item.ack {
                            let _ = ack.send(Err(StdioWriteAckError::Timeout));
                        }
                        tracing::debug!(
                            server = %writer_shared.server_name,
                            "MCP stdio stdin write timed out"
                        );
                        mark_stdio_dead(&writer_shared, StdioDeadReason::WriteTimeout);
                        break;
                    }
                }
            }
        });

        let reader_shared = Arc::clone(&shared);
        let reader_writer_tx = writer_tx.clone();
        let reader_task = tokio::spawn(async move {
            struct DeadGuard(Arc<StdioShared>);
            impl Drop for DeadGuard {
                fn drop(&mut self) {
                    mark_stdio_dead(&self.0, StdioDeadReason::Eof);
                }
            }
            let _dead_guard = DeadGuard(Arc::clone(&reader_shared));
            const MAX_OVERFLOW_REPLY_TASKS: usize = 16;
            let overflow_sem = Arc::new(tokio::sync::Semaphore::new(MAX_OVERFLOW_REPLY_TASKS));
            let mut reader = BufReader::new(stdout);
            loop {
                let dead = reader_shared.dead_notify.notified();
                tokio::pin!(dead);
                dead.as_mut().enable();
                if !reader_shared.alive.load(Ordering::Acquire) {
                    break;
                }
                let line_res = tokio::select! {
                    res = read_bounded_stdio_line(&mut reader, MCP_MAX_RESPONSE_BYTES) => res,
                    _ = &mut dead => break,
                };
                let raw = match line_res {
                    Ok(Some(line)) => line,
                    Ok(None) => {
                        mark_stdio_dead(&reader_shared, StdioDeadReason::Eof);
                        break;
                    }
                    Err(StdioReadError::Io(err)) => {
                        mark_stdio_dead(&reader_shared, StdioDeadReason::ReadIo(err.to_string()));
                        break;
                    }
                    Err(StdioReadError::FrameTooLarge(msg)) => {
                        mark_stdio_dead(&reader_shared, StdioDeadReason::FrameTooLarge(msg));
                        break;
                    }
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if !handle_stdio_incoming_value(&val, &reader_shared, &reader_writer_tx, &overflow_sem) {
                    break;
                }
            }
        });

        let proc = StdioProcess {
            writer_tx,
            shared,
            reader_task,
            writer_task,
            stderr_task,
        };

        let init_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let init_proto = self
            .cfg
            .protocol
            .as_deref()
            .map(str::trim)
            .filter(|s| is_valid_protocol_version(s))
            .unwrap_or(MCP_PROTOCOL_VERSION);
        let init_res = proc
            .request(init_id, "initialize", initialize_params(init_proto))
            .await
            .map_err(|e| {
                let err = e.into_anyhow();
                if let Some(stderr) = proc.stderr_snippet() {
                    err.context(format!(
                        "initializing MCP server `{}` (stderr: {})",
                        self.name,
                        clip(&stderr, 600)
                    ))
                } else {
                    err.context(format!("initializing MCP server `{}`", self.name))
                }
            })?;
        *self.capabilities.lock().await = ServerCapabilities::from_init_result(&init_res);
        proc.notify("notifications/initialized", json!({})).await?;
        Ok(proc)
    }

    async fn get_or_spawn_session(&self) -> anyhow::Result<Arc<StdioProcess>> {
        if let Some(sess) = self.session.read().await.clone()
            && sess.is_alive()
        {
            return Ok(sess);
        }
        let _spawn_guard = self.spawn_lock.lock().await;
        if let Some(sess) = self.session.read().await.clone()
            && sess.is_alive()
        {
            return Ok(sess);
        }
        let fresh = Arc::new(self.spawn_and_handshake().await?);
        *self.session.write().await = Some(Arc::clone(&fresh));
        Ok(fresh)
    }

    async fn evict_session(&self, failed: &Arc<StdioProcess>) {
        let mut guard = self.session.write().await;
        if guard.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, failed)) {
            guard.take();
        }
    }

    /// Sends one JSON-RPC request over the multiplexed stdio session without holding the respawn
    /// lock across I/O. Transparently restarts and retries once only when the write failed before
    /// delivery (`TransportWrite`) or when an idempotent read-only discovery method (`initialize`,
    /// `tools/list`, `resources/list`, `prompts/list`) hit `TransportRead`. Side-effecting methods
    /// like `tools/call` are NEVER auto-retried on `TransportRead` or `FrameTooLarge`.
    async fn request_with_restart(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.request_with_restart_and_progress(method, params, None, None)
            .await
    }

    async fn request_with_restart_and_progress(
        &self,
        method: &str,
        params: Value,
        progress_token: Option<&str>,
        on_progress: Option<OutputCallback>,
    ) -> anyhow::Result<Value> {
        for attempt in 0..2 {
            let session = self.get_or_spawn_session().await?;
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            match session
                .request_with_progress(
                    id,
                    method,
                    params.clone(),
                    progress_token,
                    on_progress.clone(),
                )
                .await
            {
                Ok(val) => return Ok(val),
                Err(StdioError::TransportWrite(err)) if attempt == 0 => {
                    tracing::debug!(
                        server = %self.name,
                        method,
                        error = %err,
                        "MCP stdio write failed before delivery; restarting"
                    );
                    self.evict_session(&session).await;
                    continue;
                }
                Err(StdioError::TransportRead(err))
                    if attempt == 0 && is_idempotent_mcp_method(method) =>
                {
                    tracing::debug!(
                        server = %self.name,
                        method,
                        error = %err,
                        "MCP stdio server disconnected during idempotent request; restarting"
                    );
                    self.evict_session(&session).await;
                    continue;
                }
                Err(StdioError::JsonRpc(err)) => {
                    // Application-level JSON-RPC error: stdio framing is intact, keep process alive!
                    return Err(err);
                }
                Err(StdioError::Timeout(err)) if session.is_alive() => {
                    // Single request timed out and sent `notifications/cancelled`; keep process alive.
                    return Err(err);
                }
                Err(err) => {
                    // Transport / Framing / Wedged-writer error: evict dead session.
                    let stderr = session.stderr_snippet();
                    self.evict_session(&session).await;
                    let err = err.into_anyhow();
                    if let Some(stderr) = stderr {
                        return Err(err.context(format!("MCP stderr: {}", clip(&stderr, 600))));
                    }
                    return Err(err);
                }
            }
        }
        bail!("MCP server `{}` failed after restart", self.name)
    }
}

fn is_idempotent_mcp_method(method: &str) -> bool {
    matches!(
        method,
        "initialize" | "tools/list" | "resources/list" | "prompts/list"
    )
}

enum StdioError {
    TransportWrite(anyhow::Error),
    TransportRead(anyhow::Error),
    FrameTooLarge(String),
    Timeout(anyhow::Error),
    JsonRpc(anyhow::Error),
}

impl StdioError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::TransportWrite(e)
            | Self::TransportRead(e)
            | Self::Timeout(e)
            | Self::JsonRpc(e) => e,
            Self::FrameTooLarge(msg) => anyhow::anyhow!(msg),
        }
    }
}

#[derive(Debug)]
enum StdioReadError {
    Io(std::io::Error),
    FrameTooLarge(String),
}

async fn read_bounded_stdio_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, StdioReadError> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().await.map_err(StdioReadError::Io)?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = available.iter().position(|&b| b == b'\n') {
            if buf.len().saturating_add(nl) > max_bytes {
                return Err(StdioReadError::FrameTooLarge(format!(
                    "MCP stdio line exceeded {max_bytes} byte limit"
                )));
            }
            buf.extend_from_slice(&available[..nl]);
            reader.consume(nl + 1);
            break;
        }
        let len = available.len();
        if buf.len().saturating_add(len) > max_bytes {
            return Err(StdioReadError::FrameTooLarge(format!(
                "MCP stdio line exceeded {max_bytes} byte limit"
            )));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

// ---------------------------------------------------------------------------
// Streamable HTTP MCP client (MCP 2025-03-26 JSON-RPC over HTTP + SSE)
// ---------------------------------------------------------------------------

struct CachedOAuthToken {
    access_token: String,
    expires_at: Instant,
}

fn validate_mcp_http_url(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        bail!("invalid Streamable HTTP MCP server URL");
    }
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid Streamable HTTP MCP server URL `{trimmed}`"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("refused Streamable HTTP MCP server URL containing userinfo credentials");
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("Streamable HTTP MCP server URL missing host"))?;
    match parsed.scheme() {
        "https" => {}
        "http" if oauth::url_is_loopback(parsed.as_str()) => {}
        other => {
            bail!(
                "refused insecure/unsupported Streamable HTTP MCP server URL scheme `{other}` for host `{host}` (must use `https://`, or `http://` on loopback)"
            );
        }
    }
    Ok(parsed.to_string())
}

/// Shared redirect-disabled HTTP client reused across all Streamable HTTP MCP servers so TLS
/// root certificates and connection pools are initialized once.
fn shared_mcp_http_client() -> anyhow::Result<reqwest::Client> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    match CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(MCP_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(c) => Ok(c.clone()),
        Err(e) => bail!("building Streamable HTTP MCP client: {e}"),
    }
}

/// TTL for caching negative PKCE token lookups so unauthenticated or static-header HTTP MCP
/// servers do not lock and re-parse `mcp-tokens.json` from disk on every JSON-RPC POST.
const NEGATIVE_OAUTH_CACHE_TTL: Duration = Duration::from_secs(5);

enum CachedOAuthState {
    Unchecked,
    Absent(Instant),
    Present(CachedOAuthToken),
}

struct HttpMcpClient {
    name: String,
    url: String,
    cfg: McpServerConfig,
    /// Pre-parsed custom HTTP headers from `[mcp.<name>].headers`, applied before protocol and
    /// auth headers so custom entries can never clobber negotiated sessions or refreshed OAuth tokens.
    custom_headers: reqwest::header::HeaderMap,
    /// Redirect-disabled HTTP client for JSON-RPC POSTs so custom headers, `Mcp-Session-Id`,
    /// bearer tokens, and POST bodies are never forwarded across origins on redirects.
    http: reqwest::Client,
    session_id: Mutex<Option<String>>,
    reinit_lock: Mutex<()>,
    oauth_token: Mutex<CachedOAuthState>,
    pkce_refresh_available: Mutex<Option<bool>>,
    token_store_path: Option<PathBuf>,
    capabilities: Mutex<ServerCapabilities>,
    /// Active MCP protocol revision (`"2025-03-26"` stateful or `"2026-07-28"` stateless).
    protocol_version: Mutex<String>,
    has_explicit_protocol: bool,
    stateless: AtomicBool,
    needs_reinit: AtomicBool,
    next_id: AtomicU64,
}

fn is_valid_protocol_version(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 64
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

impl HttpMcpClient {
    async fn connect(name: &str, cfg: McpServerConfig) -> anyhow::Result<Self> {
        Self::connect_inner(name, cfg, None).await
    }

    #[cfg(test)]
    async fn connect_with_token_store(
        name: &str,
        cfg: McpServerConfig,
        token_store_path: PathBuf,
    ) -> anyhow::Result<Self> {
        Self::connect_inner(name, cfg, Some(token_store_path)).await
    }

    async fn connect_inner(
        name: &str,
        cfg: McpServerConfig,
        token_store_path: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        let raw_url = cfg
            .url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("Streamable HTTP MCP server missing `url`")?;
        let url = validate_mcp_http_url(raw_url)?;
        let http = shared_mcp_http_client()?;
        let configured_proto = cfg
            .protocol
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(proto) = configured_proto
            && !is_valid_protocol_version(proto)
        {
            bail!("invalid MCP `protocol` value `{proto}` for server `{name}`");
        }
        let has_explicit_protocol = configured_proto.is_some();
        let is_stateless = configured_proto == Some(MCP_STATELESS_PROTOCOL_VERSION);
        let initial_proto = configured_proto
            .unwrap_or(MCP_PROTOCOL_VERSION)
            .to_string();
        let initial_caps = if is_stateless {
            // Stateless `2026-07-28` servers skip `initialize`; probe resources/prompts gracefully.
            ServerCapabilities {
                tools: true,
                resources: true,
                prompts: true,
            }
        } else {
            ServerCapabilities::default()
        };
        let mut custom_headers = reqwest::header::HeaderMap::new();
        for (k, v) in &cfg.headers {
            let trimmed_k = k.trim();
            if trimmed_k.is_empty()
                || crate::wire::is_reserved_transport_header(trimmed_k)
                || trimmed_k.eq_ignore_ascii_case("mcp-session-id")
                || trimmed_k.eq_ignore_ascii_case("mcp-protocol-version")
            {
                tracing::warn!(
                    server = %name,
                    header = %k,
                    "ignoring reserved or empty custom HTTP header in MCP server config"
                );
                continue;
            }
            match (
                reqwest::header::HeaderName::from_bytes(trimmed_k.as_bytes()),
                reqwest::header::HeaderValue::from_str(v),
            ) {
                (Ok(hname), Ok(mut hval)) => {
                    let lower = trimmed_k.to_ascii_lowercase();
                    if lower == "authorization"
                        || lower == "proxy-authorization"
                        || lower == "cookie"
                        || lower.contains("key")
                        || lower.contains("token")
                        || lower.contains("secret")
                        || lower.contains("auth")
                    {
                        hval.set_sensitive(true);
                    }
                    custom_headers.insert(hname, hval);
                }
                _ => {
                    tracing::warn!(
                        server = %name,
                        header = %k,
                        "ignoring invalid custom HTTP header in MCP server config"
                    );
                }
            }
        }
        let client = Self {
            name: name.to_string(),
            url,
            cfg,
            custom_headers,
            http,
            session_id: Mutex::new(None),
            reinit_lock: Mutex::new(()),
            oauth_token: Mutex::new(CachedOAuthState::Unchecked),
            pkce_refresh_available: Mutex::new(None),
            token_store_path,
            capabilities: Mutex::new(initial_caps),
            protocol_version: Mutex::new(initial_proto),
            has_explicit_protocol,
            stateless: AtomicBool::new(is_stateless),
            needs_reinit: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
        };
        if !is_stateless {
            client.initialize().await?;
        }
        Ok(client)
    }

    async fn protocol_version(&self) -> String {
        self.protocol_version.lock().await.clone()
    }

    async fn switch_to_stateless(&self) {
        self.stateless.store(true, Ordering::SeqCst);
        self.needs_reinit.store(false, Ordering::SeqCst);
        *self.protocol_version.lock().await = MCP_STATELESS_PROTOCOL_VERSION.to_string();
        *self.session_id.lock().await = None;
        *self.capabilities.lock().await = ServerCapabilities {
            tools: true,
            resources: true,
            prompts: true,
        };
    }

    async fn capabilities(&self) -> ServerCapabilities {
        *self.capabilities.lock().await
    }

    fn resolved_token_store_path(&self) -> Option<PathBuf> {
        self.token_store_path
            .clone()
            .or_else(McpTokenStore::default_path)
    }

    async fn can_refresh_auth(&self, sent_token: Option<&str>) -> bool {
        if self.cfg.resolved_bearer_token().is_some() {
            return false;
        }
        if let Some(oauth) = &self.cfg.oauth
            && !oauth.is_pkce()
        {
            return true;
        }
        if *self.pkce_refresh_available.lock().await == Some(true) {
            return true;
        }
        let Some(store_path) = self.resolved_token_store_path() else {
            return false;
        };
        let url = self.url.clone();
        let sent = sent_token.map(str::to_string);
        let (has_refresh, has_newer_disk_token) = tokio::task::spawn_blocking(move || {
            let store = McpTokenStore::load(&store_path);
            let Some(rec) = store.get(&url) else {
                return (false, false);
            };
            let has_refresh = rec.refresh_token.is_some();
            let has_newer = !rec.is_expired(OAUTH_EXPIRY_SKEW.as_secs())
                && sent.as_deref() != Some(rec.access_token.as_str());
            (has_refresh, has_newer)
        })
        .await
        .unwrap_or((false, false));
        if has_refresh {
            *self.pkce_refresh_available.lock().await = Some(true);
        }
        has_refresh || has_newer_disk_token
    }

    async fn resolve_auth_token(
        &self,
        force_refresh: bool,
        failed_token: Option<&str>,
    ) -> anyhow::Result<Option<String>> {
        if let Some(static_token) = self.cfg.resolved_bearer_token() {
            return Ok(Some(static_token));
        }

        // 1. Machine-to-machine OAuth 2.0 client_credentials flow.
        if let Some(oauth) = &self.cfg.oauth
            && !oauth.is_pkce()
        {
            let mut guard = self.oauth_token.lock().await;
            if let CachedOAuthState::Present(cached) = &*guard
                && Instant::now() < cached.expires_at
            {
                let already_refreshed =
                    force_refresh && failed_token.is_some_and(|ft| ft != cached.access_token);
                if !force_refresh || already_refreshed {
                    return Ok(Some(cached.access_token.clone()));
                }
            }
            let fetched =
                fetch_oauth_client_credentials(&self.name, &self.url, oauth).await?;
            let token = fetched.access_token.clone();
            *guard = CachedOAuthState::Present(fetched);
            return Ok(Some(token));
        }

        // 2. Interactive PKCE OAuth tokens persisted in `~/.config/entropy/mcp-tokens.json`
        //    (works both with explicit `[mcp.<name>.oauth]` and zero-config RFC 9728/8414/7591).
        let mut guard = self.oauth_token.lock().await;
        match &*guard {
            CachedOAuthState::Present(cached) if Instant::now() < cached.expires_at => {
                let already_refreshed =
                    force_refresh && failed_token.is_some_and(|ft| ft != cached.access_token);
                if !force_refresh || already_refreshed {
                    return Ok(Some(cached.access_token.clone()));
                }
            }
            CachedOAuthState::Absent(checked_at)
                if !force_refresh && checked_at.elapsed() < NEGATIVE_OAUTH_CACHE_TTL =>
            {
                return Ok(None);
            }
            _ => {}
        }

        let Some(store_path) = self.resolved_token_store_path() else {
            *self.pkce_refresh_available.lock().await = Some(false);
            *guard = CachedOAuthState::Absent(Instant::now());
            return Ok(None);
        };

        let record_opt = oauth::load_or_refresh_stored_token_with_options(
            &self.http,
            &self.url,
            &store_path,
            force_refresh && failed_token.is_some(),
            failed_token,
            OAUTH_EXPIRY_SKEW.as_secs(),
        )
        .await?;
        *self.pkce_refresh_available.lock().await = Some(
            record_opt
                .as_ref()
                .is_some_and(|rec| rec.refresh_token.is_some()),
        );

        let Some(record) = record_opt else {
            *guard = CachedOAuthState::Absent(Instant::now());
            return Ok(None);
        };
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        const MAX_OAUTH_TTL_SECS: u64 = 365 * 86_400;
        let ttl_secs = record
            .expires_at_unix
            .map(|exp| exp.saturating_sub(now_unix).saturating_sub(OAUTH_EXPIRY_SKEW.as_secs()))
            .unwrap_or(3_600)
            .clamp(1, MAX_OAUTH_TTL_SECS);
        let token = record.access_token;
        let expires_at = Instant::now()
            .checked_add(Duration::from_secs(ttl_secs))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(3_600));
        *guard = CachedOAuthState::Present(CachedOAuthToken {
            access_token: token.clone(),
            expires_at,
        });
        Ok(Some(token))
    }

    async fn initialize(&self) -> anyhow::Result<()> {
        let init_proto = self.protocol_version().await;
        let init_res = match self
            .post_jsonrpc("initialize", initialize_params(&init_proto), true, false, None)
            .await
        {
            Ok(v) => v,
            Err(HttpMcpError::StatelessFallback) => {
                tracing::debug!(
                    server = %self.name,
                    "MCP server rejected `initialize`; falling back to stateless {MCP_STATELESS_PROTOCOL_VERSION}"
                );
                self.switch_to_stateless().await;
                return Ok(());
            }
            Err(HttpMcpError::Unauthorized(failed_tok))
                if self.can_refresh_auth(failed_tok.as_deref()).await =>
            {
                match self
                    .post_jsonrpc(
                        "initialize",
                        initialize_params(&init_proto),
                        true,
                        true,
                        failed_tok.as_deref(),
                    )
                    .await
                {
                    Ok(v) => v,
                    Err(HttpMcpError::StatelessFallback) => {
                        tracing::debug!(
                            server = %self.name,
                            "MCP server rejected `initialize` after auth refresh; falling back to stateless {MCP_STATELESS_PROTOCOL_VERSION}"
                        );
                        self.switch_to_stateless().await;
                        return Ok(());
                    }
                    Err(err) => {
                        return Err(err.into_anyhow()).with_context(|| {
                            format!("initializing Streamable HTTP MCP server `{}`", self.name)
                        });
                    }
                }
            }
            Err(err) => {
                return Err(err.into_anyhow()).with_context(|| {
                    format!("initializing Streamable HTTP MCP server `{}`", self.name)
                });
            }
        };
        if let Some(negotiated) = init_res
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_protocol_version(s))
        {
            if negotiated == MCP_STATELESS_PROTOCOL_VERSION {
                self.switch_to_stateless().await;
                *self.capabilities.lock().await = ServerCapabilities::from_init_result(&init_res);
                return Ok(());
            }
            *self.protocol_version.lock().await = negotiated.to_string();
        }
        *self.capabilities.lock().await = ServerCapabilities::from_init_result(&init_res);
        self.needs_reinit.store(false, Ordering::SeqCst);
        // Notification — remote servers typically respond `202 Accepted` with empty body.
        let _ = self
            .post_notification("notifications/initialized", json!({}))
            .await;
        Ok(())
    }

    async fn request_with_reinit(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.request_with_reinit_and_progress(method, params, None)
            .await
    }

    async fn request_with_reinit_and_progress(
        &self,
        method: &str,
        params: Value,
        on_progress: Option<&OutputCallback>,
    ) -> anyhow::Result<Value> {
        let mut refreshed_auth = false;
        let mut reinitialized = false;
        let mut force_refresh_next = false;
        let mut failed_token: Option<String> = None;
        loop {
            if !self.stateless.load(Ordering::SeqCst) && self.needs_reinit.load(Ordering::SeqCst) {
                let _reinit_guard = self.reinit_lock.lock().await;
                if !self.stateless.load(Ordering::SeqCst)
                    && self.needs_reinit.load(Ordering::SeqCst)
                {
                    self.initialize().await?;
                }
            }
            let force_refresh = std::mem::take(&mut force_refresh_next);
            let failed_tok = failed_token.take();
            match self
                .post_jsonrpc_with_progress(
                    method,
                    params.clone(),
                    false,
                    force_refresh,
                    failed_tok.as_deref(),
                    on_progress,
                )
                .await
            {
                Ok(v) => return Ok(v),
                Err(HttpMcpError::Unauthorized(tok))
                    if !refreshed_auth && self.can_refresh_auth(tok.as_deref()).await =>
                {
                    tracing::debug!(server = %self.name, "MCP HTTP 401; refreshing OAuth token");
                    refreshed_auth = true;
                    force_refresh_next = true;
                    failed_token = tok;
                }
                Err(HttpMcpError::SessionExpired(sent_sid))
                    if !reinitialized && !self.stateless.load(Ordering::SeqCst) =>
                {
                    tracing::debug!(server = %self.name, "MCP HTTP session expired (404); re-initializing");
                    reinitialized = true;
                    // Serialize re-init so concurrent 404s don't wipe a newly established session ID.
                    // Mark `needs_reinit` before clearing `session_id` so a transient `initialize()`
                    // failure recovers cleanly on the next request instead of wedging the client.
                    let _reinit_guard = self.reinit_lock.lock().await;
                    let current_sid = self.session_id.lock().await.clone();
                    if current_sid == sent_sid {
                        self.needs_reinit.store(true, Ordering::SeqCst);
                        self.initialize().await?;
                    }
                }
                Err(err) => return Err(err.into_anyhow()),
            }
        }
    }

    async fn build_post(
        &self,
        payload: &Value,
        include_session_id: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
    ) -> anyhow::Result<(reqwest::RequestBuilder, Option<String>, Option<String>)> {
        let proto = self.protocol_version.lock().await.clone();
        // Build a single `HeaderMap` seeded from `custom_headers` and use `.insert(...)` so
        // protocol, session, and auth headers replace any conflicting custom entries instead of
        // appending duplicate HTTP headers.
        let mut headers = self.custom_headers.clone();
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/json"),
        );
        headers.insert(
            reqwest::header::ACCEPT,
            reqwest::header::HeaderValue::from_static("application/json, text/event-stream"),
        );
        if let Ok(proto_val) = reqwest::header::HeaderValue::from_str(&proto) {
            headers.insert(
                reqwest::header::HeaderName::from_static("mcp-protocol-version"),
                proto_val,
            );
        }
        let sid = if !include_session_id || self.stateless.load(Ordering::SeqCst) {
            None
        } else {
            self.session_id.lock().await.clone()
        };
        if let Some(ref sid_val) = sid
            && let Ok(hval) = reqwest::header::HeaderValue::from_str(sid_val)
        {
            headers.insert(
                reqwest::header::HeaderName::from_static("mcp-session-id"),
                hval,
            );
        } else {
            headers.remove("mcp-session-id");
        }
        let sent_token = self
            .resolve_auth_token(force_refresh_auth, failed_token)
            .await?;
        if let Some(ref token) = sent_token
            && let Ok(mut auth_val) =
                reqwest::header::HeaderValue::from_str(&format!("Bearer {token}"))
        {
            auth_val.set_sensitive(true);
            headers.insert(reqwest::header::AUTHORIZATION, auth_val);
        }
        let req = self
            .http
            .post(&self.url)
            .timeout(if payload.get("method").and_then(Value::as_str) == Some("tools/call") {
                MCP_TOOL_CALL_TIMEOUT
            } else {
                MCP_REQUEST_TIMEOUT
            })
            .headers(headers)
            .json(payload);
        Ok((req, sid, sent_token))
    }

    async fn post_notification(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let (req, sent_sid, _) = self.build_post(&payload, true, false, None).await?;
        let resp = req.send().await?;
        if resp.status().is_success()
            && !self.stateless.load(Ordering::SeqCst)
            && let Some(sid) = extract_session_id(resp.headers())
        {
            let mut guard = self.session_id.lock().await;
            if *guard == sent_sid {
                *guard = Some(sid);
            }
        }
        Ok(())
    }

    async fn post_jsonrpc(
        &self,
        method: &str,
        params: Value,
        is_init: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
    ) -> Result<Value, HttpMcpError> {
        self.post_jsonrpc_with_progress(
            method,
            params,
            is_init,
            force_refresh_auth,
            failed_token,
            None,
        )
        .await
    }

    async fn post_jsonrpc_with_progress(
        &self,
        method: &str,
        params: Value,
        is_init: bool,
        force_refresh_auth: bool,
        failed_token: Option<&str>,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Value, HttpMcpError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let (req, sent_sid, sent_token) = self
            .build_post(&payload, !is_init, force_refresh_auth, failed_token)
            .await
            .map_err(HttpMcpError::Other)?;
        let resp = req
            .send()
            .await
            .with_context(|| format!("reaching MCP server `{}` ({})", self.name, self.url))
            .map_err(HttpMcpError::Other)?;

        let resp_sid = if !self.stateless.load(Ordering::SeqCst) {
            extract_session_id(resp.headers())
        } else {
            None
        };

        let status = resp.status();
        if status == reqwest::StatusCode::UNAUTHORIZED {
            if !force_refresh_auth && self.can_refresh_auth(sent_token.as_deref()).await {
                return Err(HttpMcpError::Unauthorized(sent_token));
            }
            let www_auth = resp
                .headers()
                .get(reqwest::header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP server `{}` requires authentication (401 Unauthorized{www_auth}); run `entropy --mcp-auth {}` or `/mcp auth {}` (or set `bearer_token_env` / `[mcp.{}.oauth]`)",
                self.name,
                self.name,
                self.name,
                self.name
            )));
        }
        // Per MCP Streamable HTTP spec, HTTP 404 on a request sent with a session ID signals expiry.
        if !is_init
            && status == reqwest::StatusCode::NOT_FOUND
            && sent_sid.is_some()
        {
            return Err(HttpMcpError::SessionExpired(sent_sid));
        }
        if !status.is_success() {
            let bytes = read_bounded_http_body(resp, 64 * 1024)
                .await
                .unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            if is_init
                && !self.has_explicit_protocol
                && matches!(
                    status,
                    reqwest::StatusCode::BAD_REQUEST
                        | reqwest::StatusCode::METHOD_NOT_ALLOWED
                        | reqwest::StatusCode::NOT_IMPLEMENTED
                )
            {
                let lower = text.to_ascii_lowercase();
                let is_stateless_reject = lower.contains("stateless")
                    || lower.contains("2026-07-28")
                    || lower.contains("method not found")
                    || lower.contains("unknown method")
                    || lower.contains("unsupported method")
                    || lower.contains("does not support initialize")
                    || lower.contains("initialize is not supported")
                    || lower.contains("-32601")
                    || status == reqwest::StatusCode::NOT_IMPLEMENTED;
                if is_stateless_reject {
                    return Err(HttpMcpError::StatelessFallback);
                }
            }
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP server `{}` returned {status}: {}",
                self.name,
                clip(text.trim(), 400)
            )));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        let parsed_result = if content_type.contains("text/event-stream") {
            read_mcp_sse_stream(
                resp,
                id,
                &self.name,
                is_init && !self.has_explicit_protocol,
                on_progress,
            )
            .await?
        } else {
            let body = read_bounded_http_body(resp, MCP_MAX_RESPONSE_BYTES)
                .await
                .context("reading MCP HTTP response body")
                .map_err(HttpMcpError::Other)?;
            let text = String::from_utf8_lossy(&body);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(HttpMcpError::Other(anyhow::anyhow!(
                    "MCP server `{}` returned empty response body for `{method}`",
                    self.name
                )));
            }
            let val: Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON from MCP server `{}`", self.name))
                .map_err(HttpMcpError::Other)?;
            if is_init
                && !self.has_explicit_protocol
                && is_jsonrpc_stateless_init_reject(&val)
            {
                return Err(HttpMcpError::StatelessFallback);
            }
            if let Some(res) = extract_jsonrpc_response(&val, id) {
                res.map_err(HttpMcpError::Other)?
            } else {
                return Err(HttpMcpError::Other(anyhow::anyhow!(
                    "MCP server `{}` response missing id {id}",
                    self.name
                )));
            }
        };

        // Only commit `session_id` after confirming `status.is_success()` and parsing a valid
        // response body, with a CAS check so stale concurrent responses cannot clobber a freshly
        // re-initialized session ID.
        if let Some(sid) = resp_sid {
            let mut guard = self.session_id.lock().await;
            if is_init || *guard == sent_sid {
                *guard = Some(sid);
            }
        } else if is_init {
            *self.session_id.lock().await = None;
        }

        Ok(parsed_result)
    }
}

fn is_jsonrpc_stateless_init_reject(val: &Value) -> bool {
    let Some(err) = val.get("error").filter(|v| !v.is_null()) else {
        return false;
    };
    if err.get("code").and_then(Value::as_i64) == Some(-32601) {
        return true;
    }
    let msg = err["message"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    msg.contains("stateless")
        || msg.contains("2026-07-28")
        || msg.contains("method not found")
        || msg.contains("does not support initialize")
        || msg.contains("initialize is not supported")
}

#[derive(Debug)]
enum HttpMcpError {
    SessionExpired(Option<String>),
    Unauthorized(Option<String>),
    StatelessFallback,
    Other(anyhow::Error),
}

impl HttpMcpError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::SessionExpired(_) => anyhow::anyhow!("MCP HTTP session expired"),
            Self::Unauthorized(_) => anyhow::anyhow!("MCP HTTP 401 Unauthorized"),
            Self::StatelessFallback => anyhow::anyhow!("MCP server requires stateless protocol"),
            Self::Other(e) => e,
        }
    }
}

async fn fetch_oauth_client_credentials(
    server_name: &str,
    server_url: &str,
    oauth: &McpOAuthConfig,
) -> anyhow::Result<CachedOAuthToken> {
    let token_url = oauth.token_url.trim();
    if token_url.is_empty() {
        bail!("MCP server `{server_name}` oauth config is missing `token_url`");
    }
    let allow_loopback = oauth::url_is_loopback(server_url);
    let (parsed_token_url, pinned_client) = oauth::resolve_and_pin_oauth_client(
        token_url,
        "token_url",
        allow_loopback,
        MCP_REQUEST_TIMEOUT,
    )
    .await?;
    let client_id = oauth.resolved_client_id().with_context(|| {
        format!("MCP server `{server_name}` oauth config is missing `client_id` / `client_id_env`")
    })?;
    let client_secret = oauth.resolved_client_secret().with_context(|| {
        format!(
            "MCP server `{server_name}` oauth config is missing `client_secret` / `client_secret_env`"
        )
    })?;

    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "client_credentials".into()),
        ("client_id", client_id),
        ("client_secret", client_secret),
    ];
    let scope = oauth
        .scopes
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if !scope.is_empty() {
        form.push(("scope", scope));
    }
    if let Some(aud) = oauth.audience.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        form.push(("audience", aud.to_string()));
    }

    let resp = pinned_client
        .post(parsed_token_url.clone())
        .timeout(MCP_REQUEST_TIMEOUT)
        .header("Accept", "application/json")
        .form(&form)
        .send()
        .await
        .with_context(|| {
            format!(
                "fetching OAuth token for MCP server `{server_name}` from {parsed_token_url}"
            )
        })?;
    let status = resp.status();
    if status.is_redirection() {
        bail!(
            "refused redirect ({status}) from OAuth token endpoint for MCP server `{server_name}`"
        );
    }
    let bytes = read_bounded_http_body(resp, 1024 * 1024)
        .await
        .context("reading OAuth token response body")?;
    let body = String::from_utf8_lossy(&bytes);
    if !status.is_success() {
        bail!(
            "OAuth token endpoint for MCP server `{server_name}` returned {status}: {}",
            clip(body.trim(), 300)
        );
    }
    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("invalid JSON from OAuth token endpoint for MCP server `{server_name}`"))?;
    let access_token = parsed["access_token"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("OAuth token response missing `access_token`")?
        .to_string();
    const MAX_OAUTH_TTL_SECS: u64 = 365 * 86_400;
    let expires_in = parsed["expires_in"]
        .as_u64()
        .unwrap_or(3_600)
        .min(MAX_OAUTH_TTL_SECS);
    let ttl = Duration::from_secs(expires_in)
        .saturating_sub(OAUTH_EXPIRY_SKEW)
        .max(Duration::from_secs(1));
    let expires_at = Instant::now()
        .checked_add(ttl)
        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3_600));
    Ok(CachedOAuthToken {
        access_token,
        expires_at,
    })
}

fn extract_session_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

async fn read_bounded_http_body(
    resp: reqwest::Response,
    max_bytes: usize,
) -> anyhow::Result<Vec<u8>> {
    let mut stream = resp.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if out.len().saturating_add(chunk.len()) > max_bytes {
            bail!("MCP HTTP response exceeded {max_bytes} byte limit");
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

struct McpSseParser {
    expected_id: u64,
    allow_stateless_fallback: bool,
    buf: Vec<u8>,
    total_bytes: usize,
    bom_checked: bool,
    skip_leading_lf: bool,
    data_lines: Vec<String>,
}

impl McpSseParser {
    fn new(expected_id: u64, allow_stateless_fallback: bool) -> Self {
        Self {
            expected_id,
            allow_stateless_fallback,
            buf: Vec::new(),
            total_bytes: 0,
            bom_checked: false,
            skip_leading_lf: false,
            data_lines: Vec::new(),
        }
    }

    fn flush(&mut self, on_progress: Option<&OutputCallback>) -> Option<Result<Value, HttpMcpError>> {
        Self::flush_data_lines(
            &mut self.data_lines,
            self.expected_id,
            self.allow_stateless_fallback,
            on_progress,
        )
    }

    fn flush_data_lines(
        data_lines: &mut Vec<String>,
        expected_id: u64,
        allow_stateless_fallback: bool,
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        if data_lines.is_empty() {
            return None;
        }
        let payload = if data_lines.len() == 1 {
            data_lines.pop().unwrap_or_default()
        } else {
            let joined = data_lines.join("\n");
            data_lines.clear();
            joined
        };
        let trimmed = payload.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        let val: Value = serde_json::from_str(trimmed).ok()?;
        if let Some(cb) = on_progress
            && let Some((_, line)) = format_mcp_progress_notification(&val)
        {
            cb(&line);
        }
        if allow_stateless_fallback && is_jsonrpc_stateless_init_reject(&val) {
            return Some(Err(HttpMcpError::StatelessFallback));
        }
        extract_jsonrpc_response(&val, expected_id).map(|r| r.map_err(HttpMcpError::Other))
    }

    fn process_line_into(
        data_lines: &mut Vec<String>,
        expected_id: u64,
        allow_stateless_fallback: bool,
        raw_line: &[u8],
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        let line = String::from_utf8_lossy(raw_line);
        if line.is_empty() {
            return Self::flush_data_lines(
                data_lines,
                expected_id,
                allow_stateless_fallback,
                on_progress,
            );
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
        None
    }

    fn process_line(
        &mut self,
        raw_line: &[u8],
        on_progress: Option<&OutputCallback>,
    ) -> Option<Result<Value, HttpMcpError>> {
        Self::process_line_into(
            &mut self.data_lines,
            self.expected_id,
            self.allow_stateless_fallback,
            raw_line,
            on_progress,
        )
    }

    #[cfg(test)]
    fn push_chunk(
        &mut self,
        chunk: &[u8],
        server_name: &str,
    ) -> Result<Option<Value>, HttpMcpError> {
        self.push_chunk_with_progress(chunk, server_name, None)
    }

    fn push_chunk_with_progress(
        &mut self,
        chunk: &[u8],
        server_name: &str,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Option<Value>, HttpMcpError> {
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if self.total_bytes > MCP_MAX_RESPONSE_BYTES {
            return Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP SSE stream from `{server_name}` exceeded {MCP_MAX_RESPONSE_BYTES} byte limit"
            )));
        }
        let prev_len = self.buf.len();
        self.buf.extend_from_slice(chunk);

        let mut scan_from = prev_len;
        if !self.bom_checked {
            if self.buf.len() < 3 {
                if [0xEF, 0xBB, 0xBF].starts_with(&self.buf) {
                    return Ok(None);
                }
                self.bom_checked = true;
                scan_from = 0;
            } else {
                if self.buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
                    self.buf.drain(..3);
                }
                self.bom_checked = true;
                scan_from = 0;
            }
        }

        let mut consumed = 0usize;
        if self.skip_leading_lf && !self.buf.is_empty() {
            self.skip_leading_lf = false;
            if self.buf[0] == b'\n' {
                consumed = 1;
            }
        }
        scan_from = scan_from.max(consumed);

        let expected_id = self.expected_id;
        let allow_stateless_fallback = self.allow_stateless_fallback;
        while let Some(rel_sep) = self.buf[scan_from..]
            .iter()
            .position(|&b| b == b'\n' || b == b'\r')
        {
            let line_end = scan_from + rel_sep;
            let sep = self.buf[line_end];
            let line_start = consumed;
            if sep == b'\r' {
                if line_end + 1 < self.buf.len() {
                    consumed = if self.buf[line_end + 1] == b'\n' {
                        line_end + 2
                    } else {
                        line_end + 1
                    };
                } else {
                    consumed = line_end + 1;
                    self.skip_leading_lf = true;
                }
            } else {
                consumed = line_end + 1;
            }
            scan_from = consumed;
            if let Some(res) = Self::process_line_into(
                &mut self.data_lines,
                expected_id,
                allow_stateless_fallback,
                &self.buf[line_start..line_end],
                on_progress,
            ) {
                if consumed > 0 {
                    self.buf.drain(..consumed);
                }
                return res.map(Some);
            }
        }

        if consumed > 0 {
            self.buf.drain(..consumed);
        }
        Ok(None)
    }

    #[cfg(test)]
    fn finish(&mut self) -> Result<Value, HttpMcpError> {
        self.finish_with_progress(None)
    }

    fn finish_with_progress(
        &mut self,
        on_progress: Option<&OutputCallback>,
    ) -> Result<Value, HttpMcpError> {
        if !self.buf.is_empty() {
            let remaining = std::mem::take(&mut self.buf);
            if let Some(res) = self.process_line(&remaining, on_progress) {
                return res;
            }
        }
        if let Some(res) = self.flush(on_progress) {
            return res;
        }
        Err(HttpMcpError::Other(anyhow::anyhow!(
            "MCP SSE stream ended without a matching JSON-RPC response for id {}",
            self.expected_id
        )))
    }
}

async fn read_mcp_sse_stream(
    resp: reqwest::Response,
    expected_id: u64,
    server_name: &str,
    allow_stateless_fallback: bool,
    on_progress: Option<&OutputCallback>,
) -> Result<Value, HttpMcpError> {
    let mut stream = resp.bytes_stream();
    let mut parser = McpSseParser::new(expected_id, allow_stateless_fallback);

    loop {
        let next_chunk = tokio::time::timeout(MCP_REQUEST_TIMEOUT, stream.next())
            .await
            .map_err(|_| {
                HttpMcpError::Other(anyhow::anyhow!(
                    "MCP SSE stream from `{server_name}` timed out waiting for data"
                ))
            })?;
        let Some(chunk) = next_chunk else {
            break;
        };
        let chunk = chunk
            .with_context(|| format!("reading MCP SSE stream from `{server_name}`"))
            .map_err(HttpMcpError::Other)?;
        if let Some(val) = parser.push_chunk_with_progress(&chunk, server_name, on_progress)? {
            return Ok(val);
        }
    }
    parser.finish_with_progress(on_progress)
}

fn format_jsonrpc_error(err: &Value) -> anyhow::Error {
    let msg = err["message"].as_str().unwrap_or("unknown error");
    if let Some(code) = err.get("code").and_then(Value::as_i64) {
        anyhow::anyhow!("MCP error ({code}): {msg}")
    } else {
        anyhow::anyhow!("MCP error: {msg}")
    }
}

fn extract_jsonrpc_response(val: &Value, expected_id: u64) -> Option<anyhow::Result<Value>> {
    if let Some(arr) = val.as_array() {
        let mut null_id_err = None;
        for item in arr {
            if item.get("method").is_none() && item.get("id").is_none_or(Value::is_null) {
                if null_id_err.is_none()
                    && let Some(err) = item.get("error").filter(|v| !v.is_null())
                {
                    null_id_err = Some(Err(format_jsonrpc_error(err)));
                }
                continue;
            }
            if let Some(res) = extract_jsonrpc_response(item, expected_id) {
                return Some(res);
            }
        }
        return null_id_err;
    }
    // Ignore server-to-client requests/notifications (which carry a string `"method"` field).
    if val.get("method").and_then(Value::as_str).is_some() {
        return None;
    }
    // JSON-RPC 2.0 `id: null` (or omitted `id`) error response (e.g., `-32700 Parse error`,
    // `-32600 Invalid Request`).
    if val.get("method").is_none()
        && val.get("id").is_none_or(Value::is_null)
        && let Some(err) = val.get("error").filter(|v| !v.is_null())
    {
        return Some(Err(format_jsonrpc_error(err)));
    }
    let id_matches = val.get("id").and_then(Value::as_u64) == Some(expected_id)
        || val
            .get("id")
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<u64>().ok())
            == Some(expected_id);
    if !id_matches {
        return None;
    }
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        return Some(Err(format_jsonrpc_error(err)));
    }
    if let Some(result) = val.get("result") {
        return Some(Ok(result.clone()));
    }
    None
}

fn initialize_params(protocol_version: &str) -> Value {
    json!({
        "protocolVersion": protocol_version,
        "capabilities": {},
        "clientInfo": { "name": "entropy", "version": env!("CARGO_PKG_VERSION") }
    })
}

// ---------------------------------------------------------------------------
// Unified transport wrapper + McpManager
// ---------------------------------------------------------------------------

enum McpTransportClient {
    Stdio(Box<StdioMcpClient>),
    Http(Box<HttpMcpClient>),
}

impl McpTransportClient {
    async fn connect(
        name: &str,
        cfg: &McpServerConfig,
        cwd: &Path,
        extra_stripped_env: Arc<[String]>,
    ) -> anyhow::Result<Self> {
        if cfg.is_http() {
            Ok(Self::Http(Box::new(
                HttpMcpClient::connect(name, cfg.clone()).await?,
            )))
        } else {
            Ok(Self::Stdio(Box::new(
                StdioMcpClient::connect(name, cfg.clone(), cwd.to_path_buf(), extra_stripped_env)
                    .await?,
            )))
        }
    }

    async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        match self {
            Self::Stdio(c) => c.request_with_restart(method, params).await,
            Self::Http(c) => c.request_with_reinit(method, params).await,
        }
    }

    async fn capabilities(&self) -> ServerCapabilities {
        match self {
            Self::Stdio(c) => c.capabilities().await,
            Self::Http(c) => c.capabilities().await,
        }
    }

    async fn protocol_version(&self) -> String {
        match self {
            Self::Stdio(_) => MCP_PROTOCOL_VERSION.to_string(),
            Self::Http(c) => c.protocol_version().await,
        }
    }

    async fn list_tools(&self, server_name: &str) -> anyhow::Result<Vec<McpToolInfo>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;

        let mut seen_cursors: HashSet<String> = HashSet::new();
        for _ in 0..MAX_LIST_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("tools/list", params).await?;
            for item in res["tools"].as_array().into_iter().flatten() {
                let Some(remote_name) =
                    item["name"].as_str().map(str::trim).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let description = item["description"].as_str().unwrap_or("").to_string();
                let mut input_schema = item
                    .get("inputSchema")
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                if let Some(obj) = input_schema.as_object_mut() {
                    obj.entry("type").or_insert_with(|| json!("object"));
                    obj.entry("properties").or_insert_with(|| json!({}));
                }
                let annotations = item.get("annotations");
                let read_only_hint = annotations
                    .and_then(|a| a.get("readOnlyHint"))
                    .and_then(Value::as_bool);
                let destructive_hint = annotations
                    .and_then(|a| a.get("destructiveHint"))
                    .and_then(Value::as_bool);
                out.push(McpToolInfo {
                    qualified_name: qualify_tool_name(server_name, remote_name),
                    server: server_name.to_string(),
                    remote_name: remote_name.to_string(),
                    description,
                    input_schema,
                    read_only_hint,
                    destructive_hint,
                });
            }
            cursor = res
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let Some(next) = cursor.as_ref() else {
                break;
            };
            if !seen_cursors.insert(next.clone()) {
                break;
            }
        }
        Ok(out)
    }

    async fn call_tool_with_output(
        &self,
        remote_name: &str,
        arguments: Value,
        on_output: Option<OutputCallback>,
    ) -> anyhow::Result<String> {
        static PROGRESS_SEQ: AtomicU64 = AtomicU64::new(1);
        let progress_token = on_output
            .as_ref()
            .map(|_| format!("entropy-p{}", PROGRESS_SEQ.fetch_add(1, Ordering::Relaxed)));
        let mut params = json!({
            "name": remote_name,
            "arguments": arguments
        });
        if let Some(ref tok) = progress_token {
            params["_meta"] = json!({ "progressToken": tok });
        }
        let res = match self {
            Self::Stdio(c) => {
                c.request_with_restart_and_progress(
                    "tools/call",
                    params,
                    progress_token.as_deref(),
                    on_output,
                )
                .await?
            }
            Self::Http(c) => {
                c.request_with_reinit_and_progress("tools/call", params, on_output.as_ref())
                    .await?
            }
        };
        Ok(format_mcp_result(&res))
    }

    async fn list_resources(&self, server_name: &str) -> anyhow::Result<Vec<McpResourceInfo>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen_cursors = std::collections::HashSet::new();

        for _ in 0..MAX_LIST_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("resources/list", params).await?;
            for item in res["resources"].as_array().into_iter().flatten() {
                let Some(uri) = item["uri"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let name = item["name"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(uri)
                    .to_string();
                let description = item["description"].as_str().unwrap_or("").to_string();
                let mime_type = item["mimeType"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                out.push(McpResourceInfo {
                    server: server_name.to_string(),
                    uri: uri.to_string(),
                    name,
                    description,
                    mime_type,
                });
            }
            cursor = res
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            match &cursor {
                Some(c) if seen_cursors.insert(c.clone()) => {}
                _ => break,
            }
        }
        Ok(out)
    }

    async fn read_resource(&self, uri: &str) -> anyhow::Result<String> {
        let res = self.request("resources/read", json!({ "uri": uri })).await?;
        Ok(format_mcp_resource_contents(&res))
    }

    async fn list_prompts(&self, server_name: &str) -> anyhow::Result<Vec<McpPromptInfo>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen_cursors = std::collections::HashSet::new();

        for _ in 0..MAX_LIST_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("prompts/list", params).await?;
            for item in res["prompts"].as_array().into_iter().flatten() {
                let Some(name) = item["name"].as_str().map(str::trim).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let description = item["description"].as_str().unwrap_or("").to_string();
                let arguments = item["arguments"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|a| {
                        let aname = a["name"].as_str()?.trim();
                        if aname.is_empty() {
                            return None;
                        }
                        Some(McpPromptArgument {
                            name: aname.to_string(),
                            description: a["description"].as_str().unwrap_or("").to_string(),
                            required: a["required"].as_bool().unwrap_or(false),
                        })
                    })
                    .collect();
                out.push(McpPromptInfo {
                    server: server_name.to_string(),
                    name: name.to_string(),
                    description,
                    arguments,
                });
            }
            cursor = res
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            match &cursor {
                Some(c) if seen_cursors.insert(c.clone()) => {}
                _ => break,
            }
        }
        Ok(out)
    }

    async fn get_prompt(&self, name: &str, arguments: Value) -> anyhow::Result<Vec<McpPromptMessage>> {
        let params = if arguments.as_object().is_some_and(|o| !o.is_empty()) {
            json!({ "name": name, "arguments": arguments })
        } else {
            json!({ "name": name })
        };
        let res = self.request("prompts/get", params).await?;
        let mut messages = Vec::new();
        for item in res["messages"].as_array().into_iter().flatten() {
            let role = item["role"].as_str().unwrap_or("user").to_string();
            let content = match item.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Object(obj)) => obj
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| {
                        obj.get("resource")
                            .and_then(|r| r.get("text").and_then(Value::as_str))
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| Value::Object(obj.clone()).to_string()),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            messages.push(McpPromptMessage { role, content });
        }
        Ok(messages)
    }
}

/// Maximum number of cached remote MCP servers stored in the on-disk tool manifest cache.
const MAX_CACHED_MCP_SERVERS: usize = 64;
/// Maximum byte size read from the on-disk MCP tool manifest cache.
const MAX_MCP_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Cached tool manifest for a single remote HTTP MCP server so transient network outages or
/// offline startups keep previously discovered tools visible and lazily reconnect on next call.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedMcpServerTools {
    url: String,
    tools: Vec<McpToolInfo>,
}

/// On-disk manifest cache (`~/.config/entropy/mcp-tool-cache.json`) for remote HTTP MCP servers.
/// Never stores credentials or headers—only public tool definitions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct McpToolCache {
    #[serde(default)]
    servers: BTreeMap<String, CachedMcpServerTools>,
    #[serde(skip)]
    updated_keys: HashSet<String>,
}

fn tool_cache_in_process_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

impl McpToolCache {
    fn default_path() -> Option<PathBuf> {
        crate::config::EntropyConfig::global_path()
            .map(|p| p.with_file_name("mcp-tool-cache.json"))
            .or_else(|| {
                directories::BaseDirs::new()
                    .map(|b| b.home_dir().join(".config").join("entropy").join("mcp-tool-cache.json"))
            })
    }

    fn cache_key(server_name: &str, url: &str) -> String {
        format!("{server_name}::{}", url.trim().trim_end_matches('/'))
    }

    fn load(path: &Path) -> Self {
        use std::io::Read as _;
        let Ok(file) = crate::fs_util::open_regular_file_nonblocking(path, true) else {
            return Self::default();
        };
        let mut bytes = Vec::new();
        if file
            .take(MAX_MCP_CACHE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() > MAX_MCP_CACHE_BYTES
        {
            return Self::default();
        }
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    fn save(&mut self, path: &Path) {
        let Some(parent) = path.parent() else {
            return;
        };
        if crate::fs_util::create_private_dir_all(parent).is_err() {
            return;
        }
        let _in_proc_guard = tool_cache_in_process_lock()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(_file_lock) = oauth::acquire_token_store_file_lock(path) else {
            return;
        };

        // Reload-merge existing on-disk manifests under the advisory `.lock` file so concurrent
        // `entropy` instances updating different remote MCP servers never clobber each other.
        let mut merged = Self::load(path);
        if self.updated_keys.is_empty() {
            for (k, v) in &self.servers {
                merged.servers.insert(k.clone(), v.clone());
            }
        } else {
            for k in &self.updated_keys {
                if let Some(v) = self.servers.get(k) {
                    merged.servers.insert(k.clone(), v.clone());
                }
            }
        }
        while merged.servers.len() > MAX_CACHED_MCP_SERVERS {
            let evict_key = merged
                .servers
                .keys()
                .find(|k| !self.updated_keys.contains(*k))
                .or_else(|| merged.servers.keys().next())
                .cloned();
            let Some(key) = evict_key else {
                break;
            };
            merged.servers.remove(&key);
        }
        self.servers = merged.servers;
        self.updated_keys.clear();

        let Ok(payload) = serde_json::to_vec_pretty(self) else {
            return;
        };
        let _ = crate::fs_util::atomic_write_private(path, &payload);
    }

    fn get_tools(&self, server_name: &str, url: &str) -> Option<Vec<McpToolInfo>> {
        let entry = self.servers.get(&Self::cache_key(server_name, url))?;
        if entry.tools.is_empty() {
            return None;
        }
        Some(
            entry
                .tools
                .iter()
                .map(|t| McpToolInfo {
                    qualified_name: qualify_tool_name(server_name, &t.remote_name),
                    server: server_name.to_string(),
                    remote_name: t.remote_name.clone(),
                    description: t.description.clone(),
                    input_schema: t.input_schema.clone(),
                    read_only_hint: t.read_only_hint,
                    destructive_hint: t.destructive_hint,
                })
                .collect(),
        )
    }

    fn put_tools(&mut self, server_name: &str, url: &str, tools: &[McpToolInfo]) {
        let key = Self::cache_key(server_name, url);
        self.updated_keys.insert(key.clone());
        self.servers.insert(
            key,
            CachedMcpServerTools {
                url: url.trim().trim_end_matches('/').to_string(),
                tools: tools.to_vec(),
            },
        );
    }
}

#[derive(Default)]
struct McpHttpPoolInner {
    clients: HashMap<String, Arc<McpTransportClient>>,
    order: std::collections::VecDeque<String>,
}

/// Process-wide or host-owned shared pool for remote Streamable-HTTP MCP clients so multi-workspace
/// hosts (ACP, RPC, Agent Superviser) reuse live HTTP MCP connections across workspaces without
/// repeating OAuth/session handshakes.
#[derive(Clone, Default)]
pub struct McpHttpPool {
    inner: Arc<Mutex<McpHttpPoolInner>>,
}

impl std::fmt::Debug for McpHttpPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpHttpPool").finish_non_exhaustive()
    }
}

impl McpHttpPool {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(name: &str, cfg: &McpServerConfig) -> Option<String> {
        let url = cfg.url.as_deref()?.trim().trim_end_matches('/');
        if url.is_empty() {
            return None;
        }
        // Hash all connection-identifying fields (including header values, bearer token, and OAuth
        // settings) with SHA-256 so credentials never collide across workspaces and raw secrets are
        // never stored in map keys.
        let mut hasher = oauth::Sha256Hasher::new();
        let feed = |h: &mut oauth::Sha256Hasher, tag: &str, val: &str| {
            h.update(tag.as_bytes());
            h.update(&[0]);
            h.update(&(val.len() as u64).to_le_bytes());
            h.update(val.as_bytes());
            h.update(&[0]);
        };
        feed(&mut hasher, "name", name);
        feed(&mut hasher, "url", url);
        if let Some(proto) = cfg.protocol.as_deref() {
            feed(&mut hasher, "protocol", proto.trim());
        }
        if let Some(env) = cfg.bearer_token_env.as_deref() {
            feed(&mut hasher, "bearer_token_env", env.trim());
        }
        if let Some(tok) = cfg.bearer_token.as_deref() {
            feed(&mut hasher, "bearer_token", tok);
        }
        for (k, v) in &cfg.headers {
            feed(&mut hasher, "header_key", k);
            feed(&mut hasher, "header_val", v);
        }
        if let Some(oauth_cfg) = &cfg.oauth
            && let Ok(serialized) = serde_json::to_string(oauth_cfg)
        {
            feed(&mut hasher, "oauth", &serialized);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Some(hex)
    }

    async fn get(&self, name: &str, cfg: &McpServerConfig) -> Option<Arc<McpTransportClient>> {
        let k = Self::key(name, cfg)?;
        let mut guard = self.inner.lock().await;
        let client = guard.clients.get(&k).cloned()?;
        if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
            guard.order.remove(pos);
        }
        guard.order.push_back(k);
        Some(client)
    }

    async fn insert(&self, name: &str, cfg: &McpServerConfig, client: Arc<McpTransportClient>) {
        if let Some(k) = Self::key(name, cfg) {
            let mut guard = self.inner.lock().await;
            if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
                guard.order.remove(pos);
            } else {
                // Evict only the least-recently-used entry so multi-workspace hosts never wipe all
                // active connections at once.
                while guard.clients.len() >= 64 {
                    if let Some(oldest) = guard.order.pop_front() {
                        guard.clients.remove(&oldest);
                    } else {
                        guard.clients.clear();
                        break;
                    }
                }
            }
            guard.order.push_back(k.clone());
            guard.clients.insert(k, client);
        }
    }

    async fn remove(&self, name: &str, cfg: &McpServerConfig) {
        if let Some(k) = Self::key(name, cfg) {
            let mut guard = self.inner.lock().await;
            guard.clients.remove(&k);
            if let Some(pos) = guard.order.iter().position(|existing| existing == &k) {
                guard.order.remove(pos);
            }
        }
    }

    /// Drops all cached HTTP MCP clients (e.g. after explicit `/mcp reconnect`).
    pub async fn clear(&self) {
        let mut guard = self.inner.lock().await;
        guard.clients.clear();
        guard.order.clear();
    }
}

#[derive(Debug, Clone, Default)]
struct RecoveredServerData {
    tools: Vec<McpToolInfo>,
    resources: Vec<McpResourceInfo>,
    prompts: Vec<McpPromptInfo>,
}

/// Manages a set of connected stdio and Streamable HTTP MCP servers and exposes their tools,
/// resources, and prompts via [`ToolProvider`] and direct API methods.
pub struct McpManager {
    clients: RwLock<HashMap<String, Arc<McpTransportClient>>>,
    connect_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    http_pool: Option<McpHttpPool>,
    server_configs: HashMap<String, McpServerConfig>,
    cwd: PathBuf,
    extra_stripped_env: Arc<[String]>,
    cache_path: Option<PathBuf>,
    tools: Vec<McpToolInfo>,
    /// Dynamically recovered tools, resources, and prompts (keyed by server name) from HTTP MCP
    /// servers that failed transiently at startup and succeeded on a subsequent recovery retry.
    /// Replaces any stale startup-cached entries for those servers and keeps `live_statuses()`,
    /// `tool_count()`, `definitions()`, `handles()`, and resource/prompt lookups accurate.
    recovered_servers: std::sync::RwLock<HashMap<String, RecoveredServerData>>,
    /// Per-server disabled tool names (remote or qualified), initialized from
    /// `McpServerConfig::disabled_tools` and updatable live from the TUI without reconnecting.
    disabled_tools: std::sync::RwLock<HashMap<String, HashSet<String>>>,
    /// Timestamp of the last automatic turn-start HTTP recovery attempt (cooldown gate).
    last_http_retry: std::sync::Mutex<Option<Instant>>,
    resources: Vec<McpResourceInfo>,
    prompts: Vec<McpPromptInfo>,
    statuses: Vec<McpServerStatus>,
}

impl std::fmt::Debug for McpManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpManager")
            .field("servers", &self.statuses.len())
            .field("tools", &self.tools.len())
            .field("resources", &self.resources.len())
            .field("prompts", &self.prompts.len())
            .finish()
    }
}

impl McpManager {
    /// Connects to all enabled MCP servers from `servers` **in parallel** (preserving deterministic
    /// key ordering in [`McpManager::statuses`] and discovered lists). Individual server failures
    /// are recorded without aborting startup.
    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>, cwd: &Path) -> Self {
        Self::connect_all_with_cache(servers, cwd, McpToolCache::default_path().as_deref()).await
    }

    /// Variant of [`Self::connect_all`] that also strips `extra_stripped_env` from stdio MCP child
    /// environments before applying server-specific `[mcp.<name>.env]` overrides.
    pub async fn connect_all_with_stripped_env(
        servers: &BTreeMap<String, McpServerConfig>,
        cwd: &Path,
        extra_stripped_env: &[String],
    ) -> Self {
        Self::connect_all_inner(
            servers,
            cwd,
            McpToolCache::default_path().as_deref(),
            None,
            Arc::from(extra_stripped_env.to_vec()),
        )
        .await
    }

    /// Connects to all enabled MCP servers in parallel while reusing remote Streamable-HTTP
    /// clients from `pool` across workspaces/sessions.
    pub async fn connect_all_with_pool(
        servers: &BTreeMap<String, McpServerConfig>,
        cwd: &Path,
        pool: &McpHttpPool,
    ) -> Self {
        Self::connect_all_inner(
            servers,
            cwd,
            McpToolCache::default_path().as_deref(),
            Some(pool),
            Arc::from(Vec::<String>::new()),
        )
        .await
    }

    /// Connects to all enabled MCP servers in parallel, reading/updating an optional remote HTTP
    /// tool manifest cache so offline remote servers keep their last-known tools registered and
    /// reconnect lazily on the next tool call.
    pub async fn connect_all_with_cache(
        servers: &BTreeMap<String, McpServerConfig>,
        cwd: &Path,
        cache_path: Option<&Path>,
    ) -> Self {
        Self::connect_all_inner(servers, cwd, cache_path, None, Arc::from(Vec::<String>::new()))
            .await
    }

    async fn connect_all_inner(
        servers: &BTreeMap<String, McpServerConfig>,
        cwd: &Path,
        cache_path: Option<&Path>,
        http_pool: Option<&McpHttpPool>,
        extra_stripped_env: Arc<[String]>,
    ) -> Self {
        let mut tool_cache = match cache_path.map(Path::to_path_buf) {
            Some(p) => tokio::task::spawn_blocking(move || McpToolCache::load(&p))
                .await
                .unwrap_or_default(),
            None => McpToolCache::default(),
        };
        let entries: Vec<(String, McpServerConfig)> = servers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut server_configs = HashMap::with_capacity(entries.len());
        for (name, cfg) in &entries {
            if cfg.enabled {
                server_configs.insert(name.clone(), cfg.clone());
            }
        }

        let futs = entries.into_iter().map(|(name, cfg)| {
            let extra_stripped_env = Arc::clone(&extra_stripped_env);
            async move {
            let target = cfg.target_display();
            let remote_url = cfg
                .url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if !cfg.enabled {
                return (
                    name.clone(),
                    remote_url,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    McpServerStatus {
                        name,
                        command: target,
                        connected: false,
                        tools: Vec::new(),
                        resources: 0,
                        prompts: 0,
                        protocol: cfg.protocol.clone(),
                        error: Some("disabled".into()),
                    },
                );
            }
            let (mut connect_res, mut used_pooled) = if let Some(pool) = http_pool
                && cfg.is_http()
                && let Some(pooled) = pool.get(&name, &cfg).await
            {
                (Ok(pooled), true)
            } else {
                let res = match McpTransportClient::connect(
                    &name,
                    &cfg,
                    cwd,
                    Arc::clone(&extra_stripped_env),
                )
                .await
                {
                    Ok(c) => {
                        let arc = Arc::new(c);
                        if let Some(pool) = http_pool
                            && cfg.is_http()
                        {
                            pool.insert(&name, &cfg, Arc::clone(&arc)).await;
                        }
                        Ok(arc)
                    }
                    Err(e) => Err(e),
                };
                (res, false)
            };
            let fetch_catalog = |client: Arc<McpTransportClient>, server_name: String| async move {
                let caps = client.capabilities().await;
                let tools_fut = async {
                    if caps.tools {
                        client.list_tools(&server_name).await
                    } else {
                        Ok(Vec::new())
                    }
                };
                let resources_fut = async {
                    if caps.resources {
                        client.list_resources(&server_name).await.unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                };
                let prompts_fut = async {
                    if caps.prompts {
                        client.list_prompts(&server_name).await.unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                };
                let (tools_res, server_resources, server_prompts) =
                    tokio::join!(tools_fut, resources_fut, prompts_fut);
                (client, tools_res, server_resources, server_prompts)
            };
            loop {
                match connect_res {
                    Ok(client) => {
                        let (client, tools_res, server_resources, server_prompts) =
                            fetch_catalog(client, name.clone()).await;
                        match tools_res {
                            Ok(server_tools) => {
                                let proto = client.protocol_version().await;
                                let names = server_tools
                                    .iter()
                                    .map(|t| t.qualified_name.clone())
                                    .collect();
                                let status = McpServerStatus {
                                    name: name.clone(),
                                    command: target,
                                    connected: true,
                                    tools: names,
                                    resources: server_resources.len(),
                                    prompts: server_prompts.len(),
                                    protocol: Some(proto),
                                    error: None,
                                };
                                break (
                                    name,
                                    remote_url,
                                    Some(client),
                                    server_tools,
                                    server_resources,
                                    server_prompts,
                                    status,
                                );
                            }
                            Err(e) => {
                                if let Some(pool) = http_pool
                                    && cfg.is_http()
                                {
                                    pool.remove(&name, &cfg).await;
                                }
                                // If a reused pooled HTTP client went stale (e.g. server restarted
                                // and invalidated the session ID), reconnect once cleanly.
                                if used_pooled {
                                    used_pooled = false;
                                    connect_res = match McpTransportClient::connect(
                                        &name,
                                        &cfg,
                                        cwd,
                                        Arc::clone(&extra_stripped_env),
                                    )
                                    .await
                                    {
                                        Ok(c) => {
                                            let arc = Arc::new(c);
                                            if let Some(pool) = http_pool
                                                && cfg.is_http()
                                            {
                                                pool.insert(&name, &cfg, Arc::clone(&arc)).await;
                                            }
                                            Ok(arc)
                                        }
                                        Err(conn_err) => Err(conn_err),
                                    };
                                    continue;
                                }
                                let status = McpServerStatus {
                                    name: name.clone(),
                                    command: target,
                                    connected: false,
                                    tools: Vec::new(),
                                    resources: 0,
                                    prompts: 0,
                                    protocol: cfg.protocol.clone(),
                                    error: Some(format!("{e:#}")),
                                };
                                break (
                                    name,
                                    remote_url,
                                    None,
                                    Vec::new(),
                                    Vec::new(),
                                    Vec::new(),
                                    status,
                                );
                            }
                        }
                    }
                    Err(e) => {
                        let status = McpServerStatus {
                            name: name.clone(),
                            command: target,
                            connected: false,
                            tools: Vec::new(),
                            resources: 0,
                            prompts: 0,
                            protocol: cfg.protocol.clone(),
                            error: Some(format!("{e:#}")),
                        };
                        break (
                            name,
                            remote_url,
                            None,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            status,
                        );
                    }
                }
            }
            }
        });

        let results = join_all(futs).await;
        let mut clients = HashMap::new();
        let mut tools = Vec::new();
        let mut resources = Vec::new();
        let mut prompts = Vec::new();
        let mut statuses = Vec::with_capacity(results.len());
        let mut cache_dirty = false;

        let disabled_tools: HashMap<String, HashSet<String>> = server_configs
            .iter()
            .filter(|(_, cfg)| !cfg.disabled_tools.is_empty())
            .map(|(name, cfg)| {
                (
                    name.clone(),
                    cfg.disabled_tools.iter().cloned().collect::<HashSet<String>>(),
                )
            })
            .collect();

        let mut used_tool_names: HashSet<String> = HashSet::new();
        for (name, remote_url, client_opt, mut server_tools, server_resources, server_prompts, mut status) in
            results
        {
            if let Some(client) = client_opt {
                if let Some(url) = remote_url.as_deref() {
                    tool_cache.put_tools(&name, url, &server_tools);
                    cache_dirty = true;
                }
                clients.insert(name, client);
            } else if status.error.as_deref() != Some("disabled")
                && let Some(url) = remote_url.as_deref()
                && let Some(cached) = tool_cache.get_tools(&name, url)
            {
                let count = cached.len();
                server_tools = cached;
                let base_err = status.error.take().unwrap_or_else(|| "offline".into());
                status.error = Some(format!(
                    "{base_err} (using {count} cached tool{}; will reconnect on call)",
                    if count == 1 { "" } else { "s" }
                ));
            }
            for tool in &mut server_tools {
                if !used_tool_names.insert(tool.qualified_name.clone()) {
                    let base = tool.qualified_name.clone();
                    let mut suffix = 2usize;
                    while !used_tool_names.insert(format!("{base}_{suffix}")) {
                        suffix += 1;
                    }
                    tool.qualified_name = format!("{base}_{suffix}");
                }
            }
            status.tools = server_tools
                .iter()
                .filter(|t| !Self::is_tool_disabled_in(&disabled_tools, t))
                .map(|t| t.qualified_name.clone())
                .collect();
            tools.extend(server_tools);
            resources.extend(server_resources);
            prompts.extend(server_prompts);
            statuses.push(status);
        }

        if cache_dirty
            && let Some(path) = cache_path.map(Path::to_path_buf)
        {
            let _ = tokio::task::spawn_blocking(move || tool_cache.save(&path)).await;
        }

        Self {
            clients: RwLock::new(clients),
            connect_locks: Mutex::new(HashMap::new()),
            http_pool: http_pool.cloned(),
            server_configs,
            cwd: cwd.to_path_buf(),
            extra_stripped_env,
            cache_path: cache_path.map(Path::to_path_buf),
            tools,
            recovered_servers: std::sync::RwLock::new(HashMap::new()),
            disabled_tools: std::sync::RwLock::new(disabled_tools),
            last_http_retry: std::sync::Mutex::new(None),
            resources,
            prompts,
            statuses,
        }
    }

    /// Returns a connected client for `server_name`, lazily connecting once if the server was
    /// offline during startup (e.g. using cached remote HTTP tools) and is now reachable.
    async fn ensure_client(&self, server_name: &str) -> anyhow::Result<Arc<McpTransportClient>> {
        if let Some(client) = self.clients.read().await.get(server_name).cloned() {
            return Ok(client);
        }
        let cfg = self
            .server_configs
            .get(server_name)
            .with_context(|| format!("MCP server `{server_name}` is not connected"))?;
        let lock = {
            let mut locks = self.connect_locks.lock().await;
            locks
                .entry(server_name.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _connect_guard = lock.lock().await;
        if let Some(client) = self.clients.read().await.get(server_name).cloned() {
            return Ok(client);
        }
        let connected = if cfg.is_http()
            && let Some(pool) = self.http_pool.as_ref()
            && let Some(pooled) = pool.get(server_name, cfg).await
        {
            pooled
        } else {
            let fresh = Arc::new(
                McpTransportClient::connect(
                    server_name,
                    cfg,
                    &self.cwd,
                    Arc::clone(&self.extra_stripped_env),
                )
                .await?,
            );
            if cfg.is_http()
                && let Some(pool) = self.http_pool.as_ref()
            {
                pool.insert(server_name, cfg, Arc::clone(&fresh)).await;
            }
            fresh
        };
        let mut guard = self.clients.write().await;
        let entry = guard
            .entry(server_name.to_string())
            .or_insert_with(|| Arc::clone(&connected));
        Ok(Arc::clone(entry))
    }

    fn trusts_readonly_hint(&self, server: &str) -> bool {
        self.server_configs
            .get(server)
            .is_some_and(|cfg| cfg.trust_readonly_hints)
    }

    fn is_trusted_readonly_tool(&self, info: &McpToolInfo) -> bool {
        self.trusts_readonly_hint(&info.server)
            && info.read_only_hint == Some(true)
            && info.destructive_hint != Some(true)
    }

    pub fn statuses(&self) -> &[McpServerStatus] {
        &self.statuses
    }

    fn is_tool_disabled_in(
        disabled: &HashMap<String, HashSet<String>>,
        info: &McpToolInfo,
    ) -> bool {
        disabled.get(&info.server).is_some_and(|set| {
            set.contains(&info.remote_name) || set.contains(&info.qualified_name)
        })
    }

    /// Returns `true` when `info` is not disabled by per-server `disabled_tools`.
    pub fn is_tool_enabled(&self, info: &McpToolInfo) -> bool {
        let disabled = self
            .disabled_tools
            .read()
            .unwrap_or_else(|e| e.into_inner());
        !Self::is_tool_disabled_in(&disabled, info)
    }

    /// Updates the live per-server disabled tool sets immediately without reconnecting servers.
    pub fn set_disabled_tools(&self, next: HashMap<String, HashSet<String>>) {
        let mut guard = self
            .disabled_tools
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = next;
    }

    /// Constructs an offline [`McpManager`] populated with a static catalog snapshot (for tests).
    #[doc(hidden)]
    pub fn from_static_catalog(
        server_configs: HashMap<String, McpServerConfig>,
        tools: Vec<McpToolInfo>,
        resources: Vec<McpResourceInfo>,
        prompts: Vec<McpPromptInfo>,
        statuses: Vec<McpServerStatus>,
    ) -> Self {
        let disabled_tools: HashMap<String, HashSet<String>> = server_configs
            .iter()
            .filter(|(_, cfg)| !cfg.disabled_tools.is_empty())
            .map(|(name, cfg)| {
                (
                    name.clone(),
                    cfg.disabled_tools.iter().cloned().collect::<HashSet<String>>(),
                )
            })
            .collect();
        Self {
            clients: RwLock::new(HashMap::new()),
            connect_locks: Mutex::new(HashMap::new()),
            http_pool: None,
            server_configs,
            cwd: PathBuf::from("."),
            extra_stripped_env: Arc::from(Vec::<String>::new()),
            cache_path: None,
            tools,
            recovered_servers: std::sync::RwLock::new(HashMap::new()),
            disabled_tools: std::sync::RwLock::new(disabled_tools),
            last_http_retry: std::sync::Mutex::new(None),
            resources,
            prompts,
            statuses,
        }
    }

    /// Returns server statuses updated with any remote HTTP MCP servers that recovered via
    /// mid-session retries (`retry_failed_http_servers`), reflecting currently enabled tool lists.
    pub fn live_statuses(&self) -> Vec<McpServerStatus> {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let disabled = self
            .disabled_tools
            .read()
            .unwrap_or_else(|e| e.into_inner());
        self.statuses
            .iter()
            .map(|status| {
                let mut updated = status.clone();
                if let Some(rec) = recovered.get(&status.name) {
                    updated.connected = true;
                    updated.error = None;
                    updated.tools = rec
                        .tools
                        .iter()
                        .filter(|t| !Self::is_tool_disabled_in(&disabled, t))
                        .map(|t| t.qualified_name.clone())
                        .collect();
                    updated.resources = rec.resources.len();
                    updated.prompts = rec.prompts.len();
                } else if self.tools.iter().any(|t| t.server == status.name) {
                    updated.tools = self
                        .tools
                        .iter()
                        .filter(|t| {
                            t.server == status.name && !Self::is_tool_disabled_in(&disabled, t)
                        })
                        .map(|t| t.qualified_name.clone())
                        .collect();
                }
                updated
            })
            .collect()
    }

    pub fn tools(&self) -> &[McpToolInfo] {
        &self.tools
    }

    /// Returns ALL discovered tools across connected and recovered servers, including tools
    /// currently disabled via `disabled_tools` (used by the `/mcp` management overlay).
    pub fn all_live_tools(&self) -> Vec<McpToolInfo> {
        self.merged_all_tools()
    }

    /// Returns the live **enabled** tool catalog including any HTTP servers that recovered mid-session.
    pub fn live_tools(&self) -> Vec<McpToolInfo> {
        self.merged_tools()
    }

    /// Returns all discovered tools (enabled and disabled) across startup and recovered servers.
    fn merged_all_tools(&self) -> Vec<McpToolInfo> {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() {
            return self.tools.clone();
        }
        let mut out: Vec<McpToolInfo> = self
            .tools
            .iter()
            .filter(|t| !recovered.contains_key(&t.server))
            .cloned()
            .collect();
        for status in &self.statuses {
            if let Some(rec) = recovered.get(&status.name) {
                out.extend(rec.tools.iter().cloned());
            }
        }
        out
    }

    /// Returns the merged live **enabled** tool catalog: startup tools for non-recovered servers
    /// plus fresh recovered tools for any HTTP server that reconnected after startup, excluding
    /// any tools disabled via `disabled_tools`.
    fn merged_tools(&self) -> Vec<McpToolInfo> {
        let all = self.merged_all_tools();
        let disabled = self
            .disabled_tools
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if disabled.is_empty() {
            return all;
        }
        all.into_iter()
            .filter(|t| !Self::is_tool_disabled_in(&disabled, t))
            .collect()
    }

    pub fn tool_count(&self) -> usize {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let disabled = self
            .disabled_tools
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() && disabled.is_empty() {
            return self.tools.len();
        }
        let base_count = self
            .tools
            .iter()
            .filter(|t| {
                !recovered.contains_key(&t.server) && !Self::is_tool_disabled_in(&disabled, t)
            })
            .count();
        let rec_count: usize = recovered
            .values()
            .map(|r| {
                r.tools
                    .iter()
                    .filter(|t| !Self::is_tool_disabled_in(&disabled, t))
                    .count()
            })
            .sum();
        base_count + rec_count
    }

    pub fn resources(&self) -> &[McpResourceInfo] {
        &self.resources
    }

    /// Returns the live resource catalog including any HTTP servers that recovered mid-session.
    pub fn live_resources(&self) -> Vec<McpResourceInfo> {
        self.merged_resources()
    }

    fn merged_resources(&self) -> Vec<McpResourceInfo> {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() {
            return self.resources.clone();
        }
        let mut out: Vec<McpResourceInfo> = self
            .resources
            .iter()
            .filter(|r| !recovered.contains_key(&r.server))
            .cloned()
            .collect();
        for status in &self.statuses {
            if let Some(rec) = recovered.get(&status.name) {
                out.extend(rec.resources.iter().cloned());
            }
        }
        out
    }

    pub fn resource_count(&self) -> usize {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() {
            return self.resources.len();
        }
        let base = self
            .resources
            .iter()
            .filter(|r| !recovered.contains_key(&r.server))
            .count();
        let rec: usize = recovered.values().map(|r| r.resources.len()).sum();
        base + rec
    }

    pub fn prompts(&self) -> &[McpPromptInfo] {
        &self.prompts
    }

    /// Returns the live prompt catalog including any HTTP servers that recovered mid-session.
    pub fn live_prompts(&self) -> Vec<McpPromptInfo> {
        self.merged_prompts()
    }

    fn merged_prompts(&self) -> Vec<McpPromptInfo> {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() {
            return self.prompts.clone();
        }
        let mut out: Vec<McpPromptInfo> = self
            .prompts
            .iter()
            .filter(|p| !recovered.contains_key(&p.server))
            .cloned()
            .collect();
        for status in &self.statuses {
            if let Some(rec) = recovered.get(&status.name) {
                out.extend(rec.prompts.iter().cloned());
            }
        }
        out
    }

    pub fn prompt_count(&self) -> usize {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if recovered.is_empty() {
            return self.prompts.len();
        }
        let base = self
            .prompts
            .iter()
            .filter(|p| !recovered.contains_key(&p.server))
            .count();
        let rec: usize = recovered.values().map(|r| r.prompts.len()).sum();
        base + rec
    }

    /// Reads an MCP resource (`resources/read`) from `server` (or infers the server if `uri` is unique).
    pub async fn read_resource(&self, server: Option<&str>, uri: &str) -> anyhow::Result<String> {
        let server_name = match self.resolve_resource_server(server, uri) {
            Ok(name) => name,
            Err(_) if server.is_none_or(|s| s.trim().is_empty()) => {
                self.retry_failed_http_servers().await;
                self.resolve_resource_server(server, uri)?
            }
            Err(e) => return Err(e),
        };
        let client = self.ensure_client(&server_name).await?;
        client.read_resource(uri).await
    }

    /// Fetches a rendered MCP prompt (`prompts/get`) from `server` (or infers the server if `name` is unique).
    pub async fn get_prompt(
        &self,
        server: Option<&str>,
        name: &str,
        arguments: Value,
    ) -> anyhow::Result<Vec<McpPromptMessage>> {
        let server_name = match self.resolve_prompt_server(server, name) {
            Ok(name) => name,
            Err(_) if server.is_none_or(|s| s.trim().is_empty()) => {
                self.retry_failed_http_servers().await;
                self.resolve_prompt_server(server, name)?
            }
            Err(e) => return Err(e),
        };
        let client = self.ensure_client(&server_name).await?;
        client.get_prompt(name, arguments).await
    }

    fn resolve_resource_server(&self, server: Option<&str>, uri: &str) -> anyhow::Result<String> {
        if let Some(s) = server.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(s.to_string());
        }
        let all = self.merged_resources();
        let mut matches: Vec<&str> = all
            .iter()
            .filter(|r| r.uri == uri)
            .map(|r| r.server.as_str())
            .collect();
        matches.sort_unstable();
        matches.dedup();
        match matches.as_slice() {
            [only] => Ok((*only).to_string()),
            [] if self.server_configs.len() == 1 => {
                Ok(self.server_configs.keys().next().unwrap().clone())
            }
            [] => bail!("unknown MCP resource URI `{uri}`; pass `server` explicitly"),
            _ => bail!("ambiguous MCP resource URI `{uri}` across multiple servers; pass `server`"),
        }
    }

    fn resolve_prompt_server(&self, server: Option<&str>, name: &str) -> anyhow::Result<String> {
        if let Some(s) = server.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(s.to_string());
        }
        let all = self.merged_prompts();
        let mut matches: Vec<&str> = all
            .iter()
            .filter(|p| p.name == name)
            .map(|p| p.server.as_str())
            .collect();
        matches.sort_unstable();
        matches.dedup();
        match matches.as_slice() {
            [only] => Ok((*only).to_string()),
            [] if self.server_configs.len() == 1 => {
                Ok(self.server_configs.keys().next().unwrap().clone())
            }
            [] => bail!("unknown MCP prompt `{name}`; pass `server` explicitly"),
            _ => bail!("ambiguous MCP prompt `{name}` across multiple servers; pass `server`"),
        }
    }

    fn list_resources_text(&self, args: &Value) -> String {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let server_filter = args
            .get("server")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let all_resources = self.merged_resources();
        let matched: Vec<&McpResourceInfo> = all_resources
            .iter()
            .filter(|r| {
                if let Some(sf) = &server_filter
                    && !r.server.to_ascii_lowercase().contains(sf)
                {
                    return false;
                }
                if let Some(q) = &query {
                    let hay = format!("{} {} {} {}", r.server, r.uri, r.name, r.description)
                        .to_ascii_lowercase();
                    return hay.contains(q);
                }
                true
            })
            .collect();
        if matched.is_empty() {
            return format!("No MCP resources matched (total: {}).", all_resources.len());
        }
        let mut out = format!("MCP resources ({}/{}):\n", matched.len(), all_resources.len());
        for r in matched.iter().take(40) {
            let mime = r
                .mime_type
                .as_deref()
                .map(|m| format!(" ({m})"))
                .unwrap_or_default();
            let desc = if r.description.is_empty() {
                String::new()
            } else {
                format!(" — {}", r.description.lines().next().unwrap_or(""))
            };
            out.push_str(&format!("- [{}] `{}`{mime}{desc}\n", r.server, r.uri));
        }
        clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
    }

    fn list_prompts_text(&self, args: &Value) -> String {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let server_filter = args
            .get("server")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let all_prompts = self.merged_prompts();
        let matched: Vec<&McpPromptInfo> = all_prompts
            .iter()
            .filter(|p| {
                if let Some(sf) = &server_filter
                    && !p.server.to_ascii_lowercase().contains(sf)
                {
                    return false;
                }
                if let Some(q) = &query {
                    let hay = format!("{} {} {}", p.server, p.name, p.description).to_ascii_lowercase();
                    return hay.contains(q);
                }
                true
            })
            .collect();
        if matched.is_empty() {
            return format!("No MCP prompts matched (total: {}).", all_prompts.len());
        }
        let mut out = format!("MCP prompts ({}/{}):\n", matched.len(), all_prompts.len());
        for p in matched.iter().take(40) {
            let arg_list = if p.arguments.is_empty() {
                String::new()
            } else {
                let names: Vec<String> = p
                    .arguments
                    .iter()
                    .map(|a| if a.required { format!("{}*", a.name) } else { a.name.clone() })
                    .collect();
                format!(" args=[{}]", names.join(", "))
            };
            let desc = if p.description.is_empty() {
                String::new()
            } else {
                format!(" — {}", p.description.lines().next().unwrap_or(""))
            };
            out.push_str(&format!("- [{}] `{}`{arg_list}{desc}\n", p.server, p.name));
        }
        clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
    }

    /// Returns true when at least one configured remote HTTP server failed to connect at startup
    /// so `mcp_discover` / `mcp_call` can lazily retry and recover its tools mid-session.
    fn has_failed_http_servers(&self) -> bool {
        self.statuses.iter().any(|s| {
            !s.connected
                && self
                    .server_configs
                    .get(&s.name)
                    .is_some_and(McpServerConfig::is_http)
        })
    }

    /// Returns true when MCP tools are exposed lazily via `mcp_discover` + `mcp_call`.
    pub fn is_lazy(&self) -> bool {
        self.tool_count() > LAZY_MCP_THRESHOLD || self.has_failed_http_servers()
    }

    #[cfg(test)]
    fn discover_tools(&self, args: &Value) -> String {
        let all = self.merged_tools();
        self.discover_tools_in_slice(args, &all)
    }

    /// Retries any remote HTTP MCP servers that failed transiently during initial startup,
    /// subject to a short cooldown so multi-turn sessions recover automatically without stalling
    /// repeated turns while a server remains down.
    pub async fn retry_failed_http_servers_if_due(&self) {
        if !self.has_failed_http_servers() {
            return;
        }
        let now = Instant::now();
        {
            let mut last = self
                .last_http_retry
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = *last
                && now.saturating_duration_since(prev) < HTTP_TURN_RETRY_COOLDOWN
            {
                return;
            }
            *last = Some(now);
        }
        self.retry_failed_http_servers().await;
    }

    /// Retries any remote HTTP MCP servers that failed transiently during initial startup,
    /// replacing any stale startup-cached tools for recovered servers, disambiguating colliding
    /// `qualified_name`s, and refreshing the on-disk `McpToolCache`.
    pub async fn retry_failed_http_servers(&self) {
        // Select any HTTP server that failed at startup and has not yet completed recovery — even
        // if a cached-tool invocation lazily connected its transport client in `self.clients` —
        // so status transitions to `connected: true` and newly added server tools are discovered.
        let missing_http: Vec<(String, McpServerConfig)> = {
            let recovered = self
                .recovered_servers
                .read()
                .unwrap_or_else(|e| e.into_inner());
            self.statuses
                .iter()
                .filter(|s| !s.connected && !recovered.contains_key(&s.name))
                .filter_map(|s| {
                    let cfg = self.server_configs.get(&s.name)?;
                    cfg.is_http().then(|| (s.name.clone(), cfg.clone()))
                })
                .collect()
        };
        if missing_http.is_empty() {
            return;
        }
        let futs = missing_http.into_iter().map(|(name, cfg)| async move {
            let remote_url = cfg
                .url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let tried_client: Arc<std::sync::Mutex<Option<Arc<McpTransportClient>>>> =
                Arc::new(std::sync::Mutex::new(None));
            let tried_client_ref = Arc::clone(&tried_client);
            let fut = async {
                let client = self.ensure_client(&name).await.ok()?;
                *tried_client_ref.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Arc::clone(&client));
                let caps = client.capabilities().await;
                let tools_fut = async {
                    if caps.tools {
                        client.list_tools(&name).await
                    } else {
                        Ok(Vec::new())
                    }
                };
                let resources_fut = async {
                    if caps.resources {
                        client.list_resources(&name).await.unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                };
                let prompts_fut = async {
                    if caps.prompts {
                        client.list_prompts(&name).await.unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                };
                let (tools_res, server_resources, server_prompts) =
                    tokio::join!(tools_fut, resources_fut, prompts_fut);
                match tools_res {
                    Ok(tools) => Some(RecoveredServerData {
                        tools,
                        resources: server_resources,
                        prompts: server_prompts,
                    }),
                    Err(_) => {
                        // Evict only the specific unhealthy client instance so a concurrent retry
                        // that succeeded and installed a healthy client is never evicted.
                        let mut guard = self.clients.write().await;
                        if guard
                            .get(&name)
                            .is_some_and(|cur| Arc::ptr_eq(cur, &client))
                        {
                            guard.remove(&name);
                            drop(guard);
                            if let Some(pool) = self.http_pool.as_ref() {
                                pool.remove(&name, &cfg).await;
                            }
                        }
                        None
                    }
                }
            };
            match tokio::time::timeout(Duration::from_secs(5), fut).await {
                Ok(Some(rec)) => Some((name, remote_url, rec)),
                Ok(None) => None,
                Err(_) => {
                    // Timeout after `ensure_client` inserted a client would otherwise lock out
                    // subsequent recovery attempts; evict only if the exact same client is still
                    // registered.
                    let timed_out = tried_client
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    if let Some(client) = timed_out {
                        let mut guard = self.clients.write().await;
                        if guard
                            .get(&name)
                            .is_some_and(|cur| Arc::ptr_eq(cur, &client))
                        {
                            guard.remove(&name);
                            drop(guard);
                            if let Some(pool) = self.http_pool.as_ref() {
                                pool.remove(&name, &cfg).await;
                            }
                        }
                    }
                    None
                }
            }
        });
        let mut recovered_batch: Vec<(String, Option<String>, RecoveredServerData)> =
            futures_util::future::join_all(futs)
                .await
                .into_iter()
                .flatten()
                .collect();
        if recovered_batch.is_empty() {
            return;
        }
        recovered_batch.sort_by(|a, b| a.0.cmp(&b.0));

        let mut cache_updates: Vec<(String, String, Vec<McpToolInfo>)> = Vec::new();
        {
            let mut guard = self
                .recovered_servers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let batch_servers: std::collections::HashSet<&str> = recovered_batch
                .iter()
                .map(|(name, _, _)| name.as_str())
                .collect();
            let mut used_tool_names: std::collections::HashSet<String> = self
                .tools
                .iter()
                .filter(|t| {
                    !guard.contains_key(&t.server) && !batch_servers.contains(t.server.as_str())
                })
                .map(|t| t.qualified_name.clone())
                .collect();
            for (srv, existing) in guard.iter() {
                if !batch_servers.contains(srv.as_str()) {
                    for t in &existing.tools {
                        used_tool_names.insert(t.qualified_name.clone());
                    }
                }
            }
            for (name, remote_url, mut rec) in recovered_batch {
                if let Some(url) = remote_url {
                    cache_updates.push((name.clone(), url, rec.tools.clone()));
                }
                for tool in &mut rec.tools {
                    if !used_tool_names.insert(tool.qualified_name.clone()) {
                        let base = tool.qualified_name.clone();
                        let mut suffix = 2usize;
                        while !used_tool_names.insert(format!("{base}_{suffix}")) {
                            suffix += 1;
                        }
                        tool.qualified_name = format!("{base}_{suffix}");
                    }
                }
                guard.insert(name, rec);
            }
        }

        if !cache_updates.is_empty()
            && let Some(path) = self.cache_path.clone()
        {
            let _ = tokio::task::spawn_blocking(move || {
                let mut cache = McpToolCache::load(&path);
                for (name, url, tools) in cache_updates {
                    cache.put_tools(&name, &url, &tools);
                }
                cache.save(&path);
            })
            .await;
        }
    }

    fn discover_tools_in_slice(&self, args: &Value, all_tools: &[McpToolInfo]) -> String {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let server_filter = args
            .get("server")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());

        let total_configured = all_tools.len();

        let mut scored: Vec<(u8, &McpToolInfo)> = all_tools
            .iter()
            .filter_map(|t| {
                if let Some(sf) = &server_filter
                    && !t.server.to_ascii_lowercase().contains(sf)
                {
                    return None;
                }
                let Some(q) = &query else {
                    return Some((0u8, t));
                };
                let name_l = t.remote_name.to_ascii_lowercase();
                let qual_l = t.qualified_name.to_ascii_lowercase();
                let hay = format!(
                    "{} {} {} {}",
                    qual_l,
                    t.server.to_ascii_lowercase(),
                    name_l,
                    t.description.to_ascii_lowercase()
                );
                if name_l == *q || qual_l == *q {
                    Some((0, t))
                } else if name_l.starts_with(q) || qual_l.contains(q) {
                    Some((1, t))
                } else if hay.contains(q) {
                    Some((2, t))
                } else {
                    // Multi-token + fuzzy subsequence fallback for smaller local models.
                    let tokens: Vec<&str> = q
                        .split(|c: char| c.is_whitespace() || matches!(c, '_' | '-' | ':' | '/'))
                        .filter(|tok| !tok.is_empty())
                        .collect();
                    if !tokens.is_empty() && tokens.iter().all(|tok| hay.contains(tok)) {
                        Some((3, t))
                    } else if mcp_fuzzy_subsequence(q, &name_l)
                        || mcp_fuzzy_subsequence(q, &t.server.to_ascii_lowercase())
                    {
                        Some((4, t))
                    } else {
                        None
                    }
                }
            })
            .collect();
        scored.sort_by_key(|(rank, _)| *rank);
        let matched: Vec<&McpToolInfo> = scored.into_iter().map(|(_, t)| t).collect();

        if matched.is_empty() {
            return format!(
                "No MCP tools matched (total configured: {total_configured}). Call `mcp_discover` with no query to list all."
            );
        }

        let compact_catalog = query.as_deref().is_none_or(str::is_empty) && matched.len() > 5;
        let mut out = if compact_catalog {
            format!(
                "Found {} of {total_configured} MCP tool(s) (pass `query` to inspect full parameter schemas, then invoke with `mcp_call`):\n",
                matched.len()
            )
        } else {
            format!(
                "Found {} of {total_configured} MCP tool(s) (invoke with `mcp_call`):\n",
                matched.len()
            )
        };
        for t in matched.iter().take(40) {
            let desc = if t.description.is_empty() {
                String::new()
            } else {
                let first = t.description.lines().next().unwrap_or("");
                format!(
                    " — {}",
                    crate::tools::clip_inline(first, MCP_MAX_TOOL_DESC_CHARS)
                )
            };
            if compact_catalog {
                let req_keys: Vec<&str> = t
                    .input_schema
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let req_note = if req_keys.is_empty() {
                    String::new()
                } else {
                    format!(" (req: {})", req_keys.join(", "))
                };
                out.push_str(&format!(
                    "- `{}` [{}]{req_note}{desc}\n",
                    t.qualified_name, t.server
                ));
            } else {
                let schema_str = crate::tools::clip_inline(&t.input_schema.to_string(), 4_096);
                out.push_str(&format!(
                    "- `{}` [server: {}]{desc}\n  params: {schema_str}\n",
                    t.qualified_name, t.server
                ));
            }
        }
        if matched.len() > 40 {
            out.push_str(&format!(
                "({} more tools; pass `query` or `server` to narrow results)\n",
                matched.len() - 40
            ));
        }
        clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
    }

    fn resolve_tool(&self, requested: &str) -> Option<McpToolInfo> {
        let req = requested.trim();
        if req.is_empty() {
            return None;
        }
        let merged = self.merged_tools();
        resolve_tool_in_slice(&merged, req)
    }

    /// Resolves a direct (non-`mcp_call`) tool invocation name safely without colliding with
    /// built-in tools like `read`/`edit`/`bash` (requires `mcp__` prefix or an explicit
    /// `<server>` separator when not an exact registered `qualified_name`).
    fn resolve_direct_tool(&self, name: &str) -> Option<McpToolInfo> {
        let req = name.trim();
        if req.is_empty() {
            return None;
        }
        let merged = self.merged_tools();
        if let Some(t) = merged
            .iter()
            .find(|t| t.qualified_name.eq_ignore_ascii_case(req))
        {
            return Some(t.clone());
        }
        if req.contains("__") || req.contains(':') || req.contains('/') {
            return resolve_tool_in_slice(&merged, req);
        }
        None
    }

    fn is_disabled_tool_name(&self, requested: &str) -> bool {
        let req = requested.trim();
        if req.is_empty() {
            return false;
        }
        let all = self.merged_all_tools();
        if let Some(found) = resolve_tool_in_slice(&all, req) {
            return !self.is_tool_enabled(&found);
        }
        false
    }
}

fn bounded_tool_schema(schema: &Value) -> Value {
    let serialized_len = serde_json::to_string(schema).map_or(usize::MAX, |s| s.len());
    if serialized_len <= MCP_MAX_TOOL_SCHEMA_BYTES {
        schema.clone()
    } else {
        json!({
            "type": "object",
            "additionalProperties": true,
            "description": "Schema omitted (exceeded size limit); pass arguments as a JSON object."
        })
    }
}

impl ToolProvider for McpManager {
    fn definitions(&self) -> Vec<Value> {
        let live_statuses = self.live_statuses();
        let live_tool_count = self.tool_count();
        let mut defs = if self.is_lazy() {
            let connected_names: Vec<&str> = live_statuses
                .iter()
                .filter(|s| s.connected)
                .map(|s| s.name.as_str())
                .take(8)
                .collect();
            let offline_http_names: Vec<&str> = live_statuses
                .iter()
                .filter(|s| {
                    !s.connected
                        && self
                            .server_configs
                            .get(&s.name)
                            .is_some_and(McpServerConfig::is_http)
                })
                .map(|s| s.name.as_str())
                .take(8)
                .collect();
            let servers_label = match (connected_names.is_empty(), offline_http_names.is_empty()) {
                (false, true) => format!("servers: {}", connected_names.join(", ")),
                (false, false) => format!(
                    "servers: {}; offline/retryable: {}",
                    connected_names.join(", "),
                    offline_http_names.join(", ")
                ),
                (true, false) => format!("offline/retryable: {}", offline_http_names.join(", ")),
                (true, true) => format!("{} server(s)", live_statuses.len().max(1)),
            };
            let discover_desc = if live_tool_count == 0 && !offline_http_names.is_empty() {
                format!(
                    "Discover and reconnect MCP tools ({servers_label}) and get their schemas."
                )
            } else {
                format!(
                    "Search {live_tool_count} MCP tools ({servers_label}) and get their schemas."
                )
            };
            vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "mcp_discover",
                        "description": discover_desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": { "type": "string", "description": "Filter by name/description" },
                                "server": { "type": "string", "description": "Filter by server" }
                            }
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "mcp_call",
                        "description": "Invoke an MCP tool discovered via mcp_discover.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Tool name from mcp_discover" },
                                "arguments": { "type": "object" }
                            },
                            "required": ["name"]
                        }
                    }
                }),
            ]
        } else {
            self.merged_tools()
                .iter()
                .map(|t| {
                    let description = crate::tools::clip_inline(
                        &format!("[MCP:{}] {}", t.server, t.description),
                        MCP_MAX_TOOL_DESC_CHARS,
                    );
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.qualified_name,
                            "description": description,
                            "parameters": bounded_tool_schema(&t.input_schema)
                        }
                    })
                })
                .collect()
        };

        // Zero-bloat: only expose `mcp_resource` / `mcp_prompt` when connected servers actually provide them.
        let resource_count = self.resource_count();
        if resource_count > 0 {
            defs.push(json!({
                "type": "function",
                "function": {
                    "name": "mcp_resource",
                    "description": format!("List or read {resource_count} MCP resource(s)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": { "type": "string", "enum": ["list", "read"], "description": "list (default) or read" },
                            "server": { "type": "string", "description": "Optional server name" },
                            "uri": { "type": "string", "description": "Resource URI for action=read" },
                            "query": { "type": "string", "description": "Optional filter for action=list" }
                        }
                    }
                }
            }));
        }
        let prompt_count = self.prompt_count();
        if prompt_count > 0 {
            defs.push(json!({
                "type": "function",
                "function": {
                    "name": "mcp_prompt",
                    "description": format!("List or fetch {prompt_count} MCP prompt template(s)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": { "type": "string", "enum": ["list", "get"], "description": "list (default) or get" },
                            "server": { "type": "string", "description": "Optional server name" },
                            "name": { "type": "string", "description": "Prompt name for action=get" },
                            "arguments": { "type": "object", "description": "Optional prompt arguments for action=get" },
                            "query": { "type": "string", "description": "Optional filter for action=list" }
                        }
                    }
                }
            }));
        }
        defs
    }

    fn handles(&self, name: &str) -> bool {
        (self.is_lazy() && matches!(name, "mcp_discover" | "mcp_call"))
            || (self.resource_count() > 0 && name == "mcp_resource")
            || (self.prompt_count() > 0 && name == "mcp_prompt")
            || self.resolve_direct_tool(name).is_some()
    }

    fn needs_approval(&self, name: &str, policy: ApprovalPolicy) -> bool {
        if name == "mcp_discover" {
            return false;
        }
        if matches!(name, "mcp_resource" | "mcp_prompt") {
            return policy == ApprovalPolicy::Everything;
        }
        if let Some(info) = self.resolve_direct_tool(name)
            && self.is_trusted_readonly_tool(&info)
        {
            return policy == ApprovalPolicy::Everything;
        }
        policy != ApprovalPolicy::Never
    }

    fn needs_approval_for_args(&self, name: &str, arguments: &str, policy: ApprovalPolicy) -> bool {
        if name == "mcp_call"
            && let Some(target) = extract_mcp_call_target_name(arguments)
            && let Some(info) = self.resolve_tool(&target)
            && self.is_trusted_readonly_tool(&info)
        {
            return policy == ApprovalPolicy::Everything;
        }
        self.needs_approval(name, policy)
    }

    fn replay_policy(&self, name: &str) -> crate::tools::ReplayPolicy {
        if matches!(name, "mcp_discover" | "mcp_resource" | "mcp_prompt") {
            return crate::tools::ReplayPolicy::Safe;
        }
        if let Some(info) = self.resolve_direct_tool(name)
            && self.is_trusted_readonly_tool(&info)
        {
            return crate::tools::ReplayPolicy::Safe;
        }
        crate::tools::ReplayPolicy::Unsafe
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> crate::tools::ReplayPolicy {
        if name == "mcp_call"
            && let Some(target) = extract_mcp_call_target_name(arguments)
            && let Some(info) = self.resolve_tool(&target)
            && self.is_trusted_readonly_tool(&info)
        {
            return crate::tools::ReplayPolicy::Safe;
        }
        self.replay_policy(name)
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let name = name.to_string();
        let args_str = arguments.to_string();
        Box::pin(async move {
            let repaired = crate::wire::repair_tool_arguments(if args_str.trim().is_empty() {
                "{}"
            } else {
                &args_str
            });
            let parsed_args: Value = match serde_json::from_str::<Value>(&repaired) {
                Ok(v) if v.is_object() => v,
                _ => {
                    return format!(
                        "Error: MCP tool `{name}` arguments must be a valid JSON object: {}",
                        clip(&args_str, 200)
                    );
                }
            };

            if name == "mcp_discover" {
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                let all = self.merged_tools();
                return self.discover_tools_in_slice(&parsed_args, &all);
            }

            if name == "mcp_resource" {
                let action = parsed_args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                if action.eq_ignore_ascii_case("read") {
                    let Some(uri) = parsed_args
                        .get("uri")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return "Error: `mcp_resource` with `action: \"read\"` requires `uri`.".into();
                    };
                    let server = parsed_args.get("server").and_then(Value::as_str);
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = self.read_resource(server, uri) => match res {
                            Ok(out) => {
                        if crate::attachments::is_encoded_tool_image(&out) {
                            out
                        } else {
                            clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                        }
                    }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                return self.list_resources_text(&parsed_args);
            }

            if name == "mcp_prompt" {
                let action = parsed_args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                if action.eq_ignore_ascii_case("get") {
                    let Some(pname) = parsed_args
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return "Error: `mcp_prompt` with `action: \"get\"` requires `name`.".into();
                    };
                    let server = parsed_args.get("server").and_then(Value::as_str);
                    let prompt_args = parsed_args
                        .get("arguments")
                        .filter(|v| v.is_object())
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = self.get_prompt(server, pname, prompt_args) => match res {
                            Ok(msgs) => {
                                let formatted = msgs
                                    .into_iter()
                                    .map(|m| format!("[{}]\n{}", m.role, m.content))
                                    .collect::<Vec<_>>()
                                    .join("\n\n");
                                clip(&formatted, MCP_MAX_TOOL_OUTPUT_CHARS)
                            }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                return self.list_prompts_text(&parsed_args);
            }

            let (target_name, call_args) = if name == "mcp_call" {
                let Some(tname) = parsed_args
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return "Error: `mcp_call` requires a non-empty `name`.".into();
                };
                let inner_args = match parsed_args.get("arguments") {
                    Some(Value::String(s)) => {
                        let inner_repaired = crate::wire::repair_tool_arguments(if s.trim().is_empty() {
                            "{}"
                        } else {
                            s
                        });
                        match serde_json::from_str::<Value>(&inner_repaired) {
                            Ok(v) if v.is_object() => v,
                            _ => {
                                return format!(
                                    "Error: `mcp_call` `arguments` string must be a valid JSON object: {}",
                                    clip(s, 200)
                                );
                            }
                        }
                    }
                    Some(v) if v.is_object() => v.clone(),
                    Some(Value::Null) | None => json!({}),
                    Some(_) => {
                        return "Error: `mcp_call` `arguments` must be a JSON object.".into();
                    }
                };
                (tname.to_string(), inner_args)
            } else {
                (name.clone(), parsed_args)
            };

            let resolved = self.resolve_tool(&target_name);
            let Some(info) = resolved else {
                if self.is_disabled_tool_name(&target_name) {
                    return format!(
                        "Error: MCP tool `{target_name}` is disabled by configuration."
                    );
                }
                // One-shot retry for transiently offline HTTP MCP servers before failing.
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                if let Some(info) = self.resolve_tool(&target_name) {
                    let mut call_args = call_args;
                    if call_args.is_object() {
                        crate::wire::coerce_value_with_schema(&mut call_args, &info.input_schema);
                    }
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = async {
                            let client = self.ensure_client(&info.server).await?;
                            client
                                .call_tool_with_output(&info.remote_name, call_args, on_output.clone())
                                .await
                        } => match res {
                            Ok(out) => {
                                if crate::attachments::is_encoded_tool_image(&out) {
                                    out
                                } else {
                                    clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                                }
                            }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                if self.is_disabled_tool_name(&target_name) {
                    return format!(
                        "Error: MCP tool `{target_name}` is disabled by configuration."
                    );
                }
                return format!(
                    "Error: unknown MCP tool `{target_name}`. Use `mcp_discover` to inspect available tools."
                );
            };
            // Apply schema-aware argument coercion in place (e.g. `"10"` -> `10`, `"true"` -> `true`)
            // so local models don't hit avoidable MCP JSON-Schema validation errors without a JSON round-trip.
            let mut call_args = call_args;
            if call_args.is_object() {
                crate::wire::coerce_value_with_schema(&mut call_args, &info.input_schema);
            }
            if *cancel.borrow() {
                return "Not run: the user stopped the agent.".into();
            }

            tokio::select! {
                biased;
                _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                res = async {
                    let client = self.ensure_client(&info.server).await?;
                    client
                        .call_tool_with_output(&info.remote_name, call_args, on_output)
                        .await
                } => match res {
                    Ok(out) => {
                        if crate::attachments::is_encoded_tool_image(&out) {
                            out
                        } else {
                            clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                        }
                    }
                    Err(e) => format!("Error: {e:#}"),
                },
            }
        })
    }

    fn prepare_turn(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            self.retry_failed_http_servers_if_due().await;
        })
    }
}

/// Default wait limit when a turn invokes a tool on an MCP namespace that is still connecting.
const PENDING_MCP_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

/// Non-blocking [`ToolProvider`] wrapper for MCP servers still connecting in the background.
///
/// Advertises `mcp_discover` / `mcp_call` immediately (listing connecting server namespaces) so
/// turns never block startup waiting for slow MCP servers; if the model actually invokes an MCP
/// tool before connection completes, the call waits cleanly (bounded by timeout or cancellation)
/// and dispatches as soon as the real [`McpManager`] arrives.
#[derive(Debug, Clone)]
pub struct PendingMcpProvider {
    server_names: Vec<String>,
    all_http: bool,
    rx: watch::Receiver<Option<Arc<McpManager>>>,
}

impl PendingMcpProvider {
    pub fn new(
        server_names: Vec<String>,
        rx: watch::Receiver<Option<Arc<McpManager>>>,
    ) -> Self {
        Self {
            server_names,
            all_http: false,
            rx,
        }
    }

    /// Marks whether every pending server uses HTTP/Streamable HTTP transport (as opposed to
    /// local stdio subprocesses), so hosts enforcing `--no-bash` / `--sandbox workspace-net` /
    /// Plan mode can keep client-supplied HTTP MCP servers active on turn 1 before connection
    /// completes.
    pub fn with_all_http(mut self, all_http: bool) -> Self {
        self.all_http = all_http;
        self
    }

    pub fn all_http(&self) -> bool {
        self.all_http
    }

    pub fn server_names(&self) -> &[String] {
        &self.server_names
    }

    pub fn ready_manager(&self) -> Option<Arc<McpManager>> {
        self.rx.borrow().clone()
    }

    /// Waits until the background MCP connection finishes and yields the ready [`McpManager`]
    /// (or `None` if connection failed/timed out or was cancelled).
    pub async fn wait_ready(&self) -> Option<Arc<McpManager>> {
        let mut rx = self.rx.clone();
        if let Some(mgr) = rx.borrow().clone() {
            return Some(mgr);
        }
        while rx.changed().await.is_ok() {
            if let Some(mgr) = rx.borrow().clone() {
                return Some(mgr);
            }
        }
        rx.borrow().clone()
    }
}

impl ToolProvider for PendingMcpProvider {
    fn definitions(&self) -> Vec<Value> {
        if let Some(mgr) = self.ready_manager() {
            return mgr.definitions();
        }
        if self.server_names.is_empty() {
            return Vec::new();
        }
        let listed: Vec<&str> = self.server_names.iter().map(String::as_str).take(8).collect();
        let servers_label = listed.join(", ");
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "mcp_discover",
                    "description": format!("Search MCP tools (connecting: {servers_label}; waits until ready)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string", "description": "Filter by name/description" },
                            "server": { "type": "string", "description": "Filter by server" }
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "mcp_call",
                    "description": format!("Invoke an MCP tool (connecting: {servers_label}; waits until ready)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string", "description": "Tool name from mcp_discover" },
                            "arguments": { "type": "object" }
                        },
                        "required": ["name"]
                    }
                }
            }),
        ]
    }

    fn handles(&self, name: &str) -> bool {
        if !self.server_names.is_empty() && matches!(name, "mcp_discover" | "mcp_call") {
            return true;
        }
        if let Some(mgr) = self.ready_manager() {
            return mgr.handles(name);
        }
        if self.server_names.is_empty() {
            return false;
        }
        if matches!(name, "mcp_resource" | "mcp_prompt") {
            return true;
        }
        // Also route deferred direct calls (`mcp__<server>__<tool>` or `<server>__<tool>` /
        // `<server>:<tool>`) for any configured connecting server so calls wait cleanly instead
        // of failing as unknown tools during startup.
        let lower = name.trim().to_ascii_lowercase();
        if lower.starts_with("mcp__") {
            return true;
        }
        self.server_names.iter().any(|srv| {
            let srv_clean = srv.to_ascii_lowercase();
            lower
                .strip_prefix(&srv_clean)
                .is_some_and(|rest| rest.starts_with("__") || rest.starts_with(':') || rest.starts_with('/'))
        })
    }

    fn needs_approval(&self, name: &str, policy: ApprovalPolicy) -> bool {
        if let Some(mgr) = self.ready_manager() {
            return mgr.needs_approval(name, policy);
        }
        if name == "mcp_discover" {
            return false;
        }
        policy != ApprovalPolicy::Never
    }

    fn needs_approval_for_args(&self, name: &str, arguments: &str, policy: ApprovalPolicy) -> bool {
        if let Some(mgr) = self.ready_manager() {
            return mgr.needs_approval_for_args(name, arguments, policy);
        }
        self.needs_approval(name, policy)
    }

    fn replay_policy(&self, name: &str) -> crate::tools::ReplayPolicy {
        if let Some(mgr) = self.ready_manager() {
            return mgr.replay_policy(name);
        }
        if name == "mcp_discover" {
            crate::tools::ReplayPolicy::Safe
        } else {
            crate::tools::ReplayPolicy::Unsafe
        }
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> crate::tools::ReplayPolicy {
        if let Some(mgr) = self.ready_manager() {
            return mgr.replay_policy_for_args(name, arguments);
        }
        self.replay_policy(name)
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let name = name.to_string();
        let args = arguments.to_string();
        let mut rx = self.rx.clone();
        let servers_label = self.server_names.join(", ");
        Box::pin(async move {
            let mgr = if let Some(ready) = rx.borrow().clone() {
                ready
            } else {
                let waited = tokio::select! {
                    _ = wait_cancelled(&mut cancel) => {
                        return "Cancelled while waiting for MCP servers to connect.".into();
                    }
                    res = tokio::time::timeout(PENDING_MCP_WAIT_TIMEOUT, rx.wait_for(|v| v.is_some())) => res,
                };
                match waited {
                    Ok(Ok(guard)) => match guard.clone() {
                        Some(m) => m,
                        None => return format!("Error: MCP servers ({servers_label}) did not become ready."),
                    },
                    Ok(Err(_)) => {
                        return format!("Error: MCP connection task ended before servers ({servers_label}) became ready.");
                    }
                    Err(_) => {
                        return format!(
                            "Error: timed out after {}s waiting for MCP servers ({servers_label}) to connect.",
                            PENDING_MCP_WAIT_TIMEOUT.as_secs()
                        );
                    }
                }
            };
            mgr.run(&name, &args, cancel, on_output).await
        })
    }

    fn prepare_turn(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let ready = self.rx.borrow().clone();
        Box::pin(async move {
            if let Some(mgr) = ready {
                mgr.retry_failed_http_servers_if_due().await;
            }
        })
    }
}

use crate::wait_cancelled;

fn mcp_fuzzy_subsequence(needle: &str, haystack: &str) -> bool {
    let char_count = needle.chars().filter(|c| !c.is_whitespace()).count();
    if char_count < 3 {
        return false;
    }
    let mut hay_chars = haystack.chars();
    for nc in needle.chars() {
        if nc.is_whitespace() {
            continue;
        }
        if !hay_chars.any(|hc| hc == nc) {
            return false;
        }
    }
    true
}

fn resolve_tool_in_slice(tools: &[McpToolInfo], requested: &str) -> Option<McpToolInfo> {
    let req = requested.trim();
    if req.is_empty() {
        return None;
    }
    if let Some(t) = tools.iter().find(|t| t.qualified_name == req) {
        return Some(t.clone());
    }
    if let Some(t) = tools
        .iter()
        .find(|t| t.qualified_name.eq_ignore_ascii_case(req))
    {
        return Some(t.clone());
    }
    let split_pair = req
        .strip_prefix("mcp__")
        .or_else(|| req.strip_prefix("MCP__"))
        .and_then(|rest| rest.split_once("__"))
        .or_else(|| req.split_once(':'))
        .or_else(|| req.split_once('/'))
        .or_else(|| req.split_once("__"));
    if let Some((srv, tool)) = split_pair {
        let srv = srv.trim();
        let tool = tool.trim();
        if !srv.is_empty() && !tool.is_empty() {
            // Prefer exact `(server, remote_name)` before falling back to normalized qualified
            // names so punctuation-colliding servers (`a.b` vs `a_b`) or tools (`get.user` vs
            // `get/user`) route to the explicitly requested target.
            if let Some(t) = tools
                .iter()
                .find(|t| t.server.eq_ignore_ascii_case(srv) && t.remote_name.eq_ignore_ascii_case(tool))
            {
                return Some(t.clone());
            }
            let normalized_qual = qualify_tool_name(srv, tool);
            if let Some(t) = tools
                .iter()
                .find(|t| t.qualified_name.eq_ignore_ascii_case(&normalized_qual))
            {
                return Some(t.clone());
            }
        }
    }
    let by_remote_ci: Vec<&McpToolInfo> = tools
        .iter()
        .filter(|t| t.remote_name.eq_ignore_ascii_case(req))
        .collect();
    if by_remote_ci.len() == 1 {
        return Some(by_remote_ci[0].clone());
    }
    None
}

fn qualify_tool_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    };
    format!("mcp__{}__{}", clean(server), clean(tool))
}

fn format_mcp_resource_contents(result: &Value) -> String {
    if let Some(contents) = result["contents"].as_array() {
        let mut parts = Vec::new();
        for item in contents {
            let uri = item["uri"].as_str().unwrap_or("");
            if let Some(text) = item["text"].as_str() {
                if contents.len() > 1 && !uri.is_empty() {
                    parts.push(format!("--- {uri} ---\n{text}"));
                } else {
                    parts.push(text.to_string());
                }
            } else if let Some(blob) = item["blob"].as_str() {
                let mime = item["mimeType"].as_str().unwrap_or("application/octet-stream");
                parts.push(format!(
                    "[binary resource {uri} ({mime}, {} base64 chars)]",
                    blob.len()
                ));
            } else {
                parts.push(item.to_string());
            }
        }
        return parts.join("\n");
    }
    result.to_string()
}

fn extract_mcp_call_target_name(arguments: &str) -> Option<String> {
    let parsed = crate::wire::parse_tool_args_object(arguments)?;
    parsed
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn format_mcp_result(result: &Value) -> String {
    use base64::Engine as _;
    if let Some(content) = result["content"].as_array() {
        let is_error = result["isError"].as_bool().unwrap_or(false);
        let mut text_parts = Vec::new();
        let mut first_image: Option<(String, String, usize)> = None;

        for item in content {
            if let Some(text) = item["text"].as_str() {
                text_parts.push(text.to_string());
            } else if item["type"].as_str() == Some("image")
                && let Some(raw_data) = item["data"].as_str().map(str::trim).filter(|s| !s.is_empty())
            {
                let raw_mime = item["mimeType"]
                    .as_str()
                    .map(str::trim)
                    .unwrap_or("image/png");
                let normalized_mime = raw_mime
                    .split(';')
                    .next()
                    .unwrap_or(raw_mime)
                    .trim()
                    .to_ascii_lowercase();
                let supported_mime = matches!(
                    normalized_mime.as_str(),
                    "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                );
                let clean_b64: std::borrow::Cow<'_, str> =
                    if raw_data.bytes().any(|b| b.is_ascii_whitespace()) {
                        std::borrow::Cow::Owned(
                            raw_data
                                .chars()
                                .filter(|c| !c.is_ascii_whitespace())
                                .collect(),
                        )
                    } else {
                        std::borrow::Cow::Borrowed(raw_data)
                    };
                let approx_bytes = (clean_b64.len() * 3) / 4;
                if !supported_mime {
                    text_parts.push(format!(
                        "[image omitted (unsupported MIME type `{raw_mime}`)]"
                    ));
                } else if approx_bytes > crate::attachments::MAX_IMAGE_BYTES {
                    text_parts.push(format!(
                        "[image omitted ({normalized_mime}, ~{approx_bytes} bytes exceeds {} byte limit)]",
                        crate::attachments::MAX_IMAGE_BYTES
                    ));
                } else if is_error || first_image.is_some() {
                    // Only the first non-error image is attached to the tool result; avoid
                    // base64-decoding multi-MiB subsequent/error images only to discard them.
                    text_parts.push(format!(
                        "[image ({normalized_mime}, ~{approx_bytes} bytes)]"
                    ));
                } else {
                    match base64::engine::general_purpose::STANDARD.decode(clean_b64.as_bytes()) {
                        Err(_) => {
                            text_parts.push(format!(
                                "[image omitted ({normalized_mime}, invalid base64 payload)]"
                            ));
                        }
                        Ok(decoded) => {
                            let Some(detected_mime) = crate::attachments::detect_mime(&decoded) else {
                                text_parts.push(format!(
                                    "[image omitted ({normalized_mime}, unrecognized image bytes)]"
                                ));
                                continue;
                            };
                            let actual_bytes = decoded.len();
                            drop(decoded);
                            if actual_bytes > crate::attachments::MAX_IMAGE_BYTES {
                                text_parts.push(format!(
                                    "[image omitted ({detected_mime}, {actual_bytes} bytes exceeds {} byte limit)]",
                                    crate::attachments::MAX_IMAGE_BYTES
                                ));
                            } else if !is_error && first_image.is_none() {
                                first_image = Some((
                                    detected_mime.to_string(),
                                    clean_b64.into_owned(),
                                    actual_bytes,
                                ));
                            } else {
                                text_parts.push(format!(
                                    "[image ({detected_mime}, ~{actual_bytes} bytes)]"
                                ));
                            }
                        }
                    }
                }
            } else {
                text_parts.push(item.to_string());
            }
        }

        if let Some((mime, data, approx_bytes)) = first_image {
            let mut encoded = crate::attachments::encode_tool_image_result(
                "mcp-image",
                &mime,
                approx_bytes,
                &data,
            );
            if !text_parts.is_empty() {
                let joined_notes = clip(&text_parts.join("\n"), MCP_MAX_TOOL_OUTPUT_CHARS);
                let note = format!("\n{joined_notes}");
                crate::attachments::append_tool_result_note(&mut encoded, &note);
            }
            return encoded;
        }

        let joined = text_parts.join("\n");
        if is_error {
            return format!("Error: {joined}");
        }
        return joined;
    }
    result.to_string()
}

#[cfg(test)]
mod tests;
