use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, bail};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Notify, RwLock, mpsc, oneshot};

use crate::config::McpServerConfig;
use crate::tools::{OutputCallback, clip};

use super::http::{
    extract_jsonrpc_response, format_jsonrpc_error, initialize_params, is_valid_protocol_version,
};
use super::{
    MCP_MAX_RESPONSE_BYTES, MCP_PROTOCOL_VERSION, MCP_REQUEST_TIMEOUT, MCP_TOOL_CALL_TIMEOUT,
    ServerCapabilities,
};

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
                guard.send_cancel_on_drop = false;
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

        let read_timeout = if method == "tools/call" {
            MCP_TOOL_CALL_TIMEOUT
        } else {
            MCP_REQUEST_TIMEOUT
        };

        // Long-running `tools/call` requests honor `MCP_TOOL_CALL_TIMEOUT` (300s) regardless of
        // whether the server emits `notifications/progress`, while still draining progress frames
        // when a progress token is attached.
        if let Some((_, notify)) = progress_notify {
            let hard_deadline = tokio::time::Instant::now() + read_timeout;
            loop {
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
                                read_timeout.as_secs()
                            )));
                        }
                    }
                    _ = tokio::time::sleep_until(hard_deadline) => {
                        return Err(StdioError::Timeout(anyhow::anyhow!(
                            "MCP request `{method}` timed out"
                        )));
                    }
                }
            }
        }

        let read_deadline = tokio::time::Instant::now() + read_timeout;
        match tokio::time::timeout_at(read_deadline, rx).await {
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

pub(super) struct StdioMcpClient {
    name: String,
    cfg: McpServerConfig,
    cwd: PathBuf,
    extra_stripped_env: Arc<[String]>,
    /// Active multiplexed stdio transport session (swapped on respawn without holding a lock across I/O).
    session: RwLock<Option<Arc<StdioProcess>>>,
    /// Serializes spawning/restarting the child process so concurrent callers don't double-spawn.
    spawn_lock: Mutex<()>,
    capabilities: Mutex<ServerCapabilities>,
    /// Protocol version the server answered in its last `initialize` result.
    protocol_version: Mutex<String>,
    next_id: AtomicU64,
}

impl StdioMcpClient {
    pub(super) async fn connect(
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
            protocol_version: Mutex::new(MCP_PROTOCOL_VERSION.to_string()),
            next_id: AtomicU64::new(1),
        };
        client.get_or_spawn_session().await?;
        Ok(client)
    }

    pub(super) async fn capabilities(&self) -> ServerCapabilities {
        *self.capabilities.lock().await
    }

    pub(super) async fn protocol_version(&self) -> String {
        self.protocol_version.lock().await.clone()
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
                        tracing::debug!(
                            server = %writer_shared.server_name,
                            error = %msg,
                            "MCP stdio stdin write failed"
                        );
                        mark_stdio_dead(&writer_shared, StdioDeadReason::WriteIo(msg.clone()));
                        if let Some(ack) = item.ack {
                            let _ = ack.send(Err(StdioWriteAckError::Io(msg)));
                        }
                        break;
                    }
                    Err(_) => {
                        tracing::debug!(
                            server = %writer_shared.server_name,
                            "MCP stdio stdin write timed out"
                        );
                        mark_stdio_dead(&writer_shared, StdioDeadReason::WriteTimeout);
                        if let Some(ack) = item.ack {
                            let _ = ack.send(Err(StdioWriteAckError::Timeout));
                        }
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
        let negotiated = init_res
            .get("protocolVersion")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| is_valid_protocol_version(s))
            .unwrap_or(init_proto);
        *self.protocol_version.lock().await = negotiated.to_string();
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
    pub(super) async fn request_with_restart(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        self.request_with_restart_and_progress(method, params, None, None)
            .await
    }

    pub(super) async fn request_with_restart_and_progress(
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
pub(super) enum StdioReadError {
    Io(std::io::Error),
    FrameTooLarge(String),
}

pub(super) async fn read_bounded_stdio_line<R: tokio::io::AsyncBufRead + Unpin>(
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
