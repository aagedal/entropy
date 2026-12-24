//! ACP v1 agent → client reverse RPC adapters for host-delegated filesystem (`fs/*`)
//! and integrated terminal (`terminal/*`) execution.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use entropy::{CommandOutput, CommandRunner, HostFileSystem, OutputCallback};
use serde_json::{Value, json};
use tokio::sync::{oneshot, watch};

use crate::stdio_writer::AsyncFrameWriter;

use super::{
    CancelledResultHook, JSONRPC_METHOD_NOT_FOUND, PendingClientRequest, PendingClientRequests,
    SharedCancelledResultHook, invoke_cancelled_result_hook, write_json_line,
};

const HOST_RPC_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const CANCELLED_HOOK_TTL: Duration = Duration::from_secs(60);

enum ClientRpcError {
    MethodNotFound,
    Cancelled,
    TimedOut(String),
    Message(String),
}

impl ClientRpcError {
    fn into_message(self) -> String {
        match self {
            Self::MethodNotFound => "client method not found".into(),
            Self::Cancelled => "cancelled".into(),
            Self::TimedOut(m) | Self::Message(m) => m,
        }
    }
}

#[derive(Clone)]
struct AcpClientBridge {
    session_id: String,
    writer: AsyncFrameWriter,
    pending: PendingClientRequests,
    next_req_id: Arc<AtomicU64>,
    transport_closed: watch::Receiver<bool>,
}

impl AcpClientBridge {
    fn is_closed(&self) -> bool {
        *self.transport_closed.borrow()
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<Value, ClientRpcError> {
        self.request_with_cancel_cleanup(method, params, timeout, cancel, None)
            .await
    }

    async fn request_with_cancel_cleanup(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        mut cancel: Option<watch::Receiver<bool>>,
        on_cancelled_result: Option<CancelledResultHook>,
    ) -> Result<Value, ClientRpcError> {
        if self.is_closed() || cancel.as_ref().is_some_and(|c| *c.borrow()) {
            return Err(ClientRpcError::Cancelled);
        }

        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        let shared_cleanup: Option<SharedCancelledResultHook> =
            on_cancelled_result.map(|cb| Arc::new(Mutex::new(Some(cb))));
        {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            guard.retain(|_, req| {
                req.tx.is_some() || now.saturating_duration_since(req.created_at) < CANCELLED_HOOK_TTL
            });
            guard.insert(
                req_id,
                PendingClientRequest {
                    session_id: self.session_id.clone(),
                    tx: Some(tx),
                    on_cancelled_result: shared_cleanup.clone(),
                    created_at: now,
                },
            );
        }

        // Guard against future cancellation/timeout/drop:
        // - If `req_id` is still in `pending`, disarm `tx` so a late host response triggers cleanup.
        // - If the reader loop ALREADY removed `req_id` and delivered `Ok(val)` into `rx` right
        //   as cancel/timeout/drop won `select!`, drain `rx.try_recv()` and invoke the shared
        //   cleanup hook directly so host resources (e.g. `terminal/create`) can never leak.
        struct PendingDropGuard<'a> {
            bridge: &'a AcpClientBridge,
            req_id: u64,
            rx: oneshot::Receiver<Result<Value, Value>>,
            cleanup: Option<SharedCancelledResultHook>,
            armed: bool,
        }
        impl Drop for PendingDropGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let still_pending = {
                    let mut guard = self
                        .bridge
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = guard.get_mut(&self.req_id) {
                        if entry.on_cancelled_result.is_some() && !self.bridge.is_closed() {
                            entry.tx = None;
                        } else {
                            guard.remove(&self.req_id);
                        }
                        true
                    } else {
                        false
                    }
                };
                if !still_pending
                    && !self.bridge.is_closed()
                    && let Ok(Ok(val)) = self.rx.try_recv()
                    && let Some(ref hook) = self.cleanup
                {
                    invoke_cancelled_result_hook(hook, val);
                }
            }
        }
        let mut drop_guard = PendingDropGuard {
            bridge: self,
            req_id,
            rx,
            cleanup: shared_cleanup,
            armed: true,
        };

        let req = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        });
        if !write_json_line(&self.writer, &req).await {
            drop_guard.armed = false;
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&req_id);
            return Err(ClientRpcError::Cancelled);
        }

        let mut closed_rx = self.transport_closed.clone();
        let wait_closed = async move {
            if *closed_rx.borrow() {
                return;
            }
            loop {
                match closed_rx.changed().await {
                    Ok(()) if *closed_rx.borrow() => return,
                    Ok(()) => {}
                    Err(_) => return,
                }
            }
        };

        let wait_cancel = async {
            match cancel.as_mut() {
                Some(c) => {
                    if *c.borrow() {
                        return;
                    }
                    loop {
                        match c.changed().await {
                            Ok(()) if *c.borrow() => return,
                            Ok(()) => {}
                            Err(_) => std::future::pending::<()>().await,
                        }
                    }
                }
                None => std::future::pending::<()>().await,
            }
        };

        let outcome = tokio::select! {
            res = &mut drop_guard.rx => {
                match res {
                    Ok(Ok(val)) => Ok(val),
                    Ok(Err(rpc_err)) => {
                        let code = rpc_err.get("code").and_then(Value::as_i64);
                        if code == Some(JSONRPC_METHOD_NOT_FOUND) {
                            Err(ClientRpcError::MethodNotFound)
                        } else {
                            let msg = rpc_err
                                .get("message")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .unwrap_or_else(|| rpc_err.to_string());
                            Err(ClientRpcError::Message(msg))
                        }
                    }
                    Err(_) => Err(ClientRpcError::Cancelled),
                }
            }
            _ = tokio::time::sleep(timeout) => Err(ClientRpcError::TimedOut(format!(
                "ACP client request `{method}` timed out after {}s",
                timeout.as_secs()
            ))),
            _ = wait_cancel => Err(ClientRpcError::Cancelled),
            _ = wait_closed => Err(ClientRpcError::Cancelled),
        };

        if outcome.is_ok() {
            drop_guard.armed = false;
        }
        // If `outcome.is_err()`, `drop_guard` handles arming `on_cancelled_result` or removal.
        outcome
    }
}

/// [`HostFileSystem`] implementation delegating text file reads/writes to the ACP host editor
/// (`fs/read_text_file` and `fs/write_text_file`) so unsaved dirty buffers and editor undo stacks
/// stay in sync with Entropy's `read`, `edit`, and `write` tools.
pub(super) struct AcpHostFileSystem {
    bridge: AcpClientBridge,
    cwd: PathBuf,
    cancel: watch::Receiver<bool>,
    read_enabled: bool,
    write_enabled: bool,
}

impl AcpHostFileSystem {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        session_id: String,
        cwd: PathBuf,
        writer: AsyncFrameWriter,
        pending: PendingClientRequests,
        next_req_id: Arc<AtomicU64>,
        transport_closed: watch::Receiver<bool>,
        cancel: watch::Receiver<bool>,
        read_enabled: bool,
        write_enabled: bool,
    ) -> Self {
        Self {
            bridge: AcpClientBridge {
                session_id,
                writer,
                pending,
                next_req_id,
                transport_closed,
            },
            cwd,
            cancel,
            read_enabled,
            write_enabled,
        }
    }
}

fn resolve_path_inside_cwd(cwd: &Path, target: &Path) -> Option<PathBuf> {
    let ws_canon = std::fs::canonicalize(cwd).ok()?;
    let candidate = if target.is_absolute() {
        target.to_path_buf()
    } else {
        cwd.join(target)
    };
    let resolved = entropy::resolve_real_path(&candidate)?;
    resolved.starts_with(&ws_canon).then_some(resolved)
}

impl HostFileSystem for AcpHostFileSystem {
    fn read_text_file(
        &self,
        path: &Path,
    ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
        let path_buf = path.to_path_buf();
        Box::pin(async move {
            // Fall back to local disk for allowed files outside the workspace (e.g. global SKILL.md).
            if !self.read_enabled {
                return Ok(None);
            }
            let Some(resolved) = resolve_path_inside_cwd(&self.cwd, &path_buf) else {
                return Ok(None);
            };
            let path_str = resolved.display().to_string();
            let res = self
                .bridge
                .request(
                    "fs/read_text_file",
                    json!({
                        "sessionId": self.bridge.session_id,
                        "path": path_str,
                    }),
                    HOST_RPC_TIMEOUT,
                    Some(self.cancel.clone()),
                )
                .await;
            match res {
                Ok(val) => {
                    let content = val
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "ACP `fs/read_text_file` response missing `content`".to_string())?;
                    Ok(Some(content.to_string()))
                }
                Err(ClientRpcError::MethodNotFound) => Ok(None),
                Err(e) => Err(e.into_message()),
            }
        })
    }

    fn write_text_file(
        &self,
        path: &Path,
        content: &str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        let path_buf = path.to_path_buf();
        let body = content.to_string();
        Box::pin(async move {
            if self.bridge.is_closed() || *self.cancel.borrow() {
                return Err("cancelled".into());
            }
            // Fall back to local disk for allowed paths outside the workspace cwd (matching read_text_file).
            if !self.write_enabled {
                return Ok(false);
            }
            let Some(resolved) = resolve_path_inside_cwd(&self.cwd, &path_buf) else {
                return Ok(false);
            };
            let path_str = resolved.display().to_string();
            let res = self
                .bridge
                .request(
                    "fs/write_text_file",
                    json!({
                        "sessionId": self.bridge.session_id,
                        "path": path_str,
                        "content": body,
                    }),
                    HOST_RPC_TIMEOUT,
                    Some(self.cancel.clone()),
                )
                .await;
            match res {
                Ok(_) => Ok(true),
                Err(ClientRpcError::MethodNotFound) => Ok(false),
                Err(e) => Err(e.into_message()),
            }
        })
    }
}

/// [`CommandRunner`] implementation delegating shell commands to the ACP host's integrated
/// terminal (`terminal/create`, `terminal/wait_for_exit`, `terminal/output`, `terminal/kill`,
/// and `terminal/release`).
pub(super) struct AcpTerminalRunner {
    bridge: AcpClientBridge,
    cwd: PathBuf,
}

impl AcpTerminalRunner {
    pub(super) fn new(
        session_id: String,
        cwd: PathBuf,
        writer: AsyncFrameWriter,
        pending: PendingClientRequests,
        next_req_id: Arc<AtomicU64>,
        transport_closed: watch::Receiver<bool>,
    ) -> Self {
        Self {
            bridge: AcpClientBridge {
                session_id,
                writer,
                pending,
                next_req_id,
                transport_closed,
            },
            cwd,
        }
    }

    async fn fetch_output(
        &self,
        terminal_id: &str,
        cancel: Option<watch::Receiver<bool>>,
    ) -> String {
        match self
            .bridge
            .request(
                "terminal/output",
                json!({
                    "sessionId": self.bridge.session_id,
                    "terminalId": terminal_id,
                }),
                HOST_RPC_TIMEOUT,
                cancel,
            )
            .await
        {
            Ok(val) => val
                .get("output")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            Err(_) => String::new(),
        }
    }

    async fn kill_terminal_with_timeout(&self, terminal_id: &str, timeout: Duration) {
        let _ = self
            .bridge
            .request(
                "terminal/kill",
                json!({
                    "sessionId": self.bridge.session_id,
                    "terminalId": terminal_id,
                }),
                timeout,
                None,
            )
            .await;
    }

    async fn kill_terminal(&self, terminal_id: &str) {
        self.kill_terminal_with_timeout(terminal_id, Duration::from_secs(5))
            .await;
    }

    async fn release_terminal_with_timeout(&self, terminal_id: &str, timeout: Duration) {
        let _ = self
            .bridge
            .request(
                "terminal/release",
                json!({
                    "sessionId": self.bridge.session_id,
                    "terminalId": terminal_id,
                }),
                timeout,
                None,
            )
            .await;
    }

    async fn release_terminal(&self, terminal_id: &str) {
        self.release_terminal_with_timeout(terminal_id, Duration::from_secs(5))
            .await;
    }
}

impl CommandRunner for AcpTerminalRunner {
    fn shell_description(&self) -> &str {
        "host terminal"
    }

    fn is_sandboxed(&self) -> bool {
        false
    }

    fn run(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        self.run_streaming(command, timeout, cancel, None)
    }

    fn run_streaming(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        let cmd = command.to_string();
        Box::pin(async move {
            #[cfg(windows)]
            let (shell, flag) = ("cmd", "/C");
            #[cfg(not(windows))]
            let (shell, flag) = ("sh", "-c");

            // Capture a Weak handle to `pending` so the cleanup hook stored inside `pending`
            // never creates a strong Arc reference cycle.
            let cleanup_session_id = self.bridge.session_id.clone();
            let cleanup_writer = self.bridge.writer.clone();
            let cleanup_pending = Arc::downgrade(&self.bridge.pending);
            let cleanup_next_id = self.bridge.next_req_id.clone();
            let cleanup_closed = self.bridge.transport_closed.clone();
            let on_cancelled_create: CancelledResultHook = Box::new(move |val| {
                if let Some(tid) = val
                    .get("terminalId")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                {
                    let Some(pending) = cleanup_pending.upgrade() else {
                        return;
                    };
                    let cleanup_bridge = AcpClientBridge {
                        session_id: cleanup_session_id,
                        writer: cleanup_writer,
                        pending,
                        next_req_id: cleanup_next_id,
                        transport_closed: cleanup_closed,
                    };
                    if let Ok(handle) = tokio::runtime::Handle::try_current() {
                        handle.spawn(async move {
                            if cleanup_bridge.is_closed() {
                                return;
                            }
                            let _ = cleanup_bridge
                                .request(
                                    "terminal/kill",
                                    json!({
                                        "sessionId": cleanup_bridge.session_id,
                                        "terminalId": tid,
                                    }),
                                    Duration::from_secs(2),
                                    None,
                                )
                                .await;
                            let _ = cleanup_bridge
                                .request(
                                    "terminal/release",
                                    json!({
                                        "sessionId": cleanup_bridge.session_id,
                                        "terminalId": tid,
                                    }),
                                    Duration::from_secs(2),
                                    None,
                                )
                                .await;
                        });
                    }
                }
            });

            let created = self
                .bridge
                .request_with_cancel_cleanup(
                    "terminal/create",
                    json!({
                        "sessionId": self.bridge.session_id,
                        "command": shell,
                        "args": [flag, cmd],
                        "cwd": self.cwd.display().to_string(),
                        "outputByteLimit": 131_072,
                    }),
                    HOST_RPC_TIMEOUT,
                    Some(cancel.clone()),
                    Some(on_cancelled_create),
                )
                .await
                .map_err(ClientRpcError::into_message)?;

            let terminal_id = created
                .get("terminalId")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "ACP `terminal/create` response missing `terminalId`".to_string())?
                .to_string();

            // Guard against external future cancellation (e.g. sub-agent `tokio::select!` deadline):
            // if dropped before explicit release, spawn a best-effort kill + release so the host
            // terminal does not leak.
            struct TerminalDropGuard {
                bridge: AcpClientBridge,
                terminal_id: Option<String>,
            }
            impl Drop for TerminalDropGuard {
                fn drop(&mut self) {
                    if let Some(tid) = self.terminal_id.take()
                        && !self.bridge.is_closed()
                        && let Ok(handle) = tokio::runtime::Handle::try_current()
                    {
                        let bridge = self.bridge.clone();
                        handle.spawn(async move {
                            let _ = bridge
                                .request(
                                    "terminal/kill",
                                    json!({
                                        "sessionId": bridge.session_id,
                                        "terminalId": tid,
                                    }),
                                    Duration::from_secs(2),
                                    None,
                                )
                                .await;
                            let _ = bridge
                                .request(
                                    "terminal/release",
                                    json!({
                                        "sessionId": bridge.session_id,
                                        "terminalId": tid,
                                    }),
                                    Duration::from_secs(2),
                                    None,
                                )
                                .await;
                        });
                    }
                }
            }
            let mut term_guard = TerminalDropGuard {
                bridge: self.bridge.clone(),
                terminal_id: Some(terminal_id.clone()),
            };

            let wait_res = self
                .bridge
                .request(
                    "terminal/wait_for_exit",
                    json!({
                        "sessionId": self.bridge.session_id,
                        "terminalId": terminal_id,
                    }),
                    timeout,
                    Some(cancel.clone()),
                )
                .await;

            let (output, exit_summary) = match wait_res {
                Ok(val) => {
                    if *cancel.borrow() {
                        if !self.bridge.is_closed() {
                            self.release_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                                .await;
                        }
                        term_guard.terminal_id = None;
                        return Ok(CommandOutput {
                            output: String::new(),
                            exit_summary: "cancelled".into(),
                        });
                    }
                    let out = self.fetch_output(&terminal_id, Some(cancel.clone())).await;
                    if *cancel.borrow() {
                        if !self.bridge.is_closed() {
                            self.release_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                                .await;
                        }
                        term_guard.terminal_id = None;
                        return Ok(CommandOutput {
                            output: String::new(),
                            exit_summary: "cancelled".into(),
                        });
                    }
                    let summary = if let Some(code) = val.get("exitCode").and_then(Value::as_i64) {
                        format!("exit code {code}")
                    } else if let Some(sig) = val.get("signal").and_then(Value::as_str) {
                        format!("killed by signal {sig}")
                    } else {
                        "exit code 0".into()
                    };
                    (out, summary)
                }
                Err(ClientRpcError::Cancelled) => {
                    if !self.bridge.is_closed() {
                        // Skip the 30s `terminal/output` fetch on cancellation and bound
                        // kill/release tightly so cancellation returns promptly.
                        self.kill_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                            .await;
                        self.release_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                            .await;
                    }
                    term_guard.terminal_id = None;
                    return Ok(CommandOutput {
                        output: String::new(),
                        exit_summary: "cancelled".into(),
                    });
                }
                Err(ClientRpcError::TimedOut(_)) => {
                    self.kill_terminal(&terminal_id).await;
                    if *cancel.borrow() {
                        if !self.bridge.is_closed() {
                            self.release_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                                .await;
                        }
                        term_guard.terminal_id = None;
                        return Ok(CommandOutput {
                            output: String::new(),
                            exit_summary: "cancelled".into(),
                        });
                    }
                    let out = self.fetch_output(&terminal_id, Some(cancel.clone())).await;
                    if *cancel.borrow() {
                        if !self.bridge.is_closed() {
                            self.release_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                                .await;
                        }
                        term_guard.terminal_id = None;
                        return Ok(CommandOutput {
                            output: String::new(),
                            exit_summary: "cancelled".into(),
                        });
                    }
                    self.release_terminal(&terminal_id).await;
                    term_guard.terminal_id = None;
                    if let Some(cb) = &on_output
                        && !out.is_empty()
                    {
                        cb(&out);
                    }
                    return Ok(CommandOutput {
                        output: out,
                        exit_summary: format!("timed out after {}s", timeout.as_secs()),
                    });
                }
                Err(e) => {
                    if !self.bridge.is_closed() {
                        self.kill_terminal_with_timeout(&terminal_id, Duration::from_secs(2))
                            .await;
                    }
                    self.release_terminal(&terminal_id).await;
                    term_guard.terminal_id = None;
                    return Err(e.into_message());
                }
            };

            self.release_terminal(&terminal_id).await;
            term_guard.terminal_id = None;
            if let Some(cb) = &on_output
                && !output.is_empty()
            {
                cb(&output);
            }
            Ok(CommandOutput {
                output,
                exit_summary,
            })
        })
    }
}
