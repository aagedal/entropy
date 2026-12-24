//! Lightweight persistent stdio LSP client for diagnostics and symbol navigation.
//!
//! Keeps language servers (`rust-analyzer`, `typescript-language-server`, `pyright-langserver`,
//! `gopls`, `clangd`, or custom `[lsp.<name>]` entries in `config.toml`) warm across turns and
//! lazily spawns them only on demand.
//!
//! Adds **zero** extra tool schemas to the prompt—diagnostics are appended cleanly to `edit` /
//! `write` tool results through the existing batched `post_edit_check` pipeline, and symbol
//! outlines power `read(outline: true)` directly.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Notify, mpsc, oneshot, watch};

/// Maximum time to wait for `initialize` handshake from a freshly spawned language server.
const LSP_INIT_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum time allowed to enqueue or flush a single LSP frame to child stdin.
const LSP_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Bounded outgoing frame queue capacity per LSP client.
const LSP_WRITER_QUEUE_CAPACITY: usize = 128;
/// Default wait window for fresh `textDocument/publishDiagnostics` after an edit.
pub const DEFAULT_LSP_DIAGNOSTIC_WAIT: Duration = Duration::from_millis(1_500);
/// Default timeout for interactive LSP symbol/navigation queries (`documentSymbol`, `definition`, `references`).
pub const DEFAULT_LSP_QUERY_TIMEOUT: Duration = Duration::from_secs(3);
/// Default timeout for LSP workspace-wide refactoring queries (`rename`, `codeAction`, `codeAction/resolve`).
pub const DEFAULT_LSP_EDIT_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum number of raw LSP diagnostic objects cached per URI for `textDocument/codeAction`.
const MAX_CACHED_RAW_DIAGNOSTICS: usize = 256;
/// Maximum number of parsed [`LspDiagnostic`] items stored per URI.
const MAX_CACHED_DIAGNOSTIC_ITEMS: usize = MAX_CACHED_RAW_DIAGNOSTICS;
/// Maximum number of distinct URIs tracked in the diagnostic cache per LSP client.
const MAX_TRACKED_DIAGNOSTIC_URIS: usize = 2048;
/// Maximum number of active `$/progress` tokens tracked per LSP client.
const MAX_ACTIVE_PROGRESS_TOKENS: usize = 256;
/// Expiration TTL for `$/progress` tokens that never send `"end"`, preventing leaked tokens from
/// pinning `has_active_progress()` true indefinitely.
const ACTIVE_PROGRESS_TTL: Duration = Duration::from_secs(60);
/// Maximum number of `textDocument/rename` attempts during cold-start indexing retries.
const RENAME_MAX_ATTEMPTS: u32 = 6;
/// Initial exponential backoff delay between `textDocument/rename` cold-start retries.
const RENAME_INITIAL_BACKOFF_MS: u64 = 250;
/// Maximum exponential backoff delay between `textDocument/rename` cold-start retries.
const RENAME_MAX_BACKOFF_MS: u64 = 1_000;
/// Cold-start window after server spawn during which transient `Ok(null)` rename results may retry.
const RENAME_COLD_START_WINDOW: Duration = Duration::from_secs(12);
/// Overall retry budget for transient cold-start `textDocument/rename` retries.
const RENAME_RETRY_DEADLINE: Duration = Duration::from_secs(8);
/// Maximum number of distinct files accepted in a single LSP `WorkspaceEdit`.
const MAX_LSP_WORKSPACE_EDIT_FILES: usize = 200;
/// Maximum total number of `TextEdit` operations accepted in a single LSP `WorkspaceEdit`.
const MAX_LSP_WORKSPACE_TEXT_EDITS: usize = 5_000;
/// Maximum number of diagnostics reported per batch (errors prioritized over warnings).
const MAX_REPORTED_DIAGNOSTICS: usize = 20;
/// Maximum formatted character length appended to an edit tool result.
const MAX_FORMATTED_CHARS: usize = 2_000;
/// Upper bound on an incoming LSP frame's `Content-Length` header (64 MiB).
const MAX_LSP_FRAME_BYTES: usize = 64 * 1024 * 1024;
/// Maximum file size synced to an LSP server via `didOpen` / `didChange` (4 MiB).
const MAX_LSP_SYNC_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum number of `workspace/configuration` items acknowledged in one server request.
const MAX_WORKSPACE_CONFIG_ITEMS: usize = 4096;
/// Maximum cached URI-to-canonical-key entries per LSP client.
const MAX_URI_KEY_CACHE_ENTRIES: usize = 2048;
/// Maximum file size read for 1-line source previews in [`format_lsp_locations`].
const MAX_LOCATION_PREVIEW_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Configuration for one stdio Language Server Protocol server (`[lsp.<name>]` in `config.toml`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspServerConfig {
    /// Executable command for the language server (may be omitted when `disabled = true`
    /// to disable a built-in auto-detected server such as `[lsp.rust]\ndisabled = true`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// File extensions handled by this server without leading dots (e.g. `["rs"]`, `["ts", "tsx"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub disabled: bool,
}

impl std::fmt::Debug for LspServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let env_keys: Vec<&String> = self.env.keys().collect();
        f.debug_struct("LspServerConfig")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("extensions", &self.extensions)
            .field("env_keys", &env_keys)
            .field("disabled", &self.disabled)
            .finish()
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Normalized diagnostic reported by a language server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspDiagnostic {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub col: u32,
    /// LSP severity: 1 = Error, 2 = Warning, 3 = Information, 4 = Hint.
    pub severity: u8,
    pub code: Option<String>,
    pub message: String,
}

impl LspDiagnostic {
    fn severity_label(&self) -> &'static str {
        match self.severity {
            1 => "error",
            2 => "warning",
            3 => "info",
            _ => "hint",
        }
    }
}

/// Normalized symbol returned by `textDocument/documentSymbol` (supports both hierarchical
/// `DocumentSymbol` and flat `SymbolInformation`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspSymbol {
    pub name: String,
    pub kind: String,
    /// 1-based start line.
    pub start_line: u32,
    /// 1-based end line.
    pub end_line: u32,
    pub detail: Option<String>,
    pub children: Vec<LspSymbol>,
}

/// Normalized source location returned by `textDocument/definition` or `textDocument/references`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspLocation {
    /// Workspace-relative (or absolute) path.
    pub path: String,
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number.
    pub col: u32,
}

/// A single LSP `TextEdit` using 0-based UTF-16 `(line, character)` coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspTextEdit {
    pub start_line: u32,
    pub start_char: u32,
    pub end_line: u32,
    pub end_char: u32,
    pub new_text: String,
}

type LspEditBatch = (PathBuf, Vec<LspTextEdit>);

/// Parsed LSP `WorkspaceEdit` containing ordered `(path, simultaneous_edits)` batches.
///
/// For `changes`, each file appears once in deterministic URI order; for `documentChanges`,
/// `TextDocumentEdit` entries preserve server order so consecutive edits to the same file apply
/// sequentially.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LspWorkspaceEdit {
    pub files: Vec<LspEditBatch>,
    /// Preserves the server's original edits and negotiated `positionEncoding` when non-UTF-16 so
    /// workspace consumers apply exact coordinates against secondary folders, >4 MiB files, and
    /// dirty `HostFileSystem` buffers without relying on best-effort disk pre-normalization.
    pub(crate) raw_encoded_files: Option<(PositionEncoding, Vec<LspEditBatch>)>,
}

impl LspWorkspaceEdit {
    /// Creates a UTF-16 [`LspWorkspaceEdit`] from ordered `(path, edits)` batches.
    pub fn new(files: Vec<(PathBuf, Vec<LspTextEdit>)>) -> Self {
        Self {
            files,
            raw_encoded_files: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.files.iter().all(|(_, edits)| edits.is_empty())
    }

    pub(crate) fn batches_for_apply(&self) -> (PositionEncoding, &[(PathBuf, Vec<LspTextEdit>)]) {
        match &self.raw_encoded_files {
            Some((encoding, files)) => (*encoding, files.as_slice()),
            None => (PositionEncoding::Utf16, self.files.as_slice()),
        }
    }
}

/// Normalized LSP `CodeAction` returned by `textDocument/codeAction`.
#[derive(Debug, Clone)]
pub struct LspCodeAction {
    pub title: String,
    pub kind: Option<String>,
    pub is_preferred: bool,
    pub disabled_reason: Option<String>,
    pub edit: Option<LspWorkspaceEdit>,
    pub has_command: bool,
    edit_error: Option<String>,
    raw: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum PositionEncoding {
    #[default]
    Utf16,
    Utf8,
    Utf32,
}

impl PositionEncoding {
    fn from_initialize_result(val: &Value) -> Self {
        match val
            .pointer("/capabilities/positionEncoding")
            .and_then(Value::as_str)
            .map(str::trim)
        {
            Some(s) if s.eq_ignore_ascii_case("utf-8") => Self::Utf8,
            Some(s) if s.eq_ignore_ascii_case("utf-32") => Self::Utf32,
            _ => Self::Utf16,
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            Self::Utf16 => 0,
            Self::Utf8 => 1,
            Self::Utf32 => 2,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Utf8,
            2 => Self::Utf32,
            _ => Self::Utf16,
        }
    }
}

struct DiagnosticEntry {
    revision: u64,
    items: Vec<LspDiagnostic>,
    raw_items: Vec<Value>,
}

struct LspShared {
    pending: std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>,
    diagnostics: std::sync::Mutex<HashMap<String, DiagnosticEntry>>,
    diag_notify: Notify,
    progress_notify: Notify,
    dead_notify: Notify,
    alive: AtomicBool,
    killed: AtomicBool,
    spawned_at: std::time::Instant,
    active_progress: std::sync::Mutex<HashMap<String, std::time::Instant>>,
    position_encoding: AtomicU8,
    child: std::sync::Mutex<Option<Child>>,
    child_pid: Option<u32>,
    canon_workspace_root: PathBuf,
    raw_workspace_root: Option<PathBuf>,
    uri_key_cache: std::sync::Mutex<HashMap<String, String>>,
    stderr_tail: std::sync::Mutex<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStatFingerprint {
    mtime: Option<SystemTime>,
    #[cfg(unix)]
    ctime: (i64, i64),
    #[cfg(unix)]
    dev_ino: (u64, u64),
    #[cfg(not(unix))]
    ctime: Option<SystemTime>,
    len: u64,
}

impl FileStatFingerprint {
    fn in_memory(len: u64) -> Self {
        Self {
            mtime: None,
            #[cfg(unix)]
            ctime: (0, 0),
            #[cfg(unix)]
            dev_ino: (0, 0),
            #[cfg(not(unix))]
            ctime: None,
            len,
        }
    }

    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let (ctime, dev_ino) = {
            use std::os::unix::fs::MetadataExt as _;
            ((meta.ctime(), meta.ctime_nsec()), (meta.dev(), meta.ino()))
        };
        #[cfg(not(unix))]
        let ctime = meta.created().ok();
        Self {
            mtime: meta.modified().ok(),
            ctime,
            #[cfg(unix)]
            dev_ino,
            len: meta.len(),
        }
    }

    /// Returns `true` only when metadata matches `prev` and `mtime` is at least 1 second old
    /// (the racy-git rule), so same-tick same-length writes are always re-read and content-hashed.
    fn can_skip_read(&self, prev: &Self, now: SystemTime) -> bool {
        let (Some(prev_mtime), Some(cur_mtime)) = (prev.mtime, self.mtime) else {
            return false;
        };
        if prev_mtime != cur_mtime || prev.len != self.len {
            return false;
        }
        #[cfg(unix)]
        if prev.ctime != self.ctime || prev.dev_ino != self.dev_ino {
            return false;
        }
        #[cfg(not(unix))]
        if prev.ctime != self.ctime {
            return false;
        }
        now.duration_since(cur_mtime)
            .is_ok_and(|age| age >= Duration::from_secs(1))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SyncedDocState {
    version: i32,
    stat: FileStatFingerprint,
    content_hash: u64,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

type DocLock = Arc<Mutex<Option<SyncedDocState>>>;

struct LspClient {
    writer_tx: mpsc::Sender<Vec<u8>>,
    next_id: AtomicU64,
    shared: Arc<LspShared>,
    doc_access_seq: AtomicU64,
    doc_locks: std::sync::Mutex<HashMap<String, (u64, DocLock)>>,
    reader_task: tokio::task::JoinHandle<()>,
    writer_task: tokio::task::JoinHandle<()>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for LspClient {
    fn drop(&mut self) {
        self.reader_task.abort();
        self.writer_task.abort();
        if let Some(task) = self.stderr_task.take() {
            task.abort();
        }
        mark_client_dead(&self.shared, "LSP client dropped");
    }
}

fn mark_client_dead(shared: &LspShared, reason: &str) {
    let full_reason = {
        let stderr = shared.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        let trimmed = stderr.trim();
        if trimmed.is_empty() {
            reason.to_string()
        } else {
            let tail: String = trimmed.chars().take(600).collect();
            format!("{reason} (stderr: {tail})")
        }
    };
    // Flip `alive` while holding `pending` so `request()` cannot race and insert a pending waiter
    // after `drain()` has already run.
    {
        let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
        shared.alive.store(false, Ordering::Release);
        for (_, tx) in pending.drain() {
            let _ = tx.send(Err(full_reason.clone()));
        }
    }
    // Terminate the child process immediately (at most once, before dropping `Child` so the process
    // group PID cannot be recycled) so hung LSP servers never linger until the next request.
    if !shared.killed.swap(true, Ordering::AcqRel) {
        let mut child_opt = shared.child.lock().unwrap_or_else(|e| e.into_inner()).take();
        #[cfg(unix)]
        {
            crate::tools::kill_process_group(shared.child_pid);
            if let Some(ref mut child) = child_opt {
                let _ = child.start_kill();
            }
            drop(child_opt);
        }
        #[cfg(windows)]
        {
            let pid = shared.child_pid;
            if let Some(ref mut child) = child_opt {
                let _ = child.start_kill();
            }
            if pid.is_some_and(|p| p > 0) {
                // Keep `child_opt` alive until `taskkill /T /F /PID` completes so the PID
                // cannot be recycled while terminating grandchild server processes, without
                // blocking Tokio async workers.
                let _ = std::thread::Builder::new()
                    .name("entropy-lsp-kill".into())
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
    shared.diag_notify.notify_waiters();
    shared.progress_notify.notify_waiters();
}

impl LspClient {
    fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    fn position_encoding(&self) -> PositionEncoding {
        PositionEncoding::from_u8(self.shared.position_encoding.load(Ordering::Acquire))
    }

    async fn spawn(
        cfg: &LspServerConfig,
        workspace_root: &Path,
        raw_workspace_root: Option<&Path>,
        extra_stripped_env: &[String],
    ) -> anyhow::Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .current_dir(workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        // Strip terminal Program Resume Protocol token and provider/configured secret keys before
        // applying explicit user-configured `[lsp.<name>.env]` overrides.
        cmd.env_remove("OSC7577_TOKEN");
        crate::secrets::strip_provider_env(cmd.as_std_mut(), extra_stripped_env);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = crate::tools::spawn_tokio_command(&mut cmd)
            .with_context(|| format!("failed to spawn LSP server `{}`", cfg.command))?;
        let child_pid = child.id();
        let mut stdin = child.stdin.take().context("LSP server missing stdin")?;
        let stdout = child.stdout.take().context("LSP server missing stdout")?;
        let stderr = child.stderr.take();
        let (writer_tx, mut writer_rx) = mpsc::channel::<Vec<u8>>(LSP_WRITER_QUEUE_CAPACITY);
        let shared = Arc::new(LspShared {
            pending: std::sync::Mutex::new(HashMap::new()),
            diagnostics: std::sync::Mutex::new(HashMap::new()),
            diag_notify: Notify::new(),
            progress_notify: Notify::new(),
            dead_notify: Notify::new(),
            alive: AtomicBool::new(true),
            killed: AtomicBool::new(false),
            spawned_at: std::time::Instant::now(),
            active_progress: std::sync::Mutex::new(HashMap::new()),
            position_encoding: AtomicU8::new(PositionEncoding::Utf16.to_u8()),
            child: std::sync::Mutex::new(Some(child)),
            child_pid,
            canon_workspace_root: lexical_normalize_path(workspace_root),
            raw_workspace_root: raw_workspace_root.map(lexical_normalize_path),
            uri_key_cache: std::sync::Mutex::new(HashMap::new()),
            stderr_tail: std::sync::Mutex::new(String::new()),
        });

        let stderr_task = stderr.map(|mut stderr_pipe| {
            let stderr_shared = shared.clone();
            tokio::spawn(async move {
                use tokio::io::AsyncReadExt as _;
                const MAX_LSP_STDERR_BYTES: usize = 4_096;
                let mut buf = [0u8; 1024];
                loop {
                    match stderr_pipe.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let text = String::from_utf8_lossy(&buf[..n]);
                            let mut guard = stderr_shared
                                .stderr_tail
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            guard.push_str(&text);
                            if guard.len() > MAX_LSP_STDERR_BYTES {
                                let mut cut = guard.len() - MAX_LSP_STDERR_BYTES;
                                while cut < guard.len() && !guard.is_char_boundary(cut) {
                                    cut += 1;
                                }
                                guard.drain(..cut);
                            }
                        }
                    }
                }
            })
        });

        let writer_shared = shared.clone();
        let writer_task = tokio::spawn(async move {
            loop {
                let dead = writer_shared.dead_notify.notified();
                tokio::pin!(dead);
                dead.as_mut().enable();
                if !writer_shared.alive.load(Ordering::Acquire) {
                    break;
                }
                let frame = tokio::select! {
                    maybe_frame = writer_rx.recv() => match maybe_frame {
                        Some(frame) => frame,
                        None => break,
                    },
                    _ = &mut dead => break,
                };
                let write_res = tokio::time::timeout(LSP_WRITE_TIMEOUT, async {
                    stdin.write_all(&frame).await?;
                    stdin.flush().await?;
                    Ok::<(), std::io::Error>(())
                })
                .await;
                match write_res {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        tracing::debug!(error = %err, "LSP stdin write failed");
                        mark_client_dead(&writer_shared, "LSP stdin write failed");
                        break;
                    }
                    Err(_) => {
                        tracing::debug!("LSP stdin write timed out");
                        mark_client_dead(&writer_shared, "LSP stdin write timed out");
                        break;
                    }
                }
            }
        });

        let reader_shared = shared.clone();
        let reader_writer_tx = writer_tx.clone();
        let reader_task = tokio::spawn(async move {
            struct DeadGuard(Arc<LspShared>);
            impl Drop for DeadGuard {
                fn drop(&mut self) {
                    mark_client_dead(&self.0, "LSP server exited");
                }
            }
            let _dead_guard = DeadGuard(reader_shared.clone());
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
                let msg = tokio::select! {
                    res = read_lsp_message(&mut reader) => match res {
                        Ok(Some(msg)) => msg,
                        Ok(None) => break,
                        Err(err) => {
                            tracing::debug!(error = %err, "LSP reader exited with framing error");
                            break;
                        }
                    },
                    _ = &mut dead => break,
                };
                if let Some(id) = msg.get("id").filter(|v| !v.is_null()) {
                    if let Some(method) = msg.get("method").and_then(Value::as_str) {
                        // Server-to-client request (e.g. `workspace/configuration`,
                        // `client/registerCapability`, `window/workDoneProgress/create`).
                        let result = if method == "workspace/configuration" {
                            let count = msg
                                .pointer("/params/items")
                                .and_then(Value::as_array)
                                .map_or(0, Vec::len)
                                .min(MAX_WORKSPACE_CONFIG_ITEMS);
                            Value::Array(vec![Value::Null; count])
                        } else {
                            Value::Null
                        };
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": result
                        });
                        if let Ok(frame) = encode_lsp_frame(&reply) {
                            match reader_writer_tx.try_send(frame) {
                                Ok(()) => {}
                                Err(mpsc::error::TrySendError::Full(frame)) => {
                                    // Bound overflow reply tasks so a wedged server flooding
                                    // server-to-client requests cannot spawn unbounded tasks.
                                    let Ok(permit) = overflow_sem.clone().try_acquire_owned()
                                    else {
                                        mark_client_dead(
                                            &reader_shared,
                                            "LSP server-to-client reply queue saturated",
                                        );
                                        break;
                                    };
                                    let tx = reader_writer_tx.clone();
                                    let shared = reader_shared.clone();
                                    tokio::spawn(async move {
                                        let _permit = permit;
                                        match tokio::time::timeout(
                                            LSP_WRITE_TIMEOUT,
                                            tx.send(frame),
                                        )
                                        .await
                                        {
                                            Ok(Ok(())) => {}
                                            Ok(Err(_)) => {
                                                mark_client_dead(
                                                    &shared,
                                                    "LSP writer channel closed replying to server request",
                                                );
                                            }
                                            Err(_) => {
                                                tracing::debug!("LSP server-to-client reply delivery timed out");
                                                mark_client_dead(
                                                    &shared,
                                                    "LSP write queue timed out replying to server request",
                                                );
                                            }
                                        }
                                    });
                                }
                                Err(mpsc::error::TrySendError::Closed(_)) => {
                                    mark_client_dead(
                                        &reader_shared,
                                        "LSP writer channel closed replying to server request",
                                    );
                                    break;
                                }
                            }
                        }
                    } else if let Some(req_id) = id.as_u64()
                        && let Some(tx) = reader_shared
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&req_id)
                    {
                        if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                            let emsg = err["message"]
                                .as_str()
                                .map(str::to_string)
                                .unwrap_or_else(|| err.to_string());
                            let _ = tx.send(Err(emsg));
                        } else {
                            let _ = tx.send(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                } else if msg.get("method").is_none()
                    && let Some(err) = msg.get("error").filter(|v| !v.is_null())
                {
                    // JSON-RPC error response with `id: null` (e.g. parse/invalid-request error):
                    // if there is a sole in-flight waiter, fail it promptly instead of waiting for
                    // the full request timeout.
                    let sole_tx = {
                        let mut pending = reader_shared
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if pending.len() == 1 {
                            pending.drain().next().map(|(_, tx)| tx)
                        } else {
                            None
                        }
                    };
                    if let Some(tx) = sole_tx {
                        let emsg = err["message"]
                            .as_str()
                            .map(str::to_string)
                            .unwrap_or_else(|| err.to_string());
                        let _ = tx.send(Err(emsg));
                    }
                } else if msg["method"].as_str() == Some("textDocument/publishDiagnostics")
                    && let Some(params) = msg.get("params")
                    && let Some(uri) = params["uri"].as_str()
                {
                    let parsed = parse_lsp_diagnostics(&params["diagnostics"]);
                    let raw_items: Vec<Value> = params["diagnostics"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .take(MAX_CACHED_RAW_DIAGNOSTICS)
                                .cloned()
                                .collect()
                        })
                        .unwrap_or_default();
                    let key = normalize_uri_key_cached(&reader_shared, uri);
                    {
                        let mut guard = reader_shared
                            .diagnostics
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if !guard.contains_key(&key) && guard.len() >= MAX_TRACKED_DIAGNOSTIC_URIS {
                            let target_remove = guard.len() / 2;
                            let mut removed = 0usize;
                            guard.retain(|_, entry| {
                                if removed < target_remove && entry.items.is_empty() {
                                    removed += 1;
                                    false
                                } else {
                                    true
                                }
                            });
                            if removed < target_remove {
                                guard.retain(|_, _| {
                                    if removed < target_remove {
                                        removed += 1;
                                        false
                                    } else {
                                        true
                                    }
                                });
                            }
                        }
                        let next_rev = guard.get(&key).map_or(1, |e| e.revision.saturating_add(1));
                        guard.insert(
                            key,
                            DiagnosticEntry {
                                revision: next_rev,
                                items: parsed,
                                raw_items,
                            },
                        );
                    }
                    reader_shared.diag_notify.notify_waiters();
                } else if msg["method"].as_str() == Some("$/progress")
                    && let Some(params) = msg.get("params")
                {
                    let token_key = params
                        .get("token")
                        .map(|t| t.as_str().map(str::to_string).unwrap_or_else(|| t.to_string()));
                    let kind = params.pointer("/value/kind").and_then(Value::as_str);
                    if let (Some(key), Some(kind)) = (token_key, kind) {
                        let now = std::time::Instant::now();
                        let became_empty = {
                            let mut active = reader_shared
                                .active_progress
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            update_active_progress(&mut active, key, kind, now)
                        };
                        if became_empty {
                            reader_shared.progress_notify.notify_waiters();
                        }
                    }
                } else if msg["method"].as_str() == Some("experimental/serverStatus")
                    && msg.pointer("/params/quiescent").and_then(Value::as_bool) == Some(true)
                {
                    reader_shared.progress_notify.notify_waiters();
                }
            }
        });

        let client = Self {
            writer_tx,
            next_id: AtomicU64::new(1),
            shared,
            doc_access_seq: AtomicU64::new(1),
            doc_locks: std::sync::Mutex::new(HashMap::new()),
            reader_task,
            writer_task,
            stderr_task,
        };
        client.initialize(workspace_root).await?;
        Ok(client)
    }

    async fn initialize(&self, workspace_root: &Path) -> anyhow::Result<()> {
        let root_uri = path_to_file_uri(workspace_root);
        let name = workspace_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("workspace");
        let params = json!({
            "processId": std::process::id(),
            "clientInfo": { "name": "entropy", "version": env!("CARGO_PKG_VERSION") },
            "rootUri": root_uri,
            "workspaceFolders": [{ "uri": root_uri, "name": name }],
            "capabilities": {
                "general": {
                    "positionEncodings": ["utf-16"]
                },
                "window": {
                    "workDoneProgress": true
                },
                "workspace": {
                    "workspaceEdit": {
                        "documentChanges": true
                    }
                },
                "textDocument": {
                    "synchronization": {
                        "didSave": true,
                        "willSave": false,
                        "willSaveWaitUntil": false
                    },
                    "publishDiagnostics": {
                        "relatedInformation": false
                    },
                    "documentSymbol": {
                        "hierarchicalDocumentSymbolSupport": true
                    },
                    "definition": {
                        "linkSupport": true
                    },
                    "references": {},
                    "hover": {
                        "contentFormat": ["markdown", "plaintext"]
                    },
                    "rename": {
                        "dynamicRegistration": false,
                        "prepareSupport": false
                    },
                    "codeAction": {
                        "dynamicRegistration": false,
                        "codeActionLiteralSupport": {
                            "codeActionKind": {
                                "valueSet": [
                                    "",
                                    "quickfix",
                                    "refactor",
                                    "refactor.extract",
                                    "refactor.inline",
                                    "refactor.rewrite",
                                    "source",
                                    "source.organizeImports",
                                    "source.fixAll"
                                ]
                            }
                        },
                        "isPreferredSupport": true,
                        "disabledSupport": true,
                        "dataSupport": true,
                        "resolveSupport": {
                            "properties": ["edit"]
                        }
                    }
                }
            }
        });
        let init_result = self.request("initialize", params, LSP_INIT_TIMEOUT).await?;
        let encoding = PositionEncoding::from_initialize_result(&init_result);
        self.shared
            .position_encoding
            .store(encoding.to_u8(), Ordering::Release);
        if encoding != PositionEncoding::Utf16 {
            tracing::warn!(
                position_encoding = ?encoding,
                "LSP server negotiated non-UTF-16 positionEncoding; translating coordinates"
            );
        }
        self.notify("initialized", json!({})).await?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value, timeout: Duration) -> anyhow::Result<Value> {
        struct PendingGuard<'a> {
            shared: &'a LspShared,
            writer_tx: &'a mpsc::Sender<Vec<u8>>,
            id: u64,
            sent: bool,
            completed: bool,
        }
        impl Drop for PendingGuard<'_> {
            fn drop(&mut self) {
                self.shared
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.id);
                if self.sent
                    && !self.completed
                    && self.shared.alive.load(Ordering::Acquire)
                {
                    let cancel_msg = json!({
                        "jsonrpc": "2.0",
                        "method": "$/cancelRequest",
                        "params": { "id": self.id },
                    });
                    if let Ok(frame) = encode_lsp_frame(&cancel_msg) {
                        let _ = self.writer_tx.try_send(frame);
                    }
                }
            }
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !self.shared.alive.load(Ordering::Acquire) {
                bail!("LSP server is no longer running");
            }
            pending.insert(id, tx);
        }
        let mut guard = PendingGuard {
            shared: &self.shared,
            writer_tx: &self.writer_tx,
            id,
            sent: false,
            completed: false,
        };
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        send_lsp_message(&self.writer_tx, &msg).await?;
        guard.sent = true;
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok(val))) => {
                guard.completed = true;
                Ok(val)
            }
            Ok(Ok(Err(err))) => {
                guard.completed = true;
                bail!("LSP `{method}` error: {err}")
            }
            Ok(Err(_)) => {
                guard.completed = true;
                bail!("LSP `{method}` channel closed")
            }
            Err(_) => bail!("LSP `{method}` timed out after {}ms", timeout.as_millis()),
        }
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        send_lsp_message(&self.writer_tx, &msg).await
    }

    fn revision_of(&self, uri: &str) -> u64 {
        let key = normalize_uri_key_cached(&self.shared, uri);
        self.shared
            .diagnostics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map_or(0, |e| e.revision)
    }

    fn diagnostics_of(&self, uri: &str) -> Vec<LspDiagnostic> {
        let key = normalize_uri_key_cached(&self.shared, uri);
        self.shared
            .diagnostics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|e| e.items.clone())
            .unwrap_or_default()
    }

    fn raw_diagnostics_in_range(&self, uri: &str, start_line_0: u32, end_line_0: u32) -> Vec<Value> {
        let key = normalize_uri_key_cached(&self.shared, uri);
        let guard = self
            .shared
            .diagnostics
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(entry) = guard.get(&key) else {
            return Vec::new();
        };
        entry
            .raw_items
            .iter()
            .filter(|item| {
                let Some(range) = item.get("range") else {
                    return false;
                };
                let d_start = range
                    .pointer("/start/line")
                    .and_then(Value::as_u64)
                    .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
                let d_end = range
                    .pointer("/end/line")
                    .and_then(Value::as_u64)
                    .map_or(d_start, |n| u32::try_from(n).unwrap_or(u32::MAX));
                d_start <= end_line_0 && d_end >= start_line_0
            })
            .cloned()
            .collect()
    }

    async fn sync_file_with_override(
        &self,
        path: &Path,
        notify_save: bool,
        override_text: Option<&str>,
    ) -> anyhow::Result<(String, u64, bool)> {
        let canonical = tokio::fs::canonicalize(path)
            .await
            .unwrap_or_else(|_| path.to_path_buf());
        let uri = path_to_file_uri(&canonical);

        // Prime `uri_key_cache` when the caller passed a symlinked or unnormalized path so
        // `reader_task` hits the cache without blocking syscalls.
        let norm_input = lexical_normalize_path(path);
        if norm_input != canonical {
            let raw_uri = path_to_file_uri(&norm_input);
            cache_uri_key(
                &self.shared,
                &raw_uri,
                canonical.to_string_lossy().into_owned(),
            );
        }

        // Acquire only a per-URI lock across metadata/open/read/notify so concurrent callers on
        // the same file never race V1/V2 snapshots, while unrelated files never serialize on each
        // other's disk reads or LSP writes. When evicting oldest idle entries, emit
        // `textDocument/didClose` so language servers don't leak open buffers or reject a later
        // `textDocument/didOpen`.
        let access_seq = self.doc_access_seq.fetch_add(1, Ordering::Relaxed);
        let (doc_lock, evicted_docs) = {
            let mut locks = self.doc_locks.lock().unwrap_or_else(|e| e.into_inner());
            let mut evicted: Vec<(String, tokio::sync::OwnedMutexGuard<Option<SyncedDocState>>)> =
                Vec::new();
            if !locks.contains_key(&uri) && locks.len() >= MAX_TRACKED_DIAGNOSTIC_URIS {
                let mut idle: Vec<(u64, String)> = locks
                    .iter()
                    .filter(|(_, (_, lock))| Arc::strong_count(lock) == 1)
                    .map(|(k, (seq, _))| (*seq, k.clone()))
                    .collect();
                idle.sort_unstable_by_key(|(seq, _)| *seq);
                let evict_count = (locks.len() / 4).max(1).min(idle.len());
                for (_, old_uri) in idle.into_iter().take(evict_count) {
                    if let Some((_, old_lock)) = locks.get(&old_uri)
                        && let Ok(owned_guard) = Arc::clone(old_lock).try_lock_owned()
                    {
                        evicted.push((old_uri, owned_guard));
                    }
                }
            }
            let entry = locks
                .entry(uri.clone())
                .or_insert_with(|| (access_seq, Arc::new(Mutex::new(None))));
            entry.0 = access_seq;
            (Arc::clone(&entry.1), evicted)
        };
        for (old_uri, mut old_guard) in evicted_docs {
            if old_guard.is_some() {
                let _ = self
                    .notify(
                        "textDocument/didClose",
                        json!({ "textDocument": { "uri": old_uri } }),
                    )
                    .await;
                *old_guard = None;
            }
            let mut locks = self.doc_locks.lock().unwrap_or_else(|e| e.into_inner());
            // Remove the entry only if no concurrent task acquired a clone of this lock while
            // `didClose` was in flight (`locks` + `old_guard` == 2 strong references).
            if locks
                .get(&old_uri)
                .is_some_and(|(_, lock)| Arc::strong_count(lock) == 2)
            {
                locks.remove(&old_uri);
            }
            drop(locks);
            drop(old_guard);
        }
        let mut doc_state = doc_lock.lock().await;
        let prev_rev = self.revision_of(&uri);

        let (meta_stat, text_opt) = if let Some(in_mem) = override_text {
            let len = in_mem.len() as u64;
            if len > MAX_LSP_SYNC_FILE_BYTES {
                bail!(
                    "refusing to sync dirty buffer larger than {MAX_LSP_SYNC_FILE_BYTES} bytes to LSP ({len} bytes): {}",
                    canonical.display()
                );
            }
            (FileStatFingerprint::in_memory(len), Some(in_mem.to_string()))
        } else {
            let read_path = canonical.clone();
            let (meta_stat, raw_bytes_opt) = {
                let existing = *doc_state;
                tokio::task::spawn_blocking(
                    move || -> anyhow::Result<(FileStatFingerprint, Option<Vec<u8>>)> {
                        use std::io::Read as _;
                        let file = crate::fs_util::open_regular_file_nonblocking(&read_path, false)
                            .with_context(|| {
                                format!(
                                    "refusing to sync non-regular or unreadable file to LSP: {}",
                                    read_path.display()
                                )
                            })?;
                        let meta = file.metadata()?;
                        let meta_len = meta.len();
                        if meta_len > MAX_LSP_SYNC_FILE_BYTES {
                            bail!(
                                "refusing to sync file larger than {MAX_LSP_SYNC_FILE_BYTES} bytes to LSP ({meta_len} bytes): {}",
                                read_path.display()
                            );
                        }
                        let stat = FileStatFingerprint::from_metadata(&meta);
                        if !notify_save
                            && let Some(ex) = existing
                            && stat.can_skip_read(&ex.stat, SystemTime::now())
                        {
                            return Ok((stat, None));
                        }
                        let mut raw_bytes = Vec::with_capacity((meta_len as usize).min(64 * 1024));
                        file.take(MAX_LSP_SYNC_FILE_BYTES + 1)
                            .read_to_end(&mut raw_bytes)?;
                        if raw_bytes.len() as u64 > MAX_LSP_SYNC_FILE_BYTES {
                            bail!(
                                "refusing to sync file larger than {MAX_LSP_SYNC_FILE_BYTES} bytes to LSP ({} bytes): {}",
                                raw_bytes.len(),
                                read_path.display()
                            );
                        }
                        Ok((stat, Some(raw_bytes)))
                    },
                )
                .await
                .context("LSP file read task failed")??
            };
            let text_opt = match raw_bytes_opt {
                Some(raw_bytes) => Some(String::from_utf8(raw_bytes).with_context(|| {
                    format!("LSP sync requires UTF-8 text: {}", canonical.display())
                })?),
                None => None,
            };
            (meta_stat, text_opt)
        };

        let Some(text) = text_opt else {
            return Ok((uri, prev_rev, false));
        };
        let cur_len = text.len() as u64;
        let cur_hash = fnv1a_64(text.as_bytes());
        let mut cur_stat = meta_stat;
        cur_stat.len = cur_len;

        if let Some(existing) = doc_state.as_mut() {
            if !notify_save && existing.stat.len == cur_len && existing.content_hash == cur_hash {
                existing.stat = cur_stat;
                return Ok((uri, prev_rev, false));
            }
            let next_ver = existing.version + 1;
            self.notify(
                "textDocument/didChange",
                json!({
                    "textDocument": { "uri": uri, "version": next_ver },
                    "contentChanges": [{ "text": text }],
                }),
            )
            .await?;
            *existing = SyncedDocState {
                version: next_ver,
                stat: cur_stat,
                content_hash: cur_hash,
            };
        } else {
            let lang = language_id_for_path(&canonical);
            self.notify(
                "textDocument/didOpen",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": lang,
                        "version": 1,
                        "text": text,
                    }
                }),
            )
            .await?;
            *doc_state = Some(SyncedDocState {
                version: 1,
                stat: cur_stat,
                content_hash: cur_hash,
            });
        }
        if notify_save {
            // `didOpen`/`didChange` already transmitted the full document text; omit redundant
            // `text` payload in `didSave`.
            self.notify(
                "textDocument/didSave",
                json!({
                    "textDocument": { "uri": uri },
                }),
            )
            .await?;
        }
        Ok((uri, prev_rev, true))
    }

    async fn wait_for_updates(
        &self,
        tracked: &[(String, u64)],
        wait: Duration,
        mut cancel: watch::Receiver<bool>,
    ) {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            // Register notification waiter BEFORE checking revisions to avoid a lost-wakeup race.
            let notified = self.shared.diag_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let all_updated = tracked
                .iter()
                .all(|(uri, prev)| self.revision_of(uri) > *prev);
            if all_updated || !self.is_alive() {
                break;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() || *cancel.borrow() {
                break;
            }
            tokio::select! {
                _ = &mut notified => {}
                _ = tokio::time::sleep(remaining) => break,
                _ = wait_cancelled(&mut cancel) => break,
            }
        }
    }

    fn has_active_progress(&self) -> bool {
        let mut active = self
            .shared
            .active_progress
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        prune_and_has_active_progress(&mut active, std::time::Instant::now())
    }

    async fn wait_for_progress_or_delay(
        &self,
        delay: Duration,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<(), String> {
        let prog = self.shared.progress_notify.notified();
        tokio::pin!(prog);
        prog.as_mut().enable();
        if *cancel.borrow() {
            return Err("cancelled".into());
        }
        tokio::select! {
            _ = &mut prog => Ok(()),
            _ = tokio::time::sleep(delay) => Ok(()),
            _ = wait_cancelled(cancel) => Err("cancelled".into()),
        }
    }
}

fn prune_expired_progress(
    active: &mut HashMap<String, std::time::Instant>,
    now: std::time::Instant,
) {
    active.retain(|_, ts| now.saturating_duration_since(*ts) < ACTIVE_PROGRESS_TTL);
}

fn prune_and_has_active_progress(
    active: &mut HashMap<String, std::time::Instant>,
    now: std::time::Instant,
) -> bool {
    prune_expired_progress(active, now);
    !active.is_empty()
}

/// Updates the active `$/progress` token table and returns `true` when an `"end"` event leaves
/// zero active progress tokens (signaling waiters on `progress_notify`).
fn update_active_progress(
    active: &mut HashMap<String, std::time::Instant>,
    key: String,
    kind: &str,
    now: std::time::Instant,
) -> bool {
    prune_expired_progress(active, now);
    match kind {
        "begin" => {
            if !active.contains_key(&key)
                && active.len() >= MAX_ACTIVE_PROGRESS_TOKENS
                && let Some(oldest_key) = active
                    .iter()
                    .min_by_key(|(_, ts)| **ts)
                    .map(|(k, _)| k.clone())
            {
                active.remove(&oldest_key);
            }
            active.insert(key, now);
            false
        }
        "report" => {
            if let Some(ts) = active.get_mut(&key) {
                *ts = now;
            }
            false
        }
        "end" => {
            active.remove(&key);
            active.is_empty()
        }
        _ => false,
    }
}

fn is_cold_start_retryable_rename_err(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("no references found")
        || lower.contains("content modified")
        || lower.contains("not yet ready")
        || lower.contains("still indexing")
        || lower.contains("still loading")
        || lower.contains("workspace is loading")
        || lower.contains("indexing")
}

const LSP_UNAVAILABLE_RETRY_COOLDOWN: Duration = Duration::from_secs(30);
const LSP_RAPID_CRASH_WINDOW: Duration = Duration::from_secs(30);
const LSP_MAX_CRASH_BACKOFF_SECS: u64 = 300;

/// Persistent manager of lazy-started stdio LSP servers for one workspace.
pub struct LspManager {
    canonical_workspace_root: PathBuf,
    raw_workspace_root: Option<PathBuf>,
    configured: BTreeMap<String, LspServerConfig>,
    auto_detect: bool,
    wait: Duration,
    extra_stripped_env: Arc<[String]>,
    clients: Mutex<HashMap<String, Arc<LspClient>>>,
    spawn_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    unavailable: Mutex<HashMap<String, tokio::time::Instant>>,
    /// Tracks `(last_spawned_at, consecutive_rapid_crashes)` per server to apply exponential
    /// backoff if a server succeeds `initialize` and repeatedly crashes shortly afterward.
    spawn_history: Mutex<HashMap<String, (tokio::time::Instant, u32)>>,
    path_lookup_cache: std::sync::Mutex<HashMap<String, Option<PathBuf>>>,
    /// Temporary per-path in-memory buffer overrides (e.g. unsaved ACP `HostFileSystem` buffers)
    /// synced to LSP instead of stale on-disk files during an LSP query. Stored as a tokenized
    /// stack so concurrent LSP queries on the same file do not wipe each other's overrides on drop.
    dirty_overrides: std::sync::Mutex<HashMap<PathBuf, DirtyOverrideStack>>,
    next_override_token: std::sync::atomic::AtomicU64,
}

type DirtyOverrideStack = Vec<(u64, Arc<String>)>;

/// RAII guard removing a temporary in-memory LSP buffer override when the query completes.
pub struct LspDirtyBufferGuard<'a> {
    manager: &'a LspManager,
    key: PathBuf,
    token: u64,
}

impl Drop for LspDirtyBufferGuard<'_> {
    fn drop(&mut self) {
        let mut map = self
            .manager
            .dirty_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(stack) = map.get_mut(&self.key) {
            if let Some(pos) = stack.iter().rposition(|(tok, _)| *tok == self.token) {
                stack.remove(pos);
            }
            if stack.is_empty() {
                map.remove(&self.key);
            }
        }
    }
}

const BUILTIN_LSP_BINS: &[(&str, &str, &[&str], &[&str])] = &[
    ("rust-analyzer", "rust-analyzer", &["rust"], &["rs"]),
    (
        "typescript-language-server",
        "typescript-language-server",
        &["typescript", "ts"],
        &["ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs"],
    ),
    ("pyright", "pyright-langserver", &["python", "py"], &["py", "pyi"]),
    ("ruff", "ruff", &["python", "py"], &["py", "pyi"]),
    ("gopls", "gopls", &["go"], &["go"]),
    (
        "clangd",
        "clangd",
        &["c", "cpp", "c++"],
        &["c", "cc", "cpp", "cxx", "h", "hpp"],
    ),
];

impl LspManager {
    /// Creates an [`LspManager`] for `workspace_root`.
    ///
    /// - `configured`: explicit `[lsp.<name>]` entries from `config.toml`.
    /// - `auto_detect`: when `true`, automatically discovers installed built-in servers
    ///   (`rust-analyzer`, `typescript-language-server`, `pyright-langserver`, `gopls`, `clangd`)
    ///   for edited file extensions that don't have an explicit config entry.
    pub fn new(
        workspace_root: impl Into<PathBuf>,
        configured: BTreeMap<String, LspServerConfig>,
        auto_detect: bool,
    ) -> Self {
        let workspace_root = workspace_root.into();
        let normalized_raw = lexical_normalize_path(&workspace_root);
        let canonical_workspace_root =
            std::fs::canonicalize(&workspace_root).unwrap_or(workspace_root);
        let raw_workspace_root =
            (normalized_raw != canonical_workspace_root).then_some(normalized_raw);
        Self {
            canonical_workspace_root,
            raw_workspace_root,
            configured,
            auto_detect,
            wait: DEFAULT_LSP_DIAGNOSTIC_WAIT,
            extra_stripped_env: Arc::from(Vec::<String>::new()),
            clients: Mutex::new(HashMap::new()),
            spawn_locks: Mutex::new(HashMap::new()),
            unavailable: Mutex::new(HashMap::new()),
            spawn_history: Mutex::new(HashMap::new()),
            path_lookup_cache: std::sync::Mutex::new(HashMap::new()),
            dirty_overrides: std::sync::Mutex::new(HashMap::new()),
            next_override_token: std::sync::atomic::AtomicU64::new(1),
        }
    }

    fn dirty_override_key(&self, path: &Path) -> PathBuf {
        let norm = lexical_normalize_path(path);
        if let Some(raw) = &self.raw_workspace_root
            && let Ok(rel) = norm.strip_prefix(raw)
        {
            return self.canonical_workspace_root.join(rel);
        }
        norm
    }

    /// Registers a scoped in-memory buffer override (e.g., an unsaved editor buffer from
    /// [`crate::tools::HostFileSystem`]) so LSP queries on `path` sync the exact dirty buffer
    /// instead of stale on-disk bytes. Automatically cleared when the returned guard drops.
    pub fn scoped_buffer_override(&self, path: &Path, text: String) -> LspDirtyBufferGuard<'_> {
        let key = self.dirty_override_key(path);
        let token = self
            .next_override_token
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.dirty_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.clone())
            .or_default()
            .push((token, Arc::new(text)));
        LspDirtyBufferGuard {
            manager: self,
            key,
            token,
        }
    }

    fn buffer_override(&self, path: &Path) -> Option<Arc<String>> {
        let key = self.dirty_override_key(path);
        self.dirty_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .and_then(|stack| stack.last())
            .map(|(_, s)| Arc::clone(s))
    }

    pub fn with_wait(mut self, wait: Duration) -> Self {
        self.wait = wait;
        self
    }

    /// Configures additional secret environment variable names to strip from spawned LSP children
    /// before applying server-specific `[lsp.<name>.env]` overrides.
    pub fn with_stripped_env(mut self, vars: impl IntoIterator<Item = String>) -> Self {
        let mut deduped = Vec::new();
        for var in vars {
            let trimmed = var.trim();
            if !trimmed.is_empty() && !deduped.iter().any(|existing: &String| existing == trimmed) {
                deduped.push(trimmed.to_string());
            }
        }
        self.extra_stripped_env = Arc::from(deduped);
        self
    }

    fn is_builtin_disabled(&self, builtin_name: &str, aliases: &[&str], exts: &[&str]) -> bool {
        if self
            .configured
            .get(builtin_name)
            .is_some_and(|c| c.disabled)
        {
            return true;
        }
        if aliases.iter().any(|alias| {
            self.configured
                .get(*alias)
                .is_some_and(|c| c.disabled && c.extensions.is_empty())
        }) {
            return true;
        }
        if !exts.is_empty()
            && exts.iter().all(|ext| {
                self.configured.values().any(|cfg| {
                    cfg.disabled
                        && cfg
                            .extensions
                            .iter()
                            .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(ext))
                })
            })
        {
            return true;
        }
        false
    }

    /// Returns whether any explicit server is enabled or (when `auto_detect` is on) at least one
    /// built-in LSP server binary is resolvable in `PATH`, keeping idle `lsp` schema overhead at 0
    /// tokens on machines without installed language servers.
    pub fn is_active(&self) -> bool {
        if self
            .configured
            .values()
            .any(|s| !s.disabled && !s.command.trim().is_empty())
        {
            return true;
        }
        if !self.auto_detect {
            return false;
        }
        BUILTIN_LSP_BINS.iter().any(|&(name, bin, aliases, exts)| {
            !self.is_builtin_disabled(name, aliases, exts)
                && self.resolve_command_in_path(bin).is_some()
        })
    }

    pub(crate) async fn is_active_async(&self) -> bool {
        if self
            .configured
            .values()
            .any(|s| !s.disabled && !s.command.trim().is_empty())
        {
            return true;
        }
        if !self.auto_detect {
            return false;
        }
        let mut uncached: Vec<&'static str> = Vec::new();
        {
            let cache = self
                .path_lookup_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &(name, bin, aliases, exts) in BUILTIN_LSP_BINS {
                if self.is_builtin_disabled(name, aliases, exts) {
                    continue;
                }
                match cache.get(bin) {
                    Some(Some(_)) => return true,
                    Some(None) => {}
                    None => uncached.push(bin),
                }
            }
        }
        if uncached.is_empty() {
            return false;
        }
        let resolved = tokio::task::spawn_blocking(move || {
            let mut results = Vec::with_capacity(uncached.len());
            for bin in uncached {
                let found = command_in_path(bin);
                let is_some = found.is_some();
                results.push((bin, found));
                if is_some {
                    break;
                }
            }
            results
        })
        .await
        .unwrap_or_default();
        let mut found_any = false;
        let mut cache = self
            .path_lookup_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (bin, path) in resolved {
            if path.is_some() {
                found_any = true;
            }
            cache.insert(bin.to_string(), path);
        }
        found_any
    }

    fn resolve_command_in_path(&self, bin: &str) -> Option<PathBuf> {
        if let Some(cached) = self
            .path_lookup_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(bin)
            .cloned()
        {
            return cached;
        }
        let found = command_in_path(bin);
        self.path_lookup_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(bin.to_string(), found.clone());
        found
    }

    async fn resolve_command_in_path_async(&self, bin: &str) -> Option<PathBuf> {
        if let Some(cached) = self
            .path_lookup_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(bin)
            .cloned()
        {
            return cached;
        }
        let bin_owned = bin.to_string();
        let found = tokio::task::spawn_blocking(move || command_in_path(&bin_owned))
            .await
            .unwrap_or(None);
        self.path_lookup_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(bin.to_string(), found.clone());
        found
    }

    async fn resolve_server_for_ext_async(&self, ext: &str) -> Option<(String, LspServerConfig)> {
        let ext_lower = ext.trim_start_matches('.').to_ascii_lowercase();
        if ext_lower.is_empty() {
            return None;
        }
        let mut had_disabled_configured = false;
        for (name, cfg) in &self.configured {
            if cfg
                .extensions
                .iter()
                .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext_lower))
            {
                if cfg.disabled {
                    had_disabled_configured = true;
                    continue;
                }
                if cfg.command.trim().is_empty() {
                    continue;
                }
                return Some((name.clone(), cfg.clone()));
            }
        }
        if had_disabled_configured || !self.auto_detect {
            return None;
        }
        for &(name, bin, args, exts) in builtin_candidates_for_ext(&ext_lower) {
            let aliases = BUILTIN_LSP_BINS
                .iter()
                .find(|&&(bname, _, _, _)| bname == name)
                .map(|&(_, _, aliases, _)| aliases)
                .unwrap_or(&[]);
            if self.is_builtin_disabled(name, aliases, exts) {
                continue;
            }
            if let Some(resolved) = self.resolve_command_in_path_async(bin).await {
                return Some((
                    name.to_string(),
                    LspServerConfig {
                        command: resolved.to_string_lossy().into_owned(),
                        args: args.iter().map(|s| (*s).to_string()).collect(),
                        extensions: exts.iter().map(|s| (*s).to_string()).collect(),
                        env: BTreeMap::new(),
                        disabled: false,
                    },
                ));
            }
        }
        None
    }

    async fn get_or_spawn(
        &self,
        server_name: &str,
        cfg: &LspServerConfig,
    ) -> Option<Arc<LspClient>> {
        // Fast path: return an already-live client without acquiring the spawn lock.
        // Never remove a dead client outside `_spawn_guard`, or a concurrent caller could evict a
        // freshly spawned replacement client.
        if let Some(client) = self.clients.lock().await.get(server_name).cloned()
            && client.is_alive()
        {
            return Some(client);
        }
        if self
            .unavailable
            .lock()
            .await
            .get(server_name)
            .is_some_and(|until| tokio::time::Instant::now() < *until)
        {
            return None;
        }
        // Serialize spawning per server_name so parallel read(outline: true) batches don't spawn
        // duplicate language server instances.
        let lock = {
            let mut locks = self.spawn_locks.lock().await;
            locks
                .entry(server_name.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _spawn_guard = lock.lock().await;
        let mut evicted_dead = false;
        {
            let mut clients = self.clients.lock().await;
            if let Some(client) = clients.get(server_name).cloned() {
                if client.is_alive() {
                    return Some(client);
                }
                clients.remove(server_name);
                evicted_dead = true;
            }
        }
        if evicted_dead {
            let mut hist = self.spawn_history.lock().await;
            let now = tokio::time::Instant::now();
            if let Some((spawned_at, crashes)) = hist.get_mut(server_name) {
                if now.saturating_duration_since(*spawned_at) < LSP_RAPID_CRASH_WINDOW {
                    *crashes = crashes.saturating_add(1);
                    let backoff_secs = (5u64 << (*crashes - 1).min(6)).min(LSP_MAX_CRASH_BACKOFF_SECS);
                    tracing::debug!(
                        server = server_name,
                        crashes = *crashes,
                        backoff_secs,
                        "LSP server crashed shortly after initialize; backing off respawn"
                    );
                    self.unavailable
                        .lock()
                        .await
                        .insert(server_name.to_string(), now + Duration::from_secs(backoff_secs));
                    return None;
                } else {
                    *crashes = 0;
                }
            }
        }
        if self
            .unavailable
            .lock()
            .await
            .get(server_name)
            .is_some_and(|until| tokio::time::Instant::now() < *until)
        {
            return None;
        }
        match LspClient::spawn(
            cfg,
            &self.canonical_workspace_root,
            self.raw_workspace_root.as_deref(),
            &self.extra_stripped_env,
        )
        .await
        {
            Ok(client) => {
                let arc = Arc::new(client);
                let now = tokio::time::Instant::now();
                self.unavailable.lock().await.remove(server_name);
                {
                    let mut hist = self.spawn_history.lock().await;
                    let crashes = hist.get(server_name).map_or(0, |(_, c)| *c);
                    hist.insert(server_name.to_string(), (now, crashes));
                }
                self.clients
                    .lock()
                    .await
                    .insert(server_name.to_string(), arc.clone());
                Some(arc)
            }
            Err(err) => {
                tracing::debug!(
                    server = server_name,
                    command = %cfg.command,
                    error = %err,
                    "LSP server unavailable; skipping diagnostics for this language"
                );
                self.unavailable.lock().await.insert(
                    server_name.to_string(),
                    tokio::time::Instant::now() + LSP_UNAVAILABLE_RETRY_COOLDOWN,
                );
                None
            }
        }
    }

    /// Syncs `edited_paths` to matching LSP servers and returns a concise formatted diagnostics
    /// block if any errors or warnings were reported (or `None` when clean / no server applies).
    pub async fn diagnostics_for_paths(
        &self,
        edited_paths: &[PathBuf],
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        if edited_paths.is_empty() || *cancel.borrow() || !self.is_active_async().await {
            return None;
        }

        // Deduplicate canonical paths and group edited files by matching language server.
        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
        let mut by_server: BTreeMap<String, (LspServerConfig, Vec<(PathBuf, PathBuf)>)> =
            BTreeMap::new();
        for path in edited_paths {
            let canon = tokio::fs::canonicalize(path)
                .await
                .unwrap_or_else(|_| path.clone());
            if !seen_paths.insert(canon.clone()) {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if let Some((name, cfg)) = self.resolve_server_for_ext_async(ext).await {
                by_server
                    .entry(name)
                    .or_insert_with(|| (cfg, Vec::new()))
                    .1
                    .push((path.clone(), canon));
            }
        }
        if by_server.is_empty() {
            return None;
        }

        let server_futs = by_server.into_iter().map(|(server_name, (cfg, paths))| {
            let cancel = cancel.clone();
            async move {
                let mut server_collected: Vec<(String, LspDiagnostic)> = Vec::new();
                if *cancel.borrow() {
                    return server_collected;
                }
                let mut cancel_spawn = cancel.clone();
                let client = tokio::select! {
                    c = self.get_or_spawn(&server_name, &cfg) => c,
                    _ = wait_cancelled(&mut cancel_spawn) => return server_collected,
                };
                let Some(client) = client else {
                    return server_collected;
                };
                struct SyncedPath {
                    rel: String,
                    canon: PathBuf,
                    uri: String,
                    prev_rev: u64,
                    override_text: Option<Arc<String>>,
                }
                let mut synced: Vec<SyncedPath> = Vec::new();
                for (path, canon) in paths {
                    let override_text = self
                        .buffer_override(&canon)
                        .or_else(|| self.buffer_override(&path));
                    match client
                        .sync_file_with_override(
                            &path,
                            override_text.is_none(),
                            override_text.as_deref().map(String::as_str),
                        )
                        .await
                    {
                        Ok((uri, prev_rev, _)) => {
                            let rel = display_rel_path_cached(
                                &self.canonical_workspace_root,
                                self.raw_workspace_root.as_deref(),
                                &canon,
                            );
                            synced.push(SyncedPath {
                                rel,
                                canon,
                                uri,
                                prev_rev,
                                override_text,
                            });
                        }
                        Err(err) => {
                            tracing::debug!(path = %path.display(), error = %err, "LSP file sync failed");
                        }
                    }
                }
                if synced.is_empty() {
                    return server_collected;
                }
                let tracked: Vec<(String, u64)> = synced
                    .iter()
                    .map(|s| (s.uri.clone(), s.prev_rev))
                    .collect();
                client.wait_for_updates(&tracked, self.wait, cancel).await;
                let encoding = client.position_encoding();
                for item in synced {
                    let mut diags: Vec<LspDiagnostic> = client
                        .diagnostics_of(&item.uri)
                        .into_iter()
                        .filter(|diag| diag.severity <= 2)
                        .collect();
                    normalize_lsp_diagnostics_to_utf16_with_override(
                        &mut diags,
                        &item.canon,
                        item.override_text.as_deref().map(String::as_str),
                        encoding,
                    )
                    .await;
                    for diag in diags {
                        server_collected.push((item.rel.clone(), diag));
                    }
                }
                server_collected
            }
        });
        let mut collected: Vec<(String, LspDiagnostic)> = futures_util::future::join_all(server_futs)
            .await
            .into_iter()
            .flatten()
            .collect();

        format_lsp_diagnostics(&mut collected)
    }

    async fn client_and_synced_uri_with_rev(
        &self,
        path: &Path,
        cancel: &watch::Receiver<bool>,
    ) -> Result<(Arc<LspClient>, String, u64, bool), String> {
        if *cancel.borrow() {
            return Err("cancelled".into());
        }
        if !self.is_active_async().await {
            return Err("no active LSP server configured".into());
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| "file has no extension for LSP server resolution".to_string())?;
        let (server_name, cfg) = self
            .resolve_server_for_ext_async(ext)
            .await
            .ok_or_else(|| format!("no LSP server available for `.{ext}` files"))?;
        let mut cancel_rx = cancel.clone();
        let client = tokio::select! {
            c = self.get_or_spawn(&server_name, &cfg) => c.ok_or_else(|| format!("LSP server `{server_name}` could not be started"))?,
            _ = wait_cancelled(&mut cancel_rx) => return Err("cancelled".into()),
        };
        let override_text = self.buffer_override(path);
        let (uri, prev_rev, sent_update) = client
            .sync_file_with_override(path, false, override_text.as_deref().map(String::as_str))
            .await
            .map_err(|e| format!("failed to sync file to LSP: {e}"))?;
        Ok((client, uri, prev_rev, sent_update))
    }

    /// Queries diagnostics for a single file, surfacing explicit errors when no LSP server is
    /// available or failed to start instead of silently claiming `0 diagnostics`.
    pub async fn diagnostics_for_path_checked(
        &self,
        path: &Path,
        cancel: watch::Receiver<bool>,
    ) -> Result<Option<String>, String> {
        let (client, uri, prev_rev, sent_update) =
            self.client_and_synced_uri_with_rev(path, &cancel).await?;
        let tracked = vec![(uri.clone(), prev_rev)];
        // Wait for fresh diagnostics whenever we sent a document open/change or have never
        // received diagnostics for this URI yet; skip waiting for unchanged, already-diagnosed files.
        if sent_update || prev_rev == 0 {
            client
                .wait_for_updates(&tracked, self.wait, cancel.clone())
                .await;
        }
        let canon_path = file_uri_to_path(&uri);
        let rel = display_rel_path_cached(
            &self.canonical_workspace_root,
            self.raw_workspace_root.as_deref(),
            canon_path.as_deref().unwrap_or(path),
        );
        let mut diags: Vec<LspDiagnostic> = client
            .diagnostics_of(&uri)
            .into_iter()
            .filter(|diag| diag.severity <= 2)
            .collect();
        let diag_path = canon_path.as_deref().unwrap_or(path);
        let diag_override = self
            .buffer_override(diag_path)
            .or_else(|| self.buffer_override(path));
        normalize_lsp_diagnostics_to_utf16_with_override(
            &mut diags,
            diag_path,
            diag_override.as_deref().map(String::as_str),
            client.position_encoding(),
        )
        .await;
        let mut collected: Vec<(String, LspDiagnostic)> = diags
            .into_iter()
            .map(|diag| (rel.clone(), diag))
            .collect();
        Ok(format_lsp_diagnostics(&mut collected))
    }

    /// Returns a non-blocking snapshot of all cached LSP errors/warnings across currently running
    /// language servers (used by `@problems` context mentions without blocking the TUI).
    pub fn cached_diagnostics_summary(&self) -> Option<String> {
        self.cached_diagnostics_summary_with_rules(&crate::path_rules::PathBoundaryRules::default())
    }

    /// Variant of [`Self::cached_diagnostics_summary`] that excludes files matching
    /// `path_rules.hidden_paths`.
    pub fn cached_diagnostics_summary_with_rules(
        &self,
        path_rules: &crate::path_rules::PathBoundaryRules,
    ) -> Option<String> {
        let mut roots = vec![self.canonical_workspace_root.clone()];
        if let Some(raw) = &self.raw_workspace_root
            && raw != &self.canonical_workspace_root
        {
            roots.push(raw.clone());
        }
        // Snapshot raw diagnostics under the locks, then immediately drop both guards before any
        // disk reads needed for UTF-8/UTF-32 column conversion so `publishDiagnostics` ingestion
        // and other callers are never blocked by filesystem I/O.
        let mut snapshots: Vec<(PathBuf, String, PositionEncoding, Vec<LspDiagnostic>)> =
            Vec::new();
        {
            let Ok(clients_guard) = self.clients.try_lock() else {
                return None;
            };
            for client in clients_guard.values() {
                let encoding = client.position_encoding();
                let Ok(diag_guard) = client.shared.diagnostics.lock() else {
                    continue;
                };
                for (key, entry) in diag_guard.iter() {
                    let path = file_uri_to_path(key).unwrap_or_else(|| PathBuf::from(key));
                    let rel = display_rel_path_cached(
                        &self.canonical_workspace_root,
                        self.raw_workspace_root.as_deref(),
                        &path,
                    );
                    if !path_rules.hidden_paths.is_empty()
                        && (path_rules.is_hidden(&path, &roots)
                            || path_rules
                                .hidden_paths
                                .iter()
                                .any(|r| crate::path_rules::path_matches_rule(&rel, r)))
                    {
                        continue;
                    }
                    let file_diags: Vec<LspDiagnostic> = entry
                        .items
                        .iter()
                        .filter(|d| d.severity <= 2)
                        .cloned()
                        .collect();
                    if !file_diags.is_empty() {
                        snapshots.push((path, rel, encoding, file_diags));
                    }
                }
            }
        }
        let mut collected: Vec<(String, LspDiagnostic)> = Vec::new();
        for (path, rel, encoding, mut file_diags) in snapshots {
            if encoding != PositionEncoding::Utf16
                && !is_foreign_unc_path(&path, &self.canonical_workspace_root)
                && let Ok(text) =
                    crate::fs_util::read_bounded_utf8(&path, MAX_LSP_SYNC_FILE_BYTES as usize, true)
            {
                let lines: Vec<&str> = text
                    .split('\n')
                    .map(|l| l.strip_suffix('\r').unwrap_or(l))
                    .collect();
                for diag in &mut file_diags {
                    let line_0 = diag.line.saturating_sub(1) as usize;
                    if let Some(&line_str) = lines.get(line_0) {
                        diag.col =
                            encoding_col_to_utf16(line_str, diag.col.saturating_sub(1), encoding)
                                .saturating_add(1);
                    }
                }
            }
            for diag in file_diags {
                collected.push((rel.clone(), diag));
            }
        }
        format_lsp_diagnostics(&mut collected)
    }

    /// Queries `textDocument/documentSymbol` for `path`, distinguishing missing/failing servers
    /// from an empty symbol list.
    pub async fn document_symbols_checked(
        &self,
        path: &Path,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<Vec<LspSymbol>>, String> {
        let (client, uri) = self.client_and_synced_uri_with_rev(path, &cancel).await.map(|(c, u, _, _)| (c, u))?;
        let params = json!({ "textDocument": { "uri": uri } });
        let resp = tokio::select! {
            r = client.request("textDocument/documentSymbol", params, DEFAULT_LSP_QUERY_TIMEOUT) => {
                r.map_err(|e| format!("LSP `documentSymbol` failed: {e}"))?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        let symbols = parse_document_symbols(&resp);
        Ok((!symbols.is_empty()).then_some(symbols))
    }

    /// Queries `textDocument/documentSymbol` for `path`, returning normalized hierarchical or flat
    /// symbols when an active language server supports it.
    pub async fn document_symbols(
        &self,
        path: &Path,
        cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspSymbol>> {
        self.document_symbols_checked(path, cancel).await.ok().flatten()
    }

    /// Queries `textDocument/definition` at 1-based `(line, col)` in `path`, surfacing server/timeout errors.
    pub async fn definition_checked(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<Vec<LspLocation>>, String> {
        let (client, uri) = self.client_and_synced_uri_with_rev(path, &cancel).await.map(|(c, u, _, _)| (c, u))?;
        let line_0 = line.saturating_sub(1);
        let override_text = self.buffer_override(path);
        let char_0 = convert_outgoing_position_with_override(
            path,
            override_text.as_deref().map(String::as_str),
            line_0,
            col.saturating_sub(1),
            client.position_encoding(),
        )
        .await;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line_0,
                "character": char_0,
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/definition", params, DEFAULT_LSP_QUERY_TIMEOUT) => {
                r.map_err(|e| format!("LSP `definition` failed: {e}"))?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        let mut locs = parse_lsp_locations(
            &resp,
            &self.canonical_workspace_root,
            self.raw_workspace_root.as_deref(),
        );
        normalize_lsp_locations_to_utf16_with_manager(
            &mut locs,
            client.position_encoding(),
            &self.canonical_workspace_root,
            Some(self),
        )
        .await;
        Ok((!locs.is_empty()).then_some(locs))
    }

    /// Queries `textDocument/definition` at 1-based `(line, col)` in `path`.
    pub async fn definition(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspLocation>> {
        self.definition_checked(path, line, col, cancel).await.ok().flatten()
    }

    /// Queries `textDocument/references` at 1-based `(line, col)` in `path`, surfacing server/timeout errors.
    pub async fn references_checked(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        include_declaration: bool,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<Vec<LspLocation>>, String> {
        let (client, uri) = self.client_and_synced_uri_with_rev(path, &cancel).await.map(|(c, u, _, _)| (c, u))?;
        let line_0 = line.saturating_sub(1);
        let override_text = self.buffer_override(path);
        let char_0 = convert_outgoing_position_with_override(
            path,
            override_text.as_deref().map(String::as_str),
            line_0,
            col.saturating_sub(1),
            client.position_encoding(),
        )
        .await;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line_0,
                "character": char_0,
            },
            "context": {
                "includeDeclaration": include_declaration
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/references", params, DEFAULT_LSP_QUERY_TIMEOUT) => {
                r.map_err(|e| format!("LSP `references` failed: {e}"))?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        let mut locs = parse_lsp_locations(
            &resp,
            &self.canonical_workspace_root,
            self.raw_workspace_root.as_deref(),
        );
        normalize_lsp_locations_to_utf16_with_manager(
            &mut locs,
            client.position_encoding(),
            &self.canonical_workspace_root,
            Some(self),
        )
        .await;
        Ok((!locs.is_empty()).then_some(locs))
    }

    /// Queries `textDocument/references` at 1-based `(line, col)` in `path`.
    pub async fn references(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        include_declaration: bool,
        cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspLocation>> {
        self.references_checked(path, line, col, include_declaration, cancel)
            .await
            .ok()
            .flatten()
    }

    /// Queries `textDocument/hover` at 1-based `(line, col)` in `path`, surfacing server/timeout errors.
    pub async fn hover_checked(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<String>, String> {
        let (client, uri) = self.client_and_synced_uri_with_rev(path, &cancel).await.map(|(c, u, _, _)| (c, u))?;
        let line_0 = line.saturating_sub(1);
        let override_text = self.buffer_override(path);
        let char_0 = convert_outgoing_position_with_override(
            path,
            override_text.as_deref().map(String::as_str),
            line_0,
            col.saturating_sub(1),
            client.position_encoding(),
        )
        .await;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line_0,
                "character": char_0,
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/hover", params, DEFAULT_LSP_QUERY_TIMEOUT) => {
                r.map_err(|e| format!("LSP `hover` failed: {e}"))?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        Ok(parse_lsp_hover(&resp))
    }

    /// Queries `textDocument/hover` at 1-based `(line, col)` in `path`, returning normalized
    /// markdown/plain hover text (type signatures & doc comments) when available.
    pub async fn hover(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        self.hover_checked(path, line, col, cancel).await.ok().flatten()
    }

    /// Queries `workspace/symbol`, surfacing server availability and timeout errors explicitly.
    pub async fn workspace_symbols_checked(
        &self,
        query: &str,
        hint_path: Option<&Path>,
        cancel: watch::Receiver<bool>,
    ) -> Result<Option<Vec<LspWorkspaceSymbol>>, String> {
        if *cancel.borrow() {
            return Err("cancelled".into());
        }
        if !self.is_active_async().await {
            return Err("no active LSP server available".into());
        }
        let mut clients: Vec<Arc<LspClient>> = Vec::new();
        if let Some(p) = hint_path {
            let (client, _, _, _) = self.client_and_synced_uri_with_rev(p, &cancel).await?;
            clients.push(client);
        } else {
            {
                let guard = self.clients.lock().await;
                for c in guard.values() {
                    if c.is_alive() {
                        clients.push(Arc::clone(c));
                    }
                }
            }
            if clients.is_empty() {
                let mut candidates: Vec<(String, LspServerConfig)> = Vec::new();
                for (name, cfg) in &self.configured {
                    if !cfg.disabled && !cfg.command.trim().is_empty() {
                        candidates.push((name.clone(), cfg.clone()));
                    }
                }
                if candidates.is_empty() && self.auto_detect {
                    const MARKER_EXTS: &[(&str, &str)] = &[
                        ("Cargo.toml", "rs"),
                        ("tsconfig.json", "ts"),
                        ("package.json", "ts"),
                        ("pyproject.toml", "py"),
                        ("requirements.txt", "py"),
                        ("go.mod", "go"),
                        ("compile_commands.json", "c"),
                        ("CMakeLists.txt", "c"),
                    ];
                    let root = self.canonical_workspace_root.clone();
                    let matched_exts: Vec<&'static str> = tokio::task::spawn_blocking(move || {
                        MARKER_EXTS
                            .iter()
                            .filter(|(marker, _)| root.join(marker).exists())
                            .map(|&(_, ext)| ext)
                            .collect()
                    })
                    .await
                    .unwrap_or_default();
                    let mut seen_names: HashSet<String> = HashSet::new();
                    for ext in matched_exts {
                        if let Some((name, cfg)) = self.resolve_server_for_ext_async(ext).await
                            && seen_names.insert(name.clone())
                        {
                            candidates.push((name, cfg));
                        }
                    }
                }
                let spawn_futs = candidates.into_iter().take(2).map(|(name, cfg)| {
                    let mut cancel_spawn = cancel.clone();
                    async move {
                        if *cancel_spawn.borrow() {
                            return Err("cancelled".to_string());
                        }
                        tokio::select! {
                            c = self.get_or_spawn(&name, &cfg) => Ok(c),
                            _ = wait_cancelled(&mut cancel_spawn) => Err("cancelled".to_string()),
                        }
                    }
                });
                for spawned in futures_util::future::join_all(spawn_futs).await {
                    if let Some(c) = spawned? {
                        clients.push(c);
                    }
                }
            }
        }
        if clients.is_empty() {
            return Err("no LSP server running or detected for this workspace (use `grep` instead)".into());
        }
        let query_futs = clients.into_iter().map(|client| {
            let mut cancel_rx = cancel.clone();
            async move {
                if *cancel_rx.borrow() {
                    return Err("cancelled".to_string());
                }
                let params = json!({ "query": query });
                let resp = tokio::select! {
                    r = client.request("workspace/symbol", params, DEFAULT_LSP_QUERY_TIMEOUT) => {
                        r.map_err(|e| e.to_string())
                    }
                    _ = wait_cancelled(&mut cancel_rx) => Err("cancelled".to_string()),
                };
                match resp {
                    Ok(val) => {
                        let mut syms = parse_workspace_symbols_with_raw(
                            &val,
                            &self.canonical_workspace_root,
                            self.raw_workspace_root.as_deref(),
                        );
                        normalize_workspace_symbols_to_utf16_with_manager(
                            &mut syms,
                            client.position_encoding(),
                            &self.canonical_workspace_root,
                            Some(self),
                        )
                        .await;
                        Ok(syms)
                    }
                    Err(e) => Err(e),
                }
            }
        });
        let results = futures_util::future::join_all(query_futs).await;
        if *cancel.borrow() {
            return Err("cancelled".into());
        }
        let mut out: Vec<LspWorkspaceSymbol> = Vec::new();
        let mut last_err: Option<String> = None;
        let mut any_ok = false;
        for res in results {
            match res {
                Ok(syms) => {
                    any_ok = true;
                    out.extend(syms);
                }
                Err(e) => last_err = Some(e),
            }
        }
        if !any_ok && let Some(err) = last_err {
            if err == "cancelled" {
                return Err(err);
            }
            return Err(format!("LSP `workspace/symbol` failed: {err}"));
        }
        Ok((!out.is_empty()).then_some(out))
    }

    /// Queries `workspace/symbol` across active (or project-detected) language servers.
    pub async fn workspace_symbols(
        &self,
        query: &str,
        hint_path: Option<&Path>,
        cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspWorkspaceSymbol>> {
        self.workspace_symbols_checked(query, hint_path, cancel)
            .await
            .ok()
            .flatten()
    }

    /// Requests a semantic symbol rename (`textDocument/rename`) at 1-based `(line, col)` in `path`.
    ///
    /// When the language server was just spawned and is still indexing the workspace (e.g.
    /// `rust-analyzer` running initial `cargo metadata` / crate loading), transparently waits and
    /// retries on transient cold-start errors until indexing completes.
    ///
    /// Returns `Ok(Some(edit))` when the language server produced a non-empty [`LspWorkspaceEdit`],
    /// `Ok(None)` when the server returned `null` or zero edits, or `Err(msg)` on server/protocol errors.
    pub async fn rename(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        new_name: &str,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<LspWorkspaceEdit>, String> {
        let new_name = new_name.trim();
        if new_name.is_empty() {
            return Err("`new_name` must not be empty".into());
        }
        let (client, uri, _, _) = self.client_and_synced_uri_with_rev(path, &cancel).await?;
        let encoding = client.position_encoding();
        let line_0 = line.saturating_sub(1);
        let override_text = self.buffer_override(path);
        let char_0 = convert_outgoing_position_with_override(
            path,
            override_text.as_deref().map(String::as_str),
            line_0,
            col.saturating_sub(1),
            encoding,
        )
        .await;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line_0,
                "character": char_0,
            },
            "newName": new_name,
        });

        let retry_deadline = std::time::Instant::now() + RENAME_RETRY_DEADLINE;
        let mut attempt: u32 = 0;

        loop {
            attempt += 1;
            let res = tokio::select! {
                r = client.request("textDocument/rename", params.clone(), DEFAULT_LSP_EDIT_TIMEOUT) => r,
                _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
            };
            let within_cold_start_window =
                client.shared.spawned_at.elapsed() < RENAME_COLD_START_WINDOW;
            let can_retry = attempt < RENAME_MAX_ATTEMPTS
                && std::time::Instant::now() < retry_deadline
                && client.is_alive();
            let backoff = Duration::from_millis(
                (RENAME_INITIAL_BACKOFF_MS << (attempt - 1).min(4)).min(RENAME_MAX_BACKOFF_MS),
            );
            match res {
                Ok(resp) => {
                    if !resp.is_null() {
                        let edit = parse_workspace_edit(&resp)?;
                        if !edit.is_empty() {
                            let edit = normalize_workspace_edit_to_utf16_with_manager(
                                edit,
                                encoding,
                                &self.canonical_workspace_root,
                                Some(self),
                            )
                            .await;
                            return Ok(Some(edit));
                        }
                    }
                    // On cold start while indexing is still active, a `null`/empty rename can occur
                    // transiently before the server finishes loading the workspace graph.
                    // Gate strictly on `within_cold_start_window` so background tasks (e.g.
                    // `flycheck`) hours later never retry legitimate `null` rename results.
                    if within_cold_start_window && client.has_active_progress() && can_retry {
                        client
                            .wait_for_progress_or_delay(backoff, &mut cancel)
                            .await?;
                        continue;
                    }
                    return Ok(None);
                }
                Err(err) => {
                    let msg = err.to_string();
                    let in_cold_start = within_cold_start_window || client.has_active_progress();
                    if in_cold_start && is_cold_start_retryable_rename_err(&msg) && can_retry {
                        client
                            .wait_for_progress_or_delay(backoff, &mut cancel)
                            .await?;
                        continue;
                    }
                    return Err(msg);
                }
            }
        }
    }

    /// Queries `textDocument/codeAction` for the 1-based range `(start_line, start_col)..(end_line, end_col)`
    /// in `path`, including cached diagnostics overlapping that range so quickfixes are returned.
    #[allow(clippy::too_many_arguments)]
    pub async fn code_actions(
        &self,
        path: &Path,
        start_line: u32,
        start_col: u32,
        end_line: u32,
        end_col: u32,
        only_kind: Option<&str>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Vec<LspCodeAction>, String> {
        let (client, uri, prev_rev, sent_update) =
            self.client_and_synced_uri_with_rev(path, &cancel).await?;
        // Wait briefly for `publishDiagnostics` when opening or updating a document so
        // quickfixes operate on up-to-date diagnostics.
        if sent_update || prev_rev == 0 {
            let initial_wait = self.wait.min(Duration::from_millis(800));
            if !initial_wait.is_zero() {
                client
                    .wait_for_updates(&[(uri.clone(), prev_rev)], initial_wait, cancel.clone())
                    .await;
            }
        }
        let start_line_0 = start_line.saturating_sub(1);
        let end_line_0 = end_line.max(start_line).saturating_sub(1);
        let start_char_0 = start_col.saturating_sub(1);
        let end_char_0 = if end_line_0 == start_line_0 {
            end_col.saturating_sub(1).max(start_char_0)
        } else {
            end_col.saturating_sub(1)
        };
        let encoding = client.position_encoding();
        let override_text = self.buffer_override(path);
        let (start_char_enc, end_char_enc) = convert_outgoing_range_positions_with_override(
            path,
            override_text.as_deref().map(String::as_str),
            start_line_0,
            start_char_0,
            end_line_0,
            end_char_0,
            encoding,
        )
        .await;
        let raw_diags = client.raw_diagnostics_in_range(&uri, start_line_0, end_line_0);
        let mut context = json!({ "diagnostics": raw_diags });
        if let Some(kind) = only_kind.map(str::trim).filter(|s| !s.is_empty()) {
            context["only"] = json!([kind]);
        }
        let params = json!({
            "textDocument": { "uri": uri },
            "range": {
                "start": { "line": start_line_0, "character": start_char_enc },
                "end": { "line": end_line_0, "character": end_char_enc },
            },
            "context": context,
        });
        let resp = tokio::select! {
            r = client.request("textDocument/codeAction", params, DEFAULT_LSP_EDIT_TIMEOUT) => {
                r.map_err(|e| e.to_string())?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        let mut actions = parse_code_actions(&resp)?;
        if encoding != PositionEncoding::Utf16 {
            for action in &mut actions {
                if let Some(edit) = action.edit.take() {
                    action.edit = Some(
                        normalize_workspace_edit_to_utf16_with_manager(
                            edit,
                            encoding,
                            &self.canonical_workspace_root,
                            Some(self),
                        )
                        .await,
                    );
                }
            }
        }
        Ok(actions)
    }

    /// Resolves a [`LspCodeAction`]'s [`LspWorkspaceEdit`], invoking `codeAction/resolve` lazily
    /// when the server omitted `edit` in the initial `textDocument/codeAction` response.
    pub async fn resolve_code_action(
        &self,
        path: &Path,
        action: &LspCodeAction,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<Option<LspWorkspaceEdit>, String> {
        if let Some(reason) = &action.disabled_reason {
            return Err(format!("code action `{}` is disabled: {reason}", action.title));
        }
        if let Some(err) = &action.edit_error {
            return Err(err.clone());
        }
        if let Some(edit) = &action.edit {
            return Ok((!edit.is_empty()).then(|| edit.clone()));
        }
        // Only LSP CodeAction objects (not plain Command items) can be resolved via `codeAction/resolve`.
        if !action.raw.is_object() || action.raw.get("command").is_some_and(Value::is_string) {
            return Ok(None);
        }
        let (client, _, _, _) = self.client_and_synced_uri_with_rev(path, &cancel).await?;
        let resp = tokio::select! {
            r = client.request("codeAction/resolve", action.raw.clone(), DEFAULT_LSP_EDIT_TIMEOUT) => {
                r.map_err(|e| e.to_string())?
            }
            _ = wait_cancelled(&mut cancel) => return Err("cancelled".into()),
        };
        if let Some(edit_val) = resp.get("edit").filter(|v| !v.is_null()) {
            let edit = parse_workspace_edit(edit_val)?;
            let edit = normalize_workspace_edit_to_utf16_with_manager(
                edit,
                client.position_encoding(),
                &self.canonical_workspace_root,
                Some(self),
            )
            .await;
            Ok((!edit.is_empty()).then_some(edit))
        } else {
            Ok(None)
        }
    }
}

use crate::wait_cancelled;

fn lexical_normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut stack: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => stack.push(comp),
            },
            other => stack.push(other),
        }
    }
    let mut out = PathBuf::new();
    for comp in stack {
        out.push(comp.as_os_str());
    }
    out
}

fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

/// Returns `(server, share)` (lowercased) when `path` is a Windows UNC path (`\\server\share...`,
/// `//server/share...`, `\\?\UNC\server\share...`, `\\.\UNC\server\share...`, or their forward-slash
/// equivalents), while returning `None` for local verbatim/device paths like `\\?\C:\...`.
fn unc_server_share(path: &Path) -> Option<(String, String)> {
    let raw = path.to_string_lossy();
    let lower_prefix: String = raw.chars().take(8).map(|c| c.to_ascii_lowercase()).collect();
    let rest = if lower_prefix.starts_with(r"\\?\unc\")
        || lower_prefix.starts_with(r"\\.\unc\")
        || lower_prefix.starts_with("//?/unc/")
        || lower_prefix.starts_with("//./unc/")
    {
        &raw[8..]
    } else if raw.starts_with(r"\\?\")
        || raw.starts_with(r"\\.\")
        || raw.starts_with("//?/")
        || raw.starts_with("//./")
    {
        return None;
    } else {
        raw.strip_prefix(r"\\").or_else(|| raw.strip_prefix("//"))?
    };
    let mut parts = rest.split(['\\', '/']).filter(|s| !s.is_empty());
    let server = parts.next()?.to_ascii_lowercase();
    let share = parts.next()?.to_ascii_lowercase();
    Some((server, share))
}

/// Returns `true` when `path` targets a Windows UNC share that differs from `workspace_root`'s own
/// UNC share, so we never issue blocking `canonicalize` (which triggers outbound SMB / NTLM).
pub(crate) fn is_foreign_unc_path(path: &Path, workspace_root: &Path) -> bool {
    let Some(path_unc) = unc_server_share(path) else {
        return false;
    };
    unc_server_share(workspace_root).as_ref() != Some(&path_unc)
}

fn cache_uri_key(shared: &LspShared, uri: &str, key: String) {
    let mut cache = shared
        .uri_key_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !cache.contains_key(uri) && cache.len() >= MAX_URI_KEY_CACHE_ENTRIES {
        let target_remove = cache.len() / 2;
        let mut removed = 0usize;
        cache.retain(|_, _| {
            if removed < target_remove {
                removed += 1;
                false
            } else {
                true
            }
        });
    }
    cache.insert(uri.to_string(), key);
}

fn normalize_uri_key_cached(shared: &LspShared, uri: &str) -> String {
    if let Some(cached) = shared
        .uri_key_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(uri)
        .cloned()
    {
        return cached;
    }
    // Pure lexical normalization — never blocks `reader_task` or Tokio workers on
    // `std::fs::canonicalize`. Symlinked paths synced via `sync_file` are already primed in
    // `uri_key_cache` using async `tokio::fs::canonicalize`.
    let key = if let Some(p) = file_uri_to_path(uri) {
        let normalized = lexical_normalize_path(&p);
        let stripped_norm = strip_windows_verbatim_prefix(&normalized);
        let stripped_canon = strip_windows_verbatim_prefix(&shared.canon_workspace_root);
        if normalized.starts_with(&shared.canon_workspace_root) {
            normalized.to_string_lossy().into_owned()
        } else if let Ok(rel) = stripped_norm.strip_prefix(&stripped_canon) {
            shared
                .canon_workspace_root
                .join(rel)
                .to_string_lossy()
                .into_owned()
        } else if let Some(raw_root) = shared.raw_workspace_root.as_ref()
            && let Ok(rel) = stripped_norm.strip_prefix(strip_windows_verbatim_prefix(raw_root))
        {
            shared
                .canon_workspace_root
                .join(rel)
                .to_string_lossy()
                .into_owned()
        } else {
            normalized.to_string_lossy().into_owned()
        }
    } else {
        uri.to_string()
    };
    cache_uri_key(shared, uri, key.clone());
    key
}

/// One symbol match returned by `workspace/symbol`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspWorkspaceSymbol {
    pub name: String,
    pub kind: &'static str,
    pub container: Option<String>,
    pub path: PathBuf,
    pub line: u32,
    pub col: u32,
}

/// Formats `workspace/symbol` results compactly relative to `workspace_root`.
pub fn format_lsp_workspace_symbols(
    workspace_root: &Path,
    symbols: &[LspWorkspaceSymbol],
    max_bytes: usize,
) -> String {
    let mut ws_canon: Option<PathBuf> = None;
    let mut out = String::new();
    for (idx, sym) in symbols.iter().enumerate() {
        let stripped = sym.path.strip_prefix(workspace_root).ok().or_else(|| {
            let canon = ws_canon.get_or_insert_with(|| {
                std::fs::canonicalize(workspace_root)
                    .unwrap_or_else(|_| workspace_root.to_path_buf())
            });
            sym.path.strip_prefix(canon).ok()
        });
        let rel = normalize_display_path(stripped.unwrap_or(&sym.path));
        let label = match &sym.container {
            Some(c) if !c.is_empty() => format!("{c}::{}", sym.name),
            _ => sym.name.clone(),
        };
        let line = format!("{rel}:{}:{}  {}  {label}\n", sym.line, sym.col, sym.kind);
        if !out.is_empty() && out.len() + line.len() > max_bytes {
            let remaining = symbols.len().saturating_sub(idx);
            out.push_str(&format!("... ({remaining} more workspace symbols omitted)\n"));
            break;
        }
        out.push_str(&line);
    }
    out
}

const MAX_LSP_NESTING_DEPTH: usize = 32;

/// Formats normalized [`LspSymbol`]s into a compact, token-efficient indented outline capped by
/// `byte_budget`.
pub fn format_lsp_symbols(symbols: &[LspSymbol], byte_budget: usize) -> String {
    fn write_rec(
        items: &[LspSymbol],
        depth: usize,
        budget: usize,
        out: &mut String,
        omitted: &mut usize,
    ) {
        if depth > MAX_LSP_NESTING_DEPTH {
            return;
        }
        let indent = "  ".repeat(depth.min(4));
        for sym in items {
            let range = if sym.end_line > sym.start_line {
                format!("L{}-{}", sym.start_line, sym.end_line)
            } else {
                format!("L{}", sym.start_line)
            };
            let detail = sym
                .detail
                .as_deref()
                .map(str::trim)
                .filter(|d| !d.is_empty() && d.len() <= 60)
                .map(|d| format!(" — {d}"))
                .unwrap_or_default();
            let line = format!("{indent}{range} {} {}{detail}\n", sym.kind, sym.name);
            if !out.is_empty() && out.len() + line.len() > budget {
                *omitted += 1 + count_symbols(&sym.children, depth + 1);
                continue;
            }
            out.push_str(&line);
            if !sym.children.is_empty() && depth < MAX_LSP_NESTING_DEPTH {
                write_rec(&sym.children, depth + 1, budget, out, omitted);
            }
        }
    }

    fn count_symbols(items: &[LspSymbol], depth: usize) -> usize {
        if depth > MAX_LSP_NESTING_DEPTH {
            return 0;
        }
        items
            .iter()
            .map(|s| 1 + count_symbols(&s.children, depth + 1))
            .sum()
    }

    let mut out = String::new();
    let mut omitted = 0usize;
    let body_budget = byte_budget.saturating_sub(80).max(256);
    write_rec(symbols, 0, body_budget, &mut out, &mut omitted);
    if omitted > 0 {
        out.push_str(&format!("… ({omitted} more symbol(s) omitted)\n"));
    }
    out
}

const MAX_LSP_LOCATIONS: usize = 80;

/// Formats [`LspLocation`] results with 1-line source previews (for workspace files), bounded to
/// `byte_budget` and `MAX_LSP_LOCATIONS`.
pub fn format_lsp_locations(
    workspace_root: &Path,
    locations: &[LspLocation],
    byte_budget: usize,
) -> String {
    let capped = &locations[..locations.len().min(MAX_LSP_LOCATIONS)];
    let mut needed_lines: HashMap<&str, HashSet<usize>> = HashMap::new();
    for loc in capped {
        needed_lines
            .entry(loc.path.as_str())
            .or_default()
            .insert(loc.line.saturating_sub(1) as usize);
    }

    let mut file_cache: HashMap<String, HashMap<usize, String>> = HashMap::new();
    let canon_root =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let body_budget = byte_budget.saturating_sub(96).max(256);
    let mut out = String::new();
    let mut omitted = 0usize;

    for (idx, loc) in locations.iter().enumerate() {
        if idx >= MAX_LSP_LOCATIONS {
            omitted = locations.len() - idx;
            break;
        }
        let line_idx = loc.line.saturating_sub(1) as usize;
        let preview = file_cache
            .entry(loc.path.clone())
            .or_insert_with(|| {
                let Some(wanted) = needed_lines.get(loc.path.as_str()) else {
                    return HashMap::new();
                };
                let max_line = wanted.iter().copied().max().unwrap_or(0);
                let candidate = {
                    let p = Path::new(&loc.path);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        workspace_root.join(p)
                    }
                };
                if !is_foreign_unc_path(&candidate, &canon_root)
                    && let Ok(canon) = std::fs::canonicalize(&candidate)
                    && canon.starts_with(&canon_root)
                    && let Ok(text) = crate::fs_util::read_bounded_utf8(
                        &canon,
                        MAX_LOCATION_PREVIEW_FILE_BYTES as usize,
                        false,
                    )
                {
                    let mut picked = HashMap::with_capacity(wanted.len());
                    for (i, line) in text.lines().enumerate() {
                        if wanted.contains(&i) {
                            picked.insert(i, line.to_string());
                            if picked.len() == wanted.len() {
                                break;
                            }
                        }
                        if i >= max_line {
                            break;
                        }
                    }
                    picked
                } else {
                    HashMap::new()
                }
            })
            .get(&line_idx)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                if s.chars().count() > 140 {
                    let clipped: String = s.chars().take(139).collect();
                    format!(": {clipped}…")
                } else {
                    format!(": {s}")
                }
            })
            .unwrap_or_default();

        let entry = format!("{}:{}:{}{preview}\n", loc.path, loc.line, loc.col);
        if !out.is_empty() && out.len() + entry.len() > body_budget {
            omitted = locations.len() - idx;
            break;
        }
        out.push_str(&entry);
    }
    if omitted > 0 {
        out.push_str(&format!("… ({omitted} more location(s) omitted)\n"));
    }
    out
}

/// Resolves 1-based `(line, utf16_col)` inside `text` from optional `line`, `col`, and `symbol`.
///
/// Allows models to pass `symbol` (with optional approximate `line`) instead of manually counting
/// UTF-16 column offsets. Checks exact `line` first, then nearby lines (`±5`), then full file.
pub fn resolve_symbol_position(
    text: &str,
    line: Option<u32>,
    col: Option<u32>,
    symbol: Option<&str>,
) -> Result<(u32, u32), String> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Err("file is empty".into());
    }
    let total = lines.len() as u32;
    let sym = symbol.map(str::trim).filter(|s| !s.is_empty());

    if let (Some(l), Some(c)) = (line, col) {
        if l == 0 || l > total {
            return Err(format!("line {l} is out of range (file has {total} lines)"));
        }
        let c = c.max(1);
        // When `symbol` is also provided, verify that the caller's hand-counted `col` actually
        // lands on `symbol`; if not (e.g. off-by-N column guess), fall through to exact `symbol`
        // lookup on `line` (and nearby lines) so models never fail on column counting.
        if let Some(needle) = sym {
            if col_lands_on_symbol(lines[(l - 1) as usize], c, needle) {
                return Ok((l, c));
            }
        } else {
            return Ok((l, c));
        }
    }

    if let Some(needle) = sym {
        if let Some(l) = line {
            if l == 0 || l > total {
                return Err(format!("line {l} is out of range (file has {total} lines)"));
            }
            // 1. Exact line whole-word match first.
            if let Some(c) = find_symbol_utf16_col_mode(lines[(l - 1) as usize], needle, true) {
                return Ok((l, c));
            }
            // 2. Nearby lines (±1..=±5) whole-word match to tolerate minor line-number drift
            //    without accidentally matching a substring (e.g. `foo` inside `foo_bar` on `l`).
            for delta in 1..=5u32 {
                if let Some(prev) = l.checked_sub(delta).filter(|&p| p >= 1)
                    && let Some(c) =
                        find_symbol_utf16_col_mode(lines[(prev - 1) as usize], needle, true)
                {
                    return Ok((prev, c));
                }
                let next = l.saturating_add(delta);
                if next <= total
                    && let Some(c) =
                        find_symbol_utf16_col_mode(lines[(next - 1) as usize], needle, true)
                {
                    return Ok((next, c));
                }
            }
        }
        // 3. Full-file whole-word scan before any substring fallback so `foo_bar` never beats
        //    an actual whole-word `fn foo()` elsewhere in the file.
        for (idx, line_text) in lines.iter().enumerate() {
            if let Some(c) = find_symbol_utf16_col_mode(line_text, needle, true) {
                return Ok(((idx + 1) as u32, c));
            }
        }
        // 4. Local substring fallback on `line` and `line ± 1..=±5` when no whole-word match exists.
        if let Some(l) = line {
            if let Some(c) = find_symbol_utf16_col_mode(lines[(l - 1) as usize], needle, false) {
                return Ok((l, c));
            }
            for delta in 1..=5u32 {
                if let Some(prev) = l.checked_sub(delta).filter(|&p| p >= 1)
                    && let Some(c) =
                        find_symbol_utf16_col_mode(lines[(prev - 1) as usize], needle, false)
                {
                    return Ok((prev, c));
                }
                let next = l.saturating_add(delta);
                if next <= total
                    && let Some(c) =
                        find_symbol_utf16_col_mode(lines[(next - 1) as usize], needle, false)
                {
                    return Ok((next, c));
                }
            }
        }
        // 5. Full-file substring fallback.
        for (idx, line_text) in lines.iter().enumerate() {
            if let Some(c) = find_symbol_utf16_col_mode(line_text, needle, false) {
                return Ok(((idx + 1) as u32, c));
            }
        }
        return Err(format!("symbol `{needle}` not found in file"));
    }

    if let Some(l) = line {
        if l == 0 || l > total {
            return Err(format!("line {l} is out of range (file has {total} lines)"));
        }
        let line_text = lines[(l - 1) as usize];
        let first_non_ws = line_text
            .char_indices()
            .find(|(_, ch)| !ch.is_whitespace())
            .map(|(byte_idx, _)| line_text[..byte_idx].encode_utf16().count() as u32 + 1)
            .unwrap_or(1);
        return Ok((l, first_non_ws));
    }

    Err("provide `line` (and optional `col`/`symbol`) or `symbol`".into())
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn col_lands_on_symbol(line_text: &str, col_1based: u32, symbol: &str) -> bool {
    let target_u16 = col_1based.saturating_sub(1) as usize;
    let mut u16_pos = 0usize;
    let mut target_byte = None;
    for (byte_idx, ch) in line_text.char_indices() {
        if u16_pos == target_u16 {
            target_byte = Some(byte_idx);
            break;
        }
        u16_pos += ch.len_utf16();
        if u16_pos > target_u16 {
            // Column falls in the middle of a UTF-16 surrogate pair; let caller snap to exact UTF-16 offset.
            return false;
        }
    }
    let Some(byte_idx) = target_byte else {
        return false;
    };
    let mut start = 0usize;
    while let Some(rel) = line_text[start..].find(symbol) {
        let abs = start + rel;
        let end = abs + symbol.len();
        if byte_idx >= abs && byte_idx < end {
            return true;
        }
        let step = line_text[abs..].chars().next().map_or(1, char::len_utf8);
        start = abs + step;
    }
    false
}

fn find_symbol_utf16_col_mode(line_text: &str, symbol: &str, whole_word_only: bool) -> Option<u32> {
    let mut start = 0usize;
    while let Some(rel) = line_text[start..].find(symbol) {
        let abs = start + rel;
        let end = abs + symbol.len();
        if !whole_word_only {
            return Some(line_text[..abs].encode_utf16().count() as u32 + 1);
        }
        let left_ok = line_text[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let right_ok = line_text[end..]
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c));
        if left_ok && right_ok {
            return Some(line_text[..abs].encode_utf16().count() as u32 + 1);
        }
        let step = line_text[abs..]
            .chars()
            .next()
            .map_or(1, char::len_utf8);
        start = abs + step;
    }
    None
}

fn parse_lsp_hover(val: &Value) -> Option<String> {
    let contents = val.get("contents")?;
    let mut parts: Vec<String> = Vec::new();

    fn collect(item: &Value, depth: usize, out: &mut Vec<String>) {
        if depth > MAX_LSP_NESTING_DEPTH {
            return;
        }
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        } else if let Some(arr) = item.as_array() {
            for elem in arr {
                collect(elem, depth + 1, out);
            }
        } else if let Some(obj) = item.as_object()
            && let Some(val_str) = obj.get("value").and_then(Value::as_str)
        {
            let trimmed = val_str.trim();
            if !trimmed.is_empty() {
                if let Some(lang) = obj.get("language").and_then(Value::as_str)
                    && !lang.is_empty()
                {
                    out.push(format!("```{lang}\n{trimmed}\n```"));
                } else {
                    out.push(trimmed.to_string());
                }
            }
        }
    }

    collect(contents, 0, &mut parts);
    let joined = parts.join("\n\n");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Built-in default stdio LSP server lookup by file extension (checks PATH via `which`-style scan).
pub fn builtin_lsp_for_extension(ext: &str) -> Option<(String, LspServerConfig)> {
    builtin_lsp_for_extension_with(ext, command_in_path)
}

fn builtin_lsp_for_extension_with(
    ext: &str,
    resolve_cmd: impl FnMut(&str) -> Option<PathBuf>,
) -> Option<(String, LspServerConfig)> {
    builtin_lsp_for_extension_filtered(ext, resolve_cmd, |_| false)
}

type BuiltinLspCandidate = (&'static str, &'static str, &'static [&'static str], &'static [&'static str]);

fn builtin_candidates_for_ext(ext: &str) -> &'static [BuiltinLspCandidate] {
    match ext {
        "rs" => &[("rust-analyzer", "rust-analyzer", &[], &["rs"])],
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs" => &[(
            "typescript-language-server",
            "typescript-language-server",
            &["--stdio"],
            &["ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs"],
        )],
        "py" | "pyi" => &[
            ("pyright", "pyright-langserver", &["--stdio"], &["py", "pyi"]),
            ("ruff", "ruff", &["server"], &["py", "pyi"]),
        ],
        "go" => &[("gopls", "gopls", &[], &["go"])],
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => &[(
            "clangd",
            "clangd",
            &[],
            &["c", "cc", "cpp", "cxx", "h", "hpp"],
        )],
        _ => &[],
    }
}

fn builtin_lsp_for_extension_filtered(
    ext: &str,
    mut resolve_cmd: impl FnMut(&str) -> Option<PathBuf>,
    mut is_disabled: impl FnMut(&str) -> bool,
) -> Option<(String, LspServerConfig)> {
    for (name, bin, args, exts) in builtin_candidates_for_ext(ext) {
        if is_disabled(name) {
            continue;
        }
        if let Some(resolved) = resolve_cmd(bin) {
            return Some((
                (*name).to_string(),
                LspServerConfig {
                    command: resolved.to_string_lossy().into_owned(),
                    args: args.iter().map(|s| (*s).to_string()).collect(),
                    extensions: exts.iter().map(|s| (*s).to_string()).collect(),
                    env: BTreeMap::new(),
                    disabled: false,
                },
            ));
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn command_in_path_env_for_platform(
    bin: &str,
    path_var: &std::ffi::OsStr,
    windows: bool,
) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_var) {
        if !dir.is_absolute() {
            continue;
        }
        if windows {
            // On Windows, `npm install -g` creates both an extensionless POSIX `#!/bin/sh` shim
            // (e.g. `typescript-language-server`) and a `.cmd` wrapper. Prefer explicit extensions
            // when `bin` has one; otherwise probe standard executable extensions so we never try
            // to spawn a POSIX shell shim via Win32 `CreateProcess`.
            if Path::new(bin).extension().is_some() {
                let full = dir.join(bin);
                if std::fs::metadata(&full).is_ok_and(|m| m.is_file()) {
                    return Some(full);
                }
            } else {
                for ext in ["exe", "cmd", "bat", "com"] {
                    let cand = dir.join(format!("{bin}.{ext}"));
                    if std::fs::metadata(&cand).is_ok_and(|m| m.is_file()) {
                        return Some(cand);
                    }
                }
            }
        } else {
            let full = dir.join(bin);
            if is_executable_file(&full) {
                return Some(full);
            }
        }
    }
    None
}

fn command_in_path_env(bin: &str, path_var: &std::ffi::OsStr) -> Option<PathBuf> {
    command_in_path_env_for_platform(bin, path_var, cfg!(windows))
}

fn command_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    command_in_path_env(bin, &path_var)
}

/// Converts a filesystem path into an RFC 8089 `file://` URI suitable for LSP `DocumentUri`.
pub fn path_to_file_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    // Strip Windows verbatim prefixes (`\\?\UNC\server\share` / `\\?\C:\...`) returned by `canonicalize()`.
    let (is_unc, stripped) = if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        (true, rest)
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        (false, rest)
    } else if let Some(rest) = raw.strip_prefix(r"\\") {
        (true, rest)
    } else {
        (false, raw.as_ref())
    };
    let normalized = if cfg!(windows) || is_unc || raw.starts_with(r"\\?\") {
        std::borrow::Cow::Owned(stripped.replace('\\', "/"))
    } else {
        std::borrow::Cow::Borrowed(stripped)
    };
    let mut encoded = String::with_capacity(normalized.len() + 8);
    encoded.push_str("file://");
    if !is_unc && !normalized.starts_with('/') {
        encoded.push('/');
    }
    for byte in normalized.bytes() {
        let keep = byte.is_ascii_alphanumeric()
            || matches!(byte, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if keep {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn percent_decode_utf8(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            decoded.push(val);
            i += 3;
            continue;
        }
        decoded.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(decoded).ok()
}

/// Converts a `file://` URI back into a local [`PathBuf`], decoding `%XX` sequences.
pub fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    // Strip optional query/fragment suffixes.
    let rest = rest.split(['?', '#']).next().unwrap_or(rest);
    // Split authority and path: accept empty authority (`file:///...`), `localhost`, and on
    // Windows both 2-slash (`file://server/share/...`) and RFC 8089 4-slash
    // (`file:////server/share/...`) UNC URIs.
    #[allow(unused_variables)]
    let (unc_host, path_part): (Option<&str>, &str) = if let Some(after_two) = rest.strip_prefix("//") {
        #[cfg(windows)]
        {
            let slash = after_two.find('/')?;
            let host = &after_two[..slash];
            if host.is_empty() {
                return None;
            }
            (Some(host), &after_two[slash..])
        }
        #[cfg(not(windows))]
        {
            let _ = after_two;
            (None, rest)
        }
    } else if rest.starts_with('/') {
        (None, rest)
    } else {
        let slash = rest.find('/')?;
        let authority = &rest[..slash];
        if authority.eq_ignore_ascii_case("localhost") {
            (None, &rest[slash..])
        } else {
            #[cfg(windows)]
            {
                if authority.is_empty() {
                    return None;
                }
                (Some(authority), &rest[slash..])
            }
            #[cfg(not(windows))]
            {
                return None;
            }
        }
    };
    let path_str = percent_decode_utf8(path_part)?;
    #[cfg(windows)]
    let path_str = if let Some(host) = unc_host {
        let decoded_host = percent_decode_utf8(host)?;
        format!(r"\\{}{}", decoded_host, path_str.replace('/', "\\"))
    } else if path_str.len() >= 3
        && path_str.as_bytes()[0] == b'/'
        && path_str.as_bytes()[1].is_ascii_alphabetic()
        && path_str.as_bytes()[2] == b':'
    {
        let drive_path = path_str[1..].replace('/', "\\");
        if drive_path.len() == 2 {
            format!("{drive_path}\\")
        } else {
            drive_path
        }
    } else {
        path_str
    };
    Some(PathBuf::from(path_str))
}

fn lsp_symbol_kind_label(kind: u64) -> &'static str {
    match kind {
        1 => "file",
        2 => "mod",
        3 => "namespace",
        4 => "package",
        5 => "class",
        6 => "method",
        7 => "prop",
        8 => "field",
        9 => "ctor",
        10 => "enum",
        11 => "interface",
        12 => "fn",
        13 => "var",
        14 => "const",
        15 => "str",
        16 => "num",
        17 => "bool",
        18 => "array",
        19 => "obj",
        20 => "key",
        21 => "null",
        22 => "variant",
        23 => "struct",
        24 => "event",
        25 => "op",
        26 => "type",
        _ => "sym",
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_workspace_symbols(val: &Value, workspace_root: &Path) -> Vec<LspWorkspaceSymbol> {
    parse_workspace_symbols_with_raw(val, workspace_root, None)
}

fn parse_workspace_symbols_with_raw(
    val: &Value,
    workspace_root: &Path,
    raw_workspace_root: Option<&Path>,
) -> Vec<LspWorkspaceSymbol> {
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let norm_root = lexical_normalize_path(workspace_root);
    let stripped_root = strip_windows_verbatim_prefix(&norm_root);
    let stripped_raw = raw_workspace_root.map(strip_windows_verbatim_prefix);
    let mut uri_memo: HashMap<String, Option<PathBuf>> = HashMap::new();
    let mut out = Vec::new();
    for item in arr.iter().take(200) {
        let Some(name) = item.get("name").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let Some(loc) = item.get("location") else {
            continue;
        };
        let Some(uri) = loc.get("uri").and_then(Value::as_str) else {
            continue;
        };
        let canon_opt = if let Some(cached) = uri_memo.get(uri) {
            cached.clone()
        } else {
            let resolved = file_uri_to_path(uri).and_then(|path| {
                if is_foreign_unc_path(&path, &norm_root) {
                    return None;
                }
                let normalized = lexical_normalize_path(&path);
                if normalized
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    return None;
                }
                let mapped = if normalized.starts_with(&norm_root) {
                    normalized
                } else {
                    let stripped_norm = strip_windows_verbatim_prefix(&normalized);
                    if let Ok(rel) = stripped_norm.strip_prefix(&stripped_root) {
                        norm_root.join(rel)
                    } else if let Some(ref raw) = stripped_raw
                        && let Ok(rel) = stripped_norm.strip_prefix(raw)
                    {
                        norm_root.join(rel)
                    } else {
                        return None;
                    }
                };
                mapped.starts_with(&norm_root).then_some(mapped)
            });
            uri_memo.insert(uri.to_string(), resolved.clone());
            resolved
        };
        let Some(canon) = canon_opt else {
            continue;
        };
        let start = loc.get("range").and_then(|r| r.get("start"));
        let line = start
            .and_then(|s| s.get("line"))
            .and_then(Value::as_u64)
            .map_or(1, |n| u32::try_from(n).unwrap_or(u32::MAX).saturating_add(1));
        let col = start
            .and_then(|s| s.get("character"))
            .and_then(Value::as_u64)
            .map_or(1, |n| u32::try_from(n).unwrap_or(u32::MAX).saturating_add(1));
        let kind = item
            .get("kind")
            .and_then(Value::as_u64)
            .map_or("sym", lsp_symbol_kind_label);
        let container = item
            .get("containerName")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        out.push(LspWorkspaceSymbol {
            name: name.to_string(),
            kind,
            container,
            path: canon,
            line,
            col,
        });
    }
    out
}

fn parse_document_symbols(val: &Value) -> Vec<LspSymbol> {
    fn parse_one(item: &Value, depth: usize) -> Option<LspSymbol> {
        if depth > MAX_LSP_NESTING_DEPTH {
            return None;
        }
        let name = item["name"].as_str()?.trim();
        if name.is_empty() {
            return None;
        }
        let kind = lsp_symbol_kind_label(item["kind"].as_u64().unwrap_or(0)).to_string();
        let detail = item["detail"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        // Hierarchical `DocumentSymbol` has `range` + optional `children`;
        // flat `SymbolInformation` has `location.range`.
        let range = item
            .get("range")
            .or_else(|| item.get("location").and_then(|l| l.get("range")))?;
        let start_line = u32::try_from(range["start"]["line"].as_u64().unwrap_or(0))
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let end_line = u32::try_from(
            range["end"]["line"]
                .as_u64()
                .unwrap_or(start_line.saturating_sub(1) as u64),
        )
        .unwrap_or(u32::MAX)
        .saturating_add(1);
        let children = if depth < MAX_LSP_NESTING_DEPTH {
            item.get("children")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|child| parse_one(child, depth + 1))
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        Some(LspSymbol {
            name: name.to_string(),
            kind,
            start_line,
            end_line: end_line.max(start_line),
            detail,
            children,
        })
    }

    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    arr.iter().filter_map(|item| parse_one(item, 0)).collect()
}

fn parse_lsp_locations(
    val: &Value,
    canonical_workspace_root: &Path,
    raw_workspace_root: Option<&Path>,
) -> Vec<LspLocation> {
    fn parse_one(
        item: &Value,
        canonical_workspace_root: &Path,
        raw_workspace_root: Option<&Path>,
        uri_memo: &mut HashMap<String, String>,
    ) -> Option<LspLocation> {
        // Supports both `Location` (`uri` + `range`) and `LocationLink` (`targetUri` + `targetSelectionRange`/`targetRange`).
        let uri = item["uri"]
            .as_str()
            .or_else(|| item["targetUri"].as_str())?;
        let range = item
            .get("range")
            .or_else(|| item.get("targetSelectionRange"))
            .or_else(|| item.get("targetRange"))?;
        let start = &range["start"];
        let line = u32::try_from(start["line"].as_u64().unwrap_or(0))
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let col = u32::try_from(start["character"].as_u64().unwrap_or(0))
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let path = if let Some(cached) = uri_memo.get(uri) {
            cached.clone()
        } else {
            let computed = file_uri_to_path(uri)
                .map(|p| display_rel_path_cached(canonical_workspace_root, raw_workspace_root, &p))
                .unwrap_or_else(|| uri.to_string());
            uri_memo.insert(uri.to_string(), computed.clone());
            computed
        };
        Some(LspLocation { path, line, col })
    }

    let mut uri_memo: HashMap<String, String> = HashMap::new();
    if let Some(arr) = val.as_array() {
        arr.iter()
            .filter_map(|item| {
                parse_one(
                    item,
                    canonical_workspace_root,
                    raw_workspace_root,
                    &mut uri_memo,
                )
            })
            .collect()
    } else if val.is_object() {
        parse_one(
            val,
            canonical_workspace_root,
            raw_workspace_root,
            &mut uri_memo,
        )
        .into_iter()
        .collect()
    } else {
        Vec::new()
    }
}

fn language_id_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "rs" => "rust",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "typescriptreact",
        "js" | "mjs" | "cjs" => "javascript",
        "jsx" => "javascriptreact",
        "py" | "pyi" => "python",
        "go" => "go",
        "c" | "h" => "c",
        "cc" | "cpp" | "cxx" | "hpp" => "cpp",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        _ => "plaintext",
    }
}

fn normalize_display_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw.into_owned()
    };
    stripped.replace('\\', "/")
}

fn display_rel_path_cached(canon_root: &Path, raw_root: Option<&Path>, path: &Path) -> String {
    let normalized = lexical_normalize_path(path);
    if let Ok(rel) = normalized.strip_prefix(canon_root) {
        return normalize_display_path(rel);
    }
    let stripped_norm = strip_windows_verbatim_prefix(&normalized);
    let stripped_canon = strip_windows_verbatim_prefix(canon_root);
    if let Ok(rel) = stripped_norm.strip_prefix(&stripped_canon) {
        return normalize_display_path(rel);
    }
    if let Some(raw) = raw_root {
        if let Ok(rel) = normalized.strip_prefix(raw) {
            return normalize_display_path(rel);
        }
        let stripped_raw = strip_windows_verbatim_prefix(raw);
        if let Ok(rel) = stripped_norm.strip_prefix(&stripped_raw) {
            return normalize_display_path(rel);
        }
    }
    normalize_display_path(&normalized)
}

fn parse_lsp_diagnostics(val: &Value) -> Vec<LspDiagnostic> {
    let Some(items) = val.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .take(MAX_CACHED_DIAGNOSTIC_ITEMS * 4)
        .filter_map(|item| {
            let message = item["message"].as_str()?.trim();
            if message.is_empty() {
                return None;
            }
            let start = &item["range"]["start"];
            let line = u32::try_from(start["line"].as_u64().unwrap_or(0))
                .unwrap_or(u32::MAX)
                .saturating_add(1);
            let col = u32::try_from(start["character"].as_u64().unwrap_or(0))
                .unwrap_or(u32::MAX)
                .saturating_add(1);
            let severity = item["severity"].as_u64().unwrap_or(1).clamp(1, 4) as u8;
            let code = match item.get("code") {
                Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
                Some(Value::Number(n)) => Some(n.to_string()),
                _ => None,
            };
            // Collapse multiline diagnostic messages onto one concise line.
            let first_line = message
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" — ");
            Some(LspDiagnostic {
                line,
                col,
                severity,
                code,
                message: first_line,
            })
        })
        .take(MAX_CACHED_DIAGNOSTIC_ITEMS)
        .collect()
}

fn format_lsp_diagnostics(items: &mut [(String, LspDiagnostic)]) -> Option<String> {
    if items.is_empty() {
        return None;
    }
    // Sort errors before warnings, then by path and line/column.
    items.sort_by(|(pa, da), (pb, db)| {
        (da.severity, pa.as_str(), da.line, da.col).cmp(&(db.severity, pb.as_str(), db.line, db.col))
    });
    let total = items.len();
    let mut out = String::from("\n\n[LSP diagnostics]\n");
    let mut shown = 0usize;
    for (path, d) in items.iter().take(MAX_REPORTED_DIAGNOSTICS) {
        let code_part = d
            .code
            .as_deref()
            .map(|c| format!("[{c}]"))
            .unwrap_or_default();
        let line = format!(
            "{path}:{}:{} {}{}: {}\n",
            d.line,
            d.col,
            d.severity_label(),
            code_part,
            d.message
        );
        if out.len() + line.len() > MAX_FORMATTED_CHARS && shown > 0 {
            break;
        }
        out.push_str(&line);
        shown += 1;
    }
    if total > shown {
        out.push_str(&format!("… ({} more diagnostic(s) omitted)\n", total - shown));
    }
    Some(out.trim_end().to_string())
}

fn encode_lsp_frame(value: &Value) -> anyhow::Result<Vec<u8>> {
    let payload = serde_json::to_vec(value)?;
    let header = format!("Content-Length: {}\r\n\r\n", payload.len());
    let mut frame = Vec::with_capacity(header.len() + payload.len());
    frame.extend_from_slice(header.as_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

async fn send_lsp_message(writer_tx: &mpsc::Sender<Vec<u8>>, value: &Value) -> anyhow::Result<()> {
    let frame = encode_lsp_frame(value)?;
    match tokio::time::timeout(LSP_WRITE_TIMEOUT, writer_tx.send(frame)).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(_)) => bail!("LSP writer channel closed"),
        Err(_) => bail!(
            "LSP write queue timed out after {}ms",
            LSP_WRITE_TIMEOUT.as_millis()
        ),
    }
}

const MAX_LSP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_LSP_HEADERS_PER_FRAME: usize = 64;
const MAX_LSP_LEADING_BLANK_LINES: usize = 64;
const INITIAL_LSP_BODY_CAP: usize = 64 * 1024;

async fn read_lsp_header_line<R>(reader: &mut BufReader<R>) -> anyhow::Result<Option<Vec<u8>>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            return Ok(Some(buf));
        }
        if let Some(nl) = available.iter().position(|&b| b == b'\n') {
            if buf.len().saturating_add(nl) > MAX_LSP_HEADER_LINE_BYTES {
                bail!("LSP header line exceeded {MAX_LSP_HEADER_LINE_BYTES} bytes");
            }
            buf.extend_from_slice(&available[..nl]);
            reader.consume(nl + 1);
            return Ok(Some(buf));
        }
        let len = available.len();
        if buf.len().saturating_add(len) > MAX_LSP_HEADER_LINE_BYTES {
            bail!("LSP header line exceeded {MAX_LSP_HEADER_LINE_BYTES} bytes");
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
}

async fn read_lsp_message<R>(reader: &mut BufReader<R>) -> anyhow::Result<Option<Value>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut content_length: Option<usize> = None;
    let mut header_count = 0usize;
    let mut blank_lines = 0usize;
    loop {
        let Some(raw) = read_lsp_header_line(reader).await? else {
            return Ok(None);
        };
        let line = String::from_utf8_lossy(&raw);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            if header_count > 0 {
                bail!("LSP header block missing valid Content-Length");
            }
            blank_lines += 1;
            if blank_lines > MAX_LSP_LEADING_BLANK_LINES {
                bail!("LSP stream exceeded {MAX_LSP_LEADING_BLANK_LINES} leading blank lines");
            }
            continue;
        }
        header_count += 1;
        if header_count > MAX_LSP_HEADERS_PER_FRAME {
            bail!("LSP frame exceeded {MAX_LSP_HEADERS_PER_FRAME} headers");
        }
        if let Some((key, val)) = trimmed.split_once(':')
            && key.trim().eq_ignore_ascii_case("Content-Length")
        {
            let parsed = val
                .trim()
                .parse::<usize>()
                .context("invalid Content-Length header in LSP frame")?;
            if let Some(prev) = content_length
                && prev != parsed
            {
                bail!("conflicting duplicate Content-Length headers in LSP frame ({prev} vs {parsed})");
            }
            content_length = Some(parsed);
        }
    }
    let len = content_length.context("missing Content-Length header in LSP frame")?;
    if len > MAX_LSP_FRAME_BYTES {
        bail!("LSP frame too large ({len} bytes; max {MAX_LSP_FRAME_BYTES})");
    }
    // Read payload incrementally instead of eagerly zero-allocating up to 64 MiB on an unverified
    // Content-Length header.
    let mut body = Vec::with_capacity(len.min(INITIAL_LSP_BODY_CAP));
    let n = reader.take(len as u64).read_to_end(&mut body).await?;
    if n < len {
        bail!("unexpected EOF reading LSP frame body (expected {len} bytes, got {n})");
    }
    let parsed: Value = serde_json::from_slice(&body).context("invalid JSON in LSP body")?;
    Ok(Some(parsed))
}

/// Extracts the normalized lowercase `"op"` (or `"action"` alias) from raw `lsp` tool JSON arguments.
pub fn lsp_op_from_args(raw_args: &str) -> Option<String> {
    let parsed = crate::wire::parse_tool_args_object(raw_args)?;
    parsed
        .get("op")
        .or_else(|| parsed.get("action"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

/// Returns `true` when an `lsp` tool call's arguments request a workspace-mutating operation
/// (`rename`, or `code_action` with a truthy/non-empty `apply` selector).
pub fn is_lsp_mutating_args(raw_args: &str) -> bool {
    let Some(parsed) = crate::wire::parse_tool_args_object(raw_args) else {
        return false;
    };
    let op = parsed
        .get("op")
        .or_else(|| parsed.get("action"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match op.as_str() {
        "rename" => true,
        "code_action" | "code_actions" | "fix" => match parsed.get("apply") {
            Some(Value::Bool(true)) => true,
            Some(Value::Number(_)) => true,
            Some(Value::String(s)) => !s.trim().is_empty(),
            _ => false,
        },
        _ => false,
    }
}

/// Parses an LSP `WorkspaceEdit` JSON value (`documentChanges` preferred over `changes`).
pub fn parse_workspace_edit(val: &Value) -> Result<LspWorkspaceEdit, String> {
    let Some(obj) = val.as_object() else {
        return Err("LSP returned malformed WorkspaceEdit (expected object)".into());
    };
    let mut files: Vec<(PathBuf, Vec<LspTextEdit>)> = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();
    let mut total_edits: usize = 0;

    if let Some(doc_changes) = obj
        .get("documentChanges")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        for item in doc_changes {
            if let Some(kind) = item.get("kind").and_then(Value::as_str) {
                return Err(format!(
                    "LSP returned unsupported resource operation `{kind}`; apply file creation/rename/deletion manually"
                ));
            }
            let uri = item
                .pointer("/textDocument/uri")
                .and_then(Value::as_str)
                .ok_or_else(|| "LSP `documentChanges` entry missing `textDocument.uri`".to_string())?;
            let path = file_uri_to_path(uri)
                .ok_or_else(|| format!("LSP `documentChanges` contained invalid file URI `{uri}`"))?;
            let raw_edits = item
                .get("edits")
                .and_then(Value::as_array)
                .ok_or_else(|| "LSP `documentChanges` entry missing `edits` array".to_string())?;
            if raw_edits.is_empty() {
                continue;
            }
            if !seen_files.contains(&path) && seen_files.len() >= MAX_LSP_WORKSPACE_EDIT_FILES {
                return Err(format!(
                    "LSP WorkspaceEdit exceeded maximum of {MAX_LSP_WORKSPACE_EDIT_FILES} files"
                ));
            }
            if total_edits.saturating_add(raw_edits.len()) > MAX_LSP_WORKSPACE_TEXT_EDITS {
                return Err(format!(
                    "LSP WorkspaceEdit exceeded maximum of {MAX_LSP_WORKSPACE_TEXT_EDITS} text edits"
                ));
            }
            let edits = parse_lsp_text_edits(raw_edits)?;
            seen_files.insert(path.clone());
            total_edits = total_edits.saturating_add(edits.len());
            files.push((path, edits));
        }
        return Ok(LspWorkspaceEdit::new(files));
    }

    if let Some(changes) = obj.get("changes").and_then(Value::as_object) {
        let mut keys: Vec<&String> = changes.keys().collect();
        keys.sort();
        for uri in keys {
            let Some(raw_edits) = changes.get(uri).and_then(Value::as_array) else {
                continue;
            };
            if raw_edits.is_empty() {
                continue;
            }
            let path = file_uri_to_path(uri)
                .ok_or_else(|| format!("LSP `changes` contained invalid file URI `{uri}`"))?;
            if !seen_files.contains(&path) && seen_files.len() >= MAX_LSP_WORKSPACE_EDIT_FILES {
                return Err(format!(
                    "LSP WorkspaceEdit exceeded maximum of {MAX_LSP_WORKSPACE_EDIT_FILES} files"
                ));
            }
            if total_edits.saturating_add(raw_edits.len()) > MAX_LSP_WORKSPACE_TEXT_EDITS {
                return Err(format!(
                    "LSP WorkspaceEdit exceeded maximum of {MAX_LSP_WORKSPACE_TEXT_EDITS} text edits"
                ));
            }
            let edits = parse_lsp_text_edits(raw_edits)?;
            seen_files.insert(path.clone());
            total_edits = total_edits.saturating_add(edits.len());
            files.push((path, edits));
        }
    }

    Ok(LspWorkspaceEdit::new(files))
}

fn parse_lsp_text_edits(arr: &[Value]) -> Result<Vec<LspTextEdit>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let range = item
            .get("range")
            .ok_or_else(|| "LSP TextEdit missing `range`".to_string())?;
        let start = range
            .get("start")
            .ok_or_else(|| "LSP TextEdit range missing `start`".to_string())?;
        let end = range
            .get("end")
            .ok_or_else(|| "LSP TextEdit range missing `end`".to_string())?;
        let start_line = start
            .get("line")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "LSP TextEdit missing valid `range.start.line`".to_string())?;
        let start_char = start
            .get("character")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "LSP TextEdit missing valid `range.start.character`".to_string())?;
        let end_line = end
            .get("line")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "LSP TextEdit missing valid `range.end.line`".to_string())?;
        let end_char = end
            .get("character")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "LSP TextEdit missing valid `range.end.character`".to_string())?;
        let new_text = item
            .get("newText")
            .and_then(Value::as_str)
            .ok_or_else(|| "LSP TextEdit missing `newText`".to_string())?
            .to_string();
        out.push(LspTextEdit {
            start_line,
            start_char,
            end_line,
            end_char,
            new_text,
        });
    }
    Ok(out)
}

fn parse_code_actions(val: &Value) -> Result<Vec<LspCodeAction>, String> {
    if val.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = val.as_array() else {
        return Err("LSP returned malformed codeAction response (expected array)".into());
    };
    let mut actions = Vec::new();
    for item in arr.iter().take(64) {
        let Some(title) = item.get("title").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if title.is_empty() {
            continue;
        }
        let kind = item
            .get("kind")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let is_preferred = item
            .get("isPreferred")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let disabled_reason = item
            .pointer("/disabled/reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let has_command = item.get("command").is_some_and(|v| !v.is_null());
        let (edit, edit_error) = match item.get("edit").filter(|v| !v.is_null()) {
            Some(edit_val) => match parse_workspace_edit(edit_val) {
                Ok(parsed) => (Some(parsed), None),
                Err(err) => (None, Some(err)),
            },
            None => (None, None),
        };
        actions.push(LspCodeAction {
            title: title.to_string(),
            kind,
            is_preferred,
            disabled_reason,
            edit,
            has_command,
            edit_error,
            raw: item.clone(),
        });
    }
    Ok(actions)
}

fn line_str_at(text: &str, line_0: u32) -> Option<&str> {
    text.split('\n')
        .nth(line_0 as usize)
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
}

fn utf16_col_to_encoding(line: &str, utf16_col: u32, encoding: PositionEncoding) -> u32 {
    match encoding {
        PositionEncoding::Utf16 => utf16_col,
        PositionEncoding::Utf8 => {
            let mut u16_acc = 0u32;
            for (byte_idx, ch) in line.char_indices() {
                if u16_acc >= utf16_col {
                    return u32::try_from(byte_idx).unwrap_or(u32::MAX);
                }
                u16_acc = u16_acc.saturating_add(ch.len_utf16() as u32);
            }
            u32::try_from(line.len()).unwrap_or(u32::MAX)
        }
        PositionEncoding::Utf32 => {
            let mut u16_acc = 0u32;
            let mut u32_acc = 0u32;
            for ch in line.chars() {
                if u16_acc >= utf16_col {
                    return u32_acc;
                }
                u16_acc = u16_acc.saturating_add(ch.len_utf16() as u32);
                u32_acc = u32_acc.saturating_add(1);
            }
            u32_acc
        }
    }
}

fn encoding_col_to_utf16(line: &str, col: u32, encoding: PositionEncoding) -> u32 {
    match encoding {
        PositionEncoding::Utf16 => col,
        PositionEncoding::Utf8 => {
            let target = col as usize;
            let mut u16_acc = 0u32;
            for (byte_idx, ch) in line.char_indices() {
                if byte_idx >= target {
                    return u16_acc;
                }
                u16_acc = u16_acc.saturating_add(ch.len_utf16() as u32);
            }
            u16_acc
        }
        PositionEncoding::Utf32 => {
            let mut u16_acc = 0u32;
            for ch in line.chars().take(col as usize) {
                u16_acc = u16_acc.saturating_add(ch.len_utf16() as u32);
            }
            u16_acc
        }
    }
}

async fn read_file_utf8_for_encoding(path: &Path) -> Option<String> {
    let path_owned = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        crate::fs_util::read_bounded_utf8(&path_owned, MAX_LSP_SYNC_FILE_BYTES as usize, false).ok()
    })
    .await
    .ok()
    .flatten()
}

async fn convert_outgoing_position_with_override(
    path: &Path,
    override_text: Option<&str>,
    line_0: u32,
    utf16_char_0: u32,
    encoding: PositionEncoding,
) -> u32 {
    if encoding == PositionEncoding::Utf16 {
        return utf16_char_0;
    }
    let disk_text;
    let text = if let Some(ov) = override_text {
        ov
    } else {
        let Some(loaded) = read_file_utf8_for_encoding(path).await else {
            return utf16_char_0;
        };
        disk_text = loaded;
        &disk_text
    };
    line_str_at(text, line_0)
        .map(|l| utf16_col_to_encoding(l, utf16_char_0, encoding))
        .unwrap_or(utf16_char_0)
}

async fn convert_outgoing_range_positions_with_override(
    path: &Path,
    override_text: Option<&str>,
    start_line_0: u32,
    start_utf16_0: u32,
    end_line_0: u32,
    end_utf16_0: u32,
    encoding: PositionEncoding,
) -> (u32, u32) {
    if encoding == PositionEncoding::Utf16 {
        return (start_utf16_0, end_utf16_0);
    }
    let disk_text;
    let text = if let Some(ov) = override_text {
        ov
    } else {
        let Some(loaded) = read_file_utf8_for_encoding(path).await else {
            return (start_utf16_0, end_utf16_0);
        };
        disk_text = loaded;
        &disk_text
    };
    let start_enc = line_str_at(text, start_line_0)
        .map(|l| utf16_col_to_encoding(l, start_utf16_0, encoding))
        .unwrap_or(start_utf16_0);
    let end_enc = line_str_at(text, end_line_0)
        .map(|l| utf16_col_to_encoding(l, end_utf16_0, encoding))
        .unwrap_or(end_utf16_0);
    (start_enc, end_enc)
}

#[cfg(test)]
async fn normalize_lsp_diagnostics_to_utf16(
    diags: &mut [LspDiagnostic],
    path: &Path,
    encoding: PositionEncoding,
) {
    normalize_lsp_diagnostics_to_utf16_with_override(diags, path, None, encoding).await;
}

async fn normalize_lsp_diagnostics_to_utf16_with_override(
    diags: &mut [LspDiagnostic],
    path: &Path,
    override_text: Option<&str>,
    encoding: PositionEncoding,
) {
    if encoding == PositionEncoding::Utf16 || diags.is_empty() {
        return;
    }
    let disk_text;
    let text = if let Some(ov) = override_text {
        ov
    } else {
        let Some(loaded) = read_file_utf8_for_encoding(path).await else {
            return;
        };
        disk_text = loaded;
        &disk_text
    };
    let lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    for diag in diags.iter_mut() {
        let line_0 = diag.line.saturating_sub(1) as usize;
        if let Some(&line_str) = lines.get(line_0) {
            diag.col =
                encoding_col_to_utf16(line_str, diag.col.saturating_sub(1), encoding).saturating_add(1);
        }
    }
}

#[cfg(test)]
async fn normalize_lsp_locations_to_utf16(
    locs: &mut [LspLocation],
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
) {
    normalize_lsp_locations_to_utf16_with_manager(locs, encoding, canonical_workspace_root, None)
        .await;
}

async fn normalize_lsp_locations_to_utf16_with_manager(
    locs: &mut [LspLocation],
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
    manager: Option<&LspManager>,
) {
    if encoding == PositionEncoding::Utf16 || locs.is_empty() {
        return;
    }
    let mut text_cache: HashMap<PathBuf, Option<String>> = HashMap::new();
    for loc in locs.iter_mut() {
        let candidate = Path::new(&loc.path);
        let full = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            canonical_workspace_root.join(candidate)
        };
        if is_foreign_unc_path(&full, canonical_workspace_root) {
            continue;
        }
        let Ok(canon) = tokio::fs::canonicalize(&full).await else {
            continue;
        };
        if !canon.starts_with(canonical_workspace_root) {
            continue;
        }
        if !text_cache.contains_key(&canon) {
            let loaded = match manager.and_then(|m| {
                m.buffer_override(&canon)
                    .or_else(|| m.buffer_override(&full))
            }) {
                Some(ov) => Some((*ov).clone()),
                None => read_file_utf8_for_encoding(&canon).await,
            };
            text_cache.insert(canon.clone(), loaded);
        }
        if let Some(text) = text_cache.get(&canon).and_then(Option::as_deref)
            && let Some(line_str) = line_str_at(text, loc.line.saturating_sub(1))
        {
            loc.col =
                encoding_col_to_utf16(line_str, loc.col.saturating_sub(1), encoding).saturating_add(1);
        }
    }
}

#[cfg(test)]
async fn normalize_workspace_symbols_to_utf16(
    syms: &mut [LspWorkspaceSymbol],
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
) {
    normalize_workspace_symbols_to_utf16_with_manager(
        syms,
        encoding,
        canonical_workspace_root,
        None,
    )
    .await;
}

async fn normalize_workspace_symbols_to_utf16_with_manager(
    syms: &mut [LspWorkspaceSymbol],
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
    manager: Option<&LspManager>,
) {
    if encoding == PositionEncoding::Utf16 || syms.is_empty() {
        return;
    }
    let mut text_cache: HashMap<PathBuf, Option<String>> = HashMap::new();
    for sym in syms.iter_mut() {
        if is_foreign_unc_path(&sym.path, canonical_workspace_root)
            || !sym.path.starts_with(canonical_workspace_root)
        {
            continue;
        }
        if !text_cache.contains_key(&sym.path) {
            let loaded = match manager.and_then(|m| m.buffer_override(&sym.path)) {
                Some(ov) => Some((*ov).clone()),
                None => read_file_utf8_for_encoding(&sym.path).await,
            };
            text_cache.insert(sym.path.clone(), loaded);
        }
        if let Some(text) = text_cache.get(&sym.path).and_then(Option::as_deref)
            && let Some(line_str) = line_str_at(text, sym.line.saturating_sub(1))
        {
            sym.col =
                encoding_col_to_utf16(line_str, sym.col.saturating_sub(1), encoding).saturating_add(1);
        }
    }
}

#[cfg(test)]
async fn normalize_workspace_edit_to_utf16(
    edit: LspWorkspaceEdit,
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
) -> LspWorkspaceEdit {
    normalize_workspace_edit_to_utf16_with_manager(edit, encoding, canonical_workspace_root, None)
        .await
}

async fn normalize_workspace_edit_to_utf16_with_manager(
    mut edit: LspWorkspaceEdit,
    encoding: PositionEncoding,
    canonical_workspace_root: &Path,
    manager: Option<&LspManager>,
) -> LspWorkspaceEdit {
    if encoding == PositionEncoding::Utf16 || edit.files.is_empty() {
        return edit;
    }
    // Preserve the raw server-encoded batches so `Workspace::apply_lsp_workspace_edit` always
    // applies exact coordinates against secondary folders, >4 MiB files, and dirty HostFileSystem
    // buffers even when best-effort disk normalization below cannot read or match the buffer.
    edit.raw_encoded_files = Some((encoding, edit.files.clone()));

    // Resolve canonical path keys up front so multi-batch `documentChanges` referring to the same
    // file via different URI spellings (e.g. `./a.rs` vs `a.rs` or symlink) share `text_cache`
    // and sequential batch updates.
    let mut batch_keys: Vec<Option<PathBuf>> = Vec::with_capacity(edit.files.len());
    let mut remaining_per_key: HashMap<PathBuf, usize> = HashMap::new();
    for (path, _) in &edit.files {
        let key = if is_foreign_unc_path(path, canonical_workspace_root) {
            None
        } else {
            match tokio::fs::canonicalize(path).await {
                Ok(canon) if canon.starts_with(canonical_workspace_root) => Some(canon),
                _ => None,
            }
        };
        if let Some(k) = &key {
            *remaining_per_key.entry(k.clone()).or_insert(0) += 1;
        }
        batch_keys.push(key);
    }

    let mut text_cache: HashMap<PathBuf, Option<String>> = HashMap::new();
    for ((raw_path, edits), key_opt) in edit.files.iter_mut().zip(batch_keys) {
        let Some(canon_key) = key_opt else {
            continue;
        };
        let remaining = remaining_per_key.get_mut(&canon_key).map_or(0, |c| {
            *c = c.saturating_sub(1);
            *c
        });
        if !text_cache.contains_key(&canon_key) {
            let loaded = match manager.and_then(|m| {
                m.buffer_override(&canon_key)
                    .or_else(|| m.buffer_override(raw_path))
            }) {
                Some(ov) => Some((*ov).clone()),
                None => read_file_utf8_for_encoding(&canon_key).await,
            };
            text_cache.insert(canon_key.clone(), loaded);
        }
        let Some(text) = text_cache.get(&canon_key).and_then(Option::as_deref) else {
            continue;
        };
        let lines: Vec<&str> = text
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect();
        for te in edits.iter_mut() {
            if let Some(&start_line) = lines.get(te.start_line as usize) {
                te.start_char = encoding_col_to_utf16(start_line, te.start_char, encoding);
            }
            if let Some(&end_line) = lines.get(te.end_line as usize) {
                te.end_char = encoding_col_to_utf16(end_line, te.end_char, encoding);
            }
        }
        if remaining > 0
            && let Ok(updated) =
                apply_lsp_text_edits_with_encoding(text, edits, PositionEncoding::Utf16)
        {
            text_cache.insert(canon_key, Some(updated));
        }
    }
    edit
}

/// Applies a simultaneous batch of LSP [`LspTextEdit`]s (0-based UTF-16 positions) to `text`.
///
/// Rejects out-of-range lines, inverted ranges, and overlapping edits; preserves exact `\r\n`/`\n`
/// line endings and preserves server order for co-located zero-width insertions.
pub fn apply_lsp_text_edits(text: &str, edits: &[LspTextEdit]) -> Result<String, String> {
    apply_lsp_text_edits_with_encoding(text, edits, PositionEncoding::Utf16)
}

pub(crate) fn apply_lsp_text_edits_with_encoding(
    text: &str,
    edits: &[LspTextEdit],
    encoding: PositionEncoding,
) -> Result<String, String> {
    if edits.is_empty() {
        return Ok(text.to_string());
    }

    // Build `(content_start, content_end)` byte spans for each 0-based line (excluding line endings).
    let mut line_spans: Vec<(usize, usize)> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            let end = if idx > start && bytes[idx - 1] == b'\r' {
                idx - 1
            } else {
                idx
            };
            line_spans.push((start, end));
            start = idx + 1;
        }
    }
    line_spans.push((start, bytes.len()));

    let pos_to_byte = |line: u32, col: u32| -> Result<usize, String> {
        let line_idx = line as usize;
        if line_idx == line_spans.len() {
            return Ok(text.len());
        }
        let Some(&(line_start, line_end)) = line_spans.get(line_idx) else {
            return Err(format!(
                "LSP edit line {} is out of range (file has {} lines)",
                u64::from(line) + 1,
                line_spans.len()
            ));
        };
        let line_str = &text[line_start..line_end];
        match encoding {
            PositionEncoding::Utf16 => {
                let mut utf16_acc = 0u32;
                for (byte_rel, ch) in line_str.char_indices() {
                    if utf16_acc >= col {
                        return Ok(line_start + byte_rel);
                    }
                    utf16_acc = utf16_acc.saturating_add(ch.len_utf16() as u32);
                }
                Ok(line_end)
            }
            PositionEncoding::Utf8 => {
                let target = col as usize;
                for (byte_rel, _) in line_str.char_indices() {
                    if byte_rel >= target {
                        return Ok(line_start + byte_rel);
                    }
                }
                Ok(line_end)
            }
            PositionEncoding::Utf32 => {
                let mut utf32_acc = 0u32;
                for (byte_rel, _) in line_str.char_indices() {
                    if utf32_acc >= col {
                        return Ok(line_start + byte_rel);
                    }
                    utf32_acc = utf32_acc.saturating_add(1);
                }
                Ok(line_end)
            }
        }
    };

    let mut resolved: Vec<(usize, usize, usize, &str)> = Vec::with_capacity(edits.len());
    for (idx, edit) in edits.iter().enumerate() {
        let s = pos_to_byte(edit.start_line, edit.start_char)?;
        let e = pos_to_byte(edit.end_line, edit.end_char)?;
        if s > e {
            return Err(format!(
                "LSP edit has inverted range ({}:{}..{}:{})",
                u64::from(edit.start_line) + 1,
                u64::from(edit.start_char) + 1,
                u64::from(edit.end_line) + 1,
                u64::from(edit.end_char) + 1
            ));
        }
        resolved.push((s, e, idx, edit.new_text.as_str()));
    }

    resolved.sort_by_key(|&(s, e, idx, _)| (s, e, idx));
    for pair in resolved.windows(2) {
        let (_, prev_end, _, _) = pair[0];
        let (next_start, _, _, _) = pair[1];
        if next_start < prev_end {
            return Err("LSP returned overlapping text edits".into());
        }
    }

    let extra_bytes: usize = resolved
        .iter()
        .map(|&(s, e, _, new_text)| new_text.len().saturating_sub(e - s))
        .sum();
    let mut out = String::with_capacity(text.len().saturating_add(extra_bytes));
    let mut cursor = 0usize;
    for (s, e, _, new_text) in resolved {
        out.push_str(&text[cursor..s]);
        out.push_str(new_text);
        cursor = e;
    }
    out.push_str(&text[cursor..]);
    Ok(out)
}

/// Formats available [`LspCodeAction`]s as a compact numbered list capped to `byte_budget`.
pub fn format_lsp_code_actions(actions: &[LspCodeAction], byte_budget: usize) -> String {
    let body_budget = byte_budget.saturating_sub(96).max(256);
    let mut out = String::new();
    let mut omitted = 0usize;
    for (idx, action) in actions.iter().enumerate() {
        let kind_tag = action
            .kind
            .as_deref()
            .map(|k| format!("[{k}] "))
            .unwrap_or_default();
        let mut flags: Vec<String> = Vec::new();
        if action.is_preferred {
            flags.push("preferred".into());
        }
        if let Some(reason) = &action.disabled_reason {
            flags.push(format!("disabled: {reason}"));
        } else if action.edit_error.is_some() {
            flags.push("unsupported edit".into());
        } else if action.edit.is_none()
            && action.has_command
            && action.raw.get("command").is_some_and(Value::is_string)
        {
            flags.push("command-only".into());
        }
        let suffix = if flags.is_empty() {
            String::new()
        } else {
            format!(" ({})", flags.join(", "))
        };
        let line = format!("{}. {kind_tag}{}{suffix}\n", idx + 1, action.title);
        if !out.is_empty() && out.len() + line.len() > body_budget {
            omitted = actions.len() - idx;
            break;
        }
        out.push_str(&line);
    }
    if omitted > 0 {
        out.push_str(&format!("… ({omitted} more code action(s) omitted)\n"));
    }
    out
}

/// Selects one [`LspCodeAction`] by 1-based index, `"preferred"`/`"first"`, or unique case-insensitive
/// title / substring match.
pub fn select_code_action<'a>(
    actions: &'a [LspCodeAction],
    selector: &str,
) -> Result<&'a LspCodeAction, String> {
    if actions.is_empty() {
        return Err("no code actions available at this location".into());
    }
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("preferred") || trimmed.eq_ignore_ascii_case("first") {
        if let Some(pref) = actions
            .iter()
            .find(|a| a.is_preferred && a.disabled_reason.is_none())
        {
            return Ok(pref);
        }
        if let Some(enabled) = actions.iter().find(|a| a.disabled_reason.is_none()) {
            return Ok(enabled);
        }
        return Err("all available code actions are disabled".into());
    }
    if let Ok(index) = trimmed.parse::<usize>() {
        if index >= 1 && index <= actions.len() {
            return Ok(&actions[index - 1]);
        }
        return Err(format!(
            "code action index {index} is out of range (1..={})",
            actions.len()
        ));
    }
    let needle = trimmed.to_ascii_lowercase();
    let exact: Vec<&LspCodeAction> = actions
        .iter()
        .filter(|a| a.title.to_ascii_lowercase() == needle)
        .collect();
    if exact.len() == 1 {
        return Ok(exact[0]);
    }
    let partial: Vec<&LspCodeAction> = actions
        .iter()
        .filter(|a| a.title.to_ascii_lowercase().contains(&needle))
        .collect();
    match partial.len() {
        1 => Ok(partial[0]),
        0 => Err(format!(
            "no code action matching `{trimmed}` (omit `apply` to list available actions)"
        )),
        n => Err(format!(
            "ambiguous code action `{trimmed}` matched {n} actions; pass a 1-based index or exact title"
        )),
    }
}

#[cfg(test)]
mod tests;
