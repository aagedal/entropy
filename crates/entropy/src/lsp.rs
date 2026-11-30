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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, Notify, oneshot, watch};

/// Maximum time to wait for `initialize` handshake from a freshly spawned language server.
const LSP_INIT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default wait window for fresh `textDocument/publishDiagnostics` after an edit.
pub const DEFAULT_LSP_DIAGNOSTIC_WAIT: Duration = Duration::from_millis(1_500);
/// Default timeout for interactive LSP symbol/navigation queries (`documentSymbol`, `definition`, `references`).
pub const DEFAULT_LSP_QUERY_TIMEOUT: Duration = Duration::from_secs(3);
/// Maximum number of diagnostics reported per batch (errors prioritized over warnings).
const MAX_REPORTED_DIAGNOSTICS: usize = 20;
/// Maximum formatted character length appended to an edit tool result.
const MAX_FORMATTED_CHARS: usize = 2_000;
/// Upper bound on an incoming LSP frame's `Content-Length` header (64 MiB).
const MAX_LSP_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Configuration for one stdio Language Server Protocol server (`[lsp.<name>]` in `config.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspServerConfig {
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

struct DiagnosticEntry {
    revision: u64,
    items: Vec<LspDiagnostic>,
}

struct LspShared {
    pending: std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>,
    diagnostics: std::sync::Mutex<HashMap<String, DiagnosticEntry>>,
    diag_notify: Notify,
    alive: AtomicBool,
}

struct LspClient {
    _child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    next_id: AtomicU64,
    shared: Arc<LspShared>,
    doc_versions: Mutex<HashMap<String, i32>>,
    reader_task: tokio::task::JoinHandle<()>,
}

impl Drop for LspClient {
    fn drop(&mut self) {
        self.reader_task.abort();
    }
}

impl LspClient {
    fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::Acquire)
    }

    async fn spawn(cfg: &LspServerConfig, workspace_root: &Path) -> anyhow::Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .current_dir(workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn LSP server `{}`", cfg.command))?;
        let stdin = child.stdin.take().context("LSP server missing stdin")?;
        let stdout = child.stdout.take().context("LSP server missing stdout")?;
        let stdin = Arc::new(Mutex::new(stdin));
        let shared = Arc::new(LspShared {
            pending: std::sync::Mutex::new(HashMap::new()),
            diagnostics: std::sync::Mutex::new(HashMap::new()),
            diag_notify: Notify::new(),
            alive: AtomicBool::new(true),
        });

        let reader_shared = shared.clone();
        let reader_stdin = stdin.clone();
        let reader_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            while let Ok(Some(msg)) = read_lsp_message(&mut reader).await {
                if let Some(id) = msg.get("id") {
                    if let Some(method) = msg.get("method").and_then(Value::as_str) {
                        // Server-to-client request (e.g. `workspace/configuration`,
                        // `client/registerCapability`, `window/workDoneProgress/create`).
                        // LSP 3.17 requires `workspace/configuration` to return an array matching
                        // `params.items.len()`. Spawn writes off the reader task to prevent pipe
                        // deadlock when stdin is busy.
                        let result = if method == "workspace/configuration" {
                            let count = msg
                                .pointer("/params/items")
                                .and_then(Value::as_array)
                                .map_or(0, Vec::len);
                            Value::Array(vec![Value::Null; count])
                        } else {
                            Value::Null
                        };
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": result
                        });
                        let reply_stdin = reader_stdin.clone();
                        tokio::spawn(async move {
                            let _ = send_lsp_message(&reply_stdin, &reply).await;
                        });
                    } else if let Some(req_id) = id.as_u64()
                        && let Some(tx) = reader_shared.pending.lock().unwrap().remove(&req_id)
                    {
                        if let Some(err) = msg.get("error") {
                            let emsg = err["message"]
                                .as_str()
                                .map(str::to_string)
                                .unwrap_or_else(|| err.to_string());
                            let _ = tx.send(Err(emsg));
                        } else {
                            let _ = tx.send(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                } else if msg["method"].as_str() == Some("textDocument/publishDiagnostics")
                    && let Some(params) = msg.get("params")
                    && let Some(uri) = params["uri"].as_str()
                {
                    let parsed = parse_lsp_diagnostics(&params["diagnostics"]);
                    let key = normalize_uri_key(uri);
                    {
                        let mut guard = reader_shared.diagnostics.lock().unwrap();
                        let next_rev = guard.get(&key).map_or(1, |e| e.revision.saturating_add(1));
                        guard.insert(
                            key,
                            DiagnosticEntry {
                                revision: next_rev,
                                items: parsed,
                            },
                        );
                    }
                    reader_shared.diag_notify.notify_waiters();
                }
            }
            // Mark client dead and wake any pending requests/waiters if the server exited.
            reader_shared.alive.store(false, Ordering::Release);
            let mut pending = reader_shared.pending.lock().unwrap();
            for (_, tx) in pending.drain() {
                let _ = tx.send(Err("LSP server exited".into()));
            }
            reader_shared.diag_notify.notify_waiters();
        });

        let client = Self {
            _child: child,
            stdin,
            next_id: AtomicU64::new(1),
            shared,
            doc_versions: Mutex::new(HashMap::new()),
            reader_task,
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
                    }
                }
            }
        });
        let _ = self.request("initialize", params, LSP_INIT_TIMEOUT).await?;
        self.notify("initialized", json!({})).await?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value, timeout: Duration) -> anyhow::Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.shared.pending.lock().unwrap().insert(id, tx);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(e) = send_lsp_message(&self.stdin, &msg).await {
            self.shared.pending.lock().unwrap().remove(&id);
            return Err(e);
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok(val))) => Ok(val),
            Ok(Ok(Err(err))) => bail!("LSP `{method}` error: {err}"),
            Ok(Err(_)) => bail!("LSP `{method}` channel closed"),
            Err(_) => {
                self.shared.pending.lock().unwrap().remove(&id);
                bail!("LSP `{method}` timed out after {}ms", timeout.as_millis())
            }
        }
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        send_lsp_message(&self.stdin, &msg).await
    }

    fn revision_of(&self, uri: &str) -> u64 {
        let key = normalize_uri_key(uri);
        self.shared
            .diagnostics
            .lock()
            .unwrap()
            .get(&key)
            .map_or(0, |e| e.revision)
    }

    fn diagnostics_of(&self, uri: &str) -> Vec<LspDiagnostic> {
        let key = normalize_uri_key(uri);
        self.shared
            .diagnostics
            .lock()
            .unwrap()
            .get(&key)
            .map(|e| e.items.clone())
            .unwrap_or_default()
    }

    async fn sync_file(&self, path: &Path, notify_save: bool) -> anyhow::Result<(String, u64)> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let text = tokio::fs::read_to_string(&canonical).await?;
        let uri = path_to_file_uri(&canonical);
        let prev_rev = self.revision_of(&uri);
        // Hold `doc_versions` across notification send so concurrent callers never deliver
        // `didChange(v2)` before `didOpen(v1)` or out-of-order versions, and only commit the
        // version bump after the write succeeds.
        let mut versions = self.doc_versions.lock().await;
        if let Some(&existing_ver) = versions.get(&uri) {
            let next_ver = existing_ver + 1;
            self.notify(
                "textDocument/didChange",
                json!({
                    "textDocument": { "uri": uri, "version": next_ver },
                    "contentChanges": [{ "text": text }],
                }),
            )
            .await?;
            versions.insert(uri.clone(), next_ver);
            if notify_save {
                self.notify(
                    "textDocument/didSave",
                    json!({
                        "textDocument": { "uri": uri },
                        "text": text,
                    }),
                )
                .await?;
            }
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
            versions.insert(uri.clone(), 1);
        }
        Ok((uri, prev_rev))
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
}

/// Persistent manager of lazy-started stdio LSP servers for one workspace.
pub struct LspManager {
    workspace_root: PathBuf,
    configured: BTreeMap<String, LspServerConfig>,
    auto_detect: bool,
    wait: Duration,
    clients: Mutex<HashMap<String, Arc<LspClient>>>,
    spawn_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    unavailable: Mutex<HashMap<String, ()>>,
}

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
        Self {
            workspace_root: workspace_root.into(),
            configured,
            auto_detect,
            wait: DEFAULT_LSP_DIAGNOSTIC_WAIT,
            clients: Mutex::new(HashMap::new()),
            spawn_locks: Mutex::new(HashMap::new()),
            unavailable: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_wait(mut self, wait: Duration) -> Self {
        self.wait = wait;
        self
    }

    /// Returns whether any explicit server is enabled or auto-detection is active.
    pub fn is_active(&self) -> bool {
        self.auto_detect || self.configured.values().any(|s| !s.disabled)
    }

    fn resolve_server_for_ext(&self, ext: &str) -> Option<(String, LspServerConfig)> {
        let ext_lower = ext.trim_start_matches('.').to_ascii_lowercase();
        if ext_lower.is_empty() {
            return None;
        }
        for (name, cfg) in &self.configured {
            if cfg
                .extensions
                .iter()
                .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext_lower))
            {
                if cfg.disabled {
                    return None;
                }
                return Some((name.clone(), cfg.clone()));
            }
        }
        if !self.auto_detect {
            return None;
        }
        let (builtin_name, builtin_cfg) = builtin_lsp_for_extension(&ext_lower)?;
        if self
            .configured
            .get(&builtin_name)
            .is_some_and(|c| c.disabled)
        {
            return None;
        }
        Some((builtin_name, builtin_cfg))
    }

    async fn get_or_spawn(
        &self,
        server_name: &str,
        cfg: &LspServerConfig,
    ) -> Option<Arc<LspClient>> {
        if let Some(client) = self.clients.lock().await.get(server_name).cloned() {
            if client.is_alive() {
                return Some(client);
            }
            self.clients.lock().await.remove(server_name);
        }
        if self.unavailable.lock().await.contains_key(server_name) {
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
        if let Some(client) = self.clients.lock().await.get(server_name).cloned() {
            if client.is_alive() {
                return Some(client);
            }
            self.clients.lock().await.remove(server_name);
        }
        if self.unavailable.lock().await.contains_key(server_name) {
            return None;
        }
        match LspClient::spawn(cfg, &self.workspace_root).await {
            Ok(client) => {
                let arc = Arc::new(client);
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
                self.unavailable
                    .lock()
                    .await
                    .insert(server_name.to_string(), ());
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
        if edited_paths.is_empty() || !self.is_active() || *cancel.borrow() {
            return None;
        }

        // Deduplicate canonical paths and group edited files by matching language server.
        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
        let mut by_server: BTreeMap<String, (LspServerConfig, Vec<PathBuf>)> = BTreeMap::new();
        for path in edited_paths {
            let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            if !seen_paths.insert(canon) {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if let Some((name, cfg)) = self.resolve_server_for_ext(ext) {
                by_server
                    .entry(name)
                    .or_insert_with(|| (cfg, Vec::new()))
                    .1
                    .push(path.clone());
            }
        }
        if by_server.is_empty() {
            return None;
        }

        let mut collected: Vec<(String, LspDiagnostic)> = Vec::new();
        for (server_name, (cfg, paths)) in by_server {
            if *cancel.borrow() {
                break;
            }
            let Some(client) = self.get_or_spawn(&server_name, &cfg).await else {
                continue;
            };
            let mut synced: Vec<(String, String, u64)> = Vec::new();
            for path in paths {
                match client.sync_file(&path, true).await {
                    Ok((uri, prev_rev)) => {
                        let rel = display_rel_path(&self.workspace_root, &path);
                        synced.push((rel, uri, prev_rev));
                    }
                    Err(err) => {
                        tracing::debug!(path = %path.display(), error = %err, "LSP file sync failed");
                    }
                }
            }
            if synced.is_empty() {
                continue;
            }
            let tracked: Vec<(String, u64)> = synced
                .iter()
                .map(|(_, uri, prev)| (uri.clone(), *prev))
                .collect();
            client
                .wait_for_updates(&tracked, self.wait, cancel.clone())
                .await;
            for (rel, uri, _) in synced {
                for diag in client.diagnostics_of(&uri) {
                    // Only report Errors (1) and Warnings (2); omit noisy Info/Hint items.
                    if diag.severity <= 2 {
                        collected.push((rel.clone(), diag));
                    }
                }
            }
        }

        format_lsp_diagnostics(&mut collected)
    }

    async fn client_and_synced_uri(
        &self,
        path: &Path,
        cancel: &watch::Receiver<bool>,
    ) -> Option<(Arc<LspClient>, String)> {
        if !self.is_active() || *cancel.borrow() {
            return None;
        }
        let ext = path.extension().and_then(|e| e.to_str())?;
        let (server_name, cfg) = self.resolve_server_for_ext(ext)?;
        let client = self.get_or_spawn(&server_name, &cfg).await?;
        let (uri, _) = client.sync_file(path, false).await.ok()?;
        Some((client, uri))
    }

    /// Queries `textDocument/documentSymbol` for `path`, returning normalized hierarchical or flat
    /// symbols when an active language server supports it.
    pub async fn document_symbols(
        &self,
        path: &Path,
        mut cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspSymbol>> {
        let (client, uri) = self.client_and_synced_uri(path, &cancel).await?;
        let params = json!({ "textDocument": { "uri": uri } });
        let resp = tokio::select! {
            r = client.request("textDocument/documentSymbol", params, DEFAULT_LSP_QUERY_TIMEOUT) => r.ok()?,
            _ = wait_cancelled(&mut cancel) => return None,
        };
        let symbols = parse_document_symbols(&resp);
        (!symbols.is_empty()).then_some(symbols)
    }

    /// Queries `textDocument/definition` at 1-based `(line, col)` in `path`.
    pub async fn definition(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        mut cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspLocation>> {
        let (client, uri) = self.client_and_synced_uri(path, &cancel).await?;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line.saturating_sub(1),
                "character": col.saturating_sub(1),
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/definition", params, DEFAULT_LSP_QUERY_TIMEOUT) => r.ok()?,
            _ = wait_cancelled(&mut cancel) => return None,
        };
        let locs = parse_lsp_locations(&resp, &self.workspace_root);
        (!locs.is_empty()).then_some(locs)
    }

    /// Queries `textDocument/references` at 1-based `(line, col)` in `path`.
    pub async fn references(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        include_declaration: bool,
        mut cancel: watch::Receiver<bool>,
    ) -> Option<Vec<LspLocation>> {
        let (client, uri) = self.client_and_synced_uri(path, &cancel).await?;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line.saturating_sub(1),
                "character": col.saturating_sub(1),
            },
            "context": {
                "includeDeclaration": include_declaration
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/references", params, DEFAULT_LSP_QUERY_TIMEOUT) => r.ok()?,
            _ = wait_cancelled(&mut cancel) => return None,
        };
        let locs = parse_lsp_locations(&resp, &self.workspace_root);
        (!locs.is_empty()).then_some(locs)
    }

    /// Queries `textDocument/hover` at 1-based `(line, col)` in `path`, returning normalized
    /// markdown/plain hover text (type signatures & doc comments) when available.
    pub async fn hover(
        &self,
        path: &Path,
        line: u32,
        col: u32,
        mut cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let (client, uri) = self.client_and_synced_uri(path, &cancel).await?;
        let params = json!({
            "textDocument": { "uri": uri },
            "position": {
                "line": line.saturating_sub(1),
                "character": col.saturating_sub(1),
            }
        });
        let resp = tokio::select! {
            r = client.request("textDocument/hover", params, DEFAULT_LSP_QUERY_TIMEOUT) => r.ok()?,
            _ = wait_cancelled(&mut cancel) => return None,
        };
        parse_lsp_hover(&resp)
    }
}

async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        match rx.changed().await {
            Ok(()) if *rx.borrow() => return,
            Ok(()) => {}
            Err(_) => std::future::pending::<()>().await,
        }
    }
}

fn normalize_uri_key(uri: &str) -> String {
    if let Some(p) = file_uri_to_path(uri) {
        let canon = std::fs::canonicalize(&p).unwrap_or(p);
        canon.to_string_lossy().into_owned()
    } else {
        uri.to_string()
    }
}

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
                *omitted += 1 + count_symbols(&sym.children);
                continue;
            }
            out.push_str(&line);
            if !sym.children.is_empty() {
                write_rec(&sym.children, depth + 1, budget, out, omitted);
            }
        }
    }

    fn count_symbols(items: &[LspSymbol]) -> usize {
        items.iter().map(|s| 1 + count_symbols(&s.children)).sum()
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
    let mut file_cache: HashMap<String, Vec<String>> = HashMap::new();
    let canon_root = std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let body_budget = byte_budget.saturating_sub(96).max(256);
    let mut out = String::new();
    let mut omitted = 0usize;

    for (idx, loc) in locations.iter().enumerate() {
        if idx >= MAX_LSP_LOCATIONS {
            omitted = locations.len() - idx;
            break;
        }
        let preview = file_cache
            .entry(loc.path.clone())
            .or_insert_with(|| {
                let candidate = {
                    let p = Path::new(&loc.path);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else {
                        workspace_root.join(p)
                    }
                };
                if let Ok(canon) = std::fs::canonicalize(&candidate)
                    && canon.starts_with(&canon_root)
                    && let Ok(text) = std::fs::read_to_string(&canon)
                {
                    text.lines().map(str::to_string).collect()
                } else {
                    Vec::new()
                }
            })
            .get(loc.line.saturating_sub(1) as usize)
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
        return Ok((l, c.max(1)));
    }

    if let Some(needle) = sym {
        if let Some(l) = line {
            if l == 0 || l > total {
                return Err(format!("line {l} is out of range (file has {total} lines)"));
            }
            // 1. Exact line first.
            if let Some(c) = find_symbol_utf16_col(lines[(l - 1) as usize], needle) {
                return Ok((l, c));
            }
            // 2. Nearby lines (±1..=±5) to tolerate minor line-number drift.
            for delta in 1..=5u32 {
                if let Some(prev) = l.checked_sub(delta).filter(|&p| p >= 1)
                    && let Some(c) = find_symbol_utf16_col(lines[(prev - 1) as usize], needle)
                {
                    return Ok((prev, c));
                }
                let next = l.saturating_add(delta);
                if next <= total
                    && let Some(c) = find_symbol_utf16_col(lines[(next - 1) as usize], needle)
                {
                    return Ok((next, c));
                }
            }
        }
        // 3. Full-file scan fallback (whole-word preferred, then substring).
        for (idx, line_text) in lines.iter().enumerate() {
            if let Some(c) = find_symbol_utf16_col(line_text, needle) {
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

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_symbol_utf16_col(line_text: &str, symbol: &str) -> Option<u32> {
    let bytes = line_text.as_bytes();
    let mut start = 0usize;
    let mut first_substring: Option<usize> = None;
    while let Some(rel) = line_text[start..].find(symbol) {
        let abs = start + rel;
        let end = abs + symbol.len();
        if first_substring.is_none() {
            first_substring = Some(abs);
        }
        let left_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let right_ok = end >= bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return Some(line_text[..abs].encode_utf16().count() as u32 + 1);
        }
        start = abs + symbol.len().max(1);
    }
    first_substring.map(|abs| line_text[..abs].encode_utf16().count() as u32 + 1)
}

fn parse_lsp_hover(val: &Value) -> Option<String> {
    let contents = val.get("contents")?;
    let mut parts: Vec<String> = Vec::new();

    fn collect(item: &Value, out: &mut Vec<String>) {
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        } else if let Some(arr) = item.as_array() {
            for elem in arr {
                collect(elem, out);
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

    collect(contents, &mut parts);
    let joined = parts.join("\n\n");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Built-in default stdio LSP server lookup by file extension (checks PATH via `which`-style scan).
pub fn builtin_lsp_for_extension(ext: &str) -> Option<(String, LspServerConfig)> {
    let candidates: &[(&str, &str, &[&str], &[&str])] = match ext {
        "rs" => &[("rust-analyzer", "rust-analyzer", &[], &["rs"])],
        "ts" | "tsx" | "js" | "jsx" | "mts" | "cts" => &[(
            "typescript-language-server",
            "typescript-language-server",
            &["--stdio"],
            &["ts", "tsx", "js", "jsx", "mts", "cts"],
        )],
        "py" | "pyi" => &[
            ("pyright", "pyright-langserver", &["--stdio"], &["py", "pyi"]),
            ("ruff", "ruff", &["server"], &["py", "pyi"]),
        ],
        "go" => &[("gopls", "gopls", &[], &["go"])],
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => &[("clangd", "clangd", &[], &["c", "cc", "cpp", "cxx", "h", "hpp"])],
        _ => return None,
    };
    for (name, bin, args, exts) in candidates {
        if command_in_path(bin) {
            return Some((
                (*name).to_string(),
                LspServerConfig {
                    command: (*bin).to_string(),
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

fn command_in_path(bin: &str) -> bool {
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(bin);
        if full.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            if dir.join(format!("{bin}.exe")).is_file() {
                return true;
            }
        }
    }
    false
}

/// Converts a filesystem path into an RFC 8089 `file://` URI suitable for LSP `DocumentUri`.
pub fn path_to_file_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let normalized = raw.replace('\\', "/");
    let mut encoded = String::with_capacity(normalized.len() + 8);
    encoded.push_str("file://");
    if !normalized.starts_with('/') {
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

/// Converts a `file://` URI back into a local [`PathBuf`], decoding `%XX` sequences.
pub fn file_uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    let bytes = rest.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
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
    let path_str = String::from_utf8(decoded).ok()?;
    // On Windows, `file:///C:/...` has a leading slash before the drive letter.
    #[cfg(windows)]
    let path_str = if path_str.len() >= 3
        && path_str.as_bytes()[0] == b'/'
        && path_str.as_bytes()[2] == b':'
    {
        path_str[1..].to_string()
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

fn parse_document_symbols(val: &Value) -> Vec<LspSymbol> {
    fn parse_one(item: &Value) -> Option<LspSymbol> {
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
        let start_line = range["start"]["line"].as_u64().unwrap_or(0) as u32 + 1;
        let end_line = range["end"]["line"]
            .as_u64()
            .unwrap_or(start_line.saturating_sub(1) as u64) as u32
            + 1;
        let children = item
            .get("children")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(parse_one).collect())
            .unwrap_or_default();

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
    arr.iter().filter_map(parse_one).collect()
}

fn parse_lsp_locations(val: &Value, workspace_root: &Path) -> Vec<LspLocation> {
    fn parse_one(item: &Value, workspace_root: &Path) -> Option<LspLocation> {
        // Supports both `Location` (`uri` + `range`) and `LocationLink` (`targetUri` + `targetSelectionRange`/`targetRange`).
        let uri = item["uri"]
            .as_str()
            .or_else(|| item["targetUri"].as_str())?;
        let range = item
            .get("range")
            .or_else(|| item.get("targetSelectionRange"))
            .or_else(|| item.get("targetRange"))?;
        let start = &range["start"];
        let line = start["line"].as_u64().unwrap_or(0) as u32 + 1;
        let col = start["character"].as_u64().unwrap_or(0) as u32 + 1;
        let path = file_uri_to_path(uri)
            .map(|p| display_rel_path(workspace_root, &p))
            .unwrap_or_else(|| uri.to_string());
        Some(LspLocation { path, line, col })
    }

    if let Some(arr) = val.as_array() {
        arr.iter()
            .filter_map(|item| parse_one(item, workspace_root))
            .collect()
    } else if val.is_object() {
        parse_one(val, workspace_root).into_iter().collect()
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

fn display_rel_path(workspace_root: &Path, path: &Path) -> String {
    let canon_root = std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let canon_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    canon_path
        .strip_prefix(&canon_root)
        .unwrap_or(&canon_path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn parse_lsp_diagnostics(val: &Value) -> Vec<LspDiagnostic> {
    let Some(items) = val.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let message = item["message"].as_str()?.trim();
            if message.is_empty() {
                return None;
            }
            let start = &item["range"]["start"];
            let line = start["line"].as_u64().unwrap_or(0) as u32 + 1;
            let col = start["character"].as_u64().unwrap_or(0) as u32 + 1;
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

async fn send_lsp_message(stdin: &Arc<Mutex<ChildStdin>>, value: &Value) -> anyhow::Result<()> {
    let payload = serde_json::to_vec(value)?;
    let header = format!("Content-Length: {}\r\n\r\n", payload.len());
    let mut guard = stdin.lock().await;
    guard.write_all(header.as_bytes()).await?;
    guard.write_all(&payload).await?;
    guard.flush().await?;
    Ok(())
}

async fn read_lsp_message<R>(reader: &mut BufReader<R>) -> anyhow::Result<Option<Value>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            continue;
        }
        if let Some((key, val)) = trimmed.split_once(':')
            && key.trim().eq_ignore_ascii_case("Content-Length")
        {
            content_length = val.trim().parse::<usize>().ok();
        }
    }
    let len = content_length.context("missing Content-Length header in LSP frame")?;
    if len > MAX_LSP_FRAME_BYTES {
        bail!("LSP frame too large ({len} bytes; max {MAX_LSP_FRAME_BYTES})");
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).await?;
    let parsed: Value = serde_json::from_slice(&body).context("invalid JSON in LSP body")?;
    Ok(Some(parsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_file_uris_and_formats_errors_before_warnings() {
        assert_eq!(
            path_to_file_uri(Path::new("/tmp/my project/src/lib.rs")),
            "file:///tmp/my%20project/src/lib.rs"
        );

        let mut items = vec![
            (
                "src/lib.rs".into(),
                LspDiagnostic {
                    line: 10,
                    col: 5,
                    severity: 2,
                    code: None,
                    message: "unused variable `x`".into(),
                },
            ),
            (
                "src/lib.rs".into(),
                LspDiagnostic {
                    line: 4,
                    col: 12,
                    severity: 1,
                    code: Some("E0308".into()),
                    message: "mismatched types".into(),
                },
            ),
        ];
        let formatted = format_lsp_diagnostics(&mut items).unwrap();
        let err_pos = formatted.find("error[E0308]").unwrap();
        let warn_pos = formatted.find("warning:").unwrap();
        assert!(err_pos < warn_pos, "errors must sort before warnings:\n{formatted}");
        assert!(formatted.contains("src/lib.rs:4:12 error[E0308]: mismatched types"));
    }

    #[tokio::test]
    async fn lsp_manager_spawns_lazily_syncs_edits_and_reports_diagnostics() {
        // Requires python3 for a tiny zero-dep mock stdio LSP server.
        if !command_in_path("python3") {
            return;
        }
        let dir = std::env::temp_dir().join(format!("entropy-lsp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("demo.rs");
        std::fs::write(&file, "fn main() { let x: u32 = \"bad\"; }\n").unwrap();

        let mock_script = r#"
import json, sys

def read_msg():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode('utf-8', 'replace').strip()
        if not s:
            if length is not None:
                break
            continue
        if s.lower().startswith('content-length:'):
            length = int(s.split(':', 1)[1].strip())
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode('utf-8'))

def send_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('ascii') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1, "documentSymbolProvider": True, "definitionProvider": True, "referencesProvider": True}}})
    elif method == "textDocument/documentSymbol":
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [
                {
                    "name": "Demo",
                    "kind": 23,
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 3, "character": 1}},
                    "selectionRange": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 4}},
                    "children": [
                        {
                            "name": "run",
                            "kind": 6,
                            "detail": "fn(&self)",
                            "range": {"start": {"line": 1, "character": 4}, "end": {"line": 2, "character": 5}},
                            "selectionRange": {"start": {"line": 1, "character": 7}, "end": {"line": 1, "character": 10}},
                        }
                    ]
                }
            ]
        })
    elif method == "textDocument/definition":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [{"uri": uri, "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 7}}}]
        })
    elif method == "textDocument/references":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": [
                {"uri": uri, "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 7}}},
                {"uri": uri, "range": {"start": {"line": 2, "character": 8}, "end": {"line": 2, "character": 12}}}
            ]
        })
    elif method == "textDocument/hover":
        send_msg({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"contents": {"kind": "markdown", "value": "```rust\nfn main()\n```\nEntry point."}}
        })
    elif method in ("textDocument/didOpen", "textDocument/didChange"):
        params = msg["params"]
        uri = params["textDocument"]["uri"]
        text = params["textDocument"]["text"] if method == "textDocument/didOpen" else params["contentChanges"][0]["text"]
        diags = []
        if '"bad"' in text:
            diags.append({
                "range": {"start": {"line": 0, "character": 25}, "end": {"line": 0, "character": 30}},
                "severity": 1,
                "code": "E0308",
                "message": "mismatched types: expected u32, found &str"
            })
        send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}})
"#;
        let script_path = dir.join("mock_lsp.py");
        std::fs::write(&script_path, mock_script).unwrap();

        let mut servers = BTreeMap::new();
        servers.insert(
            "mock-rust".into(),
            LspServerConfig {
                command: "python3".into(),
                args: vec!["-u".into(), script_path.to_string_lossy().into_owned()],
                extensions: vec!["rs".into()],
                env: BTreeMap::new(),
                disabled: false,
            },
        );
        let mgr = LspManager::new(&dir, servers, false).with_wait(Duration::from_secs(3));
        let (_tx, cancel) = watch::channel(false);

        // 1. First edit reports type error.
        let diag1 = mgr
            .diagnostics_for_paths(std::slice::from_ref(&file), cancel.clone())
            .await
            .expect("expected LSP diagnostic");
        assert!(diag1.contains("[LSP diagnostics]"), "{diag1}");
        assert!(diag1.contains("demo.rs:1:26 error[E0308]: mismatched types"), "{diag1}");

        // 2. Fixing the file reuses the warm server (`didChange`) and clears diagnostics cleanly.
        std::fs::write(&file, "fn main() { let x: u32 = 42; }\n").unwrap();
        let diag2 = mgr
            .diagnostics_for_paths(std::slice::from_ref(&file), cancel.clone())
            .await;
        assert!(diag2.is_none(), "expected clean diagnostics after fix, got: {diag2:?}");

        // 3. Symbol outline, definition, and references reuse the same warm server.
        let syms = mgr
            .document_symbols(&file, cancel.clone())
            .await
            .expect("expected document symbols");
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].name, "Demo");
        assert_eq!(syms[0].kind, "struct");
        assert_eq!(syms[0].children.len(), 1);
        assert_eq!(syms[0].children[0].name, "run");
        let rendered = format_lsp_symbols(&syms, 4_000);
        assert!(rendered.contains("L1-4 struct Demo"), "{rendered}");
        assert!(rendered.contains("  L2-3 method run — fn(&self)"), "{rendered}");

        let defs = mgr
            .definition(&file, 1, 4, cancel.clone())
            .await
            .expect("expected definition");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].path, "demo.rs");
        assert_eq!((defs[0].line, defs[0].col), (1, 4));

        let refs = mgr
            .references(&file, 1, 4, true, cancel.clone())
            .await
            .expect("expected references");
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[1].line, 3);

        let hover = mgr
            .hover(&file, 1, 4, cancel)
            .await
            .expect("expected hover info");
        assert!(hover.contains("fn main()"), "{hover}");
        assert!(hover.contains("Entry point."), "{hover}");

        let formatted_locs = format_lsp_locations(&dir, &refs, 4_000);
        assert!(
            formatted_locs.contains("demo.rs:1:4: fn main() { let x: u32 = 42; }"),
            "{formatted_locs}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_symbol_positions_with_utf16_columns_and_line_tolerance() {
        let src = "fn alpha() {}\n// 🚀 rocket\nlet val = compute_total(alpha());\n";
        assert_eq!(resolve_symbol_position(src, Some(3), None, Some("compute_total")), Ok((3, 11)));
        assert_eq!(resolve_symbol_position(src, Some(2), None, Some("compute_total")), Ok((3, 11)));
        assert_eq!(resolve_symbol_position(src, Some(2), None, Some("rocket")), Ok((2, 7)));
        assert_eq!(resolve_symbol_position(src, None, None, Some("alpha")), Ok((1, 4)));
        assert!(resolve_symbol_position(src, Some(1), None, Some("missing_sym")).is_err());
    }
}
