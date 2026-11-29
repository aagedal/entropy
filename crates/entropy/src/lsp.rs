//! Lightweight persistent stdio LSP diagnostics client for `post_edit_check`.
//!
//! Keeps language servers (`rust-analyzer`, `typescript-language-server`, `pyright-langserver`,
//! `gopls`, `clangd`, or custom `[lsp.<name>]` entries in `config.toml`) warm across turns and
//! lazily spawns them only on the first edit to a matching file extension.
//!
//! Adds **zero** extra tool schemas to the prompt—diagnostics are appended cleanly to `edit` /
//! `write` tool results through the existing batched `post_edit_check` pipeline.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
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
/// Maximum number of diagnostics reported per batch (errors prioritized over warnings).
const MAX_REPORTED_DIAGNOSTICS: usize = 20;
/// Maximum formatted character length appended to an edit tool result.
const MAX_FORMATTED_CHARS: usize = 2_000;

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

struct DiagnosticEntry {
    revision: u64,
    items: Vec<LspDiagnostic>,
}

struct LspShared {
    pending: std::sync::Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>,
    diagnostics: std::sync::Mutex<HashMap<String, DiagnosticEntry>>,
    diag_notify: Notify,
}

struct LspClient {
    _child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    next_id: AtomicU64,
    shared: Arc<LspShared>,
    doc_versions: Mutex<HashMap<String, i32>>,
    _reader_task: tokio::task::JoinHandle<()>,
}

impl LspClient {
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
        });

        let reader_shared = shared.clone();
        let reader_stdin = stdin.clone();
        let reader_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            while let Ok(Some(msg)) = read_lsp_message(&mut reader).await {
                if let Some(id) = msg.get("id") {
                    if msg.get("method").is_some() {
                        // Server-to-client request (e.g. `workspace/configuration`,
                        // `client/registerCapability`, `window/workDoneProgress/create`).
                        // Reply politely with `result: null` so servers never block.
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": Value::Null
                        });
                        let _ = send_lsp_message(&reader_stdin, &reply).await;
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
                    {
                        let mut guard = reader_shared.diagnostics.lock().unwrap();
                        let next_rev = guard.get(uri).map_or(1, |e| e.revision.saturating_add(1));
                        guard.insert(
                            uri.to_string(),
                            DiagnosticEntry {
                                revision: next_rev,
                                items: parsed,
                            },
                        );
                    }
                    reader_shared.diag_notify.notify_waiters();
                }
            }
            // Wake any pending requests if the server exited unexpectedly.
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
            _reader_task: reader_task,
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
        self.shared
            .diagnostics
            .lock()
            .unwrap()
            .get(uri)
            .map_or(0, |e| e.revision)
    }

    fn diagnostics_of(&self, uri: &str) -> Vec<LspDiagnostic> {
        self.shared
            .diagnostics
            .lock()
            .unwrap()
            .get(uri)
            .map(|e| e.items.clone())
            .unwrap_or_default()
    }

    async fn sync_file(&self, path: &Path) -> anyhow::Result<(String, u64)> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let text = tokio::fs::read_to_string(&canonical).await?;
        let uri = path_to_file_uri(&canonical);
        let prev_rev = self.revision_of(&uri);
        let mut versions = self.doc_versions.lock().await;
        if let Some(ver) = versions.get_mut(&uri) {
            *ver += 1;
            let version = *ver;
            drop(versions);
            self.notify(
                "textDocument/didChange",
                json!({
                    "textDocument": { "uri": uri, "version": version },
                    "contentChanges": [{ "text": text }],
                }),
            )
            .await?;
            self.notify(
                "textDocument/didSave",
                json!({
                    "textDocument": { "uri": uri },
                    "text": text,
                }),
            )
            .await?;
        } else {
            versions.insert(uri.clone(), 1);
            drop(versions);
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
            let all_updated = tracked
                .iter()
                .all(|(uri, prev)| self.revision_of(uri) > *prev);
            if all_updated {
                break;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() || *cancel.borrow() {
                break;
            }
            let notified = self.shared.diag_notify.notified();
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(remaining) => break,
                _ = cancel.wait_for(|s| *s) => break,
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
            if cfg.disabled {
                continue;
            }
            if cfg
                .extensions
                .iter()
                .any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext_lower))
            {
                return Some((name.clone(), cfg.clone()));
            }
        }
        if !self.auto_detect {
            return None;
        }
        builtin_lsp_for_extension(&ext_lower)
    }

    async fn get_or_spawn(
        &self,
        server_name: &str,
        cfg: &LspServerConfig,
    ) -> Option<Arc<LspClient>> {
        if let Some(client) = self.clients.lock().await.get(server_name).cloned() {
            return Some(client);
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

        // Group edited files by matching language server.
        let mut by_server: BTreeMap<String, (LspServerConfig, Vec<PathBuf>)> = BTreeMap::new();
        for path in edited_paths {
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
                match client.sync_file(&path).await {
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
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {"textDocumentSync": 1}}})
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
            .diagnostics_for_paths(std::slice::from_ref(&file), cancel)
            .await;
        assert!(diag2.is_none(), "expected clean diagnostics after fix, got: {diag2:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
