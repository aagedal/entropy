//! Cross-process shared MCP broker (`entropy --mcp-broker`, inspired by OpenCode 2.x).
//!
//! Allows multiple `entropy` terminal windows or `--worktree` sessions on the same machine to
//! multiplex onto already-warm stdio MCP server processes over a private (`0o600`) local Unix
//! domain socket, eliminating duplicate Node/Python MCP subprocesses and RAM overhead.
//!
//! Servers are keyed by a SHA-256 digest over `(canonical_workspace, server_name, command, args,
//! sorted_env)` so distinct workspaces or environments never cross-contaminate.

#[cfg(unix)]
use std::collections::HashMap;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::Arc;
use std::time::Duration;

#[cfg(unix)]
use anyhow::Context;
use anyhow::bail;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(unix)]
use tokio::sync::Mutex;

use crate::config::McpServerConfig;
use super::oauth::sha256;
#[cfg(unix)]
use super::stdio::StdioMcpClient;

const BROKER_CONNECT_TIMEOUT: Duration = Duration::from_millis(250);
const BROKER_CALL_TIMEOUT: Duration = Duration::from_secs(300);
#[cfg(unix)]
const MAX_BROKER_LINE_BYTES: usize = 8 * 1024 * 1024;
#[cfg(unix)]
const MAX_TOOLS_LIST_PAGES: usize = 64;

/// Returns the default local socket path for the shared MCP broker.
/// Respects `ENTROPY_MCP_BROKER_SOCK` when set.
pub fn default_broker_socket_path() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("ENTROPY_MCP_BROKER_SOCK") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let dirs = directories::ProjectDirs::from("me", "aagedal", "Entropy")?;
    Some(dirs.data_dir().join("mcp-broker.sock"))
}

/// Returns the path of the shared secret that broker clients must present.
///
/// It lives in `~/.config/entropy`, which every OS sandbox backend withholds from sandboxed
/// shell commands. The socket itself sits in the data dir, which sandboxed commands can still
/// reach (a read-only mount does not stop `connect()`), so the `0600` socket mode and the UID
/// check alone would let a sandboxed command ask the broker to spawn an unsandboxed process.
pub fn default_broker_token_path() -> Option<PathBuf> {
    let base = directories::BaseDirs::new()?;
    Some(
        base.home_dir()
            .join(".config")
            .join("entropy")
            .join("mcp-broker.token"),
    )
}

#[cfg(unix)]
const BROKER_TOKEN_HEX_LEN: usize = 64;

/// Reads the broker's shared secret from `path`, creating it (`0600`, 32 random bytes as hex)
/// when it does not exist yet. Concurrent creators race on a no-clobber `hard_link`, so every
/// process ends up reading the same token.
#[cfg(unix)]
pub fn load_or_create_broker_token(path: &Path) -> anyhow::Result<String> {
    use std::os::unix::fs::MetadataExt;

    fn read_existing(path: &Path) -> anyhow::Result<Option<String>> {
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| format!("inspecting {}", path.display()));
            }
        };
        if !meta.file_type().is_file() {
            bail!("MCP broker token {} is not a regular file", path.display());
        }
        if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            bail!(
                "MCP broker token {} must be owned by you and not readable by others (chmod 600)",
                path.display()
            );
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let token = raw.trim();
        if token.len() != BROKER_TOKEN_HEX_LEN || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!(
                "MCP broker token {} is malformed; delete it to generate a new one",
                path.display()
            );
        }
        Ok(Some(token.to_string()))
    }

    if let Some(token) = read_existing(path)? {
        return Ok(token);
    }
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|e| anyhow::anyhow!("generating MCP broker token: {e}"))?;
    let token = hex::encode(bytes);
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    crate::fs_util::atomic_write_private(&tmp, token.as_bytes())
        .with_context(|| format!("writing {}", tmp.display()))?;
    let linked = std::fs::hard_link(&tmp, path);
    let _ = std::fs::remove_file(&tmp);
    match linked {
        Ok(()) => Ok(token),
        // Another process won the race; use its token.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => read_existing(path)?
            .ok_or_else(|| anyhow::anyhow!("MCP broker token {} vanished", path.display())),
        Err(e) => Err(e).with_context(|| format!("creating {}", path.display())),
    }
}

#[cfg(not(unix))]
pub fn load_or_create_broker_token(_path: &Path) -> anyhow::Result<String> {
    bail!("Cross-process shared MCP broker is currently supported on Unix platforms only.")
}

/// Computes a deterministic SHA-256 key isolating pooled MCP servers by workspace, name,
/// command, args, and environment variables.
pub fn broker_server_key(workspace_root: &Path, name: &str, cfg: &McpServerConfig) -> String {
    let canon_ws = std::fs::canonicalize(workspace_root)
        .unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut payload = String::new();
    payload.push_str(&canon_ws.to_string_lossy());
    payload.push('\0');
    payload.push_str(name);
    payload.push('\0');
    payload.push_str(&cfg.command);
    payload.push('\0');
    payload.push_str(cfg.protocol.as_deref().unwrap_or(""));
    payload.push('\0');
    for arg in &cfg.args {
        payload.push_str(arg);
        payload.push('\0');
    }
    payload.push('\x1e');
    for (k, v) in &cfg.env {
        payload.push_str(k);
        payload.push('=');
        payload.push_str(v);
        payload.push('\0');
    }
    hex::encode(sha256(payload.as_bytes()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum BrokerRequest {
    Ping,
    List,
    Ensure {
        key: String,
        name: String,
        workspace: String,
        config: Box<McpServerConfig>,
    },
    Call {
        key: String,
        method: String,
        params: Value,
    },
    Shutdown,
}

/// One request frame on the broker socket: the shared secret plus the request itself.
#[cfg(unix)]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BrokerEnvelope {
    #[serde(default)]
    token: String,
    #[serde(flatten)]
    req: BrokerRequest,
}

#[cfg(unix)]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BrokerResponse {
    ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[cfg(unix)]
impl BrokerResponse {
    fn ok(result: Value) -> Self {
        Self {
            ok: true,
            result: Some(result),
            error: None,
        }
    }

    fn err(msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            result: None,
            error: Some(msg.into()),
        }
    }
}

#[cfg(unix)]
struct PooledEntry {
    name: String,
    workspace: String,
    client: Arc<StdioMcpClient>,
}

/// Summary of one active pooled MCP server held by the broker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokerServerSummary {
    pub key: String,
    pub name: String,
    pub workspace: String,
}

#[cfg(unix)]
struct BrokerState {
    pool: Mutex<HashMap<String, PooledEntry>>,
    connect_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

#[cfg(unix)]
impl BrokerState {
    fn new() -> Self {
        Self {
            pool: Mutex::new(HashMap::new()),
            connect_locks: Mutex::new(HashMap::new()),
        }
    }

    async fn connect_lock(&self, key: &str) -> Arc<Mutex<()>> {
        let mut locks = self.connect_locks.lock().await;
        locks
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }
}

/// Runs the shared MCP broker daemon listening on `socket_path` until a `shutdown` request or
/// `shutdown_rx` signal arrives.
#[cfg(unix)]
pub async fn run_mcp_broker(
    socket_path: PathBuf,
    token: String,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use tokio::io::{AsyncWriteExt, BufReader};
    use tokio::net::{UnixListener, UnixStream};
    use tokio::task::JoinSet;

    if let Some(parent) = socket_path.parent() {
        crate::fs_util::create_private_dir_all(parent)
            .with_context(|| format!("creating private broker dir {}", parent.display()))?;
        let meta = std::fs::symlink_metadata(parent)
            .with_context(|| format!("inspecting broker dir {}", parent.display()))?;
        let mode = meta.permissions().mode() & 0o777;
        let my_uid = unsafe { libc::geteuid() };
        if meta.uid() != my_uid {
            bail!(
                "refusing to bind MCP broker socket in directory owned by another user: {}",
                parent.display()
            );
        }
        if mode & 0o077 != 0 {
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
                .with_context(|| format!("hardening broker dir {} to 0700", parent.display()))?;
        }
    }

    // Refuse to clobber a live broker; otherwise clean up stale socket or dangling symlink.
    if std::fs::symlink_metadata(&socket_path).is_ok() {
        if tokio::time::timeout(BROKER_CONNECT_TIMEOUT, UnixStream::connect(&socket_path))
            .await
            .is_ok_and(|res| res.is_ok())
        {
            bail!(
                "MCP broker is already running at {}",
                socket_path.display()
            );
        }
        std::fs::remove_file(&socket_path)
            .with_context(|| format!("removing stale broker socket {}", socket_path.display()))?;
    }

    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("binding MCP broker socket at {}", socket_path.display()))?;
    std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", socket_path.display()))?;

    if token.is_empty() {
        bail!("refusing to start MCP broker without a client token");
    }
    let token: Arc<str> = Arc::from(token);
    let my_uid = unsafe { libc::geteuid() };
    let state = Arc::new(BrokerState::new());
    let (local_stop_tx, mut local_stop_rx) = tokio::sync::watch::channel(false);
    let mut conns: JoinSet<()> = JoinSet::new();

    loop {
        tokio::select! {
            biased;
            _ = shutdown_rx.wait_for(|v| *v) => break,
            _ = local_stop_rx.wait_for(|v| *v) => break,
            Some(_) = conns.join_next(), if !conns.is_empty() => {}
            accepted = listener.accept() => {
                let (stream, _) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        tracing::warn!(error = %e, "MCP broker accept error");
                        continue;
                    }
                };
                match stream.peer_cred() {
                    Ok(cred) if cred.uid() == my_uid => {}
                    Ok(cred) => {
                        tracing::warn!(
                            peer_uid = cred.uid(),
                            expected_uid = my_uid,
                            "MCP broker rejected connection from unexpected UID"
                        );
                        continue;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "MCP broker failed to read peer credentials");
                        continue;
                    }
                }
                let state = state.clone();
                let token = token.clone();
                let stop_tx = local_stop_tx.clone();
                conns.spawn(async move {
                    let (rd, mut wr) = stream.into_split();
                    let mut reader = BufReader::new(rd);
                    loop {
                        let line = match super::stdio::read_bounded_stdio_line(
                            &mut reader,
                            MAX_BROKER_LINE_BYTES,
                        )
                        .await
                        {
                            Ok(Some(l)) => l,
                            Ok(None) => break,
                            Err(super::stdio::StdioReadError::FrameTooLarge(_)) => {
                                let resp = BrokerResponse::err("request exceeds max broker frame size");
                                if let Ok(s) = serde_json::to_string(&resp) {
                                    let _ = wr.write_all(s.as_bytes()).await;
                                    let _ = wr.write_all(b"\n").await;
                                    let _ = wr.flush().await;
                                }
                                break;
                            }
                            Err(super::stdio::StdioReadError::Io(_)) => break,
                        };
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let envelope: BrokerEnvelope = match serde_json::from_str(trimmed) {
                            Ok(r) => r,
                            Err(e) => {
                                let resp = BrokerResponse::err(format!("invalid request: {e}"));
                                if let Ok(s) = serde_json::to_string(&resp) {
                                    let _ = wr.write_all(s.as_bytes()).await;
                                    let _ = wr.write_all(b"\n").await;
                                    let _ = wr.flush().await;
                                }
                                continue;
                            }
                        };
                        if !super::oauth::constant_time_eq(
                            envelope.token.as_bytes(),
                            token.as_bytes(),
                        ) {
                            tracing::warn!("MCP broker rejected request with a missing or wrong token");
                            let resp = BrokerResponse::err("unauthorized: missing or wrong broker token");
                            if let Ok(s) = serde_json::to_string(&resp) {
                                let _ = wr.write_all(s.as_bytes()).await;
                                let _ = wr.write_all(b"\n").await;
                                let _ = wr.flush().await;
                            }
                            break;
                        }
                        let req = envelope.req;
                        let should_shutdown = matches!(req, BrokerRequest::Shutdown);
                        let resp = handle_broker_request(req, &state).await;
                        if let Ok(s) = serde_json::to_string(&resp) {
                            let _ = wr.write_all(s.as_bytes()).await;
                            let _ = wr.write_all(b"\n").await;
                            let _ = wr.flush().await;
                        }
                        if should_shutdown {
                            let _ = stop_tx.send(true);
                            break;
                        }
                    }
                });
            }
        }
    }

    conns.abort_all();
    while conns.join_next().await.is_some() {}
    state.pool.lock().await.clear();
    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

#[cfg(not(unix))]
pub async fn run_mcp_broker(
    _socket_path: PathBuf,
    _token: String,
    _shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    bail!("Cross-process shared MCP broker is currently supported on Unix platforms only.")
}

#[cfg(unix)]
async fn collect_all_tools(client: &StdioMcpClient) -> anyhow::Result<Value> {
    let mut all_tools: Vec<Value> = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..MAX_TOOLS_LIST_PAGES {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let page = client.request_with_restart("tools/list", params).await?;
        if let Some(arr) = page.get("tools").and_then(Value::as_array) {
            all_tools.extend(arr.iter().cloned());
        }
        let next = page
            .get("nextCursor")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if next.is_none() || next == cursor {
            break;
        }
        cursor = next;
    }
    Ok(json!({ "tools": all_tools }))
}

#[cfg(unix)]
async fn handle_broker_request(req: BrokerRequest, state: &BrokerState) -> BrokerResponse {
    match req {
        BrokerRequest::Ping => {
            let count = state.pool.lock().await.len();
            BrokerResponse::ok(json!({ "status": "ok", "servers": count }))
        }
        BrokerRequest::List => {
            let guard = state.pool.lock().await;
            let items: Vec<BrokerServerSummary> = guard
                .iter()
                .map(|(k, e)| BrokerServerSummary {
                    key: k.clone(),
                    name: e.name.clone(),
                    workspace: e.workspace.clone(),
                })
                .collect();
            BrokerResponse::ok(json!({ "servers": items }))
        }
        BrokerRequest::Ensure {
            key: _client_key,
            name,
            workspace,
            config,
        } => {
            // Always recompute the isolation key server-side so no client can poison another
            // workspace's pool slot with an arbitrary key.
            let key = broker_server_key(Path::new(&workspace), &name, &config);
            let existing = state.pool.lock().await.get(&key).map(|e| e.client.clone());
            let client = if let Some(c) = existing {
                c
            } else {
                let lock = state.connect_lock(&key).await;
                let _connect_guard = lock.lock().await;
                if let Some(c) = state.pool.lock().await.get(&key).map(|e| e.client.clone()) {
                    c
                } else {
                    match StdioMcpClient::connect(
                        &name,
                        *config,
                        PathBuf::from(&workspace),
                        Arc::from(Vec::<String>::new()),
                    )
                    .await
                    {
                        Ok(c) => {
                            let arc = Arc::new(c);
                            let mut guard = state.pool.lock().await;
                            guard
                                .entry(key.clone())
                                .or_insert_with(|| PooledEntry {
                                    name: name.clone(),
                                    workspace: workspace.clone(),
                                    client: arc.clone(),
                                })
                                .client
                                .clone()
                        }
                        Err(e) => return BrokerResponse::err(format!("{e:#}")),
                    }
                }
            };
            match collect_all_tools(&client).await {
                Ok(tools) => BrokerResponse::ok(json!({ "key": key, "tools": tools })),
                Err(e) => BrokerResponse::err(format!("{e:#}")),
            }
        }
        BrokerRequest::Call {
            key,
            method,
            params,
        } => {
            let client = state.pool.lock().await.get(&key).map(|e| e.client.clone());
            let Some(client) = client else {
                return BrokerResponse::err(format!("no pooled MCP server for key `{key}`"));
            };
            match client.request_with_restart(&method, params).await {
                Ok(val) => BrokerResponse::ok(val),
                Err(e) => BrokerResponse::err(format!("{e:#}")),
            }
        }
        BrokerRequest::Shutdown => {
            state.pool.lock().await.clear();
            BrokerResponse::ok(json!({ "shutdown": true }))
        }
    }
}

/// Client for talking to a running local MCP broker socket.
#[derive(Debug, Clone)]
pub struct McpBrokerClient {
    socket_path: PathBuf,
    // Only sent by the Unix transport; the broker is Unix-only.
    #[cfg_attr(not(unix), allow(dead_code))]
    token: String,
}

impl McpBrokerClient {
    /// `token` is the shared secret from [`load_or_create_broker_token`].
    pub fn new(socket_path: PathBuf, token: String) -> Self {
        Self { socket_path, token }
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    #[cfg(unix)]
    async fn round_trip(&self, req: &BrokerRequest, timeout: Duration) -> anyhow::Result<Value> {
        use tokio::io::{AsyncWriteExt, BufReader};
        use tokio::net::UnixStream;

        let stream = tokio::time::timeout(
            BROKER_CONNECT_TIMEOUT,
            UnixStream::connect(&self.socket_path),
        )
        .await
        .context("timed out connecting to MCP broker")?
        .with_context(|| format!("connecting to MCP broker {}", self.socket_path.display()))?;

        let (rd, mut wr) = stream.into_split();
        let line = serde_json::to_string(&BrokerEnvelope {
            token: self.token.clone(),
            req: req.clone(),
        })?;
        wr.write_all(line.as_bytes()).await?;
        wr.write_all(b"\n").await?;
        wr.flush().await?;

        let mut reader = BufReader::new(rd);
        let resp_line = match tokio::time::timeout(
            timeout,
            super::stdio::read_bounded_stdio_line(&mut reader, MAX_BROKER_LINE_BYTES),
        )
        .await
        .context("timed out waiting for MCP broker response")?
        {
            Ok(Some(line)) => line,
            Ok(None) => bail!("MCP broker closed connection without replying"),
            Err(super::stdio::StdioReadError::FrameTooLarge(msg)) => bail!("{msg}"),
            Err(super::stdio::StdioReadError::Io(e)) => return Err(e.into()),
        };
        let resp: BrokerResponse =
            serde_json::from_str(resp_line.trim()).context("invalid MCP broker JSON response")?;
        if resp.ok {
            Ok(resp.result.unwrap_or(Value::Null))
        } else {
            bail!(
                "{}",
                resp.error
                    .unwrap_or_else(|| "unknown MCP broker error".to_string())
            )
        }
    }

    #[cfg(not(unix))]
    async fn round_trip(&self, _req: &BrokerRequest, _timeout: Duration) -> anyhow::Result<Value> {
        bail!("MCP broker client is supported on Unix platforms only")
    }

    pub async fn ping(&self) -> anyhow::Result<usize> {
        let val = self
            .round_trip(&BrokerRequest::Ping, BROKER_CONNECT_TIMEOUT)
            .await?;
        Ok(val
            .get("servers")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize)
    }

    pub async fn list_servers(&self) -> anyhow::Result<Vec<BrokerServerSummary>> {
        let val = self
            .round_trip(&BrokerRequest::List, BROKER_CALL_TIMEOUT)
            .await?;
        let arr = val.get("servers").cloned().unwrap_or_else(|| json!([]));
        Ok(serde_json::from_value(arr)?)
    }

    pub async fn ensure_server(
        &self,
        workspace_root: &Path,
        name: &str,
        config: &McpServerConfig,
    ) -> anyhow::Result<(String, Value)> {
        let abs_ws = std::fs::canonicalize(workspace_root).unwrap_or_else(|_| {
            if workspace_root.is_absolute() {
                workspace_root.to_path_buf()
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(workspace_root))
                    .unwrap_or_else(|_| workspace_root.to_path_buf())
            }
        });
        let key = broker_server_key(&abs_ws, name, config);
        let val = self
            .round_trip(
                &BrokerRequest::Ensure {
                    key: key.clone(),
                    name: name.to_string(),
                    workspace: abs_ws.display().to_string(),
                    config: Box::new(config.clone()),
                },
                BROKER_CALL_TIMEOUT,
            )
            .await?;
        let server_key = val
            .get("key")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or(key);
        Ok((server_key, val.get("tools").cloned().unwrap_or(Value::Null)))
    }

    pub async fn call_method(
        &self,
        key: &str,
        method: &str,
        params: Value,
    ) -> anyhow::Result<Value> {
        self.round_trip(
            &BrokerRequest::Call {
                key: key.to_string(),
                method: method.to_string(),
                params,
            },
            BROKER_CALL_TIMEOUT,
        )
        .await
    }

    pub async fn shutdown(&self) -> anyhow::Result<()> {
        let _ = self
            .round_trip(&BrokerRequest::Shutdown, BROKER_CONNECT_TIMEOUT)
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broker_server_key_isolates_workspace_and_env() {
        let cfg_a = McpServerConfig {
            command: "npx".into(),
            args: vec!["-y".into(), "demo-mcp".into()],
            ..Default::default()
        };
        let mut cfg_b = cfg_a.clone();
        cfg_b.env.insert("TOKEN".into(), "secret".into());

        let k1 = broker_server_key(Path::new("/tmp/ws-a"), "fs", &cfg_a);
        let k2 = broker_server_key(Path::new("/tmp/ws-b"), "fs", &cfg_a);
        let k3 = broker_server_key(Path::new("/tmp/ws-a"), "fs", &cfg_b);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_eq!(k1, broker_server_key(Path::new("/tmp/ws-a"), "fs", &cfg_a));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broker_handles_ping_list_permissions_and_clean_shutdown() {
        use std::os::unix::fs::PermissionsExt;

        // 1. In-process protocol dispatch verification (works even under strict OS sandboxes).
        let state = BrokerState::new();
        let ping = handle_broker_request(BrokerRequest::Ping, &state).await;
        assert!(ping.ok);
        assert_eq!(ping.result.unwrap()["servers"], 0);
        let list = handle_broker_request(BrokerRequest::List, &state).await;
        assert!(list.ok);
        assert_eq!(list.result.unwrap()["servers"].as_array().unwrap().len(), 0);
        let missing = handle_broker_request(
            BrokerRequest::Call {
                key: "missing".into(),
                method: "tools/list".into(),
                params: json!({}),
            },
            &state,
        )
        .await;
        assert!(!missing.ok);
        let shut = handle_broker_request(BrokerRequest::Shutdown, &state).await;
        assert!(shut.ok);

        // 2. Live Unix-domain-socket bind, 0600 permissions, round-trip, and cleanup.
        let dir = PathBuf::from("/tmp").join(format!(
            "entropy-mcp-broker-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sock = dir.join("broker.sock");
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);

        let sock_srv = sock.clone();
        let token = "ab".repeat(32);
        let token_srv = token.clone();
        let handle =
            tokio::spawn(async move { run_mcp_broker(sock_srv, token_srv, stop_rx).await });

        for _ in 0..40 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(sock.exists(), "broker socket should exist");
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "broker socket must be 0600");

        let client = McpBrokerClient::new(sock.clone(), token.clone());
        match client.ping().await {
            Ok(n) => {
                assert_eq!(n, 0);
                // A same-UID peer without the token (e.g. a sandboxed shell command that can
                // reach the socket) must not be able to drive the broker.
                let intruder = McpBrokerClient::new(sock.clone(), "cd".repeat(32));
                let err = intruder.list_servers().await.unwrap_err();
                assert!(format!("{err:#}").contains("unauthorized"), "{err:#}");
                let tokenless = McpBrokerClient::new(sock.clone(), String::new());
                assert!(tokenless.shutdown().await.is_err());
                assert!(client.list_servers().await.unwrap().is_empty());
                client.shutdown().await.unwrap();
            }
            Err(e) if format!("{e:#}").contains("Operation not permitted") => {
                // Running inside a sandbox that forbids AF_UNIX connect; still verify clean teardown.
                let _ = stop_tx.send(true);
            }
            Err(e) => panic!("unexpected broker ping failure: {e:#}"),
        }
        let _ = stop_tx.send(true);
        handle.await.unwrap().unwrap();
        assert!(!sock.exists(), "socket cleaned up on shutdown");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn broker_token_is_created_private_and_reused() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir()
            .join(format!("entropy-mcp-broker-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("cfg").join("mcp-broker.token");
        let first = load_or_create_broker_token(&path).unwrap();
        assert_eq!(first.len(), 64);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(load_or_create_broker_token(&path).unwrap(), first);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(load_or_create_broker_token(&path).is_err(), "loose permissions are refused");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
