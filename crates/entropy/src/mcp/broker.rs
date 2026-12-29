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
const BROKER_CALL_TIMEOUT: Duration = Duration::from_secs(60);
#[cfg(unix)]
const MAX_BROKER_LINE_BYTES: usize = 8 * 1024 * 1024;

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

/// Runs the shared MCP broker daemon listening on `socket_path` until a `shutdown` request or
/// `shutdown_rx` signal arrives.
#[cfg(unix)]
pub async fn run_mcp_broker(
    socket_path: PathBuf,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating broker dir {}", parent.display()))?;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }
    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }

    let listener = UnixListener::bind(&socket_path)
        .with_context(|| format!("binding MCP broker socket at {}", socket_path.display()))?;
    std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", socket_path.display()))?;

    let pool: Arc<Mutex<HashMap<String, PooledEntry>>> = Arc::new(Mutex::new(HashMap::new()));
    let (local_stop_tx, mut local_stop_rx) = tokio::sync::watch::channel(false);

    loop {
        tokio::select! {
            biased;
            _ = shutdown_rx.wait_for(|v| *v) => break,
            _ = local_stop_rx.wait_for(|v| *v) => break,
            accepted = listener.accept() => {
                let (stream, _) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        tracing::warn!(error = %e, "MCP broker accept error");
                        continue;
                    }
                };
                let pool = pool.clone();
                let stop_tx = local_stop_tx.clone();
                tokio::spawn(async move {
                    let (rd, mut wr) = stream.into_split();
                    let mut reader = BufReader::new(rd);
                    let mut line = String::new();
                    loop {
                        line.clear();
                        match reader.read_line(&mut line).await {
                            Ok(0) => break,
                            Ok(n) if n > MAX_BROKER_LINE_BYTES => {
                                let resp = BrokerResponse::err("request exceeds max broker frame size");
                                if let Ok(s) = serde_json::to_string(&resp) {
                                    let _ = wr.write_all(s.as_bytes()).await;
                                    let _ = wr.write_all(b"\n").await;
                                }
                                break;
                            }
                            Ok(_) => {}
                            Err(_) => break,
                        }
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let req: BrokerRequest = match serde_json::from_str(trimmed) {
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
                        let should_shutdown = matches!(req, BrokerRequest::Shutdown);
                        let resp = handle_broker_request(req, &pool).await;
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

    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

#[cfg(not(unix))]
pub async fn run_mcp_broker(
    _socket_path: PathBuf,
    _shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    bail!("Cross-process shared MCP broker is currently supported on Unix platforms only.")
}

#[cfg(unix)]
async fn handle_broker_request(
    req: BrokerRequest,
    pool: &Arc<Mutex<HashMap<String, PooledEntry>>>,
) -> BrokerResponse {
    match req {
        BrokerRequest::Ping => {
            let count = pool.lock().await.len();
            BrokerResponse::ok(json!({ "status": "ok", "servers": count }))
        }
        BrokerRequest::List => {
            let guard = pool.lock().await;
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
            key,
            name,
            workspace,
            config,
        } => {
            let existing = pool.lock().await.get(&key).map(|e| e.client.clone());
            let client = if let Some(c) = existing {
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
                        let mut guard = pool.lock().await;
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
            };
            match client.request_with_restart("tools/list", json!({})).await {
                Ok(tools) => BrokerResponse::ok(json!({ "key": key, "tools": tools })),
                Err(e) => BrokerResponse::err(format!("{e:#}")),
            }
        }
        BrokerRequest::Call {
            key,
            method,
            params,
        } => {
            let client = pool.lock().await.get(&key).map(|e| e.client.clone());
            let Some(client) = client else {
                return BrokerResponse::err(format!("no pooled MCP server for key `{key}`"));
            };
            match client.request_with_restart(&method, params).await {
                Ok(val) => BrokerResponse::ok(val),
                Err(e) => BrokerResponse::err(format!("{e:#}")),
            }
        }
        BrokerRequest::Shutdown => {
            pool.lock().await.clear();
            BrokerResponse::ok(json!({ "shutdown": true }))
        }
    }
}

/// Client for talking to a running local MCP broker socket.
#[derive(Debug, Clone)]
pub struct McpBrokerClient {
    socket_path: PathBuf,
}

impl McpBrokerClient {
    pub fn new(socket_path: PathBuf) -> Self {
        Self { socket_path }
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    #[cfg(unix)]
    async fn round_trip(&self, req: &BrokerRequest, timeout: Duration) -> anyhow::Result<Value> {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::UnixStream;

        let stream = tokio::time::timeout(
            BROKER_CONNECT_TIMEOUT,
            UnixStream::connect(&self.socket_path),
        )
        .await
        .context("timed out connecting to MCP broker")?
        .with_context(|| format!("connecting to MCP broker {}", self.socket_path.display()))?;

        let (rd, mut wr) = stream.into_split();
        let line = serde_json::to_string(req)?;
        wr.write_all(line.as_bytes()).await?;
        wr.write_all(b"\n").await?;
        wr.flush().await?;

        let mut reader = BufReader::new(rd);
        let mut resp_line = String::new();
        tokio::time::timeout(timeout, reader.read_line(&mut resp_line))
            .await
            .context("timed out waiting for MCP broker response")??;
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
        let key = broker_server_key(workspace_root, name, config);
        let val = self
            .round_trip(
                &BrokerRequest::Ensure {
                    key: key.clone(),
                    name: name.to_string(),
                    workspace: workspace_root.display().to_string(),
                    config: Box::new(config.clone()),
                },
                BROKER_CALL_TIMEOUT,
            )
            .await?;
        Ok((key, val.get("tools").cloned().unwrap_or(Value::Null)))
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
        let pool: Arc<Mutex<HashMap<String, PooledEntry>>> = Arc::new(Mutex::new(HashMap::new()));
        let ping = handle_broker_request(BrokerRequest::Ping, &pool).await;
        assert!(ping.ok);
        assert_eq!(ping.result.unwrap()["servers"], 0);
        let list = handle_broker_request(BrokerRequest::List, &pool).await;
        assert!(list.ok);
        assert_eq!(list.result.unwrap()["servers"].as_array().unwrap().len(), 0);
        let missing = handle_broker_request(
            BrokerRequest::Call {
                key: "missing".into(),
                method: "tools/list".into(),
                params: json!({}),
            },
            &pool,
        )
        .await;
        assert!(!missing.ok);
        let shut = handle_broker_request(BrokerRequest::Shutdown, &pool).await;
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
        let handle = tokio::spawn(async move { run_mcp_broker(sock_srv, stop_rx).await });

        for _ in 0..40 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(sock.exists(), "broker socket should exist");
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "broker socket must be 0600");

        let client = McpBrokerClient::new(sock.clone());
        match client.ping().await {
            Ok(n) => {
                assert_eq!(n, 0);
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
}
