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

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use futures_util::future::join_all;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, watch};

use crate::config::McpServerConfig;
use crate::engine::ApprovalPolicy;
use crate::tools::{OutputCallback, ToolProvider, clip};

const MCP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_LIST_PAGES: usize = 20;
/// When more than this many MCP tools are configured, expose deferred `mcp_discover` + `mcp_call`
/// (~120 tokens) instead of injecting every MCP tool schema into the base request.
pub const LAZY_MCP_THRESHOLD: usize = 5;

/// Metadata for a single discovered MCP tool.
#[derive(Debug, Clone)]
pub struct McpToolInfo {
    /// Namespaced tool name exposed to the model: `mcp__<server>__<tool>`.
    pub qualified_name: String,
    pub server: String,
    pub remote_name: String,
    pub description: String,
    pub input_schema: Value,
}

/// Status summary for one configured MCP server (for UI inspection like `/mcp`).
#[derive(Debug, Clone)]
pub struct McpServerStatus {
    pub name: String,
    /// Display target (executable command for stdio, or endpoint URL for Streamable HTTP).
    pub command: String,
    pub connected: bool,
    pub tools: Vec<String>,
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Stdio MCP client (with transparent auto-restart on EOF / broken pipe)
// ---------------------------------------------------------------------------

struct StdioProcess {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

struct StdioMcpClient {
    name: String,
    cfg: McpServerConfig,
    cwd: PathBuf,
    /// Serializes process I/O and allows transparent respawn when the child exits mid-session.
    proc: Mutex<Option<StdioProcess>>,
    next_id: AtomicU64,
}

impl StdioMcpClient {
    async fn connect(name: &str, cfg: McpServerConfig, cwd: PathBuf) -> anyhow::Result<Self> {
        if cfg.command.trim().is_empty() {
            bail!("MCP server `{name}` has neither `command` nor `url` configured");
        }
        let client = Self {
            name: name.to_string(),
            cfg,
            cwd,
            proc: Mutex::new(None),
            next_id: AtomicU64::new(1),
        };
        client.ensure_started().await?;
        Ok(client)
    }

    async fn spawn_and_handshake(&self) -> anyhow::Result<StdioProcess> {
        let mut cmd = Command::new(&self.cfg.command);
        cmd.args(&self.cfg.args)
            .current_dir(&self.cwd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        for (k, v) in &self.cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning MCP server `{}` ({})", self.name, self.cfg.command))?;
        let stdin = child.stdin.take().context("MCP stdin not piped")?;
        let stdout = child.stdout.take().context("MCP stdout not piped")?;
        let mut proc = StdioProcess {
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
        };

        let init_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let _ = send_stdio_request(
            &self.name,
            &mut proc,
            init_id,
            "initialize",
            initialize_params(),
        )
        .await
        .with_context(|| format!("initializing MCP server `{}`", self.name))?;
        send_stdio_notify(&mut proc, "notifications/initialized", json!({})).await?;
        Ok(proc)
    }

    async fn ensure_started(&self) -> anyhow::Result<()> {
        let mut guard = self.proc.lock().await;
        if guard.is_none() {
            *guard = Some(self.spawn_and_handshake().await?);
        }
        Ok(())
    }

    /// Sends one JSON-RPC request; if the child closed stdout or broke pipe, transparently
    /// restarts the server once and retries the request.
    async fn request_with_restart(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        let mut guard = self.proc.lock().await;
        for attempt in 0..2 {
            if guard.is_none() {
                *guard = Some(self.spawn_and_handshake().await?);
            }
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            let proc = guard.as_mut().expect("spawned above");
            match send_stdio_request(&self.name, proc, id, method, params.clone()).await {
                Ok(val) => return Ok(val),
                Err(err) if attempt == 0 && is_stdio_transport_error(&err) => {
                    tracing::debug!(
                        server = %self.name,
                        method,
                        error = %err,
                        "MCP stdio server disconnected; restarting"
                    );
                    // Drop the dead child so `kill_on_drop` cleans it up before respawning.
                    *guard = None;
                    continue;
                }
                Err(err) => return Err(err),
            }
        }
        bail!("MCP server `{}` failed after restart", self.name)
    }
}

fn is_stdio_transport_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("closed stdout")
        || msg.contains("broken pipe")
        || msg.contains("unexpected eof")
        || msg.contains("connection reset")
}

async fn send_stdio_notify(proc: &mut StdioProcess, method: &str, params: Value) -> anyhow::Result<()> {
    let payload = json!({
        "jsonrpc": "2.0",
        "method": method,
        "params": params
    });
    let mut line = serde_json::to_string(&payload)?;
    line.push('\n');
    proc.stdin.write_all(line.as_bytes()).await?;
    proc.stdin.flush().await?;
    Ok(())
}

async fn send_stdio_request(
    server_name: &str,
    proc: &mut StdioProcess,
    id: u64,
    method: &str,
    params: Value,
) -> anyhow::Result<Value> {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    });
    let mut line = serde_json::to_string(&payload)?;
    line.push('\n');
    proc.stdin.write_all(line.as_bytes()).await?;
    proc.stdin.flush().await?;

    let read_fut = async {
        let mut buf = String::new();
        loop {
            buf.clear();
            let n = proc.stdout.read_line(&mut buf).await?;
            if n == 0 {
                bail!("MCP server `{server_name}` closed stdout");
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(res) = extract_jsonrpc_response(&val, id) {
                return res;
            }
        }
    };

    tokio::time::timeout(MCP_REQUEST_TIMEOUT, read_fut)
        .await
        .with_context(|| format!("MCP request `{method}` timed out"))?
}

// ---------------------------------------------------------------------------
// Streamable HTTP MCP client (MCP 2025-03-26 JSON-RPC over HTTP + SSE)
// ---------------------------------------------------------------------------

struct HttpMcpClient {
    name: String,
    url: String,
    cfg: McpServerConfig,
    http: reqwest::Client,
    session_id: Mutex<Option<String>>,
    next_id: AtomicU64,
}

impl HttpMcpClient {
    async fn connect(name: &str, cfg: McpServerConfig) -> anyhow::Result<Self> {
        let url = cfg
            .url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .context("Streamable HTTP MCP server missing `url`")?
            .to_string();
        let client = Self {
            name: name.to_string(),
            url,
            cfg,
            http: crate::wire::http_client(),
            session_id: Mutex::new(None),
            next_id: AtomicU64::new(1),
        };
        client.initialize().await?;
        Ok(client)
    }

    async fn initialize(&self) -> anyhow::Result<()> {
        let _ = self
            .post_jsonrpc("initialize", initialize_params(), true)
            .await
            .map_err(HttpMcpError::into_anyhow)
            .with_context(|| format!("initializing Streamable HTTP MCP server `{}`", self.name))?;
        // Notification — remote servers typically respond `202 Accepted` with empty body.
        let _ = self
            .post_notification("notifications/initialized", json!({}))
            .await;
        Ok(())
    }

    async fn request_with_reinit(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        match self.post_jsonrpc(method, params.clone(), false).await {
            Ok(v) => Ok(v),
            Err(HttpMcpError::SessionExpired) => {
                tracing::debug!(server = %self.name, "MCP HTTP session expired (404); re-initializing");
                *self.session_id.lock().await = None;
                self.initialize().await?;
                self.post_jsonrpc(method, params, false)
                    .await
                    .map_err(HttpMcpError::into_anyhow)
            }
            Err(err) => Err(err.into_anyhow()),
        }
    }

    async fn build_post(&self, payload: &Value) -> reqwest::RequestBuilder {
        let mut req = self
            .http
            .post(&self.url)
            .timeout(MCP_REQUEST_TIMEOUT)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
            .json(payload);
        if let Some(sid) = self.session_id.lock().await.clone() {
            req = req.header("Mcp-Session-Id", sid);
        }
        if let Some(token) = self.cfg.resolved_bearer_token() {
            req = req.bearer_auth(token);
        }
        for (k, v) in &self.cfg.headers {
            req = req.header(k, v);
        }
        req
    }

    async fn post_notification(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let resp = self.build_post(&payload).await.send().await?;
        if let Some(sid) = extract_session_id(resp.headers()) {
            *self.session_id.lock().await = Some(sid);
        }
        Ok(())
    }

    async fn post_jsonrpc(
        &self,
        method: &str,
        params: Value,
        is_init: bool,
    ) -> Result<Value, HttpMcpError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let resp = self
            .build_post(&payload)
            .await
            .send()
            .await
            .with_context(|| format!("reaching MCP server `{}` ({})", self.name, self.url))
            .map_err(HttpMcpError::Other)?;

        if let Some(sid) = extract_session_id(resp.headers()) {
            *self.session_id.lock().await = Some(sid);
        }

        let status = resp.status();
        // Per MCP Streamable HTTP spec, HTTP 404 on a request with a session ID signals session expiry.
        if !is_init
            && status == reqwest::StatusCode::NOT_FOUND
            && self.session_id.lock().await.is_some()
        {
            return Err(HttpMcpError::SessionExpired);
        }
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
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
        let body = resp
            .bytes()
            .await
            .context("reading MCP HTTP response body")
            .map_err(HttpMcpError::Other)?;

        if content_type.contains("text/event-stream") {
            parse_mcp_sse_response(&body, id).map_err(HttpMcpError::Other)
        } else {
            let text = String::from_utf8_lossy(&body);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(Value::Null);
            }
            let val: Value = serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON from MCP server `{}`", self.name))
                .map_err(HttpMcpError::Other)?;
            if let Some(res) = extract_jsonrpc_response(&val, id) {
                return res.map_err(HttpMcpError::Other);
            }
            Err(HttpMcpError::Other(anyhow::anyhow!(
                "MCP server `{}` response missing id {id}",
                self.name
            )))
        }
    }
}

enum HttpMcpError {
    SessionExpired,
    Other(anyhow::Error),
}

impl HttpMcpError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::SessionExpired => anyhow::anyhow!("MCP HTTP session expired"),
            Self::Other(e) => e,
        }
    }
}

fn extract_session_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_mcp_sse_response(raw: &[u8], expected_id: u64) -> anyhow::Result<Value> {
    let text = String::from_utf8_lossy(raw);
    let mut data_lines: Vec<&str> = Vec::new();
    let flush = |lines: &mut Vec<&str>| -> Option<anyhow::Result<Value>> {
        if lines.is_empty() {
            return None;
        }
        let joined = lines.join("\n");
        lines.clear();
        let trimmed = joined.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        let val: Value = serde_json::from_str(trimmed).ok()?;
        extract_jsonrpc_response(&val, expected_id)
    };

    for line in text.lines() {
        let stripped = line.trim_end_matches('\r');
        if stripped.is_empty() {
            if let Some(res) = flush(&mut data_lines) {
                return res;
            }
            continue;
        }
        if let Some(rest) = stripped.strip_prefix("data:") {
            data_lines.push(rest.trim_start());
        }
    }
    if let Some(res) = flush(&mut data_lines) {
        return res;
    }
    bail!("MCP SSE stream ended without a matching JSON-RPC response for id {expected_id}")
}

fn extract_jsonrpc_response(val: &Value, expected_id: u64) -> Option<anyhow::Result<Value>> {
    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(res) = extract_jsonrpc_response(item, expected_id) {
                return Some(res);
            }
        }
        return None;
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
    if let Some(err) = val.get("error") {
        let msg = err["message"].as_str().unwrap_or("unknown error");
        return Some(Err(anyhow::anyhow!("MCP error: {msg}")));
    }
    Some(Ok(val.get("result").cloned().unwrap_or(Value::Null)))
}

fn initialize_params() -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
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
    async fn connect(name: &str, cfg: &McpServerConfig, cwd: &Path) -> anyhow::Result<Self> {
        if cfg.is_http() {
            Ok(Self::Http(Box::new(
                HttpMcpClient::connect(name, cfg.clone()).await?,
            )))
        } else {
            Ok(Self::Stdio(Box::new(
                StdioMcpClient::connect(name, cfg.clone(), cwd.to_path_buf()).await?,
            )))
        }
    }

    async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        match self {
            Self::Stdio(c) => c.request_with_restart(method, params).await,
            Self::Http(c) => c.request_with_reinit(method, params).await,
        }
    }

    async fn list_tools(&self, server_name: &str) -> anyhow::Result<Vec<McpToolInfo>> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;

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
                let input_schema = item
                    .get("inputSchema")
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                out.push(McpToolInfo {
                    qualified_name: qualify_tool_name(server_name, remote_name),
                    server: server_name.to_string(),
                    remote_name: remote_name.to_string(),
                    description,
                    input_schema,
                });
            }
            cursor = res
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    async fn call_tool(&self, remote_name: &str, arguments: Value) -> anyhow::Result<String> {
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": remote_name,
                    "arguments": arguments
                }),
            )
            .await?;
        Ok(format_mcp_result(&res))
    }
}

/// Manages a set of connected stdio and Streamable HTTP MCP servers and exposes their tools via
/// [`ToolProvider`].
pub struct McpManager {
    clients: HashMap<String, Arc<McpTransportClient>>,
    tools: Vec<McpToolInfo>,
    statuses: Vec<McpServerStatus>,
}

impl std::fmt::Debug for McpManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpManager")
            .field("servers", &self.statuses.len())
            .field("tools", &self.tools.len())
            .finish()
    }
}

impl McpManager {
    /// Connects to all enabled MCP servers from `servers` **in parallel** (preserving deterministic
    /// key ordering in [`McpManager::statuses`] and tool definitions). Individual server failures
    /// are recorded without aborting startup.
    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>, cwd: &Path) -> Self {
        let entries: Vec<(String, McpServerConfig)> = servers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let futs = entries.into_iter().map(|(name, cfg)| async move {
            let target = cfg.target_display();
            if !cfg.enabled {
                return (
                    name.clone(),
                    None,
                    Vec::new(),
                    McpServerStatus {
                        name,
                        command: target,
                        connected: false,
                        tools: Vec::new(),
                        error: Some("disabled".into()),
                    },
                );
            }
            match McpTransportClient::connect(&name, &cfg, cwd).await {
                Ok(client) => match client.list_tools(&name).await {
                    Ok(server_tools) => {
                        let names = server_tools
                            .iter()
                            .map(|t| t.qualified_name.clone())
                            .collect();
                        let status = McpServerStatus {
                            name: name.clone(),
                            command: target,
                            connected: true,
                            tools: names,
                            error: None,
                        };
                        (name, Some(Arc::new(client)), server_tools, status)
                    }
                    Err(e) => {
                        let status = McpServerStatus {
                            name: name.clone(),
                            command: target,
                            connected: false,
                            tools: Vec::new(),
                            error: Some(format!("{e:#}")),
                        };
                        (name, None, Vec::new(), status)
                    }
                },
                Err(e) => {
                    let status = McpServerStatus {
                        name: name.clone(),
                        command: target,
                        connected: false,
                        tools: Vec::new(),
                        error: Some(format!("{e:#}")),
                    };
                    (name, None, Vec::new(), status)
                }
            }
        });

        let results = join_all(futs).await;
        let mut clients = HashMap::new();
        let mut tools = Vec::new();
        let mut statuses = Vec::with_capacity(results.len());

        for (name, client_opt, server_tools, status) in results {
            if let Some(client) = client_opt {
                clients.insert(name, client);
            }
            tools.extend(server_tools);
            statuses.push(status);
        }

        Self {
            clients,
            tools,
            statuses,
        }
    }

    pub fn statuses(&self) -> &[McpServerStatus] {
        &self.statuses
    }

    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    /// Returns true when MCP tools are exposed lazily via `mcp_discover` + `mcp_call`.
    pub fn is_lazy(&self) -> bool {
        self.tools.len() > LAZY_MCP_THRESHOLD
    }

    fn discover_tools(&self, args: &Value) -> String {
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

        let matched: Vec<&McpToolInfo> = self
            .tools
            .iter()
            .filter(|t| {
                if let Some(sf) = &server_filter
                    && !t.server.to_ascii_lowercase().contains(sf)
                {
                    return false;
                }
                if let Some(q) = &query {
                    let hay = format!(
                        "{} {} {} {}",
                        t.qualified_name, t.server, t.remote_name, t.description
                    )
                    .to_ascii_lowercase();
                    return hay.contains(q);
                }
                true
            })
            .collect();

        if matched.is_empty() {
            return format!(
                "No MCP tools matched (total configured: {}). Call `mcp_discover` with no query to list all.",
                self.tools.len()
            );
        }

        let mut out = format!(
            "Found {} of {} MCP tool(s) (invoke with `mcp_call`):\n",
            matched.len(),
            self.tools.len()
        );
        for t in matched.iter().take(25) {
            let desc = if t.description.is_empty() {
                String::new()
            } else {
                format!(" — {}", t.description.lines().next().unwrap_or(""))
            };
            out.push_str(&format!(
                "- `{}` [server: {}]{desc}\n  params: {}\n",
                t.qualified_name, t.server, t.input_schema
            ));
        }
        if matched.len() > 25 {
            out.push_str(&format!(
                "({} more tools; pass `query` or `server` to narrow results)\n",
                matched.len() - 25
            ));
        }
        out
    }

    fn resolve_tool(&self, requested: &str) -> Option<McpToolInfo> {
        let req = requested.trim();
        if let Some(t) = self.tools.iter().find(|t| t.qualified_name == req) {
            return Some(t.clone());
        }
        if let Some((srv, tool)) = req.split_once(':').or_else(|| req.split_once('/'))
            && let Some(t) = self
                .tools
                .iter()
                .find(|t| t.server == srv && t.remote_name == tool)
        {
            return Some(t.clone());
        }
        let by_remote: Vec<&McpToolInfo> = self.tools.iter().filter(|t| t.remote_name == req).collect();
        if by_remote.len() == 1 {
            return Some(by_remote[0].clone());
        }
        None
    }
}

impl ToolProvider for McpManager {
    fn definitions(&self) -> Vec<Value> {
        if self.is_lazy() {
            let server_count = self.statuses.iter().filter(|s| s.connected).count().max(1);
            return vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "mcp_discover",
                        "description": format!("Search {} MCP tools ({} server(s)) and get their schemas.", self.tools.len(), server_count),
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
            ];
        }
        self.tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.qualified_name,
                        "description": format!("[MCP:{}] {}", t.server, t.description),
                        "parameters": t.input_schema
                    }
                })
            })
            .collect()
    }

    fn handles(&self, name: &str) -> bool {
        (self.is_lazy() && matches!(name, "mcp_discover" | "mcp_call"))
            || self.tools.iter().any(|t| t.qualified_name == name)
    }

    fn needs_approval(&self, name: &str, policy: ApprovalPolicy) -> bool {
        if name == "mcp_discover" {
            return false;
        }
        policy != ApprovalPolicy::Never
    }

    fn replay_policy(&self, name: &str) -> crate::tools::ReplayPolicy {
        if name == "mcp_discover" {
            crate::tools::ReplayPolicy::Safe
        } else {
            crate::tools::ReplayPolicy::Unsafe
        }
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let name = name.to_string();
        let args_str = arguments.to_string();
        Box::pin(async move {
            let parsed_args: Value = serde_json::from_str(if args_str.trim().is_empty() {
                "{}"
            } else {
                &args_str
            })
            .unwrap_or_else(|_| json!({}));

            if name == "mcp_discover" {
                return self.discover_tools(&parsed_args);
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
                        serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                    }
                    Some(v) if v.is_object() => v.clone(),
                    _ => json!({}),
                };
                (tname.to_string(), inner_args)
            } else {
                (name.clone(), parsed_args)
            };

            let Some(info) = self.resolve_tool(&target_name) else {
                return format!(
                    "Error: unknown MCP tool `{target_name}`. Use `mcp_discover` to inspect available tools."
                );
            };
            let Some(client) = self.clients.get(&info.server) else {
                return format!("Error: MCP server `{}` is not connected", info.server);
            };

            tokio::select! {
                res = client.call_tool(&info.remote_name, call_args) => match res {
                    Ok(out) => clip(&out, 128_000),
                    Err(e) => format!("Error: {e:#}"),
                },
                _ = cancel.wait_for(|s| *s) => "Not run: the user stopped the agent.".into(),
            }
        })
    }
}

fn qualify_tool_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    };
    format!("mcp__{}__{}", clean(server), clean(tool))
}

fn format_mcp_result(result: &Value) -> String {
    if let Some(content) = result["content"].as_array() {
        let mut parts = Vec::new();
        for item in content {
            if let Some(text) = item["text"].as_str() {
                parts.push(text.to_string());
            } else {
                parts.push(item.to_string());
            }
        }
        let joined = parts.join("\n");
        if result["isError"].as_bool().unwrap_or(false) {
            return format!("Error: {joined}");
        }
        return joined;
    }
    result.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    #[test]
    fn qualifies_names_and_formats_mcp_results() {
        assert_eq!(qualify_tool_name("my.server", "read/file"), "mcp__my_server__read_file");
        let ok = json!({
            "content": [{ "type": "text", "text": "hello world" }],
            "isError": false
        });
        assert_eq!(format_mcp_result(&ok), "hello world");
        let err = json!({
            "content": [{ "type": "text", "text": "boom" }],
            "isError": true
        });
        assert_eq!(format_mcp_result(&err), "Error: boom");
    }

    fn fake_manager(count: usize) -> McpManager {
        let tools = (0..count)
            .map(|i| McpToolInfo {
                qualified_name: format!("mcp__srv__tool_{i}"),
                server: "srv".into(),
                remote_name: format!("tool_{i}"),
                description: format!("Performs action #{i} on docs"),
                input_schema: json!({"type": "object", "properties": {"id": {"type": "string"}}}),
            })
            .collect();
        McpManager {
            clients: HashMap::new(),
            tools,
            statuses: vec![McpServerStatus {
                name: "srv".into(),
                command: "fake".into(),
                connected: true,
                tools: Vec::new(),
                error: None,
            }],
        }
    }

    #[tokio::test]
    async fn switches_to_lazy_mcp_discovery_above_five_tools() {
        let small = fake_manager(5);
        assert!(!small.is_lazy());
        assert_eq!(small.definitions().len(), 5);

        let large = fake_manager(20);
        assert!(large.is_lazy());
        let defs = large.definitions();
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0]["function"]["name"], "mcp_discover");
        assert_eq!(defs[1]["function"]["name"], "mcp_call");
        assert!(!large.needs_approval("mcp_discover", ApprovalPolicy::Everything));
        assert!(large.needs_approval("mcp_call", ApprovalPolicy::Commands));

        // Ensure lazy schema overhead stays around ~120 tokens (< 160 tokens).
        let est_tokens: u64 = defs
            .iter()
            .map(|d| (d.to_string().len() as u64).div_ceil(4))
            .sum();
        assert!(est_tokens <= 160, "lazy MCP schemas used {est_tokens} tokens");

        let found = large
            .run("mcp_discover", r#"{"query":"tool_17"}"#, watch::channel(false).1, None)
            .await;
        assert!(found.contains("mcp__srv__tool_17"), "{found}");
        assert!(!found.contains("mcp__srv__tool_2\n"), "{found}");
    }

    async fn read_http_request(sock: &mut tokio::net::TcpStream) -> Option<(String, Value)> {
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;
        loop {
            let n = sock.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if header_end.is_none()
                && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
            {
                header_end = Some(pos + 4);
                let hdr = String::from_utf8_lossy(&raw[..pos]);
                for line in hdr.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && raw.len() >= end + content_len
            {
                break;
            }
        }
        let end = header_end?;
        let headers = String::from_utf8_lossy(&raw[..end]).into_owned();
        let body: Value = serde_json::from_slice(&raw[end..]).ok()?;
        Some((headers, body))
    }

    #[tokio::test]
    async fn streamable_http_handles_sse_pagination_headers_and_session_expiry() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let init_count = Arc::new(AtomicUsize::new(0));
        let call_count = Arc::new(AtomicUsize::new(0));
        let init_clone = init_count.clone();
        let call_clone = call_count.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let Some((headers, body)) = read_http_request(&mut sock).await else {
                    continue;
                };
                let method = body["method"].as_str().unwrap_or("");
                let id = body["id"].as_u64().unwrap_or(0);
                let lower_hdrs = headers.to_ascii_lowercase();

                // Verify bearer auth and custom header arrived on every request.
                assert!(lower_hdrs.contains("authorization: bearer secret-tok"), "{headers}");
                assert!(lower_hdrs.contains("x-team: core"), "{headers}");

                let resp = match method {
                    "initialize" => {
                        let n = init_clone.fetch_add(1, Ordering::SeqCst) + 1;
                        let payload = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {} }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess_{n}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            payload.len(),
                            payload
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    }
                    "tools/list" => {
                        let cursor = body["params"]["cursor"].as_str();
                        let payload = if cursor.is_none() {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{ "name": "ping", "description": "Ping", "inputSchema": {"type":"object"} }],
                                    "nextCursor": "page2"
                                }
                            })
                        } else {
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{ "name": "pong", "description": "Pong", "inputSchema": {"type":"object"} }]
                                }
                            })
                        }
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            payload.len(),
                            payload
                        )
                    }
                    "tools/call" => {
                        let c = call_clone.fetch_add(1, Ordering::SeqCst);
                        if c == 0 {
                            // First call returns SSE with an unrelated notification + real response.
                            assert!(lower_hdrs.contains("mcp-session-id: sess_1"), "{headers}");
                            let sse = format!(
                                "data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{\"progress\":1}}}}\n\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"sse-ok\"}}]}}}}\n\n"
                            );
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                sse.len(),
                                sse
                            )
                        } else if c == 1 {
                            // Second call simulates 404 session expiry -> client must re-init (`sess_2`) & retry!
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 15\r\nConnection: close\r\n\r\nsession expired".to_string()
                        } else {
                            assert!(lower_hdrs.contains("mcp-session-id: sess_2"), "{headers}");
                            let payload = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": "reinit-ok" }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                payload.len(),
                                payload
                            )
                        }
                    }
                    _ => "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let mut servers = BTreeMap::new();
        let mut headers = BTreeMap::new();
        headers.insert("X-Team".into(), "core".into());
        servers.insert(
            "remote".into(),
            McpServerConfig {
                url: Some(format!("http://{addr}/mcp")),
                headers,
                bearer_token: Some("secret-tok".into()),
                enabled: true,
                ..Default::default()
            },
        );

        let mgr = McpManager::connect_all(&servers, Path::new(".")).await;
        assert_eq!(mgr.statuses().len(), 1);
        assert!(mgr.statuses()[0].connected, "{:?}", mgr.statuses()[0].error);
        // Pagination fetched both page 1 (`ping`) and page 2 (`pong`).
        assert_eq!(mgr.tool_count(), 2);

        let r1 = mgr
            .run("mcp__remote__ping", "{}", watch::channel(false).1, None)
            .await;
        assert_eq!(r1, "sse-ok");

        // Triggers 404 session expiry -> transparent re-init -> retry succeeds!
        let r2 = mgr
            .run("mcp__remote__pong", "{}", watch::channel(false).1, None)
            .await;
        assert_eq!(r2, "reinit-ok");
        assert_eq!(init_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn connects_multiple_servers_in_parallel_with_deterministic_order() {
        let mut servers = BTreeMap::new();
        for name in ["alpha", "beta", "gamma"] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let tool_name = format!("tool_{name}");
            tokio::spawn(async move {
                loop {
                    let Ok((mut sock, _)) = listener.accept().await else {
                        break;
                    };
                    let Some((_hdrs, body)) = read_http_request(&mut sock).await else {
                        continue;
                    };
                    let method = body["method"].as_str().unwrap_or("");
                    let id = body["id"].as_u64().unwrap_or(0);
                    if method == "initialize" {
                        tokio::time::sleep(Duration::from_millis(120)).await;
                    }
                    let resp = match method {
                        "initialize" => {
                            let p = json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":MCP_PROTOCOL_VERSION}}).to_string();
                            format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", p.len(), p)
                        }
                        "notifications/initialized" => {
                            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                        }
                        "tools/list" => {
                            let p = json!({"jsonrpc":"2.0","id":id,"result":{"tools":[{"name":tool_name,"description":"d","inputSchema":{"type":"object"}}]}}).to_string();
                            format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", p.len(), p)
                        }
                        _ => "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                }
            });
            servers.insert(
                name.to_string(),
                McpServerConfig {
                    url: Some(format!("http://{addr}/mcp")),
                    enabled: true,
                    ..Default::default()
                },
            );
        }

        let start = std::time::Instant::now();
        let mgr = McpManager::connect_all(&servers, Path::new(".")).await;
        let elapsed = start.elapsed();

        let names: Vec<&str> = mgr.statuses().iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["alpha", "beta", "gamma"]);
        assert_eq!(mgr.tool_count(), 3);
        // Sequential 3 × 120ms would take >= 360ms; parallel should finish comfortably under 300ms.
        assert!(elapsed < Duration::from_millis(300), "expected parallel startup, took {elapsed:?}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdio_mcp_client_auto_restarts_after_child_exit() {
        let dir = std::env::temp_dir().join(format!("entropy-mcp-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let flag = dir.join("crashed_once");
        let script = dir.join("mock_mcp.sh");

        // First process handles initialize + tools/list, then exits immediately on tools/call (EOF).
        // Respawned second process sees the flag file and answers tools/call cleanly!
        let sh_body = format!(
            r#"#!/bin/sh
FLAG="{flag}"
while IFS= read -r line; do
  ID=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{{}}}}}}"
      ;;
    *'"method":"tools/list"'*)
      echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"tools\":[{{\"name\":\"echo\",\"description\":\"Echo\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}"
      ;;
    *'"method":"tools/call"'*)
      if [ ! -f "$FLAG" ]; then
        touch "$FLAG"
        exit 0
      fi
      echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"restarted-ok\"}}]}}}}"
      ;;
  esac
done
"#,
            flag = flag.display()
        );
        std::fs::write(&script, sh_body).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let mut servers = BTreeMap::new();
        servers.insert(
            "local".into(),
            McpServerConfig {
                command: script.display().to_string(),
                enabled: true,
                ..Default::default()
            },
        );

        let mgr = McpManager::connect_all(&servers, &dir).await;
        assert!(mgr.statuses()[0].connected, "{:?}", mgr.statuses()[0].error);
        let out = mgr
            .run("mcp__local__echo", "{}", watch::channel(false).1, None)
            .await;
        assert_eq!(out, "restarted-ok");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
