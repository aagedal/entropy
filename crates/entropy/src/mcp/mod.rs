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
//! [`crate::tools::ToolProvider`] (`mcp__<server>__<tool>` or deferred `mcp_discover`/`mcp_call` when >5 tools).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(test)]
use tokio::io::{AsyncWriteExt, BufReader};
#[cfg(test)]
use tokio::sync::watch;
use tokio::sync::{Mutex, RwLock};

#[cfg(test)]
use crate::config::McpOAuthConfig;
use crate::config::McpServerConfig;
#[cfg(test)]
use crate::engine::ApprovalPolicy;
#[cfg(test)]
use crate::tools::ToolProvider;
use crate::tools::{OutputCallback, clip};

pub mod broker;
mod cache;
mod http;
pub mod oauth;
mod provider;
mod stdio;

pub use broker::{
    BrokerServerSummary, McpBrokerClient, broker_server_key, default_broker_socket_path,
    default_broker_token_path, load_or_create_broker_token,
    run_mcp_broker,
};
pub use http::McpHttpPool;
pub use oauth::{
    McpAuthOutcome, McpOAuthTokenRecord, McpTokenStore, OAuthMetadata, PkcePair, RegisteredClient,
    authorize_mcp_oauth, discover_oauth_metadata, generate_pkce_pair, load_or_refresh_stored_token,
    pkce_challenge_s256, refresh_oauth_token, register_oauth_client, sha256,
};
pub use provider::PendingMcpProvider;

use cache::McpToolCache;
use http::HttpMcpClient;
#[cfg(test)]
use http::{
    McpSseParser, extract_jsonrpc_response, is_jsonrpc_stateless_init_reject, validate_mcp_http_url,
};
use provider::{
    format_mcp_resource_contents, format_mcp_result, mcp_fuzzy_subsequence, qualify_tool_name,
    resolve_tool_in_slice,
};
use stdio::StdioMcpClient;
#[cfg(test)]
use stdio::{StdioReadError, read_bounded_stdio_line};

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
            Self::Stdio(c) => c.protocol_version().await,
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

#[derive(Debug, Clone, Default)]
struct RecoveredServerData {
    tools: Vec<McpToolInfo>,
    resources: Vec<McpResourceInfo>,
    prompts: Vec<McpPromptInfo>,
}

/// Manages a set of connected stdio and Streamable HTTP MCP servers and exposes their tools,
/// resources, and prompts via [`crate::tools::ToolProvider`] and direct API methods.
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
    /// and has not yet recovered mid-session, so `mcp_discover` / `mcp_call` can lazily retry and
    /// recover its tools.
    fn has_failed_http_servers(&self) -> bool {
        let recovered = self
            .recovered_servers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        self.statuses.iter().any(|s| {
            !s.connected
                && !recovered.contains_key(&s.name)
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

#[cfg(test)]
mod tests;
