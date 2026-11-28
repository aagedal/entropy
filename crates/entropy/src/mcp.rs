//! Lightweight stdio Model Context Protocol (MCP) JSON-RPC 2.0 client.
//!
//! Spawns configured stdio MCP servers (`[mcp.<name>]` in `config.toml`), completes the
//! `initialize` → `notifications/initialized` → `tools/list` handshake, and exposes discovered
//! MCP tools as a [`ToolProvider`] (`mcp__<server>__<tool>`) usable by both Entropy TUI and
//! Agent Superviser.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, watch};

use crate::config::McpServerConfig;
use crate::engine::ApprovalPolicy;
use crate::tools::{OutputCallback, ToolProvider, clip};

const MCP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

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
    pub command: String,
    pub connected: bool,
    pub tools: Vec<String>,
    pub error: Option<String>,
}

struct McpClient {
    name: String,
    _child: Mutex<Child>,
    stdin: Mutex<ChildStdin>,
    stdout: Mutex<BufReader<ChildStdout>>,
    next_id: AtomicU64,
}

impl McpClient {
    async fn spawn(name: &str, cfg: &McpServerConfig, cwd: &Path) -> anyhow::Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .current_dir(cwd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning MCP server `{name}` ({})", cfg.command))?;
        let stdin = child.stdin.take().context("MCP stdin not piped")?;
        let stdout = child.stdout.take().context("MCP stdout not piped")?;

        let client = Self {
            name: name.to_string(),
            _child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            stdout: Mutex::new(BufReader::new(stdout)),
            next_id: AtomicU64::new(1),
        };

        // JSON-RPC 2.0 MCP handshake.
        let _init = client
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "entropy", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await
            .with_context(|| format!("initializing MCP server `{name}`"))?;
        client.notify("notifications/initialized", json!({})).await?;
        Ok(client)
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        let mut stdin = self.stdin.lock().await;
        stdin.write_all(line.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');

        {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(line.as_bytes()).await?;
            stdin.flush().await?;
        }

        let read_fut = async {
            let mut reader = self.stdout.lock().await;
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = reader.read_line(&mut buf).await?;
                if n == 0 {
                    bail!("MCP server `{}` closed stdout", self.name);
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(Value::as_u64) != Some(id) {
                    // Ignore asynchronous server notifications.
                    continue;
                }
                if let Some(err) = val.get("error") {
                    bail!(
                        "MCP error: {}",
                        err["message"].as_str().unwrap_or("unknown error")
                    );
                }
                return Ok(val.get("result").cloned().unwrap_or(Value::Null));
            }
        };

        tokio::time::timeout(MCP_REQUEST_TIMEOUT, read_fut)
            .await
            .with_context(|| format!("MCP request `{method}` timed out"))?
    }

    async fn list_tools(&self) -> anyhow::Result<Vec<McpToolInfo>> {
        let res = self.request("tools/list", json!({})).await?;
        let mut out = Vec::new();
        for item in res["tools"].as_array().into_iter().flatten() {
            let Some(remote_name) = item["name"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let description = item["description"].as_str().unwrap_or("").to_string();
            let input_schema = item
                .get("inputSchema")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            out.push(McpToolInfo {
                qualified_name: qualify_tool_name(&self.name, remote_name),
                server: self.name.clone(),
                remote_name: remote_name.to_string(),
                description,
                input_schema,
            });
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

/// Manages a set of connected stdio MCP servers and exposes their tools via [`ToolProvider`].
pub struct McpManager {
    clients: HashMap<String, Arc<McpClient>>,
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
    /// Connects to all enabled MCP servers from `servers`. Individual server failures are recorded
    /// in [`McpManager::statuses`] without aborting startup.
    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>, cwd: &Path) -> Self {
        let mut clients = HashMap::new();
        let mut tools = Vec::new();
        let mut statuses = Vec::new();

        for (name, cfg) in servers {
            if !cfg.enabled {
                statuses.push(McpServerStatus {
                    name: name.clone(),
                    command: cfg.command.clone(),
                    connected: false,
                    tools: Vec::new(),
                    error: Some("disabled".into()),
                });
                continue;
            }
            match McpClient::spawn(name, cfg, cwd).await {
                Ok(client) => match client.list_tools().await {
                    Ok(server_tools) => {
                        let names = server_tools
                            .iter()
                            .map(|t| t.qualified_name.clone())
                            .collect();
                        tools.extend(server_tools);
                        clients.insert(name.clone(), Arc::new(client));
                        statuses.push(McpServerStatus {
                            name: name.clone(),
                            command: cfg.command.clone(),
                            connected: true,
                            tools: names,
                            error: None,
                        });
                    }
                    Err(e) => {
                        statuses.push(McpServerStatus {
                            name: name.clone(),
                            command: cfg.command.clone(),
                            connected: false,
                            tools: Vec::new(),
                            error: Some(format!("{e:#}")),
                        });
                    }
                },
                Err(e) => {
                    statuses.push(McpServerStatus {
                        name: name.clone(),
                        command: cfg.command.clone(),
                        connected: false,
                        tools: Vec::new(),
                        error: Some(format!("{e:#}")),
                    });
                }
            }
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
}

impl ToolProvider for McpManager {
    fn definitions(&self) -> Vec<Value> {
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
        self.tools.iter().any(|t| t.qualified_name == name)
    }

    fn needs_approval(&self, _name: &str, policy: ApprovalPolicy) -> bool {
        policy != ApprovalPolicy::Never
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let info = self.tools.iter().find(|t| t.qualified_name == name).cloned();
        let name = name.to_string();
        let args_str = arguments.to_string();
        Box::pin(async move {
            let Some(info) = info else {
                return format!("Error: unknown MCP tool `{name}`");
            };
            let Some(client) = self.clients.get(&info.server) else {
                return format!("Error: MCP server `{}` is not connected", info.server);
            };
            let args_val: Value = serde_json::from_str(if args_str.trim().is_empty() {
                "{}"
            } else {
                &args_str
            })
            .unwrap_or_else(|_| json!({}));

            tokio::select! {
                res = client.call_tool(&info.remote_name, args_val) => match res {
                    Ok(out) => clip(&out, 30_000),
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
}
