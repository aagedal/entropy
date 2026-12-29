use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::config::McpServerConfig;
use crate::engine::ApprovalPolicy;
use crate::tools::{OutputCallback, ToolProvider, clip};
use crate::wait_cancelled;

use super::{
    MCP_MAX_TOOL_DESC_CHARS, MCP_MAX_TOOL_OUTPUT_CHARS, MCP_MAX_TOOL_SCHEMA_BYTES, McpManager,
    McpToolInfo,
};

fn bounded_tool_schema(schema: &Value) -> Value {
    let serialized_len = serde_json::to_string(schema).map_or(usize::MAX, |s| s.len());
    if serialized_len <= MCP_MAX_TOOL_SCHEMA_BYTES {
        schema.clone()
    } else {
        json!({
            "type": "object",
            "additionalProperties": true,
            "description": "Schema omitted (exceeded size limit); pass arguments as a JSON object."
        })
    }
}

impl ToolProvider for McpManager {
    fn definitions(&self) -> Vec<Value> {
        let live_statuses = self.live_statuses();
        let live_tool_count = self.tool_count();
        let mut defs = if self.is_lazy() {
            let connected_names: Vec<&str> = live_statuses
                .iter()
                .filter(|s| s.connected)
                .map(|s| s.name.as_str())
                .take(8)
                .collect();
            let offline_http_names: Vec<&str> = live_statuses
                .iter()
                .filter(|s| {
                    !s.connected
                        && self
                            .server_configs
                            .get(&s.name)
                            .is_some_and(McpServerConfig::is_http)
                })
                .map(|s| s.name.as_str())
                .take(8)
                .collect();
            let servers_label = match (connected_names.is_empty(), offline_http_names.is_empty()) {
                (false, true) => format!("servers: {}", connected_names.join(", ")),
                (false, false) => format!(
                    "servers: {}; offline/retryable: {}",
                    connected_names.join(", "),
                    offline_http_names.join(", ")
                ),
                (true, false) => format!("offline/retryable: {}", offline_http_names.join(", ")),
                (true, true) => format!("{} server(s)", live_statuses.len().max(1)),
            };
            let discover_desc = if live_tool_count == 0 && !offline_http_names.is_empty() {
                format!(
                    "Discover and reconnect MCP tools ({servers_label}) and get their schemas."
                )
            } else {
                format!(
                    "Search {live_tool_count} MCP tools ({servers_label}) and get their schemas."
                )
            };
            vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "mcp_discover",
                        "description": discover_desc,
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
            ]
        } else {
            self.merged_tools()
                .iter()
                .map(|t| {
                    let description = crate::tools::clip_inline(
                        &format!("[MCP:{}] {}", t.server, t.description),
                        MCP_MAX_TOOL_DESC_CHARS,
                    );
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.qualified_name,
                            "description": description,
                            "parameters": bounded_tool_schema(&t.input_schema)
                        }
                    })
                })
                .collect()
        };

        // Zero-bloat: only expose `mcp_resource` / `mcp_prompt` when connected servers actually provide them.
        let resource_count = self.resource_count();
        if resource_count > 0 {
            defs.push(json!({
                "type": "function",
                "function": {
                    "name": "mcp_resource",
                    "description": format!("List or read {resource_count} MCP resource(s)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": { "type": "string", "enum": ["list", "read"], "description": "list (default) or read" },
                            "server": { "type": "string", "description": "Optional server name" },
                            "uri": { "type": "string", "description": "Resource URI for action=read" },
                            "query": { "type": "string", "description": "Optional filter for action=list" }
                        }
                    }
                }
            }));
        }
        let prompt_count = self.prompt_count();
        if prompt_count > 0 {
            defs.push(json!({
                "type": "function",
                "function": {
                    "name": "mcp_prompt",
                    "description": format!("List or fetch {prompt_count} MCP prompt template(s)."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": { "type": "string", "enum": ["list", "get"], "description": "list (default) or get" },
                            "server": { "type": "string", "description": "Optional server name" },
                            "name": { "type": "string", "description": "Prompt name for action=get" },
                            "arguments": { "type": "object", "description": "Optional prompt arguments for action=get" },
                            "query": { "type": "string", "description": "Optional filter for action=list" }
                        }
                    }
                }
            }));
        }
        defs
    }

    fn handles(&self, name: &str) -> bool {
        (self.is_lazy() && matches!(name, "mcp_discover" | "mcp_call"))
            || (self.resource_count() > 0 && name == "mcp_resource")
            || (self.prompt_count() > 0 && name == "mcp_prompt")
            || self.resolve_direct_tool(name).is_some()
    }

    fn needs_approval(&self, name: &str, policy: ApprovalPolicy) -> bool {
        if name == "mcp_discover" {
            return false;
        }
        if matches!(name, "mcp_resource" | "mcp_prompt") {
            return policy == ApprovalPolicy::Everything;
        }
        if let Some(info) = self.resolve_direct_tool(name)
            && self.is_trusted_readonly_tool(&info)
        {
            return policy == ApprovalPolicy::Everything;
        }
        policy != ApprovalPolicy::Never
    }

    fn needs_approval_for_args(&self, name: &str, arguments: &str, policy: ApprovalPolicy) -> bool {
        if name == "mcp_call"
            && let Some(target) = extract_mcp_call_target_name(arguments)
            && let Some(info) = self.resolve_tool(&target)
            && self.is_trusted_readonly_tool(&info)
        {
            return policy == ApprovalPolicy::Everything;
        }
        self.needs_approval(name, policy)
    }

    fn replay_policy(&self, name: &str) -> crate::tools::ReplayPolicy {
        if matches!(name, "mcp_discover" | "mcp_resource" | "mcp_prompt") {
            return crate::tools::ReplayPolicy::Safe;
        }
        if let Some(info) = self.resolve_direct_tool(name)
            && self.is_trusted_readonly_tool(&info)
        {
            return crate::tools::ReplayPolicy::Safe;
        }
        crate::tools::ReplayPolicy::Unsafe
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> crate::tools::ReplayPolicy {
        if name == "mcp_call"
            && let Some(target) = extract_mcp_call_target_name(arguments)
            && let Some(info) = self.resolve_tool(&target)
            && self.is_trusted_readonly_tool(&info)
        {
            return crate::tools::ReplayPolicy::Safe;
        }
        self.replay_policy(name)
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let name = name.to_string();
        let args_str = arguments.to_string();
        Box::pin(async move {
            let repaired = crate::wire::repair_tool_arguments(if args_str.trim().is_empty() {
                "{}"
            } else {
                &args_str
            });
            let parsed_args: Value = match serde_json::from_str::<Value>(&repaired) {
                Ok(v) if v.is_object() => v,
                _ => {
                    return format!(
                        "Error: MCP tool `{name}` arguments must be a valid JSON object: {}",
                        clip(&args_str, 200)
                    );
                }
            };

            if name == "mcp_discover" {
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                let all = self.merged_tools();
                return self.discover_tools_in_slice(&parsed_args, &all);
            }

            if name == "mcp_resource" {
                let action = parsed_args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                if action.eq_ignore_ascii_case("read") {
                    let Some(uri) = parsed_args
                        .get("uri")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return "Error: `mcp_resource` with `action: \"read\"` requires `uri`.".into();
                    };
                    let server = parsed_args.get("server").and_then(Value::as_str);
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = self.read_resource(server, uri) => match res {
                            Ok(out) => {
                        if crate::attachments::is_encoded_tool_image(&out) {
                            out
                        } else {
                            clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                        }
                    }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                return self.list_resources_text(&parsed_args);
            }

            if name == "mcp_prompt" {
                let action = parsed_args
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("list");
                if action.eq_ignore_ascii_case("get") {
                    let Some(pname) = parsed_args
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return "Error: `mcp_prompt` with `action: \"get\"` requires `name`.".into();
                    };
                    let server = parsed_args.get("server").and_then(Value::as_str);
                    let prompt_args = parsed_args
                        .get("arguments")
                        .filter(|v| v.is_object())
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = self.get_prompt(server, pname, prompt_args) => match res {
                            Ok(msgs) => {
                                let formatted = msgs
                                    .into_iter()
                                    .map(|m| format!("[{}]\n{}", m.role, m.content))
                                    .collect::<Vec<_>>()
                                    .join("\n\n");
                                clip(&formatted, MCP_MAX_TOOL_OUTPUT_CHARS)
                            }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                return self.list_prompts_text(&parsed_args);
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
                        let inner_repaired = crate::wire::repair_tool_arguments(if s.trim().is_empty() {
                            "{}"
                        } else {
                            s
                        });
                        match serde_json::from_str::<Value>(&inner_repaired) {
                            Ok(v) if v.is_object() => v,
                            _ => {
                                return format!(
                                    "Error: `mcp_call` `arguments` string must be a valid JSON object: {}",
                                    clip(s, 200)
                                );
                            }
                        }
                    }
                    Some(v) if v.is_object() => v.clone(),
                    Some(Value::Null) | None => json!({}),
                    Some(_) => {
                        return "Error: `mcp_call` `arguments` must be a JSON object.".into();
                    }
                };
                (tname.to_string(), inner_args)
            } else {
                (name.clone(), parsed_args)
            };

            let resolved = self.resolve_tool(&target_name);
            let Some(info) = resolved else {
                if self.is_disabled_tool_name(&target_name) {
                    return format!(
                        "Error: MCP tool `{target_name}` is disabled by configuration."
                    );
                }
                // One-shot retry for transiently offline HTTP MCP servers before failing.
                let cancelled = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut cancel) => true,
                    _ = self.retry_failed_http_servers() => false,
                };
                if cancelled {
                    return "Not run: the user stopped the agent.".into();
                }
                if let Some(info) = self.resolve_tool(&target_name) {
                    let mut call_args = call_args;
                    if call_args.is_object() {
                        crate::wire::coerce_value_with_schema(&mut call_args, &info.input_schema);
                    }
                    if *cancel.borrow() {
                        return "Not run: the user stopped the agent.".into();
                    }
                    return tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                        res = async {
                            let client = self.ensure_client(&info.server).await?;
                            client
                                .call_tool_with_output(&info.remote_name, call_args, on_output.clone())
                                .await
                        } => match res {
                            Ok(out) => {
                                if crate::attachments::is_encoded_tool_image(&out) {
                                    out
                                } else {
                                    clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                                }
                            }
                            Err(e) => format!("Error: {e:#}"),
                        },
                    };
                }
                if self.is_disabled_tool_name(&target_name) {
                    return format!(
                        "Error: MCP tool `{target_name}` is disabled by configuration."
                    );
                }
                return format!(
                    "Error: unknown MCP tool `{target_name}`. Use `mcp_discover` to inspect available tools."
                );
            };
            // Apply schema-aware argument coercion in place (e.g. `"10"` -> `10`, `"true"` -> `true`)
            // so local models don't hit avoidable MCP JSON-Schema validation errors without a JSON round-trip.
            let mut call_args = call_args;
            if call_args.is_object() {
                crate::wire::coerce_value_with_schema(&mut call_args, &info.input_schema);
            }
            if *cancel.borrow() {
                return "Not run: the user stopped the agent.".into();
            }

            tokio::select! {
                biased;
                _ = wait_cancelled(&mut cancel) => "Not run: the user stopped the agent.".into(),
                res = async {
                    let client = self.ensure_client(&info.server).await?;
                    client
                        .call_tool_with_output(&info.remote_name, call_args, on_output)
                        .await
                } => match res {
                    Ok(out) => {
                        if crate::attachments::is_encoded_tool_image(&out) {
                            out
                        } else {
                            clip(&out, MCP_MAX_TOOL_OUTPUT_CHARS)
                        }
                    }
                    Err(e) => format!("Error: {e:#}"),
                },
            }
        })
    }

    fn prepare_turn(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            self.retry_failed_http_servers_if_due().await;
        })
    }
}

/// Default wait limit when a turn invokes a tool on an MCP namespace that is still connecting.
const PENDING_MCP_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

/// Non-blocking [`ToolProvider`] wrapper for MCP servers still connecting in the background.
///
/// Advertises `mcp_discover` / `mcp_call` immediately (listing connecting server namespaces) so
/// turns never block startup waiting for slow MCP servers; if the model actually invokes an MCP
/// tool before connection completes, the call waits cleanly (bounded by timeout or cancellation)
/// and dispatches as soon as the real [`McpManager`] arrives.
#[derive(Debug, Clone)]
pub struct PendingMcpProvider {
    server_names: Vec<String>,
    all_http: bool,
    rx: watch::Receiver<Option<Arc<McpManager>>>,
}

impl PendingMcpProvider {
    pub fn new(
        server_names: Vec<String>,
        rx: watch::Receiver<Option<Arc<McpManager>>>,
    ) -> Self {
        Self {
            server_names,
            all_http: false,
            rx,
        }
    }

    /// Marks whether every pending server uses HTTP/Streamable HTTP transport (as opposed to
    /// local stdio subprocesses), so hosts enforcing `--no-bash` / `--sandbox workspace-net` /
    /// Plan mode can keep client-supplied HTTP MCP servers active on turn 1 before connection
    /// completes.
    pub fn with_all_http(mut self, all_http: bool) -> Self {
        self.all_http = all_http;
        self
    }

    pub fn all_http(&self) -> bool {
        self.all_http
    }

    pub fn server_names(&self) -> &[String] {
        &self.server_names
    }

    pub fn ready_manager(&self) -> Option<Arc<McpManager>> {
        self.rx.borrow().clone()
    }

    /// Waits until the background MCP connection finishes and yields the ready [`McpManager`]
    /// (or `None` if connection failed/timed out or was cancelled).
    pub async fn wait_ready(&self) -> Option<Arc<McpManager>> {
        let mut rx = self.rx.clone();
        if let Some(mgr) = rx.borrow().clone() {
            return Some(mgr);
        }
        while rx.changed().await.is_ok() {
            if let Some(mgr) = rx.borrow().clone() {
                return Some(mgr);
            }
        }
        rx.borrow().clone()
    }
}

impl ToolProvider for PendingMcpProvider {
    fn definitions(&self) -> Vec<Value> {
        if let Some(mgr) = self.ready_manager() {
            return mgr.definitions();
        }
        if self.server_names.is_empty() {
            return Vec::new();
        }
        let listed: Vec<&str> = self.server_names.iter().map(String::as_str).take(8).collect();
        let servers_label = listed.join(", ");
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "mcp_discover",
                    "description": format!("Search MCP tools (connecting: {servers_label}; waits until ready)."),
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
                    "description": format!("Invoke an MCP tool (connecting: {servers_label}; waits until ready)."),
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
        ]
    }

    fn handles(&self, name: &str) -> bool {
        if !self.server_names.is_empty() && matches!(name, "mcp_discover" | "mcp_call") {
            return true;
        }
        if let Some(mgr) = self.ready_manager() {
            return mgr.handles(name);
        }
        if self.server_names.is_empty() {
            return false;
        }
        if matches!(name, "mcp_resource" | "mcp_prompt") {
            return true;
        }
        // Also route deferred direct calls (`mcp__<server>__<tool>` or `<server>__<tool>` /
        // `<server>:<tool>`) for any configured connecting server so calls wait cleanly instead
        // of failing as unknown tools during startup.
        let lower = name.trim().to_ascii_lowercase();
        if lower.starts_with("mcp__") {
            return true;
        }
        self.server_names.iter().any(|srv| {
            let srv_clean = srv.to_ascii_lowercase();
            lower
                .strip_prefix(&srv_clean)
                .is_some_and(|rest| rest.starts_with("__") || rest.starts_with(':') || rest.starts_with('/'))
        })
    }

    fn needs_approval(&self, name: &str, policy: ApprovalPolicy) -> bool {
        if let Some(mgr) = self.ready_manager() {
            return mgr.needs_approval(name, policy);
        }
        if name == "mcp_discover" {
            return false;
        }
        policy != ApprovalPolicy::Never
    }

    fn needs_approval_for_args(&self, name: &str, arguments: &str, policy: ApprovalPolicy) -> bool {
        if let Some(mgr) = self.ready_manager() {
            return mgr.needs_approval_for_args(name, arguments, policy);
        }
        self.needs_approval(name, policy)
    }

    fn replay_policy(&self, name: &str) -> crate::tools::ReplayPolicy {
        if let Some(mgr) = self.ready_manager() {
            return mgr.replay_policy(name);
        }
        if name == "mcp_discover" {
            crate::tools::ReplayPolicy::Safe
        } else {
            crate::tools::ReplayPolicy::Unsafe
        }
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> crate::tools::ReplayPolicy {
        if let Some(mgr) = self.ready_manager() {
            return mgr.replay_policy_for_args(name, arguments);
        }
        self.replay_policy(name)
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        mut cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let name = name.to_string();
        let args = arguments.to_string();
        let mut rx = self.rx.clone();
        let servers_label = self.server_names.join(", ");
        Box::pin(async move {
            let mgr = if let Some(ready) = rx.borrow().clone() {
                ready
            } else {
                let waited = tokio::select! {
                    _ = wait_cancelled(&mut cancel) => {
                        return "Cancelled while waiting for MCP servers to connect.".into();
                    }
                    res = tokio::time::timeout(PENDING_MCP_WAIT_TIMEOUT, rx.wait_for(|v| v.is_some())) => res,
                };
                match waited {
                    Ok(Ok(guard)) => match guard.clone() {
                        Some(m) => m,
                        None => return format!("Error: MCP servers ({servers_label}) did not become ready."),
                    },
                    Ok(Err(_)) => {
                        return format!("Error: MCP connection task ended before servers ({servers_label}) became ready.");
                    }
                    Err(_) => {
                        return format!(
                            "Error: timed out after {}s waiting for MCP servers ({servers_label}) to connect.",
                            PENDING_MCP_WAIT_TIMEOUT.as_secs()
                        );
                    }
                }
            };
            mgr.run(&name, &args, cancel, on_output).await
        })
    }

    fn prepare_turn(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let ready = self.rx.borrow().clone();
        Box::pin(async move {
            if let Some(mgr) = ready {
                mgr.retry_failed_http_servers_if_due().await;
            }
        })
    }
}

pub(super) fn mcp_fuzzy_subsequence(needle: &str, haystack: &str) -> bool {
    let char_count = needle.chars().filter(|c| !c.is_whitespace()).count();
    if char_count < 3 {
        return false;
    }
    let mut hay_chars = haystack.chars();
    for nc in needle.chars() {
        if nc.is_whitespace() {
            continue;
        }
        if !hay_chars.any(|hc| hc == nc) {
            return false;
        }
    }
    true
}

pub(super) fn resolve_tool_in_slice(tools: &[McpToolInfo], requested: &str) -> Option<McpToolInfo> {
    let req = requested.trim();
    if req.is_empty() {
        return None;
    }
    if let Some(t) = tools.iter().find(|t| t.qualified_name == req) {
        return Some(t.clone());
    }
    if let Some(t) = tools
        .iter()
        .find(|t| t.qualified_name.eq_ignore_ascii_case(req))
    {
        return Some(t.clone());
    }
    let split_pair = req
        .strip_prefix("mcp__")
        .or_else(|| req.strip_prefix("MCP__"))
        .and_then(|rest| rest.split_once("__"))
        .or_else(|| req.split_once(':'))
        .or_else(|| req.split_once('/'))
        .or_else(|| req.split_once("__"));
    if let Some((srv, tool)) = split_pair {
        let srv = srv.trim();
        let tool = tool.trim();
        if !srv.is_empty() && !tool.is_empty() {
            // Prefer exact `(server, remote_name)` before falling back to normalized qualified
            // names so punctuation-colliding servers (`a.b` vs `a_b`) or tools (`get.user` vs
            // `get/user`) route to the explicitly requested target.
            if let Some(t) = tools
                .iter()
                .find(|t| t.server.eq_ignore_ascii_case(srv) && t.remote_name.eq_ignore_ascii_case(tool))
            {
                return Some(t.clone());
            }
            let normalized_qual = qualify_tool_name(srv, tool);
            if let Some(t) = tools
                .iter()
                .find(|t| t.qualified_name.eq_ignore_ascii_case(&normalized_qual))
            {
                return Some(t.clone());
            }
        }
    }
    let by_remote_ci: Vec<&McpToolInfo> = tools
        .iter()
        .filter(|t| t.remote_name.eq_ignore_ascii_case(req))
        .collect();
    if by_remote_ci.len() == 1 {
        return Some(by_remote_ci[0].clone());
    }
    None
}

pub(super) fn qualify_tool_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    };
    format!("mcp__{}__{}", clean(server), clean(tool))
}

pub(super) fn format_mcp_resource_contents(result: &Value) -> String {
    if let Some(contents) = result["contents"].as_array() {
        let mut parts = Vec::new();
        for item in contents {
            let uri = item["uri"].as_str().unwrap_or("");
            if let Some(text) = item["text"].as_str() {
                if contents.len() > 1 && !uri.is_empty() {
                    parts.push(format!("--- {uri} ---\n{text}"));
                } else {
                    parts.push(text.to_string());
                }
            } else if let Some(blob) = item["blob"].as_str() {
                let mime = item["mimeType"].as_str().unwrap_or("application/octet-stream");
                parts.push(format!(
                    "[binary resource {uri} ({mime}, {} base64 chars)]",
                    blob.len()
                ));
            } else {
                parts.push(item.to_string());
            }
        }
        return parts.join("\n");
    }
    result.to_string()
}

fn extract_mcp_call_target_name(arguments: &str) -> Option<String> {
    let parsed = crate::wire::parse_tool_args_object(arguments)?;
    parsed
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(super) fn format_mcp_result(result: &Value) -> String {
    use base64::Engine as _;
    if let Some(content) = result["content"].as_array() {
        let is_error = result["isError"].as_bool().unwrap_or(false);
        let mut text_parts = Vec::new();
        let mut first_image: Option<(String, String, usize)> = None;

        for item in content {
            if let Some(text) = item["text"].as_str() {
                text_parts.push(text.to_string());
            } else if item["type"].as_str() == Some("image")
                && let Some(raw_data) = item["data"].as_str().map(str::trim).filter(|s| !s.is_empty())
            {
                let raw_mime = item["mimeType"]
                    .as_str()
                    .map(str::trim)
                    .unwrap_or("image/png");
                let normalized_mime = raw_mime
                    .split(';')
                    .next()
                    .unwrap_or(raw_mime)
                    .trim()
                    .to_ascii_lowercase();
                let supported_mime = matches!(
                    normalized_mime.as_str(),
                    "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                );
                let clean_b64: std::borrow::Cow<'_, str> =
                    if raw_data.bytes().any(|b| b.is_ascii_whitespace()) {
                        std::borrow::Cow::Owned(
                            raw_data
                                .chars()
                                .filter(|c| !c.is_ascii_whitespace())
                                .collect(),
                        )
                    } else {
                        std::borrow::Cow::Borrowed(raw_data)
                    };
                let approx_bytes = (clean_b64.len() * 3) / 4;
                if !supported_mime {
                    text_parts.push(format!(
                        "[image omitted (unsupported MIME type `{raw_mime}`)]"
                    ));
                } else if approx_bytes > crate::attachments::MAX_IMAGE_BYTES {
                    text_parts.push(format!(
                        "[image omitted ({normalized_mime}, ~{approx_bytes} bytes exceeds {} byte limit)]",
                        crate::attachments::MAX_IMAGE_BYTES
                    ));
                } else if is_error || first_image.is_some() {
                    // Only the first non-error image is attached to the tool result; avoid
                    // base64-decoding multi-MiB subsequent/error images only to discard them.
                    text_parts.push(format!(
                        "[image ({normalized_mime}, ~{approx_bytes} bytes)]"
                    ));
                } else {
                    match base64::engine::general_purpose::STANDARD.decode(clean_b64.as_bytes()) {
                        Err(_) => {
                            text_parts.push(format!(
                                "[image omitted ({normalized_mime}, invalid base64 payload)]"
                            ));
                        }
                        Ok(decoded) => {
                            let Some(detected_mime) = crate::attachments::detect_mime(&decoded) else {
                                text_parts.push(format!(
                                    "[image omitted ({normalized_mime}, unrecognized image bytes)]"
                                ));
                                continue;
                            };
                            let actual_bytes = decoded.len();
                            drop(decoded);
                            if actual_bytes > crate::attachments::MAX_IMAGE_BYTES {
                                text_parts.push(format!(
                                    "[image omitted ({detected_mime}, {actual_bytes} bytes exceeds {} byte limit)]",
                                    crate::attachments::MAX_IMAGE_BYTES
                                ));
                            } else if !is_error && first_image.is_none() {
                                first_image = Some((
                                    detected_mime.to_string(),
                                    clean_b64.into_owned(),
                                    actual_bytes,
                                ));
                            } else {
                                text_parts.push(format!(
                                    "[image ({detected_mime}, ~{actual_bytes} bytes)]"
                                ));
                            }
                        }
                    }
                }
            } else if item["type"].as_str() == Some("audio")
                && let Some(raw_data) = item["data"].as_str()
            {
                // Never dump base64 audio into the model context; describe it instead.
                let mime = item["mimeType"].as_str().map(str::trim).unwrap_or("audio");
                let b64_len = raw_data.bytes().filter(|b| !b.is_ascii_whitespace()).count();
                text_parts.push(format!("[audio omitted ({mime}, ~{} bytes)]", b64_len * 3 / 4));
            } else if item["type"].as_str() == Some("resource")
                && let Some(resource) = item.get("resource").filter(|r| r.is_object())
            {
                // Embedded resources: surface their text like `resources/read`, never raw JSON.
                let uri = resource["uri"].as_str().unwrap_or("");
                if let Some(text) = resource["text"].as_str() {
                    if uri.is_empty() {
                        text_parts.push(text.to_string());
                    } else {
                        text_parts.push(format!("--- {uri} ---\n{text}"));
                    }
                } else if let Some(blob) = resource["blob"].as_str() {
                    let mime = resource["mimeType"]
                        .as_str()
                        .unwrap_or("application/octet-stream");
                    text_parts.push(format!(
                        "[binary resource {uri} ({mime}, {} base64 chars)]",
                        blob.len()
                    ));
                } else {
                    text_parts.push(item.to_string());
                }
            } else if item["type"].as_str() == Some("resource_link")
                && let Some(uri) = item["uri"].as_str()
            {
                match item["name"].as_str().map(str::trim).filter(|n| !n.is_empty()) {
                    Some(name) => text_parts.push(format!("[resource link: {uri} ({name})]")),
                    None => text_parts.push(format!("[resource link: {uri}]")),
                }
            } else {
                text_parts.push(item.to_string());
            }
        }

        if let Some((mime, data, approx_bytes)) = first_image {
            let mut encoded = crate::attachments::encode_tool_image_result(
                "mcp-image",
                &mime,
                approx_bytes,
                &data,
            );
            if !text_parts.is_empty() {
                let joined_notes = clip(&text_parts.join("\n"), MCP_MAX_TOOL_OUTPUT_CHARS);
                let note = format!("\n{joined_notes}");
                crate::attachments::append_tool_result_note(&mut encoded, &note);
            }
            return encoded;
        }

        let joined = text_parts.join("\n");
        if is_error {
            return format!("Error: {joined}");
        }
        return joined;
    }
    result.to_string()
}
