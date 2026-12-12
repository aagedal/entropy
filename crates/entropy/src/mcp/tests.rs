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
            read_only_hint: None,
            destructive_hint: None,
        })
        .collect();
    McpManager {
        clients: RwLock::new(HashMap::new()),
        server_configs: HashMap::new(),
        cwd: PathBuf::from("."),
        tools,
        resources: Vec::new(),
        prompts: Vec::new(),
        statuses: vec![McpServerStatus {
            name: "srv".into(),
            command: "fake".into(),
            connected: true,
            tools: Vec::new(),
            resources: 0,
            prompts: 0,
            protocol: Some("2025-03-26".into()),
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
async fn stdio_mcp_client_does_not_replay_tools_call_on_transport_read_and_restarts_on_next_call() {
    let dir = std::env::temp_dir().join(format!("entropy-mcp-restart-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let count_file = dir.join("call_count");
    let script = dir.join("mock_mcp.sh");

    // First process handles initialize + tools/list, records a tools/call invocation, then exits
    // immediately (TransportRead EOF). `tools/call` must NOT silently auto-retry (count stays 1).
    // A subsequent explicit `tools/call` respawns a fresh child and succeeds cleanly.
    let sh_body = format!(
        r#"#!/bin/sh
COUNT_FILE="{count_file}"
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
  if [ ! -f "$COUNT_FILE" ]; then
    echo "1" > "$COUNT_FILE"
    exit 0
  fi
  echo "2" > "$COUNT_FILE"
  echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"restarted-ok\"}}]}}}}"
  ;;
  esac
done
"#,
        count_file = count_file.display()
    );
    std::fs::write(&script, sh_body).unwrap();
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

    // First call hits TransportRead (EOF after delivery) -> must fail, NOT replay!
    let first_out = mgr
        .run("mcp__local__echo", "{}", watch::channel(false).1, None)
        .await;
    assert!(first_out.starts_with("Error:"), "{first_out}");
    assert_eq!(std::fs::read_to_string(&count_file).unwrap().trim(), "1");

    // Next explicit call spawns a fresh child and succeeds.
    let second_out = mgr
        .run("mcp__local__echo", "{}", watch::channel(false).1, None)
        .await;
    assert_eq!(second_out, "restarted-ok");
    assert_eq!(std::fs::read_to_string(&count_file).unwrap().trim(), "2");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn streamable_http_supports_oauth_refresh_resources_and_prompts() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token_hits = Arc::new(AtomicUsize::new(0));
    let token_hits_srv = token_hits.clone();
    let read_attempts = Arc::new(AtomicUsize::new(0));
    let read_attempts_srv = read_attempts.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let token_hits = token_hits_srv.clone();
            let read_attempts = read_attempts_srv.clone();
            tokio::spawn(async move {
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
                let Some(end) = header_end else {
                    return;
                };
                let head = String::from_utf8_lossy(&raw[..end]).to_string();
                let body_str = String::from_utf8_lossy(&raw[end..end + content_len]).to_string();

                if head.starts_with("POST /oauth/token ") {
                    assert!(body_str.contains("grant_type=client_credentials"), "{body_str}");
                    assert!(body_str.contains("client_id=cid"), "{body_str}");
                    assert!(body_str.contains("client_secret=csec"), "{body_str}");
                    let n = token_hits.fetch_add(1, Ordering::SeqCst) + 1;
                    let resp_body = json!({
                        "access_token": format!("tok-v{n}"),
                        "token_type": "Bearer",
                        "expires_in": 3600
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = sock.write_all(http.as_bytes()).await;
                    return;
                }

                let auth = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim().eq_ignore_ascii_case("authorization").then(|| v.trim().to_string())
                    })
                    .unwrap_or_default();

                let req: Value = serde_json::from_str(&body_str).unwrap_or(Value::Null);
                let method = req["method"].as_str().unwrap_or("");
                let id = req.get("id").cloned().unwrap_or(Value::Null);

                if method == "notifications/initialized" {
                    let _ = sock
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                }

                // Force a 401 on the first `resources/read` to verify transparent OAuth refresh!
                if method == "resources/read" {
                    let attempt = read_attempts.fetch_add(1, Ordering::SeqCst);
                    if attempt == 0 && auth == "Bearer tok-v1" {
                        let _ = sock
                            .write_all(b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer error=\"invalid_token\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                        return;
                    }
                    assert_eq!(auth, "Bearer tok-v2");
                } else {
                    assert!(auth == "Bearer tok-v1" || auth == "Bearer tok-v2", "missing auth: {auth}");
                }

                let result = match method {
                    "initialize" => json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "tools": {}, "resources": {}, "prompts": {} }
                    }),
                    "tools/list" => json!({
                        "tools": [{ "name": "ping", "description": "Ping", "inputSchema": {"type": "object"} }]
                    }),
                    "resources/list" => json!({
                        "resources": [{
                            "uri": "docs://arch",
                            "name": "Architecture",
                            "description": "System architecture notes",
                            "mimeType": "text/markdown"
                        }]
                    }),
                    "resources/read" => json!({
                        "contents": [{
                            "uri": "docs://arch",
                            "mimeType": "text/markdown",
                            "text": "# Architecture\nRefreshed via OAuth v2!"
                        }]
                    }),
                    "prompts/list" => json!({
                        "prompts": [{
                            "name": "triage",
                            "description": "Triage a bug report",
                            "arguments": [{ "name": "issue", "description": "Issue ID", "required": true }]
                        }]
                    }),
                    "prompts/get" => {
                        let issue = req["params"]["arguments"]["issue"].as_str().unwrap_or("?");
                        json!({
                            "messages": [{
                                "role": "user",
                                "content": { "type": "text", "text": format!("Triage issue {issue} carefully.") }
                            }]
                        })
                    }
                    _ => json!({}),
                };
                let resp_body = json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string();
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = sock.write_all(http.as_bytes()).await;
            });
        }
    });

    let mut servers = BTreeMap::new();
    servers.insert(
        "docs".into(),
        McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            oauth: Some(McpOAuthConfig {
                token_url: format!("http://{addr}/oauth/token"),
                client_id: Some("cid".into()),
                client_secret: Some("csec".into()),
                scopes: vec!["mcp:read".into()],
                ..Default::default()
            }),
            enabled: true,
            ..Default::default()
        },
    );

    let mgr = McpManager::connect_all(&servers, Path::new(".")).await;
    assert!(mgr.statuses()[0].connected, "{:?}", mgr.statuses()[0].error);
    assert_eq!(mgr.statuses()[0].resources, 1);
    assert_eq!(mgr.statuses()[0].prompts, 1);
    assert_eq!(mgr.resources().len(), 1);
    assert_eq!(mgr.prompts().len(), 1);
    assert_eq!(token_hits.load(Ordering::SeqCst), 1, "initial token should be cached");

    // ToolProvider exposes `mcp__docs__ping`, `mcp_resource`, and `mcp_prompt` (read-only).
    let defs = mgr.definitions();
    assert!(defs.iter().any(|d| d["function"]["name"] == "mcp_resource"));
    assert!(defs.iter().any(|d| d["function"]["name"] == "mcp_prompt"));
    assert!(mgr.needs_approval("mcp_resource", ApprovalPolicy::Everything));
    assert!(mgr.needs_approval("mcp_prompt", ApprovalPolicy::Everything));
    assert!(!mgr.needs_approval("mcp_resource", ApprovalPolicy::Commands));
    assert!(!mgr.needs_approval("mcp_prompt", ApprovalPolicy::Commands));
    assert_eq!(mgr.replay_policy("mcp_resource"), crate::tools::ReplayPolicy::Safe);
    assert_eq!(mgr.replay_policy("mcp_prompt"), crate::tools::ReplayPolicy::Safe);

    // `mcp_resource` read triggers 401 -> OAuth refresh -> retry succeeds!
    let res_text = mgr
        .run(
            "mcp_resource",
            r#"{"action":"read","uri":"docs://arch"}"#,
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(res_text.contains("Refreshed via OAuth v2!"), "{res_text}");
    assert_eq!(token_hits.load(Ordering::SeqCst), 2, "401 should refresh OAuth token once");

    // `mcp_prompt` get renders arguments cleanly.
    let prompt_text = mgr
        .run(
            "mcp_prompt",
            r##"{"action":"get","name":"triage","arguments":{"issue":"#42"}}"##,
            watch::channel(false).1,
            None,
        )
        .await;
    assert!(prompt_text.contains("Triage issue #42 carefully."), "{prompt_text}");
}

#[test]
fn validates_mcp_http_urls_and_bounds_definitions_and_list_outputs() {
    assert_eq!(
        validate_mcp_http_url("HTTPS://MCP.Example.COM:443/mcp").unwrap(),
        "https://mcp.example.com/mcp"
    );
    assert!(validate_mcp_http_url("http://127.0.0.1:8080/mcp").is_ok());
    assert!(validate_mcp_http_url("http://localhost:3000/mcp").is_ok());
    assert!(validate_mcp_http_url("http://mcp.example.com/mcp").is_err());
    assert!(validate_mcp_http_url("https://user:pass@mcp.example.com/mcp").is_err());
    assert!(validate_mcp_http_url("https://mcp.example.com/a\nb").is_err());
    assert!(validate_mcp_http_url("file:///etc/passwd").is_err());

    let huge_desc = "x".repeat(20_000);
    let huge_schema = json!({
        "type": "object",
        "properties": {
            "blob": { "type": "string", "description": "y".repeat(30_000) }
        }
    });
    let mgr = McpManager {
        clients: RwLock::new(HashMap::new()),
        server_configs: HashMap::new(),
        cwd: PathBuf::from("."),
        tools: vec![McpToolInfo {
            qualified_name: "mcp__srv__big".into(),
            server: "srv".into(),
            remote_name: "big".into(),
            description: huge_desc.clone(),
            input_schema: huge_schema,
            read_only_hint: None,
            destructive_hint: None,
        }],
        resources: (0..40)
            .map(|i| McpResourceInfo {
                server: "srv".into(),
                uri: format!("res://{i}"),
                name: format!("r{i}"),
                description: "r".repeat(10_000),
                mime_type: None,
            })
            .collect(),
        prompts: (0..40)
            .map(|i| McpPromptInfo {
                server: "srv".into(),
                name: format!("p{i}"),
                description: "p".repeat(10_000),
                arguments: Vec::new(),
            })
            .collect(),
        statuses: Vec::new(),
    };

    // Per-tool description and schema in `definitions()` must be capped.
    let defs = mgr.definitions();
    let tool_def = defs
        .iter()
        .find(|d| d["function"]["name"] == "mcp__srv__big")
        .unwrap();
    let desc_len = tool_def["function"]["description"]
        .as_str()
        .unwrap()
        .chars()
        .count();
    assert!(desc_len <= MCP_MAX_TOOL_DESC_CHARS + 64, "desc_len={desc_len}");
    let schema_len = tool_def["function"]["parameters"].to_string().len();
    assert!(schema_len <= MCP_MAX_TOOL_SCHEMA_BYTES, "schema_len={schema_len}");

    // Discovery and list outputs must be bounded to MCP_MAX_TOOL_OUTPUT_CHARS.
    let res_out = mgr.list_resources_text(&json!({}));
    assert!(
        res_out.chars().count() <= MCP_MAX_TOOL_OUTPUT_CHARS + 128,
        "res_out len={}",
        res_out.chars().count()
    );
    let prompt_out = mgr.list_prompts_text(&json!({}));
    assert!(
        prompt_out.chars().count() <= MCP_MAX_TOOL_OUTPUT_CHARS + 128,
        "prompt_out len={}",
        prompt_out.chars().count()
    );
    let disc_out = mgr.discover_tools(&json!({}));
    assert!(
        disc_out.chars().count() <= MCP_MAX_TOOL_OUTPUT_CHARS + 128,
        "disc_out len={}",
        disc_out.chars().count()
    );
}

#[tokio::test]
async fn http_mcp_refuses_redirects_and_handles_404_then_401_and_deduplicates_concurrent_401() {
    // 1. Redirect refusal on connect.
    let redir_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redir_addr = redir_listener.local_addr().unwrap();
    let redir_srv = tokio::spawn(async move {
        if let Ok((mut sock, _)) = redir_listener.accept().await {
            let _ = read_http_request(&mut sock).await;
            let _ = sock
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:1/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await;
        }
    });
    let redir_cfg = McpServerConfig {
        url: Some(format!("http://{redir_addr}/mcp")),
        bearer_token: Some("secret".into()),
        enabled: true,
        ..Default::default()
    };
    let err = format!(
        "{:#}",
        HttpMcpClient::connect("redir", redir_cfg)
            .await
            .err()
            .expect("redirect must be refused")
    );
    assert!(err.contains("307"), "{err}");
    redir_srv.abort();

    // 2. 404 -> 401 sequence AND concurrent 401 refresh deduplication.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token_hits = Arc::new(AtomicUsize::new(0));
    let token_hits_srv = token_hits.clone();
    let init_hits = Arc::new(AtomicUsize::new(0));
    let init_hits_srv = init_hits.clone();
    let call_hits = Arc::new(AtomicUsize::new(0));
    let call_hits_srv = call_hits.clone();
    let concurrent_barrier = Arc::new(tokio::sync::Barrier::new(2));
    let concurrent_barrier_srv = concurrent_barrier.clone();

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let token_hits = token_hits_srv.clone();
            let init_hits = init_hits_srv.clone();
            let call_hits = call_hits_srv.clone();
            let concurrent_barrier = concurrent_barrier_srv.clone();
            tokio::spawn(async move {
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
                let Some(end) = header_end else {
                    return;
                };
                let head = String::from_utf8_lossy(&raw[..end]).to_string();
                let body_str = String::from_utf8_lossy(&raw[end..end + content_len]).to_string();

                if head.starts_with("POST /oauth/token ") {
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    let n = token_hits.fetch_add(1, Ordering::SeqCst) + 1;
                    let resp_body = json!({
                        "access_token": format!("tok-v{n}"),
                        "token_type": "Bearer",
                        "expires_in": 3600
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = sock.write_all(http.as_bytes()).await;
                    return;
                }

                let auth = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("authorization")
                            .then(|| v.trim().to_string())
                    })
                    .unwrap_or_default();
                let req: Value = serde_json::from_str(&body_str).unwrap_or(Value::Null);
                let method = req["method"].as_str().unwrap_or("");
                let id = req.get("id").cloned().unwrap_or(Value::Null);

                if method == "notifications/initialized" {
                    let _ = sock
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                }
                if method == "initialize" {
                    let n = init_hits.fetch_add(1, Ordering::SeqCst) + 1;
                    let resp_body = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {} }
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess_{n}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = sock.write_all(http.as_bytes()).await;
                    return;
                }
                if method == "tools/call" {
                    let tool = req["params"]["name"].as_str().unwrap_or("");
                    if tool == "seq_404_401" {
                        let step = call_hits.fetch_add(1, Ordering::SeqCst);
                        if step == 0 {
                            // First: 404 session expired
                            let _ = sock
                                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                            return;
                        }
                        if auth == "Bearer tok-v1" {
                            // Second (after reinit!): 401 unauthorized -> must refresh to tok-v2!
                            let _ = sock
                                .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                            return;
                        }
                        assert_eq!(auth, "Bearer tok-v2");
                    } else if tool == "concurrent_401" {
                        // Synchronize both concurrent calls so both observe 401 with tok-v2
                        // simultaneously; only ONE refresh to tok-v3 should occur.
                        if auth == "Bearer tok-v2" {
                            concurrent_barrier.wait().await;
                            let _ = sock
                                .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                            return;
                        }
                        assert_eq!(auth, "Bearer tok-v3");
                    }
                    let resp_body = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": "ok" }] }
                    })
                    .to_string();
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = sock.write_all(http.as_bytes()).await;
                }
            });
        }
    });

    let cfg = McpServerConfig {
        url: Some(format!("http://{addr}/mcp")),
        oauth: Some(McpOAuthConfig {
            token_url: format!("http://{addr}/oauth/token"),
            client_id: Some("cid".into()),
            client_secret: Some("csec".into()),
            ..Default::default()
        }),
        enabled: true,
        ..Default::default()
    };
    let client = Arc::new(HttpMcpClient::connect("srv", cfg).await.unwrap());
    assert_eq!(token_hits.load(Ordering::SeqCst), 1);

    // 404 -> reinit -> 401 -> refresh to tok-v2 -> success!
    let res = client
        .request_with_reinit("tools/call", json!({ "name": "seq_404_401", "arguments": {} }))
        .await
        .unwrap();
    assert_eq!(format_mcp_result(&res), "ok");
    assert_eq!(token_hits.load(Ordering::SeqCst), 2);
    assert_eq!(init_hits.load(Ordering::SeqCst), 2);

    // Concurrent 401s with tok-v2 must deduplicate refresh to a single tok-v3 fetch!
    let c1 = client.clone();
    let c2 = client.clone();
    let (r1, r2) = tokio::join!(
        c1.request_with_reinit("tools/call", json!({ "name": "concurrent_401", "arguments": {} })),
        c2.request_with_reinit("tools/call", json!({ "name": "concurrent_401", "arguments": {} })),
    );
    assert_eq!(format_mcp_result(&r1.unwrap()), "ok");
    assert_eq!(format_mcp_result(&r2.unwrap()), "ok");
    assert_eq!(
        token_hits.load(Ordering::SeqCst),
        3,
        "concurrent 401s must share a single token refresh"
    );

    srv.abort();
}

#[tokio::test]
async fn read_bounded_stdio_line_reports_frame_too_large() {
    let data = b"0123456789abcdef\n";
    let mut reader = BufReader::new(&data[..]);
    let err = read_bounded_stdio_line(&mut reader, 8).await.unwrap_err();
    assert!(matches!(err, StdioReadError::FrameTooLarge(_)));
}

#[test]
fn detects_jsonrpc_stateless_initialize_rejection() {
    assert!(is_jsonrpc_stateless_init_reject(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "error": { "code": -32601, "message": "Method not found" }
    })));
    assert!(is_jsonrpc_stateless_init_reject(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "error": { "code": -32600, "message": "Stateless MCP 2026-07-28 does not support initialize" }
    })));
    assert!(!is_jsonrpc_stateless_init_reject(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "error": { "code": -32000, "message": "Internal server error" }
    })));
}

#[tokio::test]
async fn mcp_manager_rejects_malformed_json_arguments_and_www_auth_handles_utf8() {
    use crate::tools::ToolProvider as _;

    let mgr = McpManager::connect_all(&BTreeMap::new(), Path::new(".")).await;
    let (_tx, cancel) = tokio::sync::watch::channel(false);
    let err_top = mgr
        .run("mcp_call", "{not valid json", cancel.clone(), None)
        .await;
    assert!(err_top.starts_with("Error:") && err_top.contains("JSON object"), "{err_top}");

    let err_inner = mgr
        .run(
            "mcp_call",
            r#"{"name":"mcp__db__delete","arguments":"not-valid-json"}"#,
            cancel,
            None,
        )
        .await;
    assert!(err_inner.starts_with("Error:") && err_inner.contains("JSON object"), "{err_inner}");

    // Non-ASCII bytes crossing `PARAM.len()` must never panic.
    assert_eq!(
        oauth::parse_www_authenticate_resource_metadata("Bearer aaaaaaaaaaaaaaaaa€"),
        None
    );
}

#[tokio::test]
async fn http_mcp_concurrent_reinit_preserves_session_header_on_inflight_requests() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let init_count = Arc::new(AtomicUsize::new(0));
    let missing_sid_on_call = Arc::new(AtomicUsize::new(0));
    let init_count_bg = init_count.clone();
    let missing_sid_bg = missing_sid_on_call.clone();

    let server = tokio::spawn(async move {
        // Handle initial initialize + notifications/initialized + tools/list + concurrent expiry/reinit + retries.
        for _ in 0..16 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let init_count_c = init_count_bg.clone();
            let missing_sid_c = missing_sid_bg.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let Ok(n) = sock.read(&mut buf).await else { return };
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let (headers, body) = req.split_once("\r\n\r\n").unwrap_or((&req, ""));
                let sid = headers.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("mcp-session-id").then(|| v.trim().to_string())
                });
                let val: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                let method = val["method"].as_str().unwrap_or("");
                let id = val["id"].clone();

                let resp = if method == "initialize" {
                    let n = init_count_c.fetch_add(1, Ordering::SeqCst) + 1;
                    if n >= 2 {
                        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
                    }
                    let new_sid = format!("sid-{n}");
                    let rbody = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "mock", "version": "1" }
                        }
                    })
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: {new_sid}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                        rbody.len()
                    )
                } else if method == "notifications/initialized" {
                    "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                } else if method == "tools/list" {
                    let rbody = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{ "name": "ping", "description": "ping", "inputSchema": { "type": "object" } }]
                        }
                    })
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                        rbody.len()
                    )
                } else if method == "tools/call" {
                    match sid.as_deref() {
                        None => {
                            missing_sid_c.fetch_add(1, Ordering::SeqCst);
                            "HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\nConnection: close\r\n\r\nmissing sid".to_string()
                        }
                        Some("sid-1") => {
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 7\r\nConnection: close\r\n\r\nexpired".to_string()
                        }
                        Some(_) => {
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": "pong" }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                    }
                } else {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let cfg = McpServerConfig {
        url: Some(format!("http://{addr}/mcp")),
        ..Default::default()
    };
    let client = HttpMcpClient::connect("mock", cfg).await.unwrap();
    let (r1, r2) = tokio::join!(
        client.request_with_reinit("tools/call", json!({"name": "ping", "arguments": {}})),
        client.request_with_reinit("tools/call", json!({"name": "ping", "arguments": {}})),
    );
    assert!(r1.is_ok(), "call 1 failed: {r1:?}");
    assert!(r2.is_ok(), "call 2 failed: {r2:?}");
    assert_eq!(
        missing_sid_on_call.load(Ordering::SeqCst),
        0,
        "concurrent request must never drop Mcp-Session-Id while re-init is in flight"
    );
    server.abort();
}

#[tokio::test]
async fn resilient_http_mcp_uses_cached_manifest_when_offline_and_lazily_reconnects_on_call() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn spawn_mock_mcp(listener: tokio::net::TcpListener) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        match tokio::time::timeout(Duration::from_millis(200), sock.read(&mut tmp))
                            .await
                        {
                            Ok(Ok(0)) | Err(_) => break,
                            Ok(Ok(n)) => {
                                raw.extend_from_slice(&tmp[..n]);
                                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let hdrs = String::from_utf8_lossy(&raw[..pos]);
                                    let cl = hdrs
                                        .lines()
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            k.eq_ignore_ascii_case("content-length")
                                                .then(|| v.trim().parse::<usize>().ok())
                                                .flatten()
                                        })
                                        .unwrap_or(0);
                                    if raw.len() >= pos + 4 + cl {
                                        break;
                                    }
                                }
                            }
                            Ok(Err(_)) => break,
                        }
                    }
                    let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
                        return;
                    };
                    let body: Value = serde_json::from_slice(&raw[pos + 4..]).unwrap_or_default();
                    let method = body["method"].as_str().unwrap_or("");
                    let id = body.get("id").cloned().unwrap_or(json!(1));
                    let resp = match method {
                        "initialize" => {
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "capabilities": { "tools": {} },
                                    "serverInfo": { "name": "cached-mock", "version": "1.0" }
                                }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-ok\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        "notifications/initialized" => {
                            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_string()
                        }
                        "tools/list" => {
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "ping",
                                        "description": "Ping remote server",
                                        "inputSchema": { "type": "object", "properties": {} }
                                    }]
                                }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        "tools/call" => {
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": "pong-after-reconnect" }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string(),
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        })
    }

    let dir = std::env::temp_dir().join(format!(
        "entropy-mcp-cache-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cache_path = dir.join("mcp-tool-cache.json");

    // 1. Start remote HTTP MCP server and connect -> populates cache on disk.
    let listener1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener1.local_addr().unwrap();
    let srv1 = spawn_mock_mcp(listener1).await;

    let mut servers = BTreeMap::new();
    servers.insert(
        "docs".to_string(),
        McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );
    let mgr1 = McpManager::connect_all_with_cache(&servers, &dir, Some(&cache_path)).await;
    assert_eq!(mgr1.tool_count(), 1);
    assert!(cache_path.exists(), "cache file should be persisted");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&cache_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "MCP tool cache must be 0o600");
    }

    // 2. Shut down the server and start a new McpManager while offline -> cached tools stay registered.
    srv1.abort();
    let _ = srv1.await;
    let mgr2 = McpManager::connect_all_with_cache(&servers, &dir, Some(&cache_path)).await;
    assert_eq!(mgr2.tool_count(), 1, "offline startup must keep cached tools available");
    assert!(!mgr2.statuses()[0].connected);
    assert!(
        mgr2.statuses()[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("cached tool"),
        "status should note cached tools: {:?}",
        mgr2.statuses()[0].error
    );
    assert!(mgr2.handles("mcp__docs__ping"));

    // 3. Bring the server back up on the same address -> next tool call lazily reconnects and succeeds!
    let listener2 = tokio::net::TcpListener::bind(addr).await.unwrap();
    let srv2 = spawn_mock_mcp(listener2).await;
    let (_tx, cancel_rx) = watch::channel(false);
    let out = mgr2.run("mcp__docs__ping", "{}", cancel_rx, None).await;
    assert_eq!(out, "pong-after-reconnect");

    srv2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lazy_mcp_call_honors_read_only_hint_for_approval_and_replay_and_formats_images() {
    let mut mgr = fake_manager(6);
    mgr.tools[0].read_only_hint = Some(true);
    mgr.tools[1].read_only_hint = Some(true);
    mgr.tools[1].destructive_hint = Some(true);
    assert!(mgr.is_lazy());

    let ro_name = mgr.tools[0].qualified_name.clone();
    let destr_name = mgr.tools[1].qualified_name.clone();
    let ro_args = format!(r#"{{"name":"{ro_name}","arguments":{{}}}}"#);
    let destr_args = format!(r#"{{"name":"{destr_name}","arguments":{{}}}}"#);
    assert!(!mgr.needs_approval_for_args("mcp_call", &ro_args, ApprovalPolicy::Commands));
    assert!(mgr.needs_approval_for_args("mcp_call", &ro_args, ApprovalPolicy::Everything));
    assert!(mgr.needs_approval_for_args("mcp_call", &destr_args, ApprovalPolicy::Commands));
    assert_eq!(
        mgr.replay_policy_for_args("mcp_call", &ro_args),
        crate::tools::ReplayPolicy::Safe
    );
    assert_eq!(
        mgr.replay_policy_for_args("mcp_call", &destr_args),
        crate::tools::ReplayPolicy::Unsafe
    );
    assert_eq!(
        mgr.replay_policy(&ro_name),
        crate::tools::ReplayPolicy::Safe
    );

    let img_res = json!({
        "content": [
            { "type": "text", "text": "Captured chart" },
            { "type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo=" }
        ]
    });
    let formatted = format_mcp_result(&img_res);
    assert!(crate::attachments::is_encoded_tool_image(&formatted));
    assert!(formatted.contains("Captured chart"));
    assert!(formatted.contains("data:image/png;base64,iVBORw0KGgo="));
}
