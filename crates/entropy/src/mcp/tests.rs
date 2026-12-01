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
        resources: Vec::new(),
        prompts: Vec::new(),
        statuses: vec![McpServerStatus {
            name: "srv".into(),
            command: "fake".into(),
            connected: true,
            tools: Vec::new(),
            resources: 0,
            prompts: 0,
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
    assert!(!mgr.needs_approval("mcp_resource", ApprovalPolicy::Everything));
    assert!(!mgr.needs_approval("mcp_prompt", ApprovalPolicy::Everything));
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
