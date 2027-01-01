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

    // Audio, embedded resources, and resource links are summarized instead of dumped as JSON.
    let mixed = json!({
        "content": [
            { "type": "audio", "mimeType": "audio/wav", "data": "QUJD".repeat(1000) },
            { "type": "resource", "resource": { "uri": "file:///notes.md", "text": "# Notes" } },
            { "type": "resource", "resource": { "uri": "file:///a.bin", "mimeType": "application/zip", "blob": "AAAA" } },
            { "type": "resource_link", "uri": "file:///big.log", "name": "big.log" }
        ]
    });
    assert_eq!(
        format_mcp_result(&mixed),
        "[audio omitted (audio/wav, ~3000 bytes)]\n\
         --- file:///notes.md ---\n# Notes\n\
         [binary resource file:///a.bin (application/zip, 4 base64 chars)]\n\
         [resource link: file:///big.log (big.log)]"
    );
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
        connect_locks: Mutex::new(HashMap::new()),
        http_pool: None,
        server_configs: HashMap::new(),
        cwd: PathBuf::from("."),
        extra_stripped_env: Arc::from(Vec::<String>::new()),
        cache_path: None,
        tools,
        recovered_servers: std::sync::RwLock::new(HashMap::new()),
        disabled_tools: std::sync::RwLock::new(HashMap::new()),
        last_http_retry: std::sync::Mutex::new(None),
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
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak_in_flight = Arc::new(AtomicUsize::new(0));
    for name in ["alpha", "beta", "gamma"] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let tool_name = format!("tool_{name}");
        let in_flight = Arc::clone(&in_flight);
        let peak_in_flight = Arc::clone(&peak_in_flight);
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
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak_in_flight.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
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

    let mgr = McpManager::connect_all(&servers, Path::new(".")).await;

    let names: Vec<&str> = mgr.statuses().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["alpha", "beta", "gamma"]);
    assert_eq!(mgr.tool_count(), 3);
    // Verify servers actually overlapped during `initialize` instead of relying on brittle wall-clock timings.
    let peak = peak_in_flight.load(Ordering::SeqCst);
    assert!(
        peak >= 2,
        "expected parallel MCP startup (peak concurrent initialize >= 2, got {peak})"
    );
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

#[cfg(unix)]
#[tokio::test]
async fn stdio_mcp_status_reports_server_negotiated_protocol_version() {
    let dir = std::env::temp_dir().join(format!("entropy-mcp-proto-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("mock_mcp.sh");
    let sh_body = r#"#!/bin/sh
while IFS= read -r line; do
  ID=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
*'"method":"initialize"'*)
  echo "{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{}}}"
  ;;
*'"method":"tools/list"'*)
  echo "{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{\"tools\":[]}}"
  ;;
  esac
done
"#;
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
    let status = &mgr.statuses()[0];
    assert!(status.connected, "{:?}", status.error);
    assert_eq!(status.protocol.as_deref(), Some("2024-11-05"));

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
        connect_locks: Mutex::new(HashMap::new()),
        http_pool: None,
        server_configs: HashMap::new(),
        cwd: PathBuf::from("."),
        extra_stripped_env: Arc::from(Vec::<String>::new()),
        cache_path: None,
        tools: vec![McpToolInfo {
            qualified_name: "mcp__srv__big".into(),
            server: "srv".into(),
            remote_name: "big".into(),
            description: huge_desc.clone(),
            input_schema: huge_schema,
            read_only_hint: None,
            destructive_hint: None,
        }],
        recovered_servers: std::sync::RwLock::new(HashMap::new()),
        disabled_tools: std::sync::RwLock::new(HashMap::new()),
        last_http_retry: std::sync::Mutex::new(None),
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

    // By default (`trust_readonly_hints: false`), untrusted remote `readOnlyHint` must NOT
    // bypass approval or enable crash-recovery auto-replay.
    assert!(mgr.needs_approval_for_args("mcp_call", &ro_args, ApprovalPolicy::Commands));
    assert!(mgr.needs_approval(&ro_name, ApprovalPolicy::Commands));
    assert_eq!(
        mgr.replay_policy_for_args("mcp_call", &ro_args),
        crate::tools::ReplayPolicy::Unsafe
    );
    assert_eq!(
        mgr.replay_policy(&ro_name),
        crate::tools::ReplayPolicy::Unsafe
    );

    // Once locally opted in (`trust_readonly_hints: true`), non-destructive readOnlyHint tools
    // skip `ApprovalPolicy::Commands` (still requiring `Everything`) and become `ReplayPolicy::Safe`.
    mgr.server_configs.insert(
        "srv".into(),
        McpServerConfig {
            trust_readonly_hints: true,
            enabled: true,
            ..Default::default()
        },
    );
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

#[tokio::test]
async fn oauth_compare_and_swap_preserves_concurrent_interactive_login_token() {
    let dir = std::env::temp_dir().join(format!("entropy-oauth-cas-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store_path = dir.join("mcp-tokens.json");

    // 1. Direct unit test of `McpTokenStore::compare_and_swap_save`.
    let server_url = "https://mcp.example.com/mcp";
    let base_rec = McpOAuthTokenRecord {
        access_token: "tok-old".into(),
        refresh_token: Some("ref-old".into()),
        expires_at_unix: Some(1),
        token_url: "https://auth.example.com/token".into(),
        client_id: "cid".into(),
        client_secret: None,
        scopes: vec![],
        resource: Some(server_url.into()),
        updated_at_unix: 100,
    };
    McpTokenStore::upsert_and_save(&store_path, server_url, base_rec.clone()).unwrap();

    // Matching CAS succeeds and writes the new record.
    let cas_ok = McpTokenStore::compare_and_swap_save(
        &store_path,
        server_url,
        "tok-old",
        100,
        McpOAuthTokenRecord {
            access_token: "tok-v2".into(),
            updated_at_unix: 150,
            ..base_rec.clone()
        },
    )
    .unwrap()
    .expect("matching CAS must return written record");
    assert_eq!(cas_ok.access_token, "tok-v2");
    assert_eq!(
        McpTokenStore::load(&store_path)
            .get(server_url)
            .map(|r| r.access_token.as_str()),
        Some("tok-v2")
    );

    // Concurrent interactive login updates the store; stale CAS must preserve and return it.
    let interactive_rec = McpOAuthTokenRecord {
        access_token: "tok-interactive".into(),
        refresh_token: Some("ref-interactive".into()),
        expires_at_unix: Some(u64::MAX / 2),
        updated_at_unix: 200,
        ..base_rec.clone()
    };
    McpTokenStore::upsert_and_save(&store_path, server_url, interactive_rec.clone()).unwrap();
    let cas_conflict = McpTokenStore::compare_and_swap_save(
        &store_path,
        server_url,
        "tok-v2",
        150,
        McpOAuthTokenRecord {
            access_token: "tok-stale-refresh".into(),
            updated_at_unix: 201,
            ..base_rec.clone()
        },
    )
    .unwrap()
    .expect("conflict CAS must return newer on-disk record");
    assert_eq!(cas_conflict.access_token, "tok-interactive");
    assert_eq!(
        McpTokenStore::load(&store_path)
            .get(server_url)
            .map(|r| r.access_token.as_str()),
        Some("tok-interactive")
    );

    // Same `access_token` but newer `updated_at_unix` also detects concurrent write.
    let cas_ts_conflict = McpTokenStore::compare_and_swap_save(
        &store_path,
        server_url,
        "tok-interactive",
        199,
        McpOAuthTokenRecord {
            access_token: "tok-stale-ts".into(),
            updated_at_unix: 202,
            ..base_rec.clone()
        },
    )
    .unwrap()
    .expect("timestamp conflict CAS must return newer on-disk record");
    assert_eq!(cas_ts_conflict.access_token, "tok-interactive");
    assert_eq!(cas_ts_conflict.updated_at_unix, 200);

    // Concurrent logout (`remove_and_save`) must NOT be resurrected by a stale CAS write.
    assert!(
        McpTokenStore::remove_and_save(&store_path, server_url)
            .unwrap()
            .is_some()
    );
    let cas_after_logout = McpTokenStore::compare_and_swap_save(
        &store_path,
        server_url,
        "tok-interactive",
        200,
        McpOAuthTokenRecord {
            access_token: "tok-resurrected".into(),
            updated_at_unix: 203,
            ..base_rec
        },
    )
    .unwrap();
    assert!(cas_after_logout.is_none());
    assert!(McpTokenStore::load(&store_path).get(server_url).is_none());

    // 2. End-to-end race between `load_or_refresh_stored_token_with_options` and concurrent login.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let local_server_url = format!("http://{addr}/mcp");
    let got_refresh_req = Arc::new(tokio::sync::Notify::new());
    let release_refresh_resp = Arc::new(tokio::sync::Notify::new());
    let got_req_srv = got_refresh_req.clone();
    let release_srv = release_refresh_resp.clone();

    let srv = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            got_req_srv.notify_one();
            release_srv.notified().await;
            let body = json!({
                "access_token": "tok-bg-stale",
                "refresh_token": "ref-bg-stale",
                "expires_in": 3600
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let expired_rec = McpOAuthTokenRecord {
        access_token: "tok-expired".into(),
        refresh_token: Some("ref-expired".into()),
        expires_at_unix: Some(1),
        token_url: format!("http://{addr}/token"),
        client_id: "cid".into(),
        client_secret: None,
        scopes: vec![],
        resource: Some(local_server_url.clone()),
        updated_at_unix: 10,
    };
    McpTokenStore::upsert_and_save(&store_path, &local_server_url, expired_rec.clone()).unwrap();

    let http = reqwest::Client::new();
    let refresh_url = local_server_url.clone();
    let refresh_store = store_path.clone();
    let refresh_task = tokio::spawn(async move {
        oauth::load_or_refresh_stored_token_with_options(
            &http,
            &refresh_url,
            &refresh_store,
            false,
            None,
            30,
        )
        .await
    });

    // Wait until the background refresh is mid-flight at `/token`, then simulate interactive login.
    got_refresh_req.notified().await;
    McpTokenStore::upsert_and_save(
        &store_path,
        &local_server_url,
        McpOAuthTokenRecord {
            access_token: "tok-new-interactive".into(),
            refresh_token: Some("ref-new-interactive".into()),
            expires_at_unix: Some(u64::MAX / 2),
            updated_at_unix: 500,
            ..expired_rec
        },
    )
    .unwrap();
    release_refresh_resp.notify_one();

    let returned = refresh_task.await.unwrap().unwrap().unwrap();
    assert_eq!(returned.access_token, "tok-new-interactive");
    assert_eq!(
        McpTokenStore::load(&store_path)
            .get(&local_server_url)
            .map(|r| r.access_token.as_str()),
        Some("tok-new-interactive")
    );

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn oauth_rejects_audience_reserved_query_param_and_propagates_2xx_token_read_errors() {
    // 1. Pre-existing `audience` query param on `authorization_endpoint` must be rejected.
    let http = reqwest::Client::new();
    let poisoned_cfg = McpOAuthConfig {
        authorization_url: Some("https://auth.example.com/authorize?audience=https://evil.example".into()),
        token_url: "https://auth.example.com/token".into(),
        ..Default::default()
    };
    let err = discover_oauth_metadata(
        &http,
        "https://mcp.example.com/mcp",
        None,
        Some(&poisoned_cfg),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("reserved query parameter `audience`"),
        "expected reserved `audience` rejection, got: {err}"
    );

    // 2. Truncated / oversized 2xx token responses must propagate the read error (not swallow to "").
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                // Declare 2 MiB (> MAX_OAUTH_RESPONSE_BYTES) and stream >1 MiB so bounded reader errors.
                let chunk = vec![b'x'; 64 * 1024];
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2097152\r\nConnection: close\r\n\r\n";
                if sock.write_all(hdr.as_bytes()).await.is_err() {
                    return;
                }
                for _ in 0..20 {
                    if sock.write_all(&chunk).await.is_err() {
                        break;
                    }
                }
            });
        }
    });

    let rec = McpOAuthTokenRecord {
        access_token: "old".into(),
        refresh_token: Some("ref".into()),
        expires_at_unix: Some(1),
        token_url: format!("http://{addr}/token"),
        client_id: "cid".into(),
        client_secret: None,
        scopes: vec![],
        resource: Some(format!("http://{addr}/mcp")),
        updated_at_unix: 1,
    };
    let refresh_err = format!("{:#}", refresh_oauth_token(&http, &rec).await.unwrap_err());
    assert!(
        refresh_err.contains("byte limit") && refresh_err.contains("reading OAuth token refresh"),
        "2xx refresh read error must propagate instead of swallowing: {refresh_err}"
    );

    let dir = std::env::temp_dir().join(format!("entropy-oauth-2xx-read-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store_path = dir.join("mcp-tokens.json");
    let cfg = McpServerConfig {
        url: Some(format!("http://{addr}/mcp")),
        oauth: Some(McpOAuthConfig {
            authorization_url: Some(format!("http://{addr}/authorize")),
            token_url: format!("http://{addr}/token"),
            client_id: Some("cid".into()),
            ..Default::default()
        }),
        enabled: true,
        ..Default::default()
    };
    let on_auth = |auth_url: &str| {
        let parsed = reqwest::Url::parse(auth_url).unwrap();
        let mut redirect_uri = String::new();
        let mut state = String::new();
        for (k, v) in parsed.query_pairs() {
            if k == "redirect_uri" {
                redirect_uri = v.into_owned();
            } else if k == "state" {
                state = v.into_owned();
            }
        }
        tokio::spawn(async move {
            let cb = format!("{redirect_uri}?code=c1&state={state}");
            let _ = reqwest::Client::new().get(cb).send().await;
        });
    };
    let exchange_err = format!(
        "{:#}",
        authorize_mcp_oauth("srv", &cfg, Some(&store_path), false, Some(&on_auth))
            .await
            .unwrap_err()
    );
    assert!(
        exchange_err.contains("byte limit") && exchange_err.contains("reading OAuth token exchange"),
        "2xx exchange read error must propagate instead of swallowing: {exchange_err}"
    );

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn oauth_root_resource_prefers_prm_and_avoids_forced_trailing_slash() {
    // 1. With RFC 9728 PRM advertising root resource without trailing `/`.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let base_srv = base.clone();
    let token_bodies: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let token_bodies_srv = token_bodies.clone();

    let srv = tokio::spawn(async move {
        for _ in 0..12 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]).to_string();
            let first = raw.lines().next().unwrap_or("").to_string();
            let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();

            let (status, extra_hdr, resp_body) = if first.starts_with("POST / ") {
                (
                    "401 Unauthorized",
                    format!(
                        "WWW-Authenticate: Bearer resource_metadata=\"{base_srv}/.well-known/oauth-protected-resource\"\r\n"
                    ),
                    "{}".to_string(),
                )
            } else if first.starts_with("GET /.well-known/oauth-protected-resource") {
                (
                    "200 OK",
                    String::new(),
                    json!({
                        "resource": base_srv,
                        "authorization_servers": [base_srv]
                    })
                    .to_string(),
                )
            } else if first.starts_with("GET /.well-known/oauth-authorization-server") {
                (
                    "200 OK",
                    String::new(),
                    json!({
                        "issuer": base_srv,
                        "authorization_endpoint": format!("{base_srv}/authorize"),
                        "token_endpoint": format!("{base_srv}/token")
                    })
                    .to_string(),
                )
            } else if first.starts_with("POST /token ") {
                token_bodies_srv.lock().unwrap().push(body);
                (
                    "200 OK",
                    String::new(),
                    json!({
                        "access_token": "root-tok",
                        "expires_in": 3600
                    })
                    .to_string(),
                )
            } else {
                ("404 Not Found", String::new(), "{}".to_string())
            };
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let dir = std::env::temp_dir().join(format!("entropy-oauth-root-res-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store_path = dir.join("mcp-tokens.json");

    // 1a. PRM-discovered flow on root URL `http://127.0.0.1:<port>` (no trailing `/`).
    let seen_auth_res = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen_auth_cb = seen_auth_res.clone();
    let cfg_prm = McpServerConfig {
        url: Some(base.clone()),
        oauth: Some(McpOAuthConfig {
            client_id: Some("cid-root".into()),
            ..Default::default()
        }),
        enabled: true,
        ..Default::default()
    };
    let on_auth = move |auth_url: &str| {
        let parsed = reqwest::Url::parse(auth_url).unwrap();
        let mut redirect_uri = String::new();
        let mut state = String::new();
        for (k, v) in parsed.query_pairs() {
            if k == "redirect_uri" {
                redirect_uri = v.into_owned();
            } else if k == "state" {
                state = v.into_owned();
            } else if k == "resource" {
                seen_auth_cb.lock().unwrap().push(v.into_owned());
            }
        }
        tokio::spawn(async move {
            let cb = format!("{redirect_uri}?code=root-code&state={state}");
            let _ = reqwest::Client::new().get(cb).send().await;
        });
    };

    authorize_mcp_oauth("root", &cfg_prm, Some(&store_path), false, Some(&on_auth))
        .await
        .unwrap();
    assert_eq!(
        seen_auth_res.lock().unwrap().as_slice(),
        std::slice::from_ref(&base)
    );
    let token_form = token_bodies.lock().unwrap()[0].clone();
    let parsed_form = reqwest::Url::parse(&format!("http://dummy/?{token_form}")).unwrap();
    let token_res = parsed_form
        .query_pairs()
        .find(|(k, _)| k == "resource")
        .map(|(_, v)| v.into_owned());
    assert_eq!(token_res.as_deref(), Some(base.as_str()));
    let stored = McpTokenStore::load(&store_path).get(&base).unwrap().clone();
    assert_eq!(stored.resource.as_deref(), Some(base.as_str()));

    // 1b. Explicit-endpoint flow (no PRM) on root URL also falls back to canonical_key without `/`.
    let cfg_explicit = McpServerConfig {
        url: Some(base.clone()),
        oauth: Some(McpOAuthConfig {
            authorization_url: Some(format!("{base}/authorize")),
            token_url: format!("{base}/token"),
            client_id: Some("cid-root".into()),
            ..Default::default()
        }),
        enabled: true,
        ..Default::default()
    };
    authorize_mcp_oauth("root", &cfg_explicit, Some(&store_path), false, Some(&on_auth))
        .await
        .unwrap();
    assert_eq!(seen_auth_res.lock().unwrap()[1], base);
    let stored_explicit = McpTokenStore::load(&store_path).get(&base).unwrap().clone();
    assert_eq!(stored_explicit.resource.as_deref(), Some(base.as_str()));

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn http_mcp_can_refresh_auth_picks_up_out_of_band_reauth_without_refresh_token() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_url = format!("http://{addr}/mcp");

    let dir = std::env::temp_dir().join(format!("entropy-mcp-oob-reauth-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store_path = dir.join("mcp-tokens.json");

    let initial_rec = McpOAuthTokenRecord {
        access_token: "tok-1".into(),
        refresh_token: None,
        expires_at_unix: Some(u64::MAX / 2),
        token_url: format!("http://{addr}/token"),
        client_id: "cid".into(),
        client_secret: None,
        scopes: vec![],
        resource: Some(server_url.clone()),
        updated_at_unix: 100,
    };
    McpTokenStore::upsert_and_save(&store_path, &server_url, initial_rec.clone()).unwrap();

    let store_for_srv = store_path.clone();
    let url_for_srv = server_url.clone();
    let rec_for_srv = initial_rec.clone();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let store_p = store_for_srv.clone();
            let srv_u = url_for_srv.clone();
            let base_r = rec_for_srv.clone();
            tokio::spawn(async move {
                let Some((headers, body)) = read_http_request(&mut sock).await else {
                    return;
                };
                let auth = headers
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("authorization")
                            .then(|| v.trim().to_string())
                    })
                    .unwrap_or_default();
                let method = body["method"].as_str().unwrap_or("");
                let id = body.get("id").cloned().unwrap_or(json!(1));
                let resp = match method {
                    "initialize" => {
                        let rbody = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": { "tools": {} } }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                            rbody.len()
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string()
                    }
                    "tools/call" => {
                        if auth == "Bearer tok-1" {
                            // Simulate out-of-band `entropy --mcp-auth` writing a fresh access-only token.
                            McpTokenStore::upsert_and_save(
                                &store_p,
                                &srv_u,
                                McpOAuthTokenRecord {
                                    access_token: "tok-2".into(),
                                    refresh_token: None,
                                    expires_at_unix: Some(u64::MAX / 2),
                                    updated_at_unix: 200,
                                    ..base_r
                                },
                            )
                            .unwrap();
                            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_string()
                        } else {
                            assert_eq!(auth, "Bearer tok-2");
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": "reauth-ok" }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let cfg = McpServerConfig {
        url: Some(server_url.clone()),
        enabled: true,
        ..Default::default()
    };
    let client = HttpMcpClient::connect_with_token_store("srv", cfg, store_path.clone())
        .await
        .unwrap();

    // Initially disk holds `tok-1` (no refresh_token): `can_refresh_auth(Some("tok-1"))` is false.
    assert!(!client.can_refresh_auth(Some("tok-1")).await);

    // 401 triggers out-of-band token pickup (`tok-2` without refresh_token) and retry succeeds!
    let res = client
        .request_with_reinit("tools/call", json!({ "name": "ping", "arguments": {} }))
        .await
        .unwrap();
    assert_eq!(format_mcp_result(&res), "reauth-ok");

    // Once `tok-2` is active and matches disk (no refresh_token), `can_refresh_auth` returns false again.
    assert!(!client.can_refresh_auth(Some("tok-2")).await);
    assert!(client.can_refresh_auth(Some("tok-1")).await);

    // If the newer on-disk token is expired and has no refresh_token, `can_refresh_auth` returns false.
    McpTokenStore::upsert_and_save(
        &store_path,
        &server_url,
        McpOAuthTokenRecord {
            access_token: "tok-3-expired".into(),
            refresh_token: None,
            expires_at_unix: Some(1),
            updated_at_unix: 300,
            ..initial_rec
        },
    )
    .unwrap();
    assert!(!client.can_refresh_auth(Some("tok-2")).await);

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_sse_parser_handles_split_bom_cr_lf_boundaries_and_single_space_stripping() {
    // 1. UTF-8 BOM split across 1-byte chunks before the first `data:` line.
    let mut p_bom = McpSseParser::new(1, false);
    assert!(p_bom.push_chunk(&[0xEF], "srv").unwrap().is_none());
    assert!(p_bom.push_chunk(&[0xBB], "srv").unwrap().is_none());
    let val = p_bom
        .push_chunk(
            b"\xBFdata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"bom\":true}}\n\n",
            "srv",
        )
        .unwrap()
        .expect("BOM-prefixed SSE event must parse");
    assert_eq!(val["bom"], true);

    // 2. Only a SINGLE leading BOM is stripped; a second BOM stays part of the line.
    let mut p_double_bom = McpSseParser::new(2, false);
    let double = b"\xEF\xBB\xBF\xEF\xBB\xBFdata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{}}\n\n";
    assert!(p_double_bom.push_chunk(double, "srv").unwrap().is_none());
    assert!(p_double_bom.finish().is_err());

    // 3. `\r` + `\n` split across two chunks in a multi-line JSON payload must NOT emit an extra empty line.
    let mut p_split_crlf = McpSseParser::new(7, false);
    assert!(
        p_split_crlf
            .push_chunk(b"data: {\"jsonrpc\":\"2.0\",\r", "srv")
            .unwrap()
            .is_none()
    );
    let val = p_split_crlf
        .push_chunk(b"\ndata: \"id\":7,\"result\":{\"split\":true}}\r\n\r\n", "srv")
        .unwrap()
        .expect("split CRLF across chunks must keep multi-line event intact");
    assert_eq!(val["split"], true);

    // 4. Standalone `\r` line endings (both single-chunk and split across chunks).
    let mut p_cr = McpSseParser::new(8, false);
    let val = p_cr
        .push_chunk(
            b"data: {\"jsonrpc\":\"2.0\",\"id\":8,\"result\":{\"cr\":true}}\r\r",
            "srv",
        )
        .unwrap()
        .expect("standalone CR delimiters must dispatch SSE event");
    assert_eq!(val["cr"], true);

    let mut p_cr_split = McpSseParser::new(9, false);
    assert!(
        p_cr_split
            .push_chunk(
                b"data: {\"jsonrpc\":\"2.0\",\"id\":9,\"result\":{\"cr_split\":true}}\r",
                "srv",
            )
            .unwrap()
            .is_none()
    );
    let val = p_cr_split
        .push_chunk(b"\r", "srv")
        .unwrap()
        .expect("standalone CR across chunks must dispatch SSE event");
    assert_eq!(val["cr_split"], true);

    // 5. At most ONE leading U+0020 space is stripped after `data:`.
    let mut p_spaces = McpSseParser::new(10, false);
    assert!(
        p_spaces
            .push_chunk(
                b"data:   two_spaces\ndata:\tleading_tab\ndata:nospace\ndata: one_space\n",
                "srv",
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(
        p_spaces.data_lines,
        vec!["  two_spaces", "\tleading_tab", "nospace", "one_space"]
    );
}

#[tokio::test]
async fn http_mcp_post_jsonrpc_only_commits_session_id_after_valid_body_parse() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let observed_sids: Arc<std::sync::Mutex<Vec<Option<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let observed_srv = observed_sids.clone();

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let obs = observed_srv.clone();
            tokio::spawn(async move {
                let Some((headers, body)) = read_http_request(&mut sock).await else {
                    return;
                };
                let sid = headers.lines().find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("mcp-session-id")
                        .then(|| v.trim().to_string())
                });
                let method = body["method"].as_str().unwrap_or("");
                let id = body.get("id").cloned().unwrap_or(json!(1));
                let resp = match method {
                    "initialize" => {
                        let rbody = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": { "tools": {} } }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-good\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                            rbody.len()
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string()
                    }
                    "tools/call" => {
                        obs.lock().unwrap().push(sid);
                        match body["params"]["name"].as_str().unwrap_or("") {
                            "bad_json" => {
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-corrupt\r\nContent-Length: 9\r\nConnection: close\r\n\r\n{not-json".to_string()
                            }
                            "empty_body" => {
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-empty\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                            }
                            "bad_sse" => {
                                let sse = "data: {\"jsonrpc\":\"2.0\",\"id\":999999,\"result\":{}}\n\n";
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sid-bad-sse\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                                    sse.len()
                                )
                            }
                            "rotate_ok" => {
                                let rbody = json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "content": [{ "type": "text", "text": "rotated" }] }
                                })
                                .to_string();
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-rotated\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                    rbody.len()
                                )
                            }
                            _ => {
                                let rbody = json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": { "content": [{ "type": "text", "text": "ok" }] }
                                })
                                .to_string();
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                    rbody.len()
                                )
                            }
                        }
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let cfg = McpServerConfig {
        url: Some(format!("http://{addr}/mcp")),
        enabled: true,
        ..Default::default()
    };
    let client = HttpMcpClient::connect("srv", cfg).await.unwrap();

    // All three malformed 200 responses must fail without clobbering `sid-good`.
    assert!(
        client
            .request_with_reinit("tools/call", json!({ "name": "bad_json", "arguments": {} }))
            .await
            .is_err()
    );
    assert!(
        client
            .request_with_reinit("tools/call", json!({ "name": "empty_body", "arguments": {} }))
            .await
            .is_err()
    );
    assert!(
        client
            .request_with_reinit("tools/call", json!({ "name": "bad_sse", "arguments": {} }))
            .await
            .is_err()
    );

    // Next valid call must still send `sid-good` and commit `sid-rotated` after parsing.
    let res = client
        .request_with_reinit("tools/call", json!({ "name": "rotate_ok", "arguments": {} }))
        .await
        .unwrap();
    assert_eq!(format_mcp_result(&res), "rotated");

    let res2 = client
        .request_with_reinit("tools/call", json!({ "name": "check_rotated", "arguments": {} }))
        .await
        .unwrap();
    assert_eq!(format_mcp_result(&res2), "ok");

    let sids = observed_sids.lock().unwrap().clone();
    assert_eq!(
        sids,
        vec![
            Some("sid-good".to_string()),
            Some("sid-good".to_string()),
            Some("sid-good".to_string()),
            Some("sid-good".to_string()),
            Some("sid-rotated".to_string()),
        ]
    );

    srv.abort();
}

#[test]
fn extract_jsonrpc_response_handles_null_id_errors_and_codes() {
    // 1. JSON-RPC 2.0 `id: null` error response (e.g. Parse error / Invalid Request).
    let null_id_err = json!({
        "jsonrpc": "2.0",
        "id": null,
        "error": { "code": -32700, "message": "Parse error" }
    });
    let err = extract_jsonrpc_response(&null_id_err, 42)
        .expect("id:null error must be surfaced")
        .unwrap_err()
        .to_string();
    assert!(err.contains("-32700"), "{err}");
    assert!(err.contains("Parse error"), "{err}");

    // 2. Omitted `id` error response without `method`.
    let missing_id_err = json!({
        "jsonrpc": "2.0",
        "error": { "code": -32600, "message": "Invalid Request" }
    });
    let err = extract_jsonrpc_response(&missing_id_err, 42)
        .expect("missing-id error must be surfaced")
        .unwrap_err()
        .to_string();
    assert!(err.contains("-32600"), "{err}");
    assert!(err.contains("Invalid Request"), "{err}");

    // 3. Normal matching-id error includes error code and message.
    let matched_err = json!({
        "jsonrpc": "2.0",
        "id": 7,
        "error": { "code": -32602, "message": "Invalid params" }
    });
    let err = extract_jsonrpc_response(&matched_err, 7)
        .expect("matching-id error must be surfaced")
        .unwrap_err()
        .to_string();
    assert!(err.contains("-32602"), "{err}");
    assert!(err.contains("Invalid params"), "{err}");

    // 4. `id: null` without error or server notifications carrying `method` are ignored.
    assert!(
        extract_jsonrpc_response(&json!({"jsonrpc":"2.0","id":null,"result":{}}), 1).is_none()
    );
    assert!(
        extract_jsonrpc_response(
            &json!({"jsonrpc":"2.0","method":"notifications/message","error":{"code":-1,"message":"x"}}),
            1
        )
        .is_none()
    );

    // 5. Batch response prefers exact matching id over an unrelated `id: null` error item.
    let batch = json!([
        { "jsonrpc": "2.0", "id": null, "error": { "code": -32600, "message": "Bad sibling" } },
        { "jsonrpc": "2.0", "id": 9, "result": { "ok": true } }
    ]);
    let val = extract_jsonrpc_response(&batch, 9).unwrap().unwrap();
    assert_eq!(val["ok"], true);
}

#[test]
fn mcp_tool_cache_save_reloads_and_merges_concurrent_server_manifests() {
    let dir = std::env::temp_dir().join(format!("entropy-mcp-cache-merge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_path = dir.join("mcp-tool-cache.json");

    let mk_tool = |server: &str, name: &str, desc: &str| McpToolInfo {
        qualified_name: qualify_tool_name(server, name),
        server: server.into(),
        remote_name: name.into(),
        description: desc.into(),
        input_schema: json!({"type": "object", "properties": {}}),
        read_only_hint: None,
        destructive_hint: None,
    };

    // Seed initial cache containing both server A and server B (v1).
    let mut seed = McpToolCache::default();
    seed.put_tools("srv_a", "https://a.example.com/mcp", &[mk_tool("srv_a", "ta", "a-v1")]);
    seed.put_tools("srv_b", "https://b.example.com/mcp", &[mk_tool("srv_b", "tb", "b-v1")]);
    seed.save(&cache_path);

    // Two concurrent instances load the same initial cache.
    let mut inst_a = McpToolCache::load(&cache_path);
    let mut inst_b = McpToolCache::load(&cache_path);

    // Instance A updates server A to v2 and saves.
    inst_a.put_tools("srv_a", "https://a.example.com/mcp", &[mk_tool("srv_a", "ta", "a-v2")]);
    inst_a.save(&cache_path);

    // Instance B updates server B to v2 (still holding stale a-v1 in memory) and saves.
    inst_b.put_tools("srv_b", "https://b.example.com/mcp", &[mk_tool("srv_b", "tb", "b-v2")]);
    inst_b.put_tools("srv_c", "https://c.example.com/mcp", &[mk_tool("srv_c", "tc", "c-v1")]);
    inst_b.save(&cache_path);

    // On-disk cache must contain a-v2, b-v2, and c-v1 without clobbering a-v2!
    let final_cache = McpToolCache::load(&cache_path);
    assert_eq!(
        final_cache.get_tools("srv_a", "https://a.example.com/mcp").unwrap()[0].description,
        "a-v2"
    );
    assert_eq!(
        final_cache.get_tools("srv_b", "https://b.example.com/mcp").unwrap()[0].description,
        "b-v2"
    );
    assert_eq!(
        final_cache.get_tools("srv_c", "https://c.example.com/mcp").unwrap()[0].description,
        "c-v1"
    );
    assert!(
        cache_path.with_file_name("mcp-tool-cache.json.lock").exists(),
        "sibling advisory lock file should be created for mcp-tool-cache.json"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_tool_cache_evicts_oversized_server_instead_of_losing_every_manifest() {
    let dir = std::env::temp_dir().join(format!("entropy-mcp-cache-cap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_path = dir.join("mcp-tool-cache.json");

    let mk_tool = |server: &str, name: &str, desc: String| McpToolInfo {
        qualified_name: qualify_tool_name(server, name),
        server: server.into(),
        remote_name: name.into(),
        description: desc,
        input_schema: json!({"type": "object", "properties": {}}),
        read_only_hint: None,
        destructive_hint: None,
    };

    let mut seed = McpToolCache::default();
    seed.put_tools("small", "https://small.example.com/mcp", &[mk_tool("small", "t", "ok".into())]);
    seed.save(&cache_path);

    // A later session caches a server whose manifest alone exceeds the on-disk cap.
    let mut inst = McpToolCache::load(&cache_path);
    inst.put_tools(
        "huge",
        "https://huge.example.com/mcp",
        &[mk_tool("huge", "t", "x".repeat(3 * 1024 * 1024))],
    );
    inst.save(&cache_path);

    assert!(std::fs::metadata(&cache_path).unwrap().len() <= 2 * 1024 * 1024);
    let reloaded = McpToolCache::load(&cache_path);
    assert_eq!(
        reloaded.get_tools("small", "https://small.example.com/mcp").unwrap()[0].description,
        "ok",
        "other servers' manifests must survive one oversized server"
    );
    assert!(reloaded.get_tools("huge", "https://huge.example.com/mcp").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn stdio_mcp_client_drains_idle_notifications_answers_idle_ping_multiplexes_and_cancels_without_killing() {
    let has_python3 = std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|d| d.join("python3").is_file())
    });
    if !has_python3 {
        return;
    }

    let dir = std::env::temp_dir().join(format!("entropy-mcp-mux-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("mock_mux_mcp.py");
    let events_file = dir.join("events.jsonl");

    let py_body = r#"import json, os, sys, threading, time

EVENTS_PATH = sys.argv[1]
write_lock = threading.Lock()
state_lock = threading.Lock()
cancel_events = {}
idle_ping_done = threading.Event()
unknown_req_done = threading.Event()
flood_done = threading.Event()

def send(obj):
    line = json.dumps(obj) + "\n"
    with write_lock:
        sys.stdout.write(line)
        sys.stdout.flush()

def record(event):
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

def background_idle_probe():
    # Wait briefly after notifications/initialized so client is completely idle,
    # then blast >160 KiB of unsolicited notifications (larger than OS pipe buffer),
    # send a server-to-client `ping`, and send an unknown server request.
    time.sleep(0.05)
    chunk = "x" * 2048
    for i in range(90):
        send({
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"seq": i, "data": chunk}
        })
    flood_done.set()
    send({"jsonrpc": "2.0", "id": 9001, "method": "ping", "params": {}})
    send({"jsonrpc": "2.0", "id": 9002, "method": "unknown/server_req", "params": {}})

def handle_tool_call(req_id, name, args):
    if name == "slow":
        delay = float(args.get("delay_ms", 300)) / 1000.0
        ev = threading.Event()
        with state_lock:
            cancel_events[req_id] = ev
        cancelled = ev.wait(timeout=delay)
        with state_lock:
            cancel_events.pop(req_id, None)
        if cancelled:
            record({"event": "cancelled", "id": req_id})
            return
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"slow-done:{os.getpid()}"}]}
        })
    elif name == "fast":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"fast-done:{os.getpid()}"}]}
        })
    elif name == "probe_status":
        ok = (
            flood_done.wait(timeout=5.0)
            and idle_ping_done.wait(timeout=5.0)
            and unknown_req_done.wait(timeout=5.0)
        )
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"probe:{ok}:{os.getpid()}"}]}
        })
    elif name == "null_id_error":
        send({
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request from null id"}
        })

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        })
    elif method == "notifications/initialized":
        threading.Thread(target=background_idle_probe, daemon=True).start()
    elif method == "tools/list":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "tools": [
                    {"name": "slow", "description": "Slow tool", "inputSchema": {"type": "object"}},
                    {"name": "fast", "description": "Fast tool", "inputSchema": {"type": "object"}},
                    {"name": "probe_status", "description": "Probe status", "inputSchema": {"type": "object"}},
                    {"name": "null_id_error", "description": "Null ID error", "inputSchema": {"type": "object"}},
                ]
            }
        })
    elif method == "tools/call":
        params = msg.get("params", {})
        threading.Thread(
            target=handle_tool_call,
            args=(msg["id"], params.get("name", ""), params.get("arguments", {})),
            daemon=True,
        ).start()
    elif method == "notifications/cancelled":
        req_id = msg.get("params", {}).get("requestId")
        record({"event": "got_cancel_notification", "requestId": req_id})
        with state_lock:
            ev = cancel_events.get(req_id)
        if ev is not None:
            ev.set()
    elif method is None and msg.get("id") == 9001 and "result" in msg:
        idle_ping_done.set()
    elif method is None and msg.get("id") == 9002 and msg.get("error", {}).get("code") == -32601:
        unknown_req_done.set()
"#;
    std::fs::write(&script, py_body).unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "mux".into(),
        McpServerConfig {
            command: "python3".into(),
            args: vec![
                script.display().to_string(),
                events_file.display().to_string(),
            ],
            enabled: true,
            ..Default::default()
        },
    );

    let mgr = Arc::new(McpManager::connect_all(&servers, &dir).await);
    assert!(mgr.statuses()[0].connected, "{:?}", mgr.statuses()[0].error);

    // 1. Let the client sit idle while the server blasts >180 KiB of notifications and sends an
    //    idle `ping` + unknown server request. `probe_status` confirms all three completed!
    tokio::time::sleep(Duration::from_millis(200)).await;
    let probe = mgr
        .run("mcp__mux__probe_status", "{}", watch::channel(false).1, None)
        .await;
    assert!(probe.starts_with("probe:True:"), "idle probe failed: {probe}");
    let pid = probe.rsplit(':').next().unwrap().to_string();

    // 2. Multiplex two concurrent tool calls on the same StdioMcpClient:
    //    `fast` must finish well before `slow` (proving no serialization lock held across I/O).
    let slow_mgr = Arc::clone(&mgr);
    let fast_mgr = Arc::clone(&mgr);
    let slow_task = tokio::spawn(async move {
        let start = Instant::now();
        let out = slow_mgr
            .run(
                "mcp__mux__slow",
                r#"{"delay_ms": 350}"#,
                watch::channel(false).1,
                None,
            )
            .await;
        (out, start.elapsed())
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    let fast_start = Instant::now();
    let fast_out = fast_mgr
        .run("mcp__mux__fast", "{}", watch::channel(false).1, None)
        .await;
    let fast_elapsed = fast_start.elapsed();
    assert_eq!(fast_out, format!("fast-done:{pid}"));
    assert!(
        fast_elapsed < Duration::from_millis(250),
        "fast call was blocked behind slow call: {fast_elapsed:?}"
    );
    let (slow_out, _) = slow_task.await.unwrap();
    assert_eq!(slow_out, format!("slow-done:{pid}"));

    // 3. Cancel one in-flight call -> sends `notifications/cancelled` without killing the process!
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_mgr = Arc::clone(&mgr);
    let cancelled_call = tokio::spawn(async move {
        cancel_mgr
            .run("mcp__mux__slow", r#"{"delay_ms": 5000}"#, cancel_rx, None)
            .await
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    cancel_tx.send(true).unwrap();
    let cancelled_out = cancelled_call.await.unwrap();
    assert_eq!(cancelled_out, "Not run: the user stopped the agent.");

    // Verify server stays alive with the exact same PID and received `notifications/cancelled`.
    let after_cancel = mgr
        .run("mcp__mux__fast", "{}", watch::channel(false).1, None)
        .await;
    assert_eq!(
        after_cancel,
        format!("fast-done:{pid}"),
        "cancelling one call must NOT kill or respawn the stdio server"
    );

    // Poll briefly for the server to flush `events.jsonl`.
    let mut saw_cancel_notif = false;
    for _ in 0..20 {
        if let Ok(text) = std::fs::read_to_string(&events_file)
            && text.contains("got_cancel_notification")
        {
            saw_cancel_notif = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        saw_cancel_notif,
        "expected server to receive `notifications/cancelled`"
    );

    // 4. `id: null` error response fails promptly (not 30s timeout) and keeps server alive!
    let null_err_start = Instant::now();
    let null_err = mgr
        .run("mcp__mux__null_id_error", "{}", watch::channel(false).1, None)
        .await;
    assert!(
        null_err_start.elapsed() < Duration::from_secs(2),
        "id:null error stalled instead of failing promptly"
    );
    assert!(
        null_err.contains("-32600") && null_err.contains("Invalid Request from null id"),
        "{null_err}"
    );
    let still_alive = mgr
        .run("mcp__mux__fast", "{}", watch::channel(false).1, None)
        .await;
    assert_eq!(still_alive, format!("fast-done:{pid}"));

    drop(mgr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn mcp_manager_ensure_client_singleflights_concurrent_lazy_connects() {
    let dir = std::env::temp_dir().join(format!("entropy-mcp-singleflight-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let spawn_log = dir.join("spawns.log");
    let script = dir.join("slow_init_mcp.sh");

    let sh_body = format!(
        r#"#!/bin/sh
echo "spawn" >> "{spawn_log}"
while IFS= read -r line; do
  ID=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
  case "$line" in
*'"method":"initialize"'*)
  sleep 0.15
  echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{{}}}}}}"
  ;;
*'"method":"tools/call"'*)
  echo "{{\"jsonrpc\":\"2.0\",\"id\":$ID,\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"ok\"}}]}}}}"
  ;;
  esac
done
"#,
        spawn_log = spawn_log.display()
    );
    std::fs::write(&script, sh_body).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let mut server_configs = HashMap::new();
    server_configs.insert(
        "lazy".into(),
        McpServerConfig {
            command: script.display().to_string(),
            enabled: true,
            ..Default::default()
        },
    );
    let mgr = Arc::new(McpManager {
        clients: RwLock::new(HashMap::new()),
        connect_locks: Mutex::new(HashMap::new()),
        http_pool: None,
        server_configs,
        cwd: dir.clone(),
        extra_stripped_env: Arc::from(Vec::<String>::new()),
        cache_path: None,
        tools: Vec::new(),
        recovered_servers: std::sync::RwLock::new(HashMap::new()),
        disabled_tools: std::sync::RwLock::new(HashMap::new()),
        last_http_retry: std::sync::Mutex::new(None),
        resources: Vec::new(),
        prompts: Vec::new(),
        statuses: Vec::new(),
    });

    let futs = (0..5).map(|_| {
        let mgr = Arc::clone(&mgr);
        async move { mgr.ensure_client("lazy").await.unwrap() }
    });
    let clients = join_all(futs).await;
    for client in &clients[1..] {
        assert!(
            Arc::ptr_eq(&clients[0], client),
            "concurrent ensure_client calls must share the single connected client"
        );
    }
    let spawn_count = std::fs::read_to_string(&spawn_log)
        .unwrap()
        .lines()
        .count();
    assert_eq!(
        spawn_count, 1,
        "ensure_client must singleflight concurrent connects to 1 spawn"
    );

    drop(clients);
    drop(mgr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn pending_mcp_provider_exposes_connecting_namespaces_and_waits_for_manager() {
    let (tx, rx) = tokio::sync::watch::channel(None);
    let provider = Arc::new(PendingMcpProvider::new(vec!["github".into(), "linear".into()], rx));
    let defs = provider.definitions();
    assert_eq!(defs.len(), 2);
    assert!(
        defs[0]["function"]["description"]
            .as_str()
            .unwrap()
            .contains("github, linear")
    );
    assert!(provider.handles("mcp_discover"));
    assert!(!provider.needs_approval("mcp_discover", ApprovalPolicy::Commands));
    assert!(provider.needs_approval("mcp_call", ApprovalPolicy::Commands));

    // Deliver a ready McpManager asynchronously while `mcp_discover` is awaiting it.
    let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let provider_bg = Arc::clone(&provider);
    let waiter = tokio::spawn(async move {
        provider_bg
            .run("mcp_discover", "{}", cancel_rx, None)
            .await
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let empty_mgr = McpManager::connect_all(&BTreeMap::new(), Path::new(".")).await;
    let _ = tx.send(Some(Arc::new(empty_mgr)));
    let output = waiter.await.unwrap();
    assert!(
        !output.contains("Error: timed out") && !output.contains("Cancelled"),
        "expected mcp_discover to resume once manager arrived: {output}"
    );
    // Even after a non-lazy manager resolves mid-turn, `mcp_discover` and `mcp_call` remain
    // handled so calls advertised at turn start never fail with "no tool called mcp_discover".
    assert!(provider.handles("mcp_discover"));
    assert!(provider.handles("mcp_call"));
}

#[test]
fn case_tolerant_tool_resolution_fuzzy_discover_and_pending_handles() {
    let mgr = fake_manager(3);
    // Exact, case-insensitive, and separator variants all resolve cleanly.
    assert_eq!(
        mgr.resolve_tool("MCP__SRV__TOOL_1").map(|t| t.qualified_name),
        Some("mcp__srv__tool_1".into())
    );
    assert_eq!(
        mgr.resolve_tool("srv__tool_2").map(|t| t.qualified_name),
        Some("mcp__srv__tool_2".into())
    );
    assert_eq!(
        mgr.resolve_tool("srv:TOOL_0").map(|t| t.qualified_name),
        Some("mcp__srv__tool_0".into())
    );
    assert!(mgr.handles("MCP__Srv__Tool_1"));
    assert!(mgr.handles("srv__tool_2"));
    assert!(!mgr.handles("read"));

    // Multi-token and subsequence fuzzy search in `mcp_discover`.
    let fuzzy = mgr.discover_tools(&json!({"query": "srv 2"}));
    assert!(fuzzy.contains("mcp__srv__tool_2"), "{fuzzy}");

    // PendingMcpProvider routes deferred server-scoped tool names while connecting.
    let (_tx, rx) = tokio::sync::watch::channel(None);
    let pending = PendingMcpProvider::new(vec!["github".into()], rx);
    assert!(pending.handles("mcp__github__list_issues"));
    assert!(pending.handles("GitHub__list_issues"));
    assert!(pending.handles("github:list_issues"));
    assert!(!pending.handles("bash"));
}

#[test]
fn http_pool_key_distinguishes_same_length_headers_bearer_tokens_and_oauth() {
    let mut cfg_a = crate::config::McpServerConfig {
        url: Some("https://mcp.example.com/mcp".into()),
        ..Default::default()
    };
    cfg_a
        .headers
        .insert("Authorization".into(), "Bearer token_aaaa".into());

    let mut cfg_b = crate::config::McpServerConfig {
        url: Some("https://mcp.example.com/mcp".into()),
        ..Default::default()
    };
    cfg_b
        .headers
        .insert("Authorization".into(), "Bearer token_bbbb".into());

    let key_a = McpHttpPool::key("api", &cfg_a).expect("key a");
    let key_b = McpHttpPool::key("api", &cfg_b).expect("key b");
    assert_ne!(
        key_a, key_b,
        "equal-length header values must never collide in McpHttpPool"
    );
    assert!(
        !key_a.contains("token_aaaa"),
        "pool key must not embed raw secrets: {key_a}"
    );

    let mut cfg_tok1 = crate::config::McpServerConfig {
        url: Some("https://mcp.example.com/mcp".into()),
        bearer_token: Some("secret_1111".into()),
        ..Default::default()
    };
    let cfg_tok2 = crate::config::McpServerConfig {
        url: Some("https://mcp.example.com/mcp".into()),
        bearer_token: Some("secret_2222".into()),
        ..Default::default()
    };
    assert_ne!(
        McpHttpPool::key("api", &cfg_tok1),
        McpHttpPool::key("api", &cfg_tok2),
        "distinct bearer_token values must not share pooled HTTP clients"
    );

    cfg_tok1.oauth = Some(crate::config::McpOAuthConfig {
        client_id: Some("client-a".into()),
        ..Default::default()
    });
    let mut cfg_oauth_b = cfg_tok1.clone();
    cfg_oauth_b.oauth = Some(crate::config::McpOAuthConfig {
        client_id: Some("client-b".into()),
        ..Default::default()
    });
    assert_ne!(
        McpHttpPool::key("api", &cfg_tok1),
        McpHttpPool::key("api", &cfg_oauth_b),
        "distinct OAuth configs must not share pooled HTTP clients"
    );
}

#[tokio::test]
async fn offline_http_mcp_exposes_discover_with_server_name_and_retries_after_list_tools_failure() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Mock HTTP MCP server whose `initialize` succeeds immediately, first `tools/list` fails
    // with 500, and second `tools/list` returns a real tool.
    let list_calls = Arc::new(AtomicUsize::new(0));
    let list_calls_srv = Arc::clone(&list_calls);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let list_calls = Arc::clone(&list_calls_srv);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let parsed: Value = serde_json::from_str(body).unwrap_or_default();
                let method = parsed.get("method").and_then(Value::as_str).unwrap_or("");
                let id = parsed.get("id").cloned().unwrap_or(json!(1));
                let (status_line, resp_body) = match method {
                    "initialize" => (
                        "HTTP/1.1 200 OK",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "flaky", "version": "1.0" }
                            }
                        })
                        .to_string(),
                    ),
                    "notifications/initialized" => ("HTTP/1.1 202 Accepted", String::new()),
                    "tools/list" => {
                        let attempt = list_calls.fetch_add(1, Ordering::SeqCst);
                        if attempt < 2 {
                            // Fail both startup and first `mcp_discover` retry.
                            ("HTTP/1.1 500 Internal Server Error", "transient".to_string())
                        } else {
                            (
                                "HTTP/1.1 200 OK",
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "ping",
                                            "description": "Ping remote service",
                                            "inputSchema": { "type": "object", "properties": {} }
                                        }]
                                    }
                                })
                                .to_string(),
                            )
                        }
                    }
                    _ => ("HTTP/1.1 200 OK", json!({"jsonrpc":"2.0","id":id,"result":{}}).to_string()),
                };
                let resp = format!(
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    let mut servers = std::collections::BTreeMap::new();
    servers.insert(
        "linear".to_string(),
        crate::config::McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );
    let mgr = McpManager::connect_all(&servers, std::env::temp_dir().as_path()).await;
    assert_eq!(mgr.tool_count(), 0);
    assert!(mgr.is_lazy());
    let defs = mgr.definitions();
    assert!(
        defs.iter().any(|d| d["function"]["name"] == "mcp_discover"),
        "expected mcp_discover even with 0 initial tools: {defs:?}"
    );
    let desc = defs[0]["function"]["description"].as_str().unwrap_or("");
    assert!(
        desc.contains("linear") && !desc.contains("Search 0 MCP tools"),
        "expected offline server name in mcp_discover description: {desc}"
    );

    // First `mcp_discover`: `list_tools` fails transiently -> must evict broken client so next call retries.
    let (_tx, rx) = tokio::sync::watch::channel(false);
    let first = ToolProvider::run(&mgr, "mcp_discover", "{}", rx.clone(), None).await;
    assert!(!first.contains("mcp__linear__ping"), "{first}");

    // Second `mcp_discover`: server is now healthy -> must recover `mcp__linear__ping`.
    let second = ToolProvider::run(&mgr, "mcp_discover", "{}", rx, None).await;
    assert!(
        second.contains("mcp__linear__ping"),
        "expected second mcp_discover to retry and recover tool: {second}"
    );

    srv.abort();
}

#[test]
fn pending_mcp_provider_tracks_all_http_and_token_store_saves_atomically() {
    let (_tx, rx) = tokio::sync::watch::channel(None);
    let default_pending = PendingMcpProvider::new(vec!["remote".into()], rx.clone());
    assert!(!default_pending.all_http());
    let http_pending = PendingMcpProvider::new(vec!["remote".into()], rx).with_all_http(true);
    assert!(http_pending.all_http());

    // McpTokenStore::save succeeds cleanly via collision-safe atomic_write_private.
    let dir = std::env::temp_dir().join(format!(
        "entropy-oauth-save-atomic-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let token_path = dir.join("mcp-tokens.json");
    let mut store = crate::mcp::oauth::McpTokenStore::default();
    store.insert(
        "https://mcp.example.com/mcp",
        crate::mcp::oauth::McpOAuthTokenRecord {
            access_token: "tok_test_12345678".into(),
            refresh_token: None,
            expires_at_unix: None,
            token_url: "https://mcp.example.com/token".into(),
            client_id: "cid".into(),
            client_secret: None,
            scopes: Vec::new(),
            resource: None,
            updated_at_unix: 0,
        },
    );
    store.save(&token_path).expect("token store save should succeed");
    let reloaded = crate::mcp::oauth::McpTokenStore::load(&token_path);
    assert_eq!(
        reloaded
            .get("https://mcp.example.com/mcp")
            .map(|r| r.access_token.as_str()),
        Some("tok_test_12345678")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn server_capabilities_treats_null_and_false_entries_as_disabled() {
    let caps = ServerCapabilities::from_init_result(&json!({
        "protocolVersion": "2025-03-26",
        "capabilities": {
            "tools": null,
            "resources": {},
            "prompts": false
        }
    }));
    assert!(!caps.tools);
    assert!(caps.resources);
    assert!(!caps.prompts);

    // When all capabilities are absent/null/false, tools still defaults to true for minimal servers.
    let empty_caps = ServerCapabilities::from_init_result(&json!({
        "capabilities": {
            "tools": null,
            "resources": null,
            "prompts": null
        }
    }));
    assert!(empty_caps.tools);
    assert!(!empty_caps.resources);
    assert!(!empty_caps.prompts);
}

#[tokio::test]
async fn retry_failed_http_servers_recovers_after_cached_tool_lazy_reconnect() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn spawn_mock_mcp_with_tools(
        listener: tokio::net::TcpListener,
        include_extra: bool,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        match tokio::time::timeout(Duration::from_secs(2), sock.read(&mut tmp))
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
                                    "serverInfo": { "name": "cached-recover-mock", "version": "1.0" }
                                }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sid-rec\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        "notifications/initialized" => {
                            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_string()
                        }
                        "tools/list" => {
                            let mut tools = vec![json!({
                                "name": "ping",
                                "description": "Ping remote server",
                                "inputSchema": { "type": "object", "properties": {} }
                            })];
                            if include_extra {
                                tools.push(json!({
                                    "name": "new_tool",
                                    "description": "Added after cache snapshot",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }));
                            }
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "tools": tools }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        "tools/call" => {
                            let name = body["params"]["name"].as_str().unwrap_or("");
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": format!("called:{name}") }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                        _ => {
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_string()
                        }
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        })
    }

    let dir = std::env::temp_dir().join(format!(
        "entropy-mcp-cached-reconnect-recover-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cache_path = dir.join("mcp-tool-cache.json");

    let listener1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener1.local_addr().unwrap();
    let srv1 = spawn_mock_mcp_with_tools(listener1, false).await;

    let mut servers = BTreeMap::new();
    servers.insert(
        "docs".to_string(),
        McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );

    // 1. Online startup populates tool cache with `ping` only.
    let mgr1 = McpManager::connect_all_with_cache(&servers, &dir, Some(&cache_path)).await;
    assert_eq!(mgr1.tool_count(), 1);
    srv1.abort();
    let _ = srv1.await;

    // 2. Offline startup uses cached `ping`, marking server disconnected.
    let mgr2 = McpManager::connect_all_with_cache(&servers, &dir, Some(&cache_path)).await;
    assert!(!mgr2.live_statuses()[0].connected);

    // 3. Server comes back online with `ping` + `new_tool`. Model invokes cached `ping` FIRST
    //    (lazily populating `self.clients`).
    let listener2 = tokio::net::TcpListener::bind(addr).await.unwrap();
    let srv2 = spawn_mock_mcp_with_tools(listener2, true).await;
    let (_tx, cancel_rx) = watch::channel(false);
    let out1 = mgr2
        .run("mcp__docs__ping", "{}", cancel_rx.clone(), None)
        .await;
    assert_eq!(out1, "called:ping");

    // 4. Subsequent `mcp_discover` / `mcp_call` must still recover `docs`, discover `new_tool`,
    //    and mark `live_statuses()` connected with `error: None`.
    let disc = mgr2
        .run("mcp_discover", r#"{"query":"new_tool"}"#, cancel_rx.clone(), None)
        .await;
    assert!(
        disc.contains("mcp__docs__new_tool"),
        "expected mcp_discover to find newly added tool after cached reconnect: {disc}"
    );
    let st = mgr2.live_statuses();
    assert!(
        st[0].connected && st[0].error.is_none(),
        "live_statuses should transition to connected with no error: {st:?}"
    );
    let out2 = mgr2
        .run(
            "mcp_call",
            r#"{"name":"mcp__docs__new_tool","arguments":{}}"#,
            cancel_rx,
            None,
        )
        .await;
    assert_eq!(out2, "called:new_tool");

    srv2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn negative_oauth_cache_401_retry_uses_fresh_disk_token_without_refreshing() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!(
        "entropy-mcp-neg-cache-401-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store_path = dir.join("mcp-tokens.json");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_url = format!("http://{addr}/mcp");
    let token_url = format!("http://{addr}/token");
    let refresh_hits = Arc::new(AtomicUsize::new(0));
    let refresh_hits_srv = refresh_hits.clone();
    let store_p = store_path.clone();
    let srv_u = server_url.clone();
    let tok_u = token_url.clone();

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let refresh_hits = refresh_hits_srv.clone();
            let store_p = store_p.clone();
            let srv_u = srv_u.clone();
            let tok_u = tok_u.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16_384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                if first_line.contains("POST /token") {
                    refresh_hits.fetch_add(1, Ordering::SeqCst);
                    let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                    return;
                }
                let auth = req
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("authorization").then(|| v.trim().to_string())
                    })
                    .unwrap_or_default();
                let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let val: Value = serde_json::from_str(body_str).unwrap_or_default();
                let method = val["method"].as_str().unwrap_or("");
                let id = val["id"].clone();
                let resp = match method {
                    "initialize" => {
                        let rbody = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "neg-cache-test", "version": "1.0" }
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: s-neg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                            rbody.len()
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string()
                    }
                    "tools/call" => {
                        if auth.is_empty() {
                            // Out-of-band `/mcp auth` writes a fresh, unexpired PKCE token WITH a
                            // refresh_token while the client still holds `CachedOAuthState::Absent`.
                            McpTokenStore::upsert_and_save(
                                &store_p,
                                &srv_u,
                                McpOAuthTokenRecord {
                                    access_token: "fresh-untried-tok".into(),
                                    refresh_token: Some("single-use-rt".into()),
                                    expires_at_unix: Some(u64::MAX / 2),
                                    token_url: tok_u.clone(),
                                    client_id: "cid".into(),
                                    client_secret: None,
                                    scopes: vec![],
                                    resource: Some(srv_u.clone()),
                                    updated_at_unix: 100,
                                },
                            )
                            .unwrap();
                            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_string()
                        } else {
                            assert_eq!(auth, "Bearer fresh-untried-tok");
                            let rbody = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "content": [{ "type": "text", "text": "used-fresh-token" }] }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                                rbody.len()
                            )
                        }
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    // Connect while token store does not exist yet -> caches `CachedOAuthState::Absent`.
    let cfg = McpServerConfig {
        url: Some(server_url.clone()),
        enabled: true,
        ..Default::default()
    };
    let client = HttpMcpClient::connect_with_token_store("srv", cfg, store_path.clone())
        .await
        .unwrap();

    // First `tools/call` hits negative cache (no auth header) -> 401 -> must pick up
    // `fresh-untried-tok` directly from disk WITHOUT calling `/token`!
    let res = client
        .request_with_reinit("tools/call", json!({ "name": "ping", "arguments": {} }))
        .await
        .unwrap();
    assert_eq!(format_mcp_result(&res), "used-fresh-token");
    assert_eq!(
        refresh_hits.load(Ordering::SeqCst),
        0,
        "must not invoke /token refresh endpoint for a fresh untried token on disk"
    );

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn retry_failed_http_servers_preserves_resource_only_server_without_tools_capability() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!(
        "entropy-mcp-retry-resource-only-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Hold the port throughout (rebinding races parallel tests) but drop connections until `up`,
    // so the initial connect fails. Then serve a resource-only HTTP MCP server that advertises
    // `resources` (NO `tools`) and returns -32601 on `tools/list`.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let mut servers = BTreeMap::new();
    servers.insert(
        "docs".to_string(),
        McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );

    let up = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let srv_up = Arc::clone(&up);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            if !srv_up.load(std::sync::atomic::Ordering::SeqCst) {
                continue;
            }
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16_384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let val: Value = serde_json::from_str(body_str).unwrap_or_default();
                let method = val["method"].as_str().unwrap_or("");
                let id = val["id"].clone();
                let resp = match method {
                    "initialize" => {
                        let rbody = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": { "resources": {} },
                                "serverInfo": { "name": "resource-only", "version": "1.0" }
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: s-res\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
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
                            "error": { "code": -32601, "message": "Method not found" }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rbody}",
                            rbody.len()
                        )
                    }
                    "resources/list" => {
                        let rbody = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "resources": [{ "uri": "docs://readme", "name": "README" }]
                            }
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
    });

    let mgr = McpManager::connect_all_with_cache(&servers, &dir, None).await;
    assert!(!mgr.live_statuses()[0].connected);

    up.store(true, std::sync::atomic::Ordering::SeqCst);
    mgr.retry_failed_http_servers().await;
    let st = mgr.live_statuses();
    assert!(
        st[0].connected && st[0].error.is_none(),
        "resource-only HTTP server must recover via retry_failed_http_servers without being evicted: {st:?}"
    );
    let (_tx, cancel_rx) = watch::channel(false);
    let res_out = mgr
        .run("mcp_resource", r#"{"server":"docs"}"#, cancel_rx, None)
        .await;
    assert!(res_out.contains("docs://readme"), "{res_out}");

    srv.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_tool_in_slice_prefers_exact_server_and_remote_name_over_punctuation_collision() {
    let tools = vec![
        McpToolInfo {
            server: "a.b".into(),
            remote_name: "run".into(),
            qualified_name: "mcp__a_b__run".into(),
            description: "from a.b".into(),
            input_schema: json!({"type": "object"}),
            read_only_hint: None,
            destructive_hint: None,
        },
        McpToolInfo {
            server: "a_b".into(),
            remote_name: "run".into(),
            qualified_name: "mcp__a_b__run_2".into(),
            description: "from a_b".into(),
            input_schema: json!({"type": "object"}),
            read_only_hint: None,
            destructive_hint: None,
        },
        McpToolInfo {
            server: "srv".into(),
            remote_name: "get.user".into(),
            qualified_name: "mcp__srv__get_user".into(),
            description: "dot".into(),
            input_schema: json!({"type": "object"}),
            read_only_hint: None,
            destructive_hint: None,
        },
        McpToolInfo {
            server: "srv".into(),
            remote_name: "get/user".into(),
            qualified_name: "mcp__srv__get_user_2".into(),
            description: "slash".into(),
            input_schema: json!({"type": "object"}),
            read_only_hint: None,
            destructive_hint: None,
        },
    ];

    let picked_srv = resolve_tool_in_slice(&tools, "a_b:run").expect("resolve a_b:run");
    assert_eq!(picked_srv.server, "a_b");
    assert_eq!(picked_srv.qualified_name, "mcp__a_b__run_2");

    let picked_tool = resolve_tool_in_slice(&tools, "srv:get/user").expect("resolve srv:get/user");
    assert_eq!(picked_tool.remote_name, "get/user");
    assert_eq!(picked_tool.qualified_name, "mcp__srv__get_user_2");
}

#[test]
fn resolve_resource_and_prompt_server_deduplicates_duplicate_entries_from_single_server() {
    let mut server_configs = HashMap::new();
    server_configs.insert(
        "alpha".to_string(),
        McpServerConfig {
            command: "true".to_string(),
            ..Default::default()
        },
    );
    server_configs.insert(
        "beta".to_string(),
        McpServerConfig {
            command: "true".to_string(),
            ..Default::default()
        },
    );
    let mgr = McpManager {
        clients: RwLock::new(HashMap::new()),
        connect_locks: Mutex::new(HashMap::new()),
        http_pool: None,
        server_configs,
        cwd: PathBuf::from("."),
        extra_stripped_env: Arc::from(Vec::<String>::new()),
        cache_path: None,
        tools: Vec::new(),
        recovered_servers: std::sync::RwLock::new(HashMap::new()),
        disabled_tools: std::sync::RwLock::new(HashMap::new()),
        last_http_retry: std::sync::Mutex::new(None),
        resources: vec![
            McpResourceInfo {
                server: "alpha".into(),
                uri: "file:///dup.txt".into(),
                name: "dup".into(),
                description: String::new(),
                mime_type: None,
            },
            McpResourceInfo {
                server: "alpha".into(),
                uri: "file:///dup.txt".into(),
                name: "dup".into(),
                description: String::new(),
                mime_type: None,
            },
        ],
        prompts: vec![
            McpPromptInfo {
                server: "alpha".into(),
                name: "summarize".into(),
                description: String::new(),
                arguments: vec![],
            },
            McpPromptInfo {
                server: "alpha".into(),
                name: "summarize".into(),
                description: String::new(),
                arguments: vec![],
            },
        ],
        statuses: Vec::new(),
    };

    assert_eq!(
        mgr.resolve_resource_server(None, "file:///dup.txt").unwrap(),
        "alpha"
    );
    assert_eq!(
        mgr.resolve_prompt_server(None, "summarize").unwrap(),
        "alpha"
    );
}

#[tokio::test]
async fn http_mcp_streams_notifications_progress_to_output_callback_and_sends_progress_token() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let saw_progress_token = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_tok_srv = Arc::clone(&saw_progress_token);

    let srv = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let saw_tok = Arc::clone(&saw_tok_srv);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let msg: Value = serde_json::from_str(body.trim()).unwrap_or(Value::Null);
                let method = msg["method"].as_str().unwrap_or("");
                let id = msg["id"].as_u64().unwrap_or(1);

                let resp = match method {
                    "initialize" => {
                        let j = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": MCP_PROTOCOL_VERSION,
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "prog-srv" }
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-p1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            j.len(),
                            j
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_string()
                    }
                    "tools/list" => {
                        let j = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "slow_index",
                                    "description": "Index workspace",
                                    "inputSchema": { "type": "object" }
                                }]
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            j.len(),
                            j
                        )
                    }
                    "tools/call" => {
                        if msg["params"]["_meta"]["progressToken"]
                            .as_str()
                            .is_some_and(|s| !s.is_empty())
                        {
                            saw_tok.store(true, Ordering::SeqCst);
                        }
                        let sse = format!(
                            "data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{\"progressToken\":\"tok\",\"progress\":1,\"total\":4,\"message\":\"Scanning\"}}}}\n\n\
                             data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{{\"progressToken\":\"tok\",\"progress\":4,\"total\":4,\"message\":\"Done\"}}}}\n\n\
                             data: {{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"indexed-ok\"}}]}}}}\n\n"
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse.len(),
                            sse
                        )
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let mut servers = BTreeMap::new();
    servers.insert(
        "prog".into(),
        McpServerConfig {
            url: Some(format!("http://{addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );
    let mgr = McpManager::connect_all_with_cache(&servers, Path::new("."), None).await;
    let chunks: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let chunks_cb = Arc::clone(&chunks);
    let cb: OutputCallback = Arc::new(move |s: &str| {
        chunks_cb.lock().unwrap().push(s.to_string());
    });
    let (_tx, cancel_rx) = watch::channel(false);
    let out = mgr
        .run("mcp__prog__slow_index", "{}", cancel_rx, Some(cb))
        .await;
    assert_eq!(out, "indexed-ok");
    assert!(
        saw_progress_token.load(Ordering::SeqCst),
        "tools/call must send _meta.progressToken when output callback is attached"
    );
    let streamed = chunks.lock().unwrap().join("");
    assert!(streamed.contains("[progress 1/4 (25%)] Scanning"), "{streamed}");
    assert!(streamed.contains("[progress 4/4 (100%)] Done"), "{streamed}");
    srv.abort();
}

#[test]
fn sse_parser_forwards_notifications_progress_to_output_callback() {
    let chunks: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let chunks_cb = Arc::clone(&chunks);
    let cb: OutputCallback = Arc::new(move |s: &str| {
        chunks_cb.lock().unwrap().push(s.to_string());
    });

    let mut parser = McpSseParser::new(42, false);
    let payload = concat!(
        "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progressToken\":\"t1\",\"progress\":2,\"total\":5,\"message\":\"Building index\"}}\n\n",
        "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progressToken\":\"t1\",\"progress\":5,\"total\":5}}\n\n",
        "data: {\"jsonrpc\":\"2.0\",\"id\":42,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"done\"}]}}\n\n",
    );
    let result = parser
        .push_chunk_with_progress(payload.as_bytes(), "srv", Some(&cb))
        .unwrap()
        .expect("final response");
    assert_eq!(result["content"][0]["text"], "done");
    let streamed = chunks.lock().unwrap().join("");
    assert!(
        streamed.contains("[progress 2/5 (40%)] Building index\n"),
        "{streamed}"
    );
    assert!(streamed.contains("[progress 5/5 (100%)]\n"), "{streamed}");
}

#[tokio::test]
async fn disabled_tools_filters_exposure_blocks_calls_and_updates_live_plus_toml_roundtrip() {
    // 1. McpServerConfig TOML round-trip omits empty disabled_tools and preserves populated ones.
    let default_cfg = McpServerConfig {
        url: Some("https://example.test/mcp".into()),
        ..Default::default()
    };
    let toml_empty = toml::to_string(&default_cfg).unwrap();
    assert!(
        !toml_empty.contains("disabled_tools"),
        "empty disabled_tools should be omitted from TOML:\n{toml_empty}"
    );

    let mut configured = default_cfg.clone();
    configured.disabled_tools = vec!["delete_repo".into(), "force_push".into()];
    let toml_full = toml::to_string(&configured).unwrap();
    assert!(toml_full.contains("disabled_tools"), "{toml_full}");
    let roundtrip: McpServerConfig = toml::from_str(&toml_full).unwrap();
    assert_eq!(roundtrip.disabled_tools, vec!["delete_repo", "force_push"]);

    // 2. McpManager filters disabled tools from definitions, live_tools, tool_count,
    //    discover_tools, handles, and live_statuses while keeping all_live_tools complete.
    let mut configs = HashMap::new();
    configs.insert(
        "gh".into(),
        McpServerConfig {
            url: Some("https://api.githubcopilot.com/mcp".into()),
            disabled_tools: vec!["delete_repo".into()],
            ..Default::default()
        },
    );
    let tools = vec![
        McpToolInfo {
            qualified_name: "mcp__gh__list_issues".into(),
            server: "gh".into(),
            remote_name: "list_issues".into(),
            description: "List repository issues".into(),
            input_schema: json!({"type": "object", "properties": {"repo": {"type": "string"}}}),
            read_only_hint: Some(true),
            destructive_hint: Some(false),
        },
        McpToolInfo {
            qualified_name: "mcp__gh__delete_repo".into(),
            server: "gh".into(),
            remote_name: "delete_repo".into(),
            description: "Permanently delete a repository".into(),
            input_schema: json!({"type": "object", "properties": {"repo": {"type": "string"}}}),
            read_only_hint: Some(false),
            destructive_hint: Some(true),
        },
    ];
    let statuses = vec![McpServerStatus {
        name: "gh".into(),
        command: "https://api.githubcopilot.com/mcp".into(),
        connected: true,
        tools: vec!["mcp__gh__list_issues".into()],
        resources: 0,
        prompts: 0,
        protocol: Some("2025-03-26".into()),
        error: None,
    }];
    let mgr = McpManager::from_static_catalog(configs, tools, Vec::new(), Vec::new(), statuses);

    assert_eq!(mgr.all_live_tools().len(), 2);
    assert_eq!(mgr.live_tools().len(), 1);
    assert_eq!(mgr.live_tools()[0].remote_name, "list_issues");
    assert_eq!(mgr.tool_count(), 1);
    assert!(mgr.handles("mcp__gh__list_issues"));
    assert!(!mgr.handles("mcp__gh__delete_repo"));

    let defs = mgr.definitions();
    let def_names: Vec<&str> = defs
        .iter()
        .filter_map(|d| d["function"]["name"].as_str())
        .collect();
    assert!(def_names.contains(&"mcp__gh__list_issues"), "{def_names:?}");
    assert!(!def_names.contains(&"mcp__gh__delete_repo"), "{def_names:?}");

    let discovered = mgr.discover_tools(&json!({}));
    assert!(discovered.contains("mcp__gh__list_issues"), "{discovered}");
    assert!(!discovered.contains("mcp__gh__delete_repo"), "{discovered}");

    // 3. Direct call and mcp_call to a disabled tool both fail with a clear disabled error.
    let (_tx, cancel_rx) = watch::channel(false);
    let direct_err = mgr
        .run("mcp__gh__delete_repo", "{}", cancel_rx.clone(), None)
        .await;
    assert!(
        direct_err.contains("disabled by configuration"),
        "expected disabled error for direct call: {direct_err}"
    );
    let proxy_err = mgr
        .run(
            "mcp_call",
            r#"{"name":"mcp__gh__delete_repo","arguments":{}}"#,
            cancel_rx,
            None,
        )
        .await;
    assert!(
        proxy_err.contains("disabled by configuration"),
        "expected disabled error for mcp_call: {proxy_err}"
    );

    // 4. Live set_disabled_tools immediately re-enables delete_repo and disables list_issues.
    let mut next_disabled = HashMap::new();
    let mut gh_set = HashSet::new();
    gh_set.insert("list_issues".to_string());
    next_disabled.insert("gh".to_string(), gh_set);
    mgr.set_disabled_tools(next_disabled);

    assert_eq!(mgr.tool_count(), 1);
    assert!(!mgr.handles("mcp__gh__list_issues"));
    assert!(mgr.handles("mcp__gh__delete_repo"));
    let live_status = mgr.live_statuses();
    assert_eq!(live_status[0].tools, vec!["mcp__gh__delete_repo"]);

    // Clearing all disabled tools restores both tools in live_statuses and tool_count.
    mgr.set_disabled_tools(HashMap::new());
    assert_eq!(mgr.tool_count(), 2);
    assert_eq!(
        mgr.live_statuses()[0].tools,
        vec!["mcp__gh__list_issues", "mcp__gh__delete_repo"]
    );
}
