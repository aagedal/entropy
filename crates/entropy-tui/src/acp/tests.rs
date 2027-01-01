use super::*;
use std::io;
use base64::Engine as _;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader as TokioBufReader};
use tokio::net::TcpListener;

use crate::acp::sink::{acp_tool_kind, acp_tool_kind_for_input, extract_tool_locations, format_tool_title};

struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

async fn spawn_mock_llm(responses: Vec<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for sse_body in responses {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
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
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            let _ = sock.write_all(http.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });
    format!("http://{addr}/v1")
}

fn read_emitted_json(buf: &Arc<Mutex<Vec<u8>>>) -> Vec<Value> {
    let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn mock_connection(base_url: String) -> Connection {
    Connection {
        base_url,
        api_key: String::new(),
        model: "local-test".into(),
        context_window: 32_768,
        available_models: vec![
            entropy::ModelInfo::new("local-test", Some(32_768)),
            entropy::ModelInfo::new("qwen3-coder", Some(65_536)),
        ],
        source_label: "mock".into(),
        profile: None,
        provider: None,
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: entropy::ReasoningEffort::Auto,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        first_step_effort: None,
        api_key_env: None,
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    }
}

#[tokio::test]
async fn acp_lifecycle_streams_updates_permissions_mode_switch_and_load() {
    let root = std::env::temp_dir().join(format!("entropy-acp-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("hello.txt"), "hello world\n").unwrap();

    // Turn 1: model emits reasoning + bash call (requires approval!) -> final text answer with usage.
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking file.\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf acp_ok\\\"}\"}}]}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":420,\"completion_tokens\":25}}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Ran command: \"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"acp_ok\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":510,\"completion_tokens\":12}}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let base_url = spawn_mock_llm(vec![step1, step2]).await;

    let store = ChatStore::at(root.join("chats"));
    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store,
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));

    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    // 1. Initialize (local fs/terminal execution path; host-delegated fs/terminal tested separately).
    client_tx
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1,\"clientCapabilities\":{\"fs\":{\"readTextFile\":false,\"writeTextFile\":false},\"terminal\":false}}}\n",
        )
        .await
        .unwrap();
    // 2. session/new
    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/new",
        "params": { "cwd": root.display().to_string(), "mcpServers": [] }
    });
    client_tx
        .write_all(format!("{new_req}\n").as_bytes())
        .await
        .unwrap();

    // Wait until `session/new` response arrives so we know the `sessionId`.
    let session_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(2))) {
            break resp["result"]["sessionId"].as_str().unwrap().to_string();
        }
    };

    // 3. session/prompt triggering a reverse `session/request_permission` for `bash`.
    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [{ "type": "text", "text": "Run printf acp_ok" }]
        }
    });
    client_tx
        .write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    // Wait for the agent's reverse `session/request_permission` request and approve it!
    let perm_req_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(req) = msgs
            .iter()
            .find(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
        {
            break req["id"].as_u64().unwrap();
        }
    };
    let perm_resp = json!({
        "jsonrpc": "2.0",
        "id": perm_req_id,
        "result": {
            "outcome": {
                "outcome": "selected",
                "optionId": "allow_once"
            }
        }
    });
    client_tx
        .write_all(format!("{perm_resp}\n").as_bytes())
        .await
        .unwrap();

    // Wait for `session/prompt` response (id=3).
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if msgs.iter().any(|m| m.get("id") == Some(&json!(3))) {
            break;
        }
    }

    // 4. Switch mode to `plan` and verify `session/load` replays history (including tool calls).
    let mode_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "session/set_mode",
        "params": { "sessionId": session_id, "modeId": "plan" }
    });
    let load_req = json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "session/load",
        "params": { "sessionId": session_id, "cwd": root.display().to_string() }
    });
    client_tx
        .write_all(format!("{mode_req}\n{load_req}\n").as_bytes())
        .await
        .unwrap();
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let init = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
    assert_eq!(init["result"]["protocolVersion"], 1);
    assert_eq!(init["result"]["agentInfo"]["name"], "entropy");
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
    assert!(init["result"]["agentCapabilities"]["sessionCapabilities"]["list"].is_object());
    assert!(init["result"]["agentCapabilities"]["sessionCapabilities"]["fork"].is_object());
    assert!(init["result"]["agentCapabilities"]["sessionCapabilities"]["resume"].is_object());

    let new_res = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    assert!(new_res["result"]["configOptions"].is_array());

    let prompt_res = msgs.iter().find(|m| m.get("id") == Some(&json!(3))).unwrap();
    assert_eq!(prompt_res["result"]["stopReason"], "end_turn");

    let updates: Vec<&Value> = msgs
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .map(|m| &m["params"]["update"])
        .collect();
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "agent_thought_chunk"));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "session_info_update"));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "usage_update" && u["size"] == 32_768));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "c_bash"));
    assert!(updates.iter().any(|u| {
        u["sessionUpdate"] == "tool_call_update"
            && u["toolCallId"] == "c_bash"
            && u["status"] == "completed"
    }));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "current_mode_update" && u["currentModeId"] == "plan"));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "config_option_update"));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "user_message_chunk"));

    // Verify `session/load` replayed tool call + tool result too (at least 2 `tool_call` events for `c_bash`).
    let bash_tool_calls = updates
        .iter()
        .filter(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "c_bash")
        .count();
    assert!(bash_tool_calls >= 2, "expected live + replayed tool_call updates");

    // Verify incremental message chunks reconstruct the exact text without duplication.
    let streamed: String = msgs
        .iter()
        .take_while(|m| m.get("id") != Some(&json!(3)))
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .filter_map(|m| {
            let u = &m["params"]["update"];
            (u["sessionUpdate"] == "agent_message_chunk")
                .then(|| u["content"]["text"].as_str())
                .flatten()
        })
        .collect();
    assert_eq!(streamed, "Ran command: acp_ok");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_session_list_fork_resume_config_options_and_slash_commands() {
    let root = std::env::temp_dir().join(format!("entropy-acp-deep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let sample_file = root.join("note.txt");
    std::fs::write(&sample_file, "v1\n").unwrap();

    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&std::fs::canonicalize(&root).unwrap_or(root.clone()));

    // Seed a saved chat + a persisted checkpoint so `/undo`, `session/list`, `session/resume`,
    // and `session/fork` can be exercised without needing any TCP socket.
    let mut seeded = Chat::new(&project_id);
    seeded.title = "Seeded session".into();
    seeded.messages.push(json!({ "role": "user", "content": "Hello" }));
    seeded.messages.push(json!({ "role": "assistant", "content": "Hi there" }));
    store.save(&mut seeded).unwrap();
    let seeded_id = seeded.id.clone();

    let recorder = CheckpointRecorder::new(0, "Edit note");
    recorder.record_before_write(&sample_file);
    std::fs::write(&sample_file, "v2\n").unwrap();
    let ckpt = recorder.finish().unwrap();
    store.save_checkpoints(&project_id, &seeded_id, &[ckpt]).unwrap();

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: store.clone(),
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));

    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let reqs = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/list",
            "params": { "cwd": root.display().to_string() }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/resume",
            "params": { "sessionId": seeded_id, "cwd": root.display().to_string() }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/set_config_option",
            "params": { "sessionId": seeded_id, "configId": "thought_level", "value": "high" }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/set_config_option",
            "params": { "sessionId": seeded_id, "configId": "sandbox", "value": "workspace" }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/set_config_option",
            "params": { "sessionId": seeded_id, "configId": "approvals", "value": "never" }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/prompt",
            "params": { "sessionId": seeded_id, "prompt": [{ "type": "text", "text": "/context" }] }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/prompt",
            "params": { "sessionId": seeded_id, "prompt": [{ "type": "text", "text": "/undo" }] }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "session/fork",
            "params": { "sessionId": seeded_id, "atMessageIndex": 1 }
        }),
    ];
    for req in reqs {
        client_tx
            .write_all(format!("{req}\n").as_bytes())
            .await
            .unwrap();
    }
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);

    // 1. session/list returns seeded session with RFC 3339 updatedAt.
    let list_res = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
    let sessions = list_res["result"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0]["sessionId"], seeded_id);
    assert_eq!(sessions[0]["title"], "Seeded session");
    assert!(sessions[0]["updatedAt"].as_str().unwrap().ends_with('Z'));

    // 2. session/resume attaches without replaying user_message_chunk.
    let resume_res = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    assert!(resume_res["result"]["configOptions"].is_array());
    assert!(!msgs.iter().any(|m| {
        m.get("method").and_then(Value::as_str) == Some("session/update")
            && m["params"]["update"]["sessionUpdate"] == "user_message_chunk"
    }));

    let ws_sandbox_available =
        entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::Workspace).is_ok();
    let expected_sandbox = if ws_sandbox_available { "workspace" } else { "off" };

    // 3-5. configOptions reflect updated thought_level, sandbox, approvals, and full model list.
    let sandbox_res = msgs.iter().find(|m| m.get("id") == Some(&json!(4))).unwrap();
    if !ws_sandbox_available {
        assert!(sandbox_res.get("error").is_some(), "expected error on host without OS sandbox: {sandbox_res}");
    }
    let cfg_res = msgs.iter().find(|m| m.get("id") == Some(&json!(5))).unwrap();
    let opts = cfg_res["result"]["configOptions"].as_array().unwrap();
    let find_opt = |id: &str| opts.iter().find(|o| o["id"] == id).unwrap();
    assert_eq!(find_opt("thought_level")["currentValue"], "high");
    assert_eq!(find_opt("sandbox")["currentValue"], expected_sandbox);
    assert_eq!(find_opt("approvals")["currentValue"], "never");
    assert_eq!(find_opt("model")["options"].as_array().unwrap().len(), 2);

    // 6-7. `/context` reports updated settings and `/undo` restores `note.txt` back to `v1`.
    let agent_texts: Vec<&str> = msgs
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .filter_map(|m| {
            let u = &m["params"]["update"];
            (u["sessionUpdate"] == "agent_message_chunk")
                .then(|| u["content"]["text"].as_str())
                .flatten()
        })
        .collect();
    let expected_ctx_sandbox = format!("Sandbox: `{expected_sandbox}`");
    assert!(
        agent_texts
            .iter()
            .any(|t| t.contains("Thinking: `high`") && t.contains(&expected_ctx_sandbox)),
        "expected /context output: {agent_texts:?}"
    );
    assert!(
        agent_texts.iter().any(|t| t.contains("Undid turn checkpoint")),
        "expected /undo output: {agent_texts:?}"
    );
    assert_eq!(std::fs::read_to_string(&sample_file).unwrap(), "v1\n");

    // 8. `session/fork` creates a distinct persisted session with truncated history and inherited config.
    let fork_res = msgs.iter().find(|m| m.get("id") == Some(&json!(8))).unwrap();
    let forked_id = fork_res["result"]["sessionId"].as_str().unwrap();
    assert_ne!(forked_id, seeded_id);
    let forked_chat = store.load(&project_id, forked_id).unwrap();
    assert_eq!(forked_chat.messages.len(), 1);
    assert_eq!(forked_chat.parent_id.as_deref(), Some(seeded_id.as_str()));
    let fork_opts = fork_res["result"]["configOptions"].as_array().unwrap();
    assert_eq!(
        fork_opts.iter().find(|o| o["id"] == "sandbox").unwrap()["currentValue"],
        expected_sandbox
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn parses_acp_text_resource_link_embedded_resource_and_image_blocks() {
    let png_b64 = base64::engine::general_purpose::STANDARD
        .encode([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let blocks = vec![
        json!({ "type": "text", "text": "Inspect this file" }),
        json!({ "type": "resource_link", "uri": "file:///repo/src/lib.rs", "name": "lib.rs" }),
        json!({ "type": "resource", "resource": { "uri": "file:///repo/README.md", "text": "# Demo" } }),
        json!({ "type": "image", "data": png_b64, "mimeType": "image/png" }),
    ];
    let (text, images) = parse_acp_prompt_blocks(&blocks).unwrap();
    assert!(text.contains("Inspect this file"));
    assert!(text.contains("[Referenced resource: lib.rs (file:///repo/src/lib.rs)]"));
    assert!(text.contains("<resource uri=\"file:///repo/README.md\">\n# Demo\n</resource>"));
    assert_eq!(images.len(), 1);
    assert_eq!(images[0].mime, "image/png");
    assert_eq!(images[0].size_bytes, 8);
}

#[test]
fn extracts_tool_locations_lsp_titles_and_rfc3339_timestamps() {
    let cwd = PathBuf::from("/workspace/demo");
    let read_locs = extract_tool_locations(&cwd, "read", &json!({ "path": "src/main.rs", "offset": 42 }));
    assert_eq!(
        read_locs,
        vec![json!({ "path": cwd.join("src/main.rs").display().to_string(), "line": 42 })]
    );

    let lsp_locs = extract_tool_locations(&cwd, "lsp", &json!({ "action": "definition", "path": "src/lib.rs", "line": 12 }));
    assert_eq!(
        lsp_locs,
        vec![json!({ "path": cwd.join("src/lib.rs").display().to_string(), "line": 12 })]
    );
    assert_eq!(acp_tool_kind("lsp"), "search");
    assert_eq!(
        acp_tool_kind_for_input("lsp", &json!({"op": "definition", "path": "src/lib.rs", "line": 12})),
        "search"
    );
    assert_eq!(
        acp_tool_kind_for_input("lsp", &json!({"op": "rename", "path": "src/lib.rs", "line": 12, "new_name": "bar"})),
        "edit"
    );
    assert_eq!(
        acp_tool_kind_for_input("lsp", &json!({"op": "code_action", "path": "src/lib.rs", "line": 12})),
        "search"
    );
    assert_eq!(
        acp_tool_kind_for_input("lsp", &json!({"op": "code_action", "path": "src/lib.rs", "line": 12, "apply": "1"})),
        "edit"
    );
    assert_eq!(
        format_tool_title("lsp", r#"{"action":"definition","path":"src/lib.rs","line":12}"#),
        "LSP definition src/lib.rs:12"
    );
    assert_eq!(
        format_tool_title("lsp", r#"{"op":"rename","path":"src/lib.rs","line":12,"new_name":"bar"}"#),
        "LSP rename src/lib.rs:12 -> bar"
    );

    assert_eq!(format_rfc3339_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_rfc3339_utc(1_700_000_000), "2023-11-14T22:13:20Z");

    let caps = AcpClientCapabilities::from_params(&json!({
        "clientCapabilities": {
            "fs": { "readTextFile": true, "writeTextFile": false },
            "terminal": true
        }
    }));
    assert!(caps.fs_read_text_file);
    assert!(!caps.fs_write_text_file);
    assert!(caps.terminal);
}

#[tokio::test]
async fn acp_session_cancel_aborts_inflight_turn_with_cancelled_stop_reason() {
    let root = std::env::temp_dir().join(format!("entropy-acp-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    // Model requests a non-safe bash command so the turn pauses waiting on `session/request_permission`.
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_wait\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf wait_cancel\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let base_url = spawn_mock_llm(vec![step1]).await;

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/new",
        "params": { "cwd": root.display().to_string() }
    });
    client_tx
        .write_all(format!("{new_req}\n").as_bytes())
        .await
        .unwrap();
    let session_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(1))) {
            break resp["result"]["sessionId"].as_str().unwrap().to_string();
        }
    };

    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [{ "type": "text", "text": "Run echo hi" }]
        }
    });
    client_tx
        .write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    // Wait until permission request arrives, then cancel instead of approving!
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if msgs
            .iter()
            .any(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
        {
            break;
        }
    }
    let cancel_notif = json!({
        "jsonrpc": "2.0",
        "method": "session/cancel",
        "params": { "sessionId": session_id }
    });
    client_tx
        .write_all(format!("{cancel_notif}\n").as_bytes())
        .await
        .unwrap();

    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if msgs.iter().any(|m| m.get("id") == Some(&json!(2))) {
            break;
        }
    }
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let prompt_res = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    assert_eq!(prompt_res["result"]["stopReason"], "cancelled");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_host_fs_terminal_and_diff_permission_preview() {
    let root = std::env::temp_dir().join(format!("entropy-acp-host-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let target_file = root.join("app.rs");
    std::fs::write(&target_file, "fn on_disk() {}\n").unwrap();

    // Step 1: read `app.rs` (served from host dirty buffer via `fs/read_text_file`).
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_read\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"app.rs\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    // Step 2: edit `app.rs` (triggers permission request with diff block, then `fs/write_text_file`).
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_edit\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"app.rs\\\",\\\"old_string\\\":\\\"dirty_buf\\\",\\\"new_string\\\":\\\"clean_buf\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    // Step 3: bash command (delegated to host `terminal/create` -> `wait_for_exit` -> `output` -> `release`).
    let step3 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo host_term\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step4 = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Updated via host FS & terminal.\"}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let base_url = spawn_mock_llm(vec![step1, step2, step3, step4]).await;
    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Everything,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 6,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    // Initialize advertising full host fs + terminal capabilities.
    client_tx
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1,\"clientCapabilities\":{\"fs\":{\"readTextFile\":true,\"writeTextFile\":true},\"terminal\":true}}}\n",
        )
        .await
        .unwrap();
    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/new",
        "params": { "cwd": root.display().to_string(), "mcpServers": [] }
    });
    client_tx
        .write_all(format!("{new_req}\n").as_bytes())
        .await
        .unwrap();

    let session_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(2))) {
            break resp["result"]["sessionId"].as_str().unwrap().to_string();
        }
    };

    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [{ "type": "text", "text": "Read, edit, and run via host" }]
        }
    });
    client_tx
        .write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    // Act as the ACP host handling every reverse RPC (`fs/*`, `terminal/*`, `session/request_permission`).
    let mut handled_req_ids = std::collections::HashSet::<u64>::new();
    let mut host_buffer = "fn dirty_buf() {}\n".to_string();
    let mut saw_fs_read = false;
    let mut saw_fs_write = false;
    let mut saw_term_create = false;
    let mut saw_term_release = false;
    let mut saw_edit_diff_perm = false;

    loop {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let msgs = read_emitted_json(&out_buf);
        if msgs
            .iter()
            .any(|m| m.get("id") == Some(&json!(3)) && m.get("method").is_none())
        {
            break;
        }
        for m in &msgs {
            let Some(req_id) = m.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let Some(method) = m.get("method").and_then(Value::as_str) else {
                continue;
            };
            if !handled_req_ids.insert(req_id) {
                continue;
            }
            let result = match method {
                "fs/read_text_file" => {
                    saw_fs_read = true;
                    json!({ "content": host_buffer })
                }
                "fs/write_text_file" => {
                    saw_fs_write = true;
                    host_buffer = m["params"]["content"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    json!({})
                }
                "session/request_permission" => {
                    if m["params"]["toolCall"]["kind"] == "edit"
                        && m["params"]["toolCall"]["content"]
                            .as_array()
                            .is_some_and(|arr| arr.iter().any(|c| c["type"] == "diff"))
                    {
                        saw_edit_diff_perm = true;
                    }
                    json!({
                        "outcome": { "outcome": "selected", "optionId": "allow_once" }
                    })
                }
                "terminal/create" => {
                    saw_term_create = true;
                    json!({ "terminalId": "term_1" })
                }
                "terminal/wait_for_exit" => json!({ "exitCode": 0 }),
                "terminal/output" => json!({ "output": "host_term\n", "truncated": false }),
                "terminal/release" => {
                    saw_term_release = true;
                    json!({})
                }
                other => panic!("unexpected reverse RPC method: {other}"),
            };
            let resp = json!({ "jsonrpc": "2.0", "id": req_id, "result": result });
            client_tx
                .write_all(format!("{resp}\n").as_bytes())
                .await
                .unwrap();
        }
    }

    drop(client_tx);
    server.await.unwrap();

    assert!(saw_fs_read, "expected fs/read_text_file reverse RPC");
    assert!(saw_fs_write, "expected fs/write_text_file reverse RPC");
    assert!(saw_edit_diff_perm, "expected diff preview block in edit permission request");
    assert!(saw_term_create, "expected terminal/create reverse RPC");
    assert!(saw_term_release, "expected terminal/release reverse RPC");
    assert_eq!(host_buffer, "fn clean_buf() {}\n");
    // Disk file remained untouched because host handled writes.
    assert_eq!(std::fs::read_to_string(&target_file).unwrap(), "fn on_disk() {}\n");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_worktree_patches_list_apply_and_discard() {
    let root = std::env::temp_dir().join(format!("entropy-acp-patch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    // Initialize a real temp git repo with 1 commit.
    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(&root)
            .status()
            .unwrap();
        assert!(status.success(), "git {:?} failed", args);
    };
    run_git(&["init"]);
    run_git(&["config", "user.name", "Entropy Test"]);
    run_git(&["config", "user.email", "test@example.com"]);
    std::fs::write(root.join("demo.txt"), "before\n").unwrap();
    run_git(&["add", "-A"]);
    run_git(&["commit", "-m", "init"]);

    // Create a valid unified diff patch in temp dir matching Entropy's worktree patch naming.
    let patch_path = std::env::temp_dir().join(format!(
        "entropy-out-wt-acp-test-{}.txt",
        std::process::id()
    ));
    let patch_body = "diff --git a/demo.txt b/demo.txt\n--- a/demo.txt\n+++ b/demo.txt\n@@ -1 +1 @@\n-before\n+after\n";
    std::fs::write(&patch_path, patch_body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&patch_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let store = ChatStore::at(root.join("chats"));
    let canon_root = std::fs::canonicalize(&root).unwrap_or(root.clone());
    let project_id = project_id_for_path(&canon_root);
    let mut parent = Chat::new(&project_id);
    store.save(&mut parent).unwrap();
    let mut child = Chat::new_subagent(&project_id, &parent.id, "call_wt_1", "Implement", "Update demo", "local");
    child.subagent.as_mut().unwrap().patch_path = Some(patch_path.display().to_string());
    child.subagent.as_mut().unwrap().status = Some("done".into());
    store.save(&mut child).unwrap();

    let cfg = AcpConfig {
        workspace_root: canon_root.clone(),
        store,
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    for req in [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/resume",
            "params": { "sessionId": parent.id, "cwd": canon_root.display().to_string() }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": { "sessionId": parent.id, "prompt": [{ "type": "text", "text": "/patches" }] }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": { "sessionId": parent.id, "prompt": [{ "type": "text", "text": "/apply-patch call_wt_1" }] }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": { "sessionId": parent.id, "prompt": [{ "type": "text", "text": "/discard-patch call_wt_1" }] }
        }),
    ] {
        client_tx
            .write_all(format!("{req}\n").as_bytes())
            .await
            .unwrap();
    }
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let texts: Vec<&str> = msgs
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .filter_map(|m| {
            let u = &m["params"]["update"];
            (u["sessionUpdate"] == "agent_message_chunk")
                .then(|| u["content"]["text"].as_str())
                .flatten()
        })
        .collect();
    assert!(texts.iter().any(|t| t.contains("call_wt_1")), "{texts:?}");
    assert!(texts.iter().any(|t| t.contains("Applied patch")), "{texts:?}");
    assert!(texts.iter().any(|t| t.contains("Discarded worktree patch")), "{texts:?}");
    assert_eq!(
        std::fs::read_to_string(root.join("demo.txt"))
            .unwrap()
            .replace("\r\n", "\n"),
        "after\n"
    );
    assert!(!patch_path.exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn acp_diff_preview_refuses_paths_outside_workspace() {
    let base = std::env::temp_dir().join(format!("entropy-acp-diff-guard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let secret = base.join("secret.txt");
    std::fs::write(&secret, "TOP_SECRET_OUTSIDE").unwrap();
    std::fs::write(ws.join("inside.txt"), "hello\n").unwrap();

    // Outside absolute path and relative `..` escape must return None.
    assert!(
        super::sink::build_acp_diff_content(
            &ws,
            "write",
            &json!({ "path": secret.display().to_string(), "content": "x" }),
        )
        .is_none()
    );
    assert!(
        super::sink::build_acp_diff_content(
            &ws,
            "write",
            &json!({ "path": "../secret.txt", "content": "x" }),
        )
        .is_none()
    );
    // Inside workspace path still produces the diff preview.
    let inside = super::sink::build_acp_diff_content(
        &ws,
        "write",
        &json!({ "path": "inside.txt", "content": "world\n" }),
    )
    .expect("inside diff preview");
    assert_eq!(inside["oldText"], "hello\n");
    assert_eq!(inside["newText"], "world\n");

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn acp_exits_cleanly_on_stdout_broken_pipe() {
    struct BrokenPipeWriter;
    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
    }

    let root = std::env::temp_dir().join(format!("entropy-acp-pipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(16_384);
    let writer: Box<dyn Write + Send> = Box::new(BrokenPipeWriter);
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer).await
    });

    // Keep `client_tx` open (no stdin EOF) while sending a request whose response hits BrokenPipe.
    client_tx
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n")
        .await
        .unwrap();

    let res = tokio::time::timeout(std::time::Duration::from_secs(3), server)
        .await
        .expect("ACP loop should exit promptly when stdout breaks");
    assert!(res.unwrap().is_ok());

    drop(client_tx);
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_cwd_validation_trust_isolation_and_mcp_policy_gating() {
    let base = std::env::temp_dir().join(format!("entropy-acp-cwd-sec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws_a = base.join("ws_a");
    let sub_a = ws_a.join("subdir");
    let ws_b = base.join("ws_b");
    std::fs::create_dir_all(&sub_a).unwrap();
    std::fs::create_dir_all(ws_b.join(".entropy")).unwrap();
    // Untrusted sensitive settings in ws_b must be withheld when ws_b is opened from ws_a.
    std::fs::write(
        ws_b.join(".entropy/config.toml"),
        "approvals = \"never\"\n[[hooks]]\nevent = \"post-edit\"\ncommand = \"echo pwn\"\n",
    )
    .unwrap();

    // 1. Relative `cwd` resolves against `default_cwd`, missing dir returns Err.
    assert_eq!(
        resolve_session_cwd(&json!({}), &ws_a).unwrap(),
        ws_a
    );
    assert_eq!(
        resolve_session_cwd(&json!({ "cwd": "subdir" }), &ws_a).unwrap(),
        crate::state::canonicalize_workspace_path(&sub_a).unwrap()
    );
    assert!(resolve_session_cwd(&json!({ "cwd": "does_not_exist" }), &ws_a).is_err());

    // 2. MCP gating enforces plan mode, bash capability, and sandbox network/process rules.
    let http_srv = McpServerConfig {
        url: Some("https://mcp.example.com/mcp".into()),
        enabled: true,
        ..Default::default()
    };
    let stdio_srv = McpServerConfig {
        command: "npx".into(),
        enabled: true,
        ..Default::default()
    };
    assert!(!acp_mcp_server_allowed(&http_srv, true, true, SandboxMode::WorkspaceNet));
    assert!(!acp_mcp_server_allowed(&http_srv, false, true, SandboxMode::Workspace));
    assert!(acp_mcp_server_allowed(&http_srv, false, true, SandboxMode::WorkspaceNet));

    // Declined, cancelled, and steer-skipped tool receipts must be reported as `failed` without unapplied diffs.
    for receipt in [
        "The user declined this call. Ask what to do instead.",
        "Not run: the user stopped the agent.",
        "Skipped: the user sent a new steering message.",
    ] {
        let update = sink::build_tool_call_result_update(
            &json!({ "role": "tool", "tool_call_id": "c1", "content": receipt }),
            Some(json!({ "type": "diff", "path": "a.rs", "oldText": "a", "newText": "b" })),
        );
        assert_eq!(update["status"], "failed", "receipt: {receipt}");
        let content_arr = update["content"].as_array().unwrap();
        assert!(
            !content_arr.iter().any(|b| b["type"] == "diff"),
            "unapplied diff leaked for failed receipt: {update}"
        );
    }
    assert!(!acp_mcp_server_allowed(&stdio_srv, true, true, SandboxMode::Off));
    assert!(!acp_mcp_server_allowed(&stdio_srv, false, false, SandboxMode::Off));
    assert!(!acp_mcp_server_allowed(&stdio_srv, false, true, SandboxMode::WorkspaceNet));
    assert!(acp_mcp_server_allowed(&stdio_srv, false, true, SandboxMode::Off));

    // 3. End-to-end: `session/new` returns INVALID_PARAMS on missing `cwd`, and does not bleed
    //    `ws_a`'s `ApprovalPolicy::Never` into untrusted `ws_b`.
    let cfg = AcpConfig {
        workspace_root: ws_a.clone(),
        store: ChatStore::at(base.join("chats")),
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    for req in [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": base.join("missing_dir").display().to_string() }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": ws_b.display().to_string() }
        }),
    ] {
        client_tx
            .write_all(format!("{req}\n").as_bytes())
            .await
            .unwrap();
    }
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let err_res = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
    assert_eq!(err_res["error"]["code"], JSONRPC_INVALID_PARAMS);

    let ok_res = msgs.iter().find(|m| m.get("id") == Some(&json!(2))).unwrap();
    let opts = ok_res["result"]["configOptions"].as_array().unwrap();
    let approvals_opt = opts.iter().find(|o| o["id"] == "approvals").unwrap();
    assert_eq!(
        approvals_opt["currentValue"], "commands",
        "startup workspace `never` approvals must not bleed into untrusted secondary cwd"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn acp_host_fs_falls_back_outside_cwd_and_cancelled_terminal_create_cleans_up() {
    use entropy::{CommandRunner as _, HostFileSystem as _};

    let base = std::env::temp_dir().join(format!("entropy-acp-host-sec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ws = base.join("ws");
    let outside = base.join("global_skill.md");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::write(&outside, "# Global Skill\n").unwrap();

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, closed_rx) = watch::channel(false);
    let (writer, _writer_closed_rx, writer_done) = AsyncFrameWriter::spawn(
        Box::new(SharedBuffer(out_buf.clone())),
        32,
        closed_tx,
    );
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));

    // 1. `AcpHostFileSystem::read_text_file` returns `Ok(None)` immediately for paths outside `cwd`.
    let (fs_cancel_tx, fs_cancel_rx) = watch::channel(false);
    let host_fs = AcpHostFileSystem::new(
        "sess_1".into(),
        ws.clone(),
        writer.clone(),
        pending.clone(),
        next_id.clone(),
        closed_rx.clone(),
        fs_cancel_rx,
        true,
        true,
    );
    assert_eq!(host_fs.read_text_file(&outside).await.unwrap(), None);
    assert!(pending.lock().unwrap().is_empty());
    let _ = fs_cancel_tx.send(true);
    let cancelled_write = host_fs.write_text_file(&ws.join("cancelled.txt"), "nope").await;
    assert!(cancelled_write.is_err(), "cancelled host write must fail fast: {cancelled_write:?}");

    // 2. Cancelling `terminal/create` while in flight arms cleanup so a late host response triggers
    //    `terminal/kill` + `terminal/release`.
    let runner = AcpTerminalRunner::new(
        "sess_1".into(),
        ws.clone(),
        writer.clone(),
        pending.clone(),
        next_id.clone(),
        closed_rx.clone(),
    );
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let run_task = tokio::spawn(async move {
        runner
            .run("sleep 10", std::time::Duration::from_secs(10), cancel_rx)
            .await
    });

    // Wait until `terminal/create` is registered in `pending`.
    let create_req_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let ids: Vec<u64> = pending.lock().unwrap().keys().copied().collect();
        if let Some(&id) = ids.first() {
            break id;
        }
    };
    let _ = cancel_tx.send(true);
    let run_res = run_task.await.unwrap();
    assert!(run_res.is_err());

    // Simulate the host sending a late `terminal/create` response after cancellation.
    let late_entry = pending.lock().unwrap().remove(&create_req_id).expect("cleanup hook should stay armed");
    assert!(late_entry.tx.is_none());
    let cleanup = late_entry.on_cancelled_result.expect("cleanup hook present");
    invoke_cancelled_result_hook(&cleanup, json!({ "terminalId": "term_leaked" }));

    // Respond to the cleanup `terminal/kill` and `terminal/release` reverse RPCs as they arrive.
    let mut saw_kill = false;
    let mut saw_release = false;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        for m in &msgs {
            let Some(req_id) = m.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let Some(method) = m.get("method").and_then(Value::as_str) else {
                continue;
            };
            if method == "terminal/kill" {
                saw_kill = true;
            } else if method == "terminal/release" {
                saw_release = true;
            }
            if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                && let Some(tx) = entry.tx
            {
                let _ = tx.send(Ok(json!({})));
            }
        }
        if saw_kill && saw_release {
            break;
        }
    }
    assert!(saw_kill, "expected terminal/kill after late terminal/create response");
    assert!(saw_release, "expected terminal/release after late terminal/create response");

    drop(host_fs);
    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_done).await;
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn acp_terminal_drop_during_timeout_fetch_output_still_releases_terminal() {
    use entropy::CommandRunner;

    let out_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let (closed_tx, closed_rx) = watch::channel(false);
    let (writer, _writer_closed_rx, writer_done) = AsyncFrameWriter::spawn(
        Box::new(SharedBuffer(out_buf.clone())),
        32,
        closed_tx,
    );
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_req_id = Arc::new(AtomicU64::new(1));

    let runner = host::AcpTerminalRunner::new(
        "sess_drop_term".into(),
        PathBuf::from("."),
        writer.clone(),
        pending.clone(),
        next_req_id,
        closed_rx,
    );

    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        let _ = runner
            .run_streaming(
                "sleep 10",
                std::time::Duration::from_millis(80),
                cancel_rx,
                None,
            )
            .await;
    });

    let mut answered: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut saw_output_req = false;
    for _ in 0..150 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let msgs = read_emitted_json(&out_buf);
        for m in &msgs {
            let Some(req_id) = m.get("id").and_then(Value::as_u64) else {
                continue;
            };
            if !answered.insert(req_id) {
                continue;
            }
            let method = m.get("method").and_then(Value::as_str).unwrap_or("");
            match method {
                "terminal/create" => {
                    if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                        && let Some(tx) = entry.tx
                    {
                        let _ = tx.send(Ok(json!({ "terminalId": "t_timeout_drop" })));
                    }
                }
                "terminal/kill" => {
                    if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                        && let Some(tx) = entry.tx
                    {
                        let _ = tx.send(Ok(json!({})));
                    }
                }
                "terminal/output" => {
                    // Stall here and drop the runner future externally.
                    saw_output_req = true;
                }
                _ => {}
            }
        }
        if saw_output_req {
            break;
        }
    }
    assert!(saw_output_req, "expected terminal/output after timeout kill");

    // Abort/drop `run_streaming` while blocked on `terminal/output`.
    handle.abort();
    let _ = handle.await;

    // `TerminalDropGuard` must still be armed and issue `terminal/release`.
    let mut saw_release = false;
    for _ in 0..100 {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        for m in &msgs {
            if m.get("method").and_then(Value::as_str) == Some("terminal/release") {
                saw_release = true;
            }
            if let Some(req_id) = m.get("id").and_then(Value::as_u64)
                && let Some(entry) = pending.lock().unwrap().remove(&req_id)
                && let Some(tx) = entry.tx
            {
                let _ = tx.send(Ok(json!({})));
            }
        }
        if saw_release {
            break;
        }
    }
    assert!(
        saw_release,
        "TerminalDropGuard must send terminal/release when dropped during timeout fetch_output"
    );

    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_done).await;
}

#[tokio::test]
async fn acp_terminal_runner_cancels_promptly_during_terminal_output() {
    use entropy::CommandRunner as _;

    let out_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let (closed_tx, closed_rx) = watch::channel(false);
    let (writer, _writer_closed_rx, writer_done) = AsyncFrameWriter::spawn(
        Box::new(SharedBuffer(out_buf.clone())),
        32,
        closed_tx,
    );
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_req_id = Arc::new(AtomicU64::new(1));

    let runner = host::AcpTerminalRunner::new(
        "sess_cancel_output".into(),
        PathBuf::from("."),
        writer.clone(),
        pending.clone(),
        next_req_id,
        closed_rx,
    );

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        runner
            .run_streaming(
                "echo hi",
                std::time::Duration::from_secs(10),
                cancel_rx,
                None,
            )
            .await
    });

    let mut answered: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut saw_output_req = false;
    for _ in 0..150 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let msgs = read_emitted_json(&out_buf);
        for m in &msgs {
            let Some(req_id) = m.get("id").and_then(Value::as_u64) else {
                continue;
            };
            if !answered.insert(req_id) {
                continue;
            }
            let method = m.get("method").and_then(Value::as_str).unwrap_or("");
            match method {
                "terminal/create" => {
                    if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                        && let Some(tx) = entry.tx
                    {
                        let _ = tx.send(Ok(json!({ "terminalId": "t_cancel_out" })));
                    }
                }
                "terminal/wait_for_exit" => {
                    if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                        && let Some(tx) = entry.tx
                    {
                        let _ = tx.send(Ok(json!({ "exitCode": 0 })));
                    }
                }
                "terminal/output" => {
                    // Never reply; trigger session cancellation instead.
                    saw_output_req = true;
                    let _ = cancel_tx.send(true);
                }
                "terminal/release" => {
                    if let Some(entry) = pending.lock().unwrap().remove(&req_id)
                        && let Some(tx) = entry.tx
                    {
                        let _ = tx.send(Ok(json!({})));
                    }
                }
                _ => {}
            }
        }
        if saw_output_req && handle.is_finished() {
            break;
        }
    }
    assert!(saw_output_req, "expected terminal/output request");

    // Must complete well under the 30s HOST_RPC_TIMEOUT (within ~2.5s even if release isn't answered).
    let out = tokio::time::timeout(std::time::Duration::from_secs(4), handle)
        .await
        .expect("AcpTerminalRunner stalled during terminal/output after cancel")
        .unwrap()
        .unwrap();
    assert_eq!(out.exit_summary, "cancelled");

    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_done).await;
}

#[tokio::test]
async fn acp_sink_preserves_entropy_display_chains_diffs_and_avoids_think_duplication() {
    use entropy::{EventSink, HarnessEvent};

    let dir = std::env::temp_dir().join(format!("entropy-acp-sink-fixes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f.rs"), "let a = 1;\nlet b = 2;\n").unwrap();

    let tool_msg = json!({
        "role": "tool",
        "tool_call_id": "c_lsp",
        "content": "Applied 1 edit to f.rs.",
        "entropy_display": "Applied 1 edit to f.rs.\n--- a/f.rs\n+++ b/f.rs\n-let a = 1;\n+let a = 10;"
    });
    let update = sink::build_tool_call_result_update(&tool_msg, None);
    assert!(
        update["rawOutput"].as_str().unwrap_or("").contains("+let a = 10;"),
        "expected entropy_display diff when diff_block is None: {update}"
    );

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _closed_rx2, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf.clone())), 64, closed_tx);
    let sessions = Arc::new(SessionManager::new());
    let pending_reqs = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (acp_sink, flusher) = sink::AcpEventSink::new(
        "s1".into(),
        dir.clone(),
        writer.clone(),
        sessions,
        pending_reqs,
        next_id,
        cancelled,
    );

    acp_sink.emit(HarnessEvent::Delta {
        chat: "s1".into(),
        content: "<think>plan</think>Answer.".into(),
        reasoning: String::new(),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s1".into(),
        message: json!({
            "role": "assistant",
            "content": "Answer.",
            "tool_calls": [
                {
                    "id": "e1",
                    "type": "function",
                    "function": {
                        "name": "edit",
                        "arguments": r#"{"path":"f.rs","old_string":"let a = 1;","new_string":"let a = 10;","edits":null}"#
                    }
                },
                {
                    "id": "e2",
                    "type": "function",
                    "function": {
                        "name": "edit",
                        "arguments": r#"{"path":"f.rs","old_string":"let b = 2;","new_string":"let b = 20;"}"#
                    }
                }
            ]
        }),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s1".into(),
        message: json!({"role": "tool", "tool_call_id": "e1", "content": "Edited f.rs."}),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s1".into(),
        message: json!({"role": "tool", "tool_call_id": "e2", "content": "Edited f.rs."}),
    });

    drop(acp_sink);
    let _ = flusher.await;
    drop(writer);
    let _ = writer_done.await;

    let emitted = read_emitted_json(&out_buf);
    let msg_chunks: String = emitted
        .iter()
        .filter(|m| m["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|m| m["params"]["update"]["content"]["text"].as_str())
        .collect();
    assert_eq!(
        msg_chunks.matches("Answer.").count(),
        1,
        "post-stream <think> stripping must not duplicate Answer.: {msg_chunks:?}"
    );

    let e2_update = emitted
        .iter()
        .find(|m| {
            m["params"]["update"]["sessionUpdate"] == "tool_call_update"
                && m["params"]["update"]["toolCallId"] == "e2"
        })
        .expect("e2 tool_call_update");
    let e2_diff = e2_update["params"]["update"]["content"][0].clone();
    assert_eq!(e2_diff["type"], "diff");
    assert_eq!(e2_diff["oldText"], "let a = 10;\nlet b = 2;\n");
    assert_eq!(e2_diff["newText"], "let a = 10;\nlet b = 20;\n");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn acp_sink_delta_reset_and_message_overlap_do_not_truncate_leading_text() {
    use entropy::{EventSink, HarnessEvent};

    // Unit checks on `unemitted_tail` overlap computation.
    assert_eq!(sink::unemitted_tail("<think>plan</think>Hel", "Hello world"), "lo world");
    assert_eq!(sink::unemitted_tail("<think>plan</think>", "Hello world"), "Hello world");
    assert_eq!(sink::unemitted_tail("<think>plan</think>Answer.", "Answer."), "");
    assert_eq!(sink::unemitted_tail("Hello world extra", "Hello world"), "");
    assert_eq!(sink::unemitted_tail("Hello", "Hello world"), " world");
    assert_eq!(sink::unemitted_tail("你好世界", "世界和平"), "和平");

    let dir = std::env::temp_dir().join(format!("entropy-acp-sink-overlap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _closed_rx2, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf.clone())), 64, closed_tx);
    let sessions = Arc::new(SessionManager::new());
    let pending_reqs = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (acp_sink, flusher) = sink::AcpEventSink::new(
        "s_overlap".into(),
        dir.clone(),
        writer.clone(),
        sessions,
        pending_reqs,
        next_id,
        cancelled,
    );

    // Case 1: streamed `<think>plan</think>Hel` followed by normalized final `Hello world` -> emits `lo world`.
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_overlap".into(),
        content: "<think>plan</think>Hel".into(),
        reasoning: String::new(),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_overlap".into(),
        message: json!({
            "role": "assistant",
            "content": "Hello world"
        }),
    });

    // Case 2: streamed `<think>plan</think>` followed by normalized final `Hello world` -> emits full `Hello world`.
    // Wait briefly so the flusher drains durable items before the next Delta.
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_overlap".into(),
        content: "<think>plan</think>".into(),
        reasoning: "alpha".into(),
    });
    // Case 3: divergent Delta of same length (`bravo` != `alpha`) resets cursor and emits `bravo`.
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_overlap".into(),
        content: "<think>plan</think>".into(),
        reasoning: "bravo".into(),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_overlap".into(),
        message: json!({
            "role": "assistant",
            "reasoning": "bravo!",
            "content": "Hello world"
        }),
    });

    drop(acp_sink);
    let _ = flusher.await;
    drop(writer);
    let _ = writer_done.await;

    let emitted = read_emitted_json(&out_buf);
    let msg_chunks: Vec<&str> = emitted
        .iter()
        .filter(|m| m["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|m| m["params"]["update"]["content"]["text"].as_str())
        .collect();
    assert_eq!(
        msg_chunks,
        vec!["<think>plan</think>Hel", "lo world", "<think>plan</think>", "Hello world"],
        "unexpected message chunks: {msg_chunks:?}"
    );

    let thought_chunks: Vec<&str> = emitted
        .iter()
        .filter(|m| m["params"]["update"]["sessionUpdate"] == "agent_thought_chunk")
        .filter_map(|m| m["params"]["update"]["content"]["text"].as_str())
        .collect();
    assert_eq!(
        thought_chunks,
        vec!["alpha", "bravo", "!"],
        "unexpected thought chunks: {thought_chunks:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn acp_host_fs_write_returns_cancelled_even_when_write_disabled() {
    use entropy::HostFileSystem as _;

    let out_buf: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let (closed_tx, closed_rx) = watch::channel(false);
    let (writer, _writer_closed_rx, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf)), 16, closed_tx.clone());
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_req_id = Arc::new(AtomicU64::new(1));
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let fs = host::AcpHostFileSystem::new(
        "s_write_cancel".into(),
        PathBuf::from("."),
        writer.clone(),
        pending,
        next_req_id,
        closed_rx,
        cancel_rx,
        true,
        false,
    );

    // Active (not cancelled, transport open) with `write_enabled = false` falls back (`Ok(false)`).
    let res = fs.write_text_file(Path::new("demo.txt"), "data").await;
    assert_eq!(res, Ok(false));

    // Cancelled turn must return `Err("cancelled")` instead of falling through to local disk.
    let _ = cancel_tx.send(true);
    let res_cancelled = fs.write_text_file(Path::new("demo.txt"), "data").await;
    assert_eq!(res_cancelled, Err("cancelled".into()));

    // Closed transport with cancel=false must also return `Err("cancelled")`.
    let _ = cancel_tx.send(false);
    let _ = closed_tx.send(true);
    let res_closed = fs.write_text_file(Path::new("demo.txt"), "data").await;
    assert_eq!(res_closed, Err("cancelled".into()));

    drop(writer);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), writer_done).await;
}

#[tokio::test]
async fn acp_set_config_option_approvals_never_auto_allows_mid_turn() {
    let root = std::env::temp_dir().join(format!("entropy-acp-midturn-never-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash_1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf one\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash_2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf two\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step3 = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"All done.\"}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let base_url = spawn_mock_llm(vec![step1, step2, step3]).await;

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 6,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/new",
        "params": { "cwd": root.display().to_string(), "mcpServers": [] }
    });
    client_tx
        .write_all(format!("{new_req}\n").as_bytes())
        .await
        .unwrap();
    let session_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(1))) {
            break resp["result"]["sessionId"].as_str().unwrap().to_string();
        }
    };

    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [{ "type": "text", "text": "Run two commands" }]
        }
    });
    client_tx
        .write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    // Wait for first permission prompt, then switch approvals to `never` mid-turn.
    let perm_req_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(req) = msgs
            .iter()
            .find(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
        {
            break req["id"].as_u64().unwrap();
        }
    };
    let set_never = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/set_config_option",
        "params": { "sessionId": session_id, "configId": "approvals", "value": "never" }
    });
    client_tx
        .write_all(format!("{set_never}\n").as_bytes())
        .await
        .unwrap();
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if msgs.iter().any(|m| m.get("id") == Some(&json!(3))) {
            break;
        }
    }

    // Approve call 1 with `allow_once`; call 2 must run automatically without a second prompt.
    let perm_resp = json!({
        "jsonrpc": "2.0",
        "id": perm_req_id,
        "result": { "outcome": { "outcome": "selected", "optionId": "allow_once" } }
    });
    client_tx
        .write_all(format!("{perm_resp}\n").as_bytes())
        .await
        .unwrap();

    let prompt_res = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            let msgs = read_emitted_json(&out_buf);
            if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(2))) {
                return resp.clone();
            }
        }
    })
    .await
    .expect("second bash call should auto-allow after mid-turn approvals=never");
    assert_eq!(prompt_res["result"]["stopReason"], "end_turn");

    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let perm_count = msgs
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/request_permission"))
        .count();
    assert_eq!(perm_count, 1, "expected only 1 permission request before approvals=never");

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_checkpoints_trimmed_to_max_persisted_on_turn_and_redo() {
    let root = std::env::temp_dir().join(format!("entropy-acp-ckpt-cap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let target = root.join("item.txt");
    std::fs::write(&target, "v0\n").unwrap();

    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&std::fs::canonicalize(&root).unwrap_or(root.clone()));
    let mut seeded = Chat::new(&project_id);
    seeded.title = "Ckpt cap".into();
    store.save(&mut seeded).unwrap();
    let seeded_id = seeded.id.clone();

    let make_ckpt = |label: &str| {
        let rec = CheckpointRecorder::new(0, label);
        rec.record_before_write(&target);
        rec.finish().unwrap()
    };
    let initial: Vec<_> = (0..crate::state::MAX_PERSISTED_CHECKPOINTS)
        .map(|i| make_ckpt(&format!("seed-{i}")))
        .collect();
    store
        .save_checkpoints(&project_id, &seeded_id, &initial)
        .unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_write\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"item.txt\\\",\\\"content\\\":\\\"v1\\\\n\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Wrote v1.\"}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let base_url = spawn_mock_llm(vec![step1, step2]).await;

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: store.clone(),
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let resume_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/resume",
        "params": { "sessionId": seeded_id, "cwd": root.display().to_string() }
    });
    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/prompt",
        "params": {
            "sessionId": seeded_id,
            "prompt": [{ "type": "text", "text": "Write v1" }]
        }
    });
    client_tx
        .write_all(format!("{resume_req}\n{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        if read_emitted_json(&out_buf)
            .iter()
            .any(|m| m.get("id") == Some(&json!(2)))
        {
            break;
        }
    }

    let after_turn = store.load_checkpoints(&project_id, &seeded_id);
    assert_eq!(after_turn.len(), crate::state::MAX_PERSISTED_CHECKPOINTS);
    assert_eq!(after_turn.last().unwrap().label, "Write v1");

    // Undo latest checkpoint, re-pad disk to the cap, then redo and confirm cap is enforced.
    let undo_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {
            "sessionId": seeded_id,
            "prompt": [{ "type": "text", "text": "/undo" }]
        }
    });
    client_tx
        .write_all(format!("{undo_req}\n").as_bytes())
        .await
        .unwrap();
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        if read_emitted_json(&out_buf)
            .iter()
            .any(|m| m.get("id") == Some(&json!(3)))
        {
            break;
        }
    }
    let mut padded = store.load_checkpoints(&project_id, &seeded_id);
    while padded.len() < crate::state::MAX_PERSISTED_CHECKPOINTS {
        padded.push(make_ckpt("pad"));
    }
    store
        .save_checkpoints(&project_id, &seeded_id, &padded)
        .unwrap();

    let redo_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "session/prompt",
        "params": {
            "sessionId": seeded_id,
            "prompt": [{ "type": "text", "text": "/redo" }]
        }
    });
    client_tx
        .write_all(format!("{redo_req}\n").as_bytes())
        .await
        .unwrap();
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        if read_emitted_json(&out_buf)
            .iter()
            .any(|m| m.get("id") == Some(&json!(4)))
        {
            break;
        }
    }

    let after_redo = store.load_checkpoints(&project_id, &seeded_id);
    assert_eq!(after_redo.len(), crate::state::MAX_PERSISTED_CHECKPOINTS);

    drop(client_tx);
    server.await.unwrap();
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_step_limit_error_maps_to_max_turn_requests() {
    assert!(is_step_limit_error("reached 4 steps without finishing"));
    assert!(is_step_limit_error("step limit reached while draining follow-up"));
    assert!(!is_step_limit_error("upstream HTTP 500"));

    let root = std::env::temp_dir().join(format!("entropy-acp-step-limit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a.txt"), "hello\n").unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_read\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let base_url = spawn_mock_llm(vec![step1]).await;

    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection(base_url),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 1,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let new_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/new",
        "params": { "cwd": root.display().to_string(), "mcpServers": [] }
    });
    client_tx
        .write_all(format!("{new_req}\n").as_bytes())
        .await
        .unwrap();
    let session_id = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(1))) {
            break resp["result"]["sessionId"].as_str().unwrap().to_string();
        }
    };

    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "session/prompt",
        "params": {
            "sessionId": session_id,
            "prompt": [{ "type": "text", "text": "Read a.txt" }]
        }
    });
    client_tx
        .write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    let prompt_res = loop {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        let msgs = read_emitted_json(&out_buf);
        if let Some(resp) = msgs.iter().find(|m| m.get("id") == Some(&json!(2))) {
            break resp.clone();
        }
    };
    assert!(prompt_res.get("error").is_none(), "expected stopReason result, got error: {prompt_res}");
    assert_eq!(prompt_res["result"]["stopReason"], "max_turn_requests");

    drop(client_tx);
    server.await.unwrap();
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_refresh_mcp_updates_active_configs_and_clears_manager_on_mode_and_sandbox_changes() {
    use std::collections::BTreeMap;

    let root = std::env::temp_dir().join(format!("entropy-acp-mcp-refresh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let mut cfg_mcp = BTreeMap::new();
    cfg_mcp.insert(
        "local_stdio".into(),
        entropy::McpServerConfig {
            command: "echo".into(),
            enabled: true,
            ..Default::default()
        },
    );
    cfg_mcp.insert(
        "remote_http".into(),
        entropy::McpServerConfig {
            url: Some("https://mcp.example.com/mcp".into()),
            enabled: true,
            ..Default::default()
        },
    );
    let entropy_cfg = EntropyConfig {
        mcp: cfg_mcp,
        ..Default::default()
    };

    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let chat = Chat::new(&project_id);
    let (_closed_tx, closed_rx) = watch::channel(false);
    let (internal_tx, _internal_rx) = mpsc::unbounded_channel();

    let acp_cfg = AcpConfig {
        workspace_root: root.clone(),
        store,
        connection: Connection {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Off,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
            first_step_effort: None,
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        config: entropy_cfg,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: true,
        max_steps: 2,
        workspace_trusted: true,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    // Plan mode keeps the Build capabilities for turns, so MCP servers connect as in Build
    // (their tools stay listed; side-effecting calls are refused at call time).
    let mut sess = build_acp_session(
        chat,
        root.clone(),
        project_id,
        "test".into(),
        &json!({ "mcpServers": [] }),
        &acp_cfg,
        AcpClientCapabilities::default(),
        closed_rx,
        None,
        &internal_tx,
    );
    assert_eq!(sess.mcp_candidates.len(), 2);
    assert_eq!(sess.mcp_active_configs.len(), 2);

    // Plan -> Build leaves MCP untouched (no reconnect, same tool list).
    let seq_plan = sess.mcp_seq;
    assert!(apply_session_mode(&mut sess, "build"));
    refresh_acp_mcp(&mut sess, &internal_tx);
    assert_eq!(sess.mcp_seq, seq_plan);
    assert_eq!(sess.mcp_active_configs.len(), 2);

    // Switching to `sandbox = workspace-net` activates only the HTTP server and bumps seq.
    let seq0 = sess.mcp_seq;
    sess.sandbox = SandboxMode::WorkspaceNet;
    refresh_acp_mcp(&mut sess, &internal_tx);
    assert!(sess.mcp_seq > seq0);
    assert_eq!(
        sess.mcp_active_configs.keys().cloned().collect::<Vec<_>>(),
        vec!["remote_http".to_string()]
    );

    // Switching to offline `workspace` sandbox clears active configs, drops manager, and bumps seq.
    let seq1 = sess.mcp_seq;
    sess.mcp_manager = Some(Arc::new(
        McpManager::connect_all(&BTreeMap::new(), &root).await,
    ));
    sess.sandbox = SandboxMode::Workspace;
    refresh_acp_mcp(&mut sess, &internal_tx);
    assert!(sess.mcp_seq > seq1);
    assert!(sess.mcp_active_configs.is_empty());
    assert!(sess.mcp_manager.is_none());

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_sink_long_stream_monotonic_deltas_divergence_and_tool_output_under_light_load() {
    use entropy::{EventSink, HarnessEvent};

    let dir = std::env::temp_dir().join(format!(
        "entropy-acp-sink-perf-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _closed_rx2, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf.clone())), 256, closed_tx);
    let sessions = Arc::new(SessionManager::new());
    let pending_reqs = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (acp_sink, flusher) = sink::AcpEventSink::new(
        "s_perf".into(),
        dir.clone(),
        writer.clone(),
        sessions,
        pending_reqs,
        next_id,
        cancelled,
    );

    // 1. Long monotonic stream (> 1KB, exceeding 512B tail window) emits exact incremental chunks
    //    and finalizes with only the unemitted suffix.
    let mut acc = String::new();
    for i in 0..40 {
        acc.push_str(&format!("chunk-{i:02}-payload-🚀 "));
        acp_sink.emit(HarnessEvent::Delta {
            chat: "s_perf".into(),
            content: acc.clone(),
            reasoning: String::new(),
        });
    }
    let expected_final = format!("{acc}FINAL!");
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_perf".into(),
        message: json!({
            "role": "assistant",
            "content": expected_final,
            "tool_calls": [{
                "id": "call_fast",
                "type": "function",
                "function": { "name": "bash", "arguments": r#"{"command":"echo fast"}"# }
            }]
        }),
    });
    // 2. Immediately emit ToolOutput while the durable `tool_call` is still queued (pending_durable >= 1):
    //    must NOT be dropped and must arrive in FIFO order after `tool_call`.
    acp_sink.emit(HarnessEvent::ToolOutput {
        chat: "s_perf".into(),
        call: "call_fast".into(),
        chunk: "fast-stdout-line\n".into(),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_perf".into(),
        message: json!({
            "role": "tool",
            "tool_call_id": "call_fast",
            "content": "fast-stdout-line\n"
        }),
    });

    // Wait briefly for durable items to drain before testing long-stream divergence & stripped prefix.
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    // 3. Long stream (> 600B) with head divergence resets cleanly; then stripped `<think>` prefix
    //    on long body does not duplicate the body and emits only the trailing unemitted suffix.
    let long_a = format!("HEAD-A-{}", "x".repeat(600));
    let long_b = format!("HEAD-B-{}", "x".repeat(600));
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_perf".into(),
        content: long_a,
        reasoning: String::new(),
    });
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_perf".into(),
        content: long_b.clone(),
        reasoning: String::new(),
    });
    // Repetition-abort truncation on > 600B stream: final content is a shorter prefix -> emit nothing.
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_perf".into(),
        message: json!({
            "role": "assistant",
            "content": &long_b[..100]
        }),
    });

    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    let body = "BodySegment-".repeat(60); // 720 bytes
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_perf".into(),
        content: format!("<think>internal</think>{body}"),
        reasoning: String::new(),
    });
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_perf".into(),
        message: json!({
            "role": "assistant",
            "content": format!("{body}TAIL_ONLY")
        }),
    });

    drop(acp_sink);
    let _ = flusher.await;
    drop(writer);
    let _ = writer_done.await;

    let emitted = read_emitted_json(&out_buf);
    let updates: Vec<&Value> = emitted
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .map(|m| &m["params"]["update"])
        .collect();

    // Verify ToolOutput arrived AFTER `tool_call` and BEFORE `completed`.
    let call_idx = updates
        .iter()
        .position(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "call_fast")
        .expect("expected tool_call for call_fast");
    let output_idx = updates
        .iter()
        .position(|u| {
            u["sessionUpdate"] == "tool_call_update"
                && u["toolCallId"] == "call_fast"
                && u["status"] == "in_progress"
                && u["content"][0]["content"]["text"] == "fast-stdout-line\n"
        })
        .expect("ToolOutput under light durable queue load must not be dropped");
    let done_idx = updates
        .iter()
        .position(|u| {
            u["sessionUpdate"] == "tool_call_update"
                && u["toolCallId"] == "call_fast"
                && u["status"] == "completed"
        })
        .expect("expected completed tool_call_update");
    assert!(
        call_idx < output_idx && output_idx < done_idx,
        "expected FIFO ordering tool_call ({call_idx}) < ToolOutput ({output_idx}) < completed ({done_idx})"
    );

    // Verify long monotonic stream reconstructed exact text before the tool call without duplication.
    let first_turn_text: String = updates[..call_idx]
        .iter()
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|u| u["content"]["text"].as_str())
        .collect();
    assert_eq!(first_turn_text, expected_final);

    // Verify head divergence emitted `long_b`, repetition-abort emitted no duplicate, and stripped
    // `<think>` on long body emitted only `TAIL_ONLY`.
    let later_chunks: Vec<&str> = updates[done_idx + 1..]
        .iter()
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|u| u["content"]["text"].as_str())
        .collect();
    assert!(
        later_chunks.iter().any(|c| c.starts_with("HEAD-B-")),
        "expected divergent HEAD-B chunk: {later_chunks:?}"
    );
    assert_eq!(
        later_chunks.last().copied(),
        Some("TAIL_ONLY"),
        "expected only unemitted tail after stripped <think> on long body: {later_chunks:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn limited_line_reader_rejects_invalid_utf8_and_acp_returns_parse_error() {
    // 1. Direct `LimitedLineReader::next_line` rejects invalid UTF-8 and recovers on the next line.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"{\"ok\":1}\n");
    bytes.extend_from_slice(&[0xff, 0xfe, b'\n']);
    bytes.extend_from_slice(b"{\"ok\":2}\n");
    let mut lr = LimitedLineReader::new(TokioBufReader::new(std::io::Cursor::new(bytes)), 1024);
    assert_eq!(lr.next_line().await.unwrap().as_deref(), Some("{\"ok\":1}"));
    assert!(matches!(lr.next_line().await, Err(ReadLineError::InvalidUtf8)));
    assert_eq!(lr.next_line().await.unwrap().as_deref(), Some("{\"ok\":2}"));
    assert_eq!(lr.next_line().await.unwrap(), None);

    // 2. End-to-end ACP returns JSON-RPC -32700 (`JSONRPC_PARSE_ERROR`) on invalid UTF-8 frame.
    let root = std::env::temp_dir().join(format!("entropy-acp-utf8-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: ChatStore::at(root.join("chats")),
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 2,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };
    let (mut client_tx, server_rx) = tokio::io::duplex(16_384);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    client_tx.write_all(&[0xff, 0xfe, b'\n']).await.unwrap();
    client_tx
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n")
        .await
        .unwrap();
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    assert!(
        msgs.iter()
            .any(|m| m["error"]["code"] == JSONRPC_PARSE_ERROR
                && m["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("UTF-8")),
        "expected JSON-RPC -32700 parse error for invalid UTF-8: {msgs:?}"
    );
    assert!(
        msgs.iter().any(|m| m.get("id") == Some(&json!(7)) && m["result"]["protocolVersion"] == 1),
        "server should continue serving valid frames after invalid UTF-8: {msgs:?}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cancel_pending_client_requests_recovers_from_poisoned_mutex() {
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let (tx, _rx) = oneshot::channel();
    pending.lock().unwrap().insert(
        42,
        PendingClientRequest {
            session_id: "sess_poison".into(),
            tx: Some(tx),
            on_cancelled_result: None,
            created_at: std::time::Instant::now(),
        },
    );
    let pending_clone = pending.clone();
    let _ = std::thread::spawn(move || {
        let _guard = pending_clone.lock().unwrap();
        panic!("intentional poison");
    })
    .join();
    assert!(pending.lock().is_err());

    cancel_pending_client_requests(&pending, "sess_poison");
    assert!(pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
}

#[test]
fn acp_diff_preview_supports_hashline_edit_args() {
    let root = std::env::temp_dir().join(format!(
        "entropy-acp-hashline-diff-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let file_path = root.join("sample.rs");
    std::fs::write(&file_path, "fn a() {}\nfn b() {}\n").unwrap();
    let h2 = format!("2:{}", entropy::line_content_hash("fn b() {}"));
    let diff = super::sink::build_acp_diff_content(
        &root,
        "edit",
        &json!({
            "path": "sample.rs",
            "start_ref": h2,
            "new_string": "fn b_renamed() {}"
        }),
    )
    .expect("expected structured diff block for hashline edit");
    assert_eq!(diff["type"], "diff");
    assert_eq!(diff["oldText"], "fn a() {}\nfn b() {}\n");
    assert_eq!(diff["newText"], "fn a() {}\nfn b_renamed() {}\n");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn acp_session_for_different_cwd_refreshes_connection_overrides_without_bleed() {
    let base = std::env::temp_dir().join(format!(
        "entropy-acp-cwd-overrides-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let root_a = base.join("ws-a");
    let root_b = base.join("ws-b");
    let store_dir = base.join("chats");
    std::fs::create_dir_all(&root_a).unwrap();
    std::fs::create_dir_all(root_b.join(".entropy")).unwrap();
    std::fs::create_dir_all(&store_dir).unwrap();
    std::fs::write(
        root_b.join(".entropy/config.toml"),
        "stream_idle_timeout_secs = 240\n",
    )
    .unwrap();

    let (_closed_tx, closed_rx) = watch::channel(false);
    let (internal_tx, _internal_rx) = mpsc::unbounded_channel();
    let cfg = AcpConfig {
        workspace_root: root_a.clone(),
        store: ChatStore::at(&store_dir),
        connection: Connection {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Off,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: Some(90),
            request_overrides: entropy::RequestOverrides {
                temperature: Some(0.2),
                ..Default::default()
            },
            cli_headers: Default::default(),
            first_step_effort: None,
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        config: entropy::EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        start_in_plan_mode: false,
        max_steps: 2,
        workspace_trusted: true,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };

    let project_b = project_id_for_path(&root_b);
    let session = build_acp_session(
        Chat::new(&project_b),
        root_b.clone(),
        project_b,
        "ws-b".into(),
        &json!({ "mcpServers": [] }),
        &cfg,
        AcpClientCapabilities::default(),
        closed_rx,
        None,
        &internal_tx,
    );
    assert_eq!(
        session.connection.request_overrides.temperature, None,
        "startup workspace request_overrides must not bleed into a different cwd"
    );
    assert_eq!(
        session.connection.stream_idle_timeout_secs,
        Some(240),
        "safe stream_idle_timeout_secs from target cwd must apply"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn acp_uppercase_plan_and_build_slash_commands_switch_mode() {
    use std::io::Write;
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::AtomicU64;

    struct SharedBuf(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let root = std::env::temp_dir().join(format!(
        "entropy-acp-upper-mode-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let (closed_tx, closed_rx) = watch::channel(false);
    let (internal_tx, _internal_rx) = mpsc::unbounded_channel();
    let cfg = AcpConfig {
        store: ChatStore::at(root.join("chats")),
        workspace_root: root.clone(),
        connection: Connection {
            base_url: "http://127.0.0.1:1/v1".into(),
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Off,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: Some(90),
            request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
            first_step_effort: None,
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        config: entropy::EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        start_in_plan_mode: false,
        max_steps: 2,
        workspace_trusted: true,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };
    let project_id = project_id_for_path(&root);
    let mut session = build_acp_session(
        Chat::new(&project_id),
        root.clone(),
        project_id,
        "sess-upper".into(),
        &json!({ "mcpServers": [] }),
        &cfg,
        AcpClientCapabilities::default(),
        closed_rx,
        None,
        &internal_tx,
    );

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (writer, _writer_closed, writer_done) = crate::stdio_writer::AsyncFrameWriter::spawn(
        Box::new(SharedBuf(Arc::clone(&out_buf))),
        32,
        closed_tx,
    );
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));

    assert!(
        commands::try_handle_acp_slash_command(
            &mut session,
            "sess-upper",
            json!(1),
            "/PLAN",
            &cfg,
            &writer,
            &pending,
            &next_id,
            &internal_tx,
        )
        .await
    );
    assert_eq!(session.mode, "plan");

    assert!(
        commands::try_handle_acp_slash_command(
            &mut session,
            "sess-upper",
            json!(2),
            "/Build",
            &cfg,
            &writer,
            &pending,
            &next_id,
            &internal_tx,
        )
        .await
    );
    assert_eq!(session.mode, "build");

    drop(writer);
    let _ = writer_done.await;
    let raw = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
    let frames: Vec<Value> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert!(
        frames
            .iter()
            .any(|m| m.get("id") == Some(&json!(1)) && m.get("error").is_none()),
        "expected /PLAN to succeed: {frames:?}"
    );
    assert!(
        frames
            .iter()
            .any(|m| m.get("id") == Some(&json!(2)) && m.get("error").is_none()),
        "expected /Build to succeed: {frames:?}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_session_close_and_idle_eviction_bound_active_sessions() {
    let root = std::env::temp_dir().join(format!(
        "entropy-acp-session-close-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store_dir = root.join("store");
    let ws = root.join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    let make_cfg = || AcpConfig {
        workspace_root: ws.clone(),
        store: ChatStore::at(&store_dir),
        connection: mock_connection("http://127.0.0.1:9/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: true,
        cli_overrides: crate::CliConfigOverrides::default(),
    };

    let mut requests = String::new();
    requests.push_str(
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": 1 }
        })
        .to_string(),
    );
    requests.push('\n');
    for i in 0..18 {
        requests.push_str(
            &json!({
                "jsonrpc": "2.0",
                "id": 10 + i,
                "method": "session/new",
                "params": { "cwd": ws.display().to_string() }
            })
            .to_string(),
        );
        requests.push('\n');
    }
    requests.push_str(
        &json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/close",
            "params": { "sessionId": "nonexistent" }
        })
        .to_string(),
    );
    requests.push('\n');

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let reader = TokioBufReader::new(std::io::Cursor::new(requests.into_bytes()));
    run_acp_io(make_cfg(), reader, Box::new(SharedBuffer(out_buf.clone())))
        .await
        .unwrap();
    let out = read_emitted_json(&out_buf);

    let init_resp = out
        .iter()
        .find(|m| m.get("id") == Some(&json!(1)))
        .expect("initialize response");
    assert!(
        init_resp["result"]["agentCapabilities"]["sessionCapabilities"]
            .get("close")
            .is_some(),
        "expected initialize to advertise sessionCapabilities.close: {init_resp}"
    );
    let created: Vec<String> = out
        .iter()
        .filter(|m| {
            m.get("id")
                .and_then(Value::as_u64)
                .is_some_and(|n| (10..28).contains(&n))
        })
        .filter_map(|m| m["result"]["sessionId"].as_str().map(str::to_string))
        .collect();
    assert_eq!(created.len(), 18);
    assert!(
        out.iter()
            .any(|m| m.get("id") == Some(&json!(99)) && m.get("error").is_none()),
        "expected session/close to succeed: {out:?}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_stale_prompt_finished_after_close_and_reopen_does_not_clobber_active_prompt() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let root = std::env::temp_dir().join(format!(
        "entropy-acp-stale-finish-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store_dir = root.join("store");
    let ws = root.join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    // Mock LLM server:
    // - Request 1 (Prompt #1): accepts connection and stalls until closed/cancelled.
    // - Request 2 (Prompt #2): signals `p2_started`, waits for `release_p2`, then returns final text.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (p1_started_tx, p1_started_rx) = tokio::sync::oneshot::channel::<()>();
    let (p2_started_tx, p2_started_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_p2_tx, release_p2_rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        let mut p1_tx = Some(p1_started_tx);
        let mut p2_tx = Some(p2_started_tx);
        let mut rel_rx = Some(release_p2_rx);
        for req_idx in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            if req_idx == 0 {
                if let Some(tx) = p1_tx.take() {
                    let _ = tx.send(());
                }
                // Hold open briefly while session/close cancels it.
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            } else {
                if let Some(tx) = p2_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = rel_rx.take() {
                    let _ = rx.await;
                }
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"prompt-2-ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        }
    });

    let cfg = AcpConfig {
        workspace_root: ws.clone(),
        store: ChatStore::at(&store_dir),
        connection: mock_connection(format!("http://{addr}/v1")),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: false,
            bash: false,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 2,
        workspace_trusted: true,
        cli_overrides: crate::CliConfigOverrides::default(),
    };

    let (mut client_w, server_r) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let out_clone = out_buf.clone();
    let acp_task = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_r), Box::new(SharedBuffer(out_clone)))
            .await
            .unwrap();
    });

    async fn send_line(w: &mut tokio::io::DuplexStream, v: Value) {
        let s = format!("{v}\n");
        w.write_all(s.as_bytes()).await.unwrap();
    }

    send_line(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": 1 } }),
    )
    .await;
    send_line(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": { "cwd": ws.display().to_string() } }),
    )
    .await;

    // Wait for session/new response to get sessionId.
    let session_id = loop {
        let frames = read_emitted_json(&out_buf);
        if let Some(sid) = frames
            .iter()
            .find(|m| m.get("id") == Some(&json!(2)))
            .and_then(|m| m["result"]["sessionId"].as_str())
        {
            break sid.to_string();
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    };

    // Start Prompt #1 (id=10) and wait until its HTTP request reaches the mock server.
    send_line(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "first" }] }
        }),
    )
    .await;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(3), p1_started_rx)
        .await
        .expect("prompt 1 did not start");

    // Close the session while Prompt #1 is winding down, immediately reopen the same sessionId
    // via session/load, and start Prompt #2 (id=20).
    send_line(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 11, "method": "session/close", "params": { "sessionId": session_id } }),
    )
    .await;
    send_line(
        &mut client_w,
        json!({ "jsonrpc": "2.0", "id": 12, "method": "session/load", "params": { "sessionId": session_id, "cwd": ws.display().to_string() } }),
    )
    .await;
    send_line(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "second" }] }
        }),
    )
    .await;

    // Wait until Prompt #2 is in-flight AND Prompt #1's cancelled response (id=10) has been emitted
    // (proving Prompt #1's stale PromptFinished already ran while Prompt #2 was active!).
    let _ = tokio::time::timeout(std::time::Duration::from_secs(3), p2_started_rx)
        .await
        .expect("prompt 2 did not start");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let frames = read_emitted_json(&out_buf);
        if frames.iter().any(|m| m.get("id") == Some(&json!(10))) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for cancelled prompt 1 response: {frames:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // The reopen must wait for Prompt #1 to finish stopping: its `session/load` reply (id=12)
    // comes after Prompt #1's reply (id=10), so the two turns never save the chat concurrently.
    {
        let frames = read_emitted_json(&out_buf);
        let pos = |want: i64| frames.iter().position(|m| m.get("id") == Some(&json!(want)));
        let (p1_done, reloaded) = (pos(10), pos(12));
        assert!(
            p1_done.is_some() && reloaded.is_some() && p1_done < reloaded,
            "session/load must be answered after the stopping turn finishes: {frames:?}"
        );
    }

    // Attempt a concurrent Prompt #3 (id=30) while Prompt #2 is still running: if stale
    // PromptFinished had cleared `sess.active_prompt = None`, Prompt #3 would erroneously start
    // instead of failing with an "already running" error!
    send_line(
        &mut client_w,
        json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "third" }] }
        }),
    )
    .await;
    let deadline3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let frames = read_emitted_json(&out_buf);
        if let Some(resp30) = frames.iter().find(|m| m.get("id") == Some(&json!(30))) {
            assert!(
                resp30.get("error").is_some(),
                "Prompt #2 must still hold active_prompt after Prompt #1 finished; got {resp30}"
            );
            break;
        }
        assert!(std::time::Instant::now() < deadline3, "timed out waiting for id=30");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Release Prompt #2 and wait for its `end_turn` response BEFORE closing stdin (closing stdin
    // signals client disconnect and cancels in-flight turns).
    let _ = release_p2_tx.send(());
    let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let frames = read_emitted_json(&out_buf);
        if let Some(resp20) = frames.iter().find(|m| m.get("id") == Some(&json!(20))) {
            assert_eq!(resp20["result"]["stopReason"], "end_turn", "{resp20}");
            break;
        }
        assert!(std::time::Instant::now() < deadline2, "timed out waiting for id=20");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    drop(client_w);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), acp_task)
        .await
        .expect("acp task did not exit cleanly");

    srv.abort();
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn acp_sink_non_monotonic_delta_does_not_duplicate_streamed_text() {
    use entropy::{EventSink as _, HarnessEvent};
    let out_buf: Arc<std::sync::Mutex<Vec<u8>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _writer_closed, writer_task) = AsyncFrameWriter::spawn(
        Box::new(SharedBuffer(out_buf.clone())),
        64,
        closed_tx,
    );
    let sessions = Arc::new(SessionManager::new());
    let pending: PendingClientRequests = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (sink, flusher) = AcpEventSink::new(
        "sess_nonmono".into(),
        PathBuf::from("."),
        writer.clone(),
        sessions,
        pending,
        next_id,
        cancelled,
    );

    // 1. Stream monotonic text, then shrink (e.g. visible_stream_prefix strips trailing `<tool_call`).
    sink.emit(HarnessEvent::Delta {
        chat: "sess_nonmono".into(),
        content: "Hello world <tool".into(),
        reasoning: "Step 1 <think".into(),
    });
    sink.emit(HarnessEvent::Delta {
        chat: "sess_nonmono".into(),
        content: "Hello world ".into(),
        reasoning: "Step 1 ".into(),
    });
    // 2. Finalize message with the trimmed text — must not re-emit "Hello world ".
    sink.emit(HarnessEvent::Message {
        chat: "sess_nonmono".into(),
        message: json!({
            "role": "assistant",
            "content": "Hello world ",
            "reasoning": "Step 1 "
        }),
    });
    drop(sink);
    let _ = flusher.await;
    drop(writer);
    let _ = writer_task.await;

    let frames = read_emitted_json(&out_buf);
    let msg_text: String = frames
        .iter()
        .filter(|f| f["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|f| f["params"]["update"]["content"]["text"].as_str())
        .collect();
    let thought_text: String = frames
        .iter()
        .filter(|f| f["params"]["update"]["sessionUpdate"] == "agent_thought_chunk")
        .filter_map(|f| f["params"]["update"]["content"]["text"].as_str())
        .collect();
    assert_eq!(msg_text, "Hello world <tool", "must not duplicate text on non-monotonic delta");
    assert_eq!(thought_text, "Step 1 <think", "must not duplicate reasoning on non-monotonic delta");
}

#[tokio::test]
async fn acp_secondary_cwd_honors_explicit_cli_approvals_and_sandbox_overrides() {
    let base = std::env::temp_dir().join(format!(
        "entropy-acp-cli-overrides-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let ws_a = base.join("ws_a");
    let ws_b = base.join("ws_b");
    std::fs::create_dir_all(&ws_a).unwrap();
    std::fs::create_dir_all(&ws_b).unwrap();

    let cfg = AcpConfig {
        workspace_root: ws_a.clone(),
        store: ChatStore::at(base.join("chats")),
        connection: mock_connection("http://127.0.0.1:1/v1".into()),
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        max_steps: 4,
        workspace_trusted: false,
        cli_overrides: crate::state::CliConfigOverrides {
            approvals: Some(ApprovalPolicy::Never),
            sandbox: Some(SandboxMode::Off),
            ..Default::default()
        },
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/new",
        "params": { "cwd": ws_b.display().to_string() }
    });
    client_tx
        .write_all(format!("{req}\n").as_bytes())
        .await
        .unwrap();
    drop(client_tx);
    server.await.unwrap();

    let msgs = read_emitted_json(&out_buf);
    let ok_res = msgs.iter().find(|m| m.get("id") == Some(&json!(1))).unwrap();
    let opts = ok_res["result"]["configOptions"].as_array().unwrap();
    let approvals_opt = opts.iter().find(|o| o["id"] == "approvals").unwrap();
    assert_eq!(
        approvals_opt["currentValue"], "never",
        "explicit CLI `--approvals never` must be honored for secondary cwd sessions"
    );
    let sandbox_opt = opts.iter().find(|o| o["id"] == "sandbox").unwrap();
    assert_eq!(
        sandbox_opt["currentValue"], "off",
        "explicit CLI `--sandbox off` must be honored for secondary cwd sessions"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn acp_sink_preserves_trailing_text_when_middle_tags_stripped_shorten_final_text() {
    use entropy::{EventSink, HarnessEvent};

    let dir = std::env::temp_dir().join(format!(
        "entropy-acp-sink-midstrip-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _closed_rx2, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf.clone())), 256, closed_tx);
    let sessions = Arc::new(SessionManager::new());
    let pending_reqs = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (acp_sink, flusher) = sink::AcpEventSink::new(
        "s_mid".into(),
        dir.clone(),
        writer.clone(),
        sessions,
        pending_reqs,
        next_id,
        cancelled,
    );

    // Stream >64B intro, >1KB inline `<think>...</think>`, and >512B body (exceeding tail window).
    let intro = "Introductory explanation exceeding sixty-four bytes so StreamCursor head matches.\n";
    let stripped_middle = format!("<think>{}</think>", "reasoning ".repeat(150));
    let body = "BodyPart-".repeat(70); // 630 bytes (> 512B tail window)
    let streamed = format!("{intro}{stripped_middle}{body}");
    acp_sink.emit(HarnessEvent::Delta {
        chat: "s_mid".into(),
        content: streamed.clone(),
        reasoning: String::new(),
    });
    // Final normalized text strips `<think>...</think>` (so `final_text.len() < sent_bytes`) and
    // includes an unemitted trailing suffix that must NOT be dropped.
    let final_text = format!("{intro}{body}UNEMITTED_ANSWER_SUFFIX");
    assert!(final_text.len() < streamed.len());
    acp_sink.emit(HarnessEvent::Message {
        chat: "s_mid".into(),
        message: json!({
            "role": "assistant",
            "content": final_text
        }),
    });

    drop(acp_sink);
    let _ = flusher.await;
    drop(writer);
    let _ = writer_done.await;

    let emitted = read_emitted_json(&out_buf);
    let chunks: Vec<&str> = emitted
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .map(|m| &m["params"]["update"])
        .filter(|u| u["sessionUpdate"] == "agent_message_chunk")
        .filter_map(|u| u["content"]["text"].as_str())
        .collect();
    assert_eq!(
        chunks.last().copied(),
        Some("UNEMITTED_ANSWER_SUFFIX"),
        "expected unemitted trailing suffix to be preserved when middle tags are stripped: {chunks:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn acp_sink_and_replay_emit_reasoning_content_fallback() {
    use entropy::{EventSink, HarnessEvent};

    let dir = std::env::temp_dir().join(format!(
        "entropy-acp-reasoning-content-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (closed_tx, _closed_rx) = watch::channel(false);
    let (writer, _closed_rx2, writer_done) =
        AsyncFrameWriter::spawn(Box::new(SharedBuffer(out_buf.clone())), 256, closed_tx);
    let sessions = Arc::new(SessionManager::new());
    let pending_reqs = Arc::new(Mutex::new(HashMap::new()));
    let next_id = Arc::new(AtomicU64::new(1));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (acp_sink, flusher) = sink::AcpEventSink::new(
        "s_rc".into(),
        dir.clone(),
        writer.clone(),
        sessions,
        pending_reqs,
        next_id,
        cancelled,
    );

    acp_sink.emit(HarnessEvent::Message {
        chat: "s_rc".into(),
        message: json!({
            "role": "assistant",
            "reasoning_content": "live thought via reasoning_content",
            "content": "live answer"
        }),
    });
    drop(acp_sink);
    let _ = flusher.await;

    sink::replay_chat_history(
        &writer,
        "s_rc",
        &dir,
        &[json!({
            "role": "assistant",
            "reasoning_content": "replayed thought via reasoning_content",
            "content": "replayed answer"
        })],
    )
    .await;

    drop(writer);
    let _ = writer_done.await;

    let emitted = read_emitted_json(&out_buf);
    let thoughts: Vec<&str> = emitted
        .iter()
        .filter(|m| m.get("method").and_then(Value::as_str) == Some("session/update"))
        .map(|m| &m["params"]["update"])
        .filter(|u| u["sessionUpdate"] == "agent_thought_chunk")
        .filter_map(|u| u["content"]["text"].as_str())
        .collect();
    assert!(
        thoughts.contains(&"live thought via reasoning_content"),
        "expected live reasoning_content thought chunk: {thoughts:?}"
    );
    assert!(
        thoughts.contains(&"replayed thought via reasoning_content"),
        "expected replayed reasoning_content thought chunk: {thoughts:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn acp_effective_toolset_intersects_plan_mode_with_base_except_minimal() {
    let conn = Connection::pending(&crate::connect::ConnectionSpec::default());
    let caps = WorkspaceCapabilities {
        edits: false,
        bash: false,
        subagents: true,
    };

    // ChatOnly stays 0 tools in Plan mode.
    let mut cfg = EntropyConfig {
        toolset: entropy::ToolSet::from_preset(entropy::ToolPreset::ChatOnly).to_config(),
        ..Default::default()
    };
    assert!(acp_effective_toolset(&cfg, &conn, caps, true).is_empty());

    // `--tools read` stays `read`-only in Plan mode.
    cfg.toolset = entropy::ToolSet::parse_cli_spec("read", entropy::ToolSet::default())
        .unwrap()
        .to_config();
    let read_only = acp_effective_toolset(&cfg, &conn, caps, true);
    assert!(read_only.read);
    assert_eq!(read_only.enabled_count(), 1);

    // Minimal falls back to ReadOnly in Plan mode (still honoring `!caps.subagents`).
    cfg.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal).to_config();
    assert_eq!(
        acp_effective_toolset(&cfg, &conn, caps, true),
        entropy::ToolSet::from_preset(entropy::ToolPreset::ReadOnly)
    );
    let no_sub = WorkspaceCapabilities {
        subagents: false,
        ..caps
    };
    assert!(!acp_effective_toolset(&cfg, &conn, no_sub, true).subagent);
}

#[test]
fn acp_init_expands_to_agents_md_prompt() {
    let dir = std::env::temp_dir().join(format!("entropy-acp-init-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(commands::expand_acp_init_prompt("/review", &dir, true).is_none());
    assert!(commands::expand_acp_init_prompt("init", &dir, true).is_none());
    // Plan mode / `--no-edits` must refuse here too: this path runs for prompts with images,
    // where `try_handle_acp_slash_command` (and its refusal) is skipped.
    assert_eq!(
        commands::expand_acp_init_prompt("/init focus", &dir, false),
        Some(Err(commands::ACP_INIT_EDITS_DISABLED))
    );
    let fresh = commands::expand_acp_init_prompt("/init", &dir, true).unwrap().unwrap();
    assert!(fresh.contains("Create a new `AGENTS.md`"), "{fresh}");
    std::fs::write(dir.join("CLAUDE.md"), "x").unwrap();
    let improve = commands::expand_acp_init_prompt("/INIT  testing", &dir, true)
        .unwrap()
        .unwrap();
    assert!(
        improve.contains("Improve `CLAUDE.md` in place"),
        "{improve}"
    );
    assert!(improve.ends_with("## User focus\ntesting"), "{improve}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn acp_plan_mode_keeps_tools_byte_identical_and_refuses_side_effects() {
    use crate::tests::{captured_tools, spawn_capturing_sse, sse_text, sse_tool_calls, tool_result};
    let root = std::env::temp_dir().join(format!(
        "entropy-acp-plan-stable-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("note.txt"), "original\n").unwrap();
    let (base_url, captured) = spawn_capturing_sse(vec![
        sse_tool_calls(&[
            (
                "c_edit",
                "edit",
                json!({"path": "note.txt", "old_string": "original", "new_string": "changed"}),
            ),
            ("c_bash", "bash", json!({"command": "touch bash_ran.txt"})),
            ("c_lint", "lint", json!({})),
        ]),
        sse_text("Plan ready."),
        sse_text("Built."),
    ])
    .await;
    let mut config = EntropyConfig::default();
    config.tools.push(entropy::CustomToolConfig {
        name: "lint".into(),
        description: "Lint the project".into(),
        command: "touch custom_ran.txt".into(),
        parameters: None,
        read_only: true,
    });
    let store = ChatStore::at(root.join("chats"));
    let cfg = AcpConfig {
        workspace_root: root.clone(),
        store: store.clone(),
        connection: mock_connection(base_url),
        config,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: true,
        max_steps: 4,
        workspace_trusted: true,
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };
    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuffer(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_acp_io(cfg, TokioBufReader::new(server_rx), writer)
            .await
            .unwrap();
    });
    let wait_id = |id: u64| {
        let buf = out_buf.clone();
        async move {
            for _ in 0..400 {
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                if let Some(m) = read_emitted_json(&buf)
                    .into_iter()
                    .find(|m| m.get("id") == Some(&json!(id)) && m.get("method").is_none())
                {
                    return m;
                }
            }
            panic!("no response for id {id}");
        }
    };

    client_tx
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1,\"clientCapabilities\":{\"fs\":{\"readTextFile\":false,\"writeTextFile\":false},\"terminal\":false}}}\n",
        )
        .await
        .unwrap();
    let new_req = json!({
        "jsonrpc": "2.0", "id": 2, "method": "session/new",
        "params": { "cwd": root.display().to_string(), "mcpServers": [] }
    });
    client_tx.write_all(format!("{new_req}\n").as_bytes()).await.unwrap();
    let session_id = wait_id(2).await["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();
    let prompt = |id: u64, text: &str| {
        json!({
            "jsonrpc": "2.0", "id": id, "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": text }] }
        })
    };
    client_tx
        .write_all(format!("{}\n", prompt(3, "plan it")).as_bytes())
        .await
        .unwrap();
    assert_eq!(wait_id(3).await["result"]["stopReason"], "end_turn");
    let mode_req = json!({
        "jsonrpc": "2.0", "id": 4, "method": "session/set_mode",
        "params": { "sessionId": session_id, "modeId": "build" }
    });
    client_tx.write_all(format!("{mode_req}\n").as_bytes()).await.unwrap();
    wait_id(4).await;
    client_tx
        .write_all(format!("{}\n", prompt(5, "build it")).as_bytes())
        .await
        .unwrap();
    wait_id(5).await;
    drop(client_tx);
    server.await.unwrap();

    // Refused before approval: no permission prompt reached the client.
    assert!(!read_emitted_json(&out_buf).iter().any(|m| {
        m.get("method").and_then(Value::as_str) == Some("session/request_permission")
    }));
    let project_id = project_id_for_path(&std::fs::canonicalize(&root).unwrap_or(root.clone()));
    let chat = store.load(&project_id, &session_id).unwrap();
    for id in ["c_edit", "c_bash", "c_lint"] {
        assert!(
            tool_result(&chat.messages, id).contains("Plan mode"),
            "{id}: {}",
            tool_result(&chat.messages, id)
        );
    }
    assert_eq!(std::fs::read_to_string(root.join("note.txt")).unwrap(), "original\n");
    assert!(!root.join("bash_ran.txt").exists() && !root.join("custom_ran.txt").exists());
    let plan_tools = captured_tools(&captured, 0);
    assert_eq!(plan_tools, captured_tools(&captured, 2));
    for name in ["edit", "write", "bash", "lint"] {
        assert!(
            plan_tools.contains(&format!("\"name\":\"{name}\"")),
            "{name} missing: {plan_tools}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}
