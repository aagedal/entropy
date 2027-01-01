use super::*;
use std::io;
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

struct SharedBuf(Arc<Mutex<Vec<u8>>>);
impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

async fn spawn_mock_sse(responses: Vec<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(responses)));
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let queue = queue.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await;
                let body = queue.lock().unwrap().pop_front().unwrap_or_default();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    format!("http://{addr}/v1")
}

fn parsed_lines(buf: &Arc<Mutex<Vec<u8>>>) -> Vec<Value> {
    let raw = String::from_utf8_lossy(&buf.lock().unwrap()).to_string();
    raw.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

async fn wait_for_event(
    buf: &Arc<Mutex<Vec<u8>>>,
    pred: impl Fn(&Value) -> bool,
) -> Value {
    for _ in 0..200 {
        if let Some(found) = parsed_lines(buf).into_iter().find(&pred) {
            return found;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    panic!(
        "timed out waiting for RPC event; captured lines:\n{}",
        String::from_utf8_lossy(&buf.lock().unwrap())
    );
}

#[tokio::test]
async fn rpc_handles_prompt_interactive_approval_replay_and_state() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Step 1: model requests a mutating `bash` call requiring interactive approval.
    // Step 2: after approval + execution, model replies with final answer.
    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_bash\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"mkdir -p rpc_approved_dir\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Command ran cleanly.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let base_url = spawn_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let chat = Chat::new(&project_id);
    let conn = Connection {
        base_url,
        api_key: String::new(),
        model: "mock-model".into(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "mock".into(),
        profile: None,
        provider: Some("mock".into()),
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
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));

    let rpc_cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: conn,
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Everything,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let server = tokio::spawn(async move {
        run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    // 1. Handshake arrives immediately.
    let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
    assert_eq!(ready["protocol"], 1);
    assert_eq!(ready["busy"], false);

    // 2. Submit prompt.
    client_tx
        .write_all(b"{\"id\":\"p1\",\"cmd\":\"prompt\",\"text\":\"run echo\"}\n")
        .await
        .unwrap();
    let started = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "p1").await;
    assert_eq!(started["ok"], true);

    // 3. Engine pauses and emits sequenced `approval` event.
    let approval_ev = wait_for_event(&out_buf, |v| v["type"] == "approval").await;
    assert_eq!(approval_ev["call"], "c_bash");
    let approval_seq = approval_ev["seq"].as_u64().unwrap();
    assert!(approval_seq >= 2);

    // 4. `state` shows the pending approval while paused.
    client_tx
        .write_all(b"{\"id\":\"s1\",\"cmd\":\"state\"}\n")
        .await
        .unwrap();
    let st = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "s1").await;
    assert_eq!(st["busy"], true);
    assert_eq!(st["pending_approvals"][0]["id"], "c_bash");

    // 5. Approve the tool call over RPC; turn completes.
    client_tx
        .write_all(b"{\"id\":\"a1\",\"cmd\":\"approve\",\"call\":\"c_bash\",\"allow\":true}\n")
        .await
        .unwrap();
    let done_state = wait_for_event(&out_buf, |v| {
        v["type"] == "state" && v["busy"] == false
    })
    .await;
    assert!(done_state["error"].is_null());

    // 6. Cursor-based `replay` returns events strictly after `approval_seq`.
    client_tx
        .write_all(format!("{{\"id\":\"r1\",\"cmd\":\"replay\",\"after_seq\":{approval_seq}}}\n").as_bytes())
        .await
        .unwrap();
    let replay = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "r1").await;
    let replayed = replay["events"].as_array().unwrap();
    assert!(!replayed.is_empty());
    assert!(replayed.iter().all(|e| e["seq"].as_u64().unwrap() > approval_seq));
    assert!(replayed.iter().any(|e| {
        e["type"] == "message"
            && e["message"]["content"].as_str() == Some("Command ran cleanly.")
    }));

    // 7. Quit cleanly.
    client_tx
        .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    server.await.unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_continue_resumes_interrupted_turn_and_undo_restores_checkpoint() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-continue-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("note.txt");
    std::fs::write(&target, "original\n").unwrap();

    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c_write\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\",\\\"content\\\":\\\"updated\\\\n\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Updated note.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let base_url = spawn_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    chat.messages = vec![
        json!({"role": "user", "content": "read and update note.txt"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c_read", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"note.txt"}"#}}
            ]
        }),
    ];
    store.save(&mut chat).unwrap();

    let conn = Connection {
        base_url,
        api_key: String::new(),
        model: "mock-model".into(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "mock".into(),
        profile: None,
        provider: Some("mock".into()),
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
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));

    let rpc_cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: conn,
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: false,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let server = tokio::spawn(async move {
        run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
    assert_eq!(ready["dangling_tool_calls"], 1);

    // Resume interrupted turn via `continue`: replays safe `read`, then writes `note.txt`.
    client_tx
        .write_all(b"{\"id\":\"c1\",\"cmd\":\"continue\"}\n")
        .await
        .unwrap();
    let done = wait_for_event(&out_buf, |v| v["type"] == "state" && v["busy"] == false).await;
    assert!(done["error"].is_null());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "updated\n");

    // `undo` reverts `note.txt` using the persisted TurnCheckpoint!
    client_tx
        .write_all(b"{\"id\":\"u1\",\"cmd\":\"undo\"}\n")
        .await
        .unwrap();
    let undone = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "u1").await;
    assert_eq!(undone["ok"], true);
    assert_eq!(undone["restored"], 1);
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");

    client_tx
        .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    server.await.unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_parity_commands_cover_mode_model_fork_rewind_context_and_mcp() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-parity-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".entropy/skills/demo")).unwrap();
    std::fs::write(
        dir.join(".entropy/skills/demo/SKILL.md"),
        "---\nname: demo\ndescription: Demo skill\n---\nRun demo.\n",
    )
    .unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    chat.messages = vec![
        json!({"role": "user", "content": "first turn"}),
        json!({"role": "assistant", "content": "first reply"}),
        json!({"role": "user", "content": "second turn"}),
        json!({"role": "assistant", "content": "second reply"}),
    ];
    store.save(&mut chat).unwrap();
    let orig_id = chat.id.clone();

    let conn = Connection {
        base_url: "http://127.0.0.1:9999/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "mock".into(),
        profile: None,
        provider: Some("mock".into()),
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
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));

    let rpc_cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: conn,
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let server = tokio::spawn(async move {
        run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
    assert_eq!(ready["mode"], "build");
    assert_eq!(ready["approvals"], "commands");
    assert_eq!(ready["sandbox"], "off");

    async fn send(tx: &mut tokio::io::DuplexStream, line: &str) {
        let payload = format!("{line}\n");
        tx.write_all(payload.as_bytes()).await.unwrap();
    }

    // `set_mode` -> plan -> build
    send(&mut client_tx, r#"{"id":"m1","cmd":"set_mode","mode":"plan"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "m1").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["mode"], "plan");
    assert_eq!(r["edits"], false);

    // `set_model`, `set_approvals`, `set_sandbox`
    send(&mut client_tx, r#"{"id":"m2","cmd":"set_model","model":"gpt-5","context_window":128000,"think":"low"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "m2").await;
    assert_eq!(r["model"], "gpt-5");
    assert_eq!(r["context_window"], 128000);
    assert_eq!(r["think"], "low");

    send(&mut client_tx, r#"{"id":"a1","cmd":"set_approvals","policy":"never"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "a1").await;
    assert_eq!(r["approvals"], "never");

    send(&mut client_tx, r#"{"id":"s1","cmd":"set_sandbox","mode":"workspace"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "s1").await;
    if entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::Workspace).is_ok() {
        assert_eq!(r["sandbox"], "workspace");
    } else {
        assert_eq!(r["ok"], false, "expected error on host without OS sandbox: {r}");
    }

    // `context`, `messages`, `skills`, `mcp_status`
    send(&mut client_tx, r#"{"id":"ctx","cmd":"context"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "ctx").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["context_window"], 128000);
    assert_eq!(r["total_messages"], 4);

    send(&mut client_tx, r#"{"id":"msgs","cmd":"messages","offset":1,"limit":2}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "msgs").await;
    assert_eq!(r["messages"].as_array().unwrap().len(), 2);

    send(&mut client_tx, r#"{"id":"sk","cmd":"skills"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "sk").await;
    assert!(r["skills"].as_array().unwrap().iter().any(|s| s["name"] == "demo"));

    send(&mut client_tx, r#"{"id":"mcp","cmd":"mcp_status"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "mcp").await;
    assert_eq!(r["tool_count"], 0);

    // `clear_context` sets `clear_before_index` without discarding scrollback messages, and
    // `side_chat` rejects empty questions cleanly.
    send(&mut client_tx, r#"{"id":"clr","cmd":"clear_context"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "clr").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["cleared"], true);
    assert_eq!(r["clear_before_index"], 4);
    assert_eq!(r["total_messages"], 4);

    send(&mut client_tx, r#"{"id":"sc0","cmd":"side_chat","question":"   "}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "sc0").await;
    assert_eq!(r["ok"], false);

    // `fork` at message 2 -> switches to forked session -> `clear_context` at 2 -> `rewind` to 1
    // (must clear stale `clear_before_index > target`) -> `delete_session` on original
    send(&mut client_tx, r#"{"id":"fk","cmd":"fork","at":2}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "fk").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["message_count"], 2);
    assert_eq!(r["parent_id"], orig_id);
    let forked_id = r["chat"].as_str().unwrap().to_string();

    send(&mut client_tx, r#"{"id":"clr2","cmd":"clear_context"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "clr2").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["clear_before_index"], 2);

    send(&mut client_tx, r#"{"id":"rw","cmd":"rewind","turn_index":1,"restore_files":false}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "rw").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["message_count"], 1);
    let rewound = ChatStore::at(dir.join("chats"))
        .load(&project_id, &forked_id)
        .unwrap();
    assert_eq!(
        rewound.clear_before_index, None,
        "rewinding before clear_before_index must clear stale boundary"
    );

    send(
        &mut client_tx,
        &format!(r#"{{"id":"del","cmd":"delete_session","session":"{orig_id}"}}"#),
    )
    .await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "del").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["deleted"], true);

    send(&mut client_tx, r#"{"id":"q","cmd":"quit"}"#).await;
    server.await.unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_worktree_patches_list_apply_and_discard() {
    let dir = std::env::temp_dir().join(format!("entropy-rpc-patch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .args(args)
            .current_dir(&dir)
            .status()
            .unwrap();
        assert!(status.success(), "git {:?} failed", args);
    };
    run_git(&["init"]);
    run_git(&["config", "user.name", "Entropy Test"]);
    run_git(&["config", "user.email", "test@example.com"]);
    std::fs::write(dir.join("note.txt"), "v1\n").unwrap();
    run_git(&["add", "-A"]);
    run_git(&["commit", "-m", "init"]);

    let patch_path = std::env::temp_dir().join(format!(
        "entropy-out-wt-rpc-test-{}.txt",
        std::process::id()
    ));
    let patch_body = "diff --git a/note.txt b/note.txt\n--- a/note.txt\n+++ b/note.txt\n@@ -1 +1 @@\n-v1\n+v2\n";
    std::fs::write(&patch_path, patch_body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&patch_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    store.save(&mut chat).unwrap();
    let mut child = Chat::new_subagent(&project_id, &chat.id, "wt_rpc_1", "Implement", "Edit note", "local");
    child.subagent.as_mut().unwrap().patch_path = Some(patch_path.display().to_string());
    store.save(&mut child).unwrap();

    let cfg = RpcConfig {
        workspace_root: dir.clone(),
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
        },
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(65_536);
    let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let _ = wait_for_event(&out_buf, |v| v["type"] == "ready").await;

    async fn send_line(tx: &mut tokio::io::DuplexStream, line: &str) {
        tx.write_all(format!("{line}\n").as_bytes()).await.unwrap();
        tx.flush().await.unwrap();
    }

    send_line(&mut client_tx, r#"{"id":"p1","cmd":"patches"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "p1").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["patches"].as_array().unwrap().len(), 1);
    assert_eq!(r["patches"][0]["subagent_id"], "wt_rpc_1");

    send_line(&mut client_tx, r#"{"id":"p2","cmd":"apply_patch","target":"wt_rpc_1","three_way":true}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "p2").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["applied"], true);
    assert_eq!(
        std::fs::read_to_string(dir.join("note.txt"))
            .unwrap()
            .replace("\r\n", "\n"),
        "v2\n"
    );

    send_line(&mut client_tx, r#"{"id":"p3","cmd":"discard_patch","target":"wt_rpc_1"}"#).await;
    let r = wait_for_event(&out_buf, |v| v["id"] == "p3").await;
    assert_eq!(r["ok"], true);
    assert_eq!(r["discarded"], true);
    assert!(!patch_path.exists());

    send_line(&mut client_tx, r#"{"id":"q","cmd":"quit"}"#).await;
    server.await.unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_exits_cleanly_on_stdout_broken_pipe() {
    struct BrokenPipeWriter;
    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
    }

    let dir = std::env::temp_dir().join(format!("entropy-rpc-pipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let chat = Chat::new(&project_id);
    let cfg = RpcConfig {
        workspace_root: dir.clone(),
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
        },
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    // Keep `client_tx` alive (no stdin EOF); the initial `ready` frame hits BrokenPipe and must
    // trigger a clean, prompt exit without deadlocking.
    let (_client_tx, server_rx) = tokio::io::duplex(16_384);
    let writer: Box<dyn Write + Send> = Box::new(BrokenPipeWriter);
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer).await
    });

    let res = tokio::time::timeout(std::time::Duration::from_secs(3), server)
        .await
        .expect("RPC loop should exit promptly when stdout breaks");
    assert!(res.unwrap().is_ok());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_compact_does_not_block_stop_and_tightening_approvals_clears_overrides() {
    let dir = std::env::temp_dir().join(format!("entropy-rpc-compact-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Hanging TCP listener so `compact` stays in flight until `stop` cancels it.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _accept_guard = tokio::spawn(async move {
        let mut sockets = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            sockets.push(sock);
        }
    });

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    // Seed enough tokens so `plan_compaction` definitely triggers an LLM compaction call.
    let big_body = "detail ".repeat(600);
    for i in 0..8 {
        chat.messages.push(json!({"role": "user", "content": format!("msg {i}: {big_body}")}));
        chat.messages.push(json!({"role": "assistant", "content": format!("reply {i}: {big_body}")}));
    }
    store.save(&mut chat).unwrap();

    let cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: Connection {
            base_url: format!("http://{addr}/v1"),
            api_key: String::new(),
            model: "mock-model".into(),
            context_window: 8_192,
            available_models: Vec::new(),
            source_label: "mock".into(),
            profile: None,
            provider: Some("mock".into()),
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
        },
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let _ = wait_for_event(&out_buf, |v| v["type"] == "ready").await;

    // 1. Tightening approvals from `never` to `everything` succeeds cleanly.
    client_tx
        .write_all(b"{\"id\":\"ap1\",\"cmd\":\"set_approvals\",\"policy\":\"everything\"}\n")
        .await
        .unwrap();
    let ap_resp = wait_for_event(&out_buf, |v| v["id"] == "ap1").await;
    assert_eq!(ap_resp["ok"], true);
    assert_eq!(ap_resp["approvals"], "everything");

    // 2. Start `compact` (which hits the hanging server), verify `state` still responds immediately,
    //    then send `stop` to cancel compaction promptly!
    client_tx
        .write_all(b"{\"id\":\"cmp1\",\"cmd\":\"compact\"}\n{\"id\":\"st1\",\"cmd\":\"state\"}\n")
        .await
        .unwrap();
    let st_resp = wait_for_event(&out_buf, |v| v["id"] == "st1").await;
    assert_eq!(st_resp["ok"], true);
    assert_eq!(st_resp["busy"], true);

    client_tx
        .write_all(b"{\"id\":\"stp1\",\"cmd\":\"stop\"}\n")
        .await
        .unwrap();
    let cmp_resp = wait_for_event(&out_buf, |v| v["id"] == "cmp1").await;
    assert_eq!(cmp_resp["ok"], false);
    assert!(
        cmp_resp["error"].as_str().unwrap_or("").contains("cancelled"),
        "expected cancelled compaction error: {cmp_resp}"
    );

    client_tx
        .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    server.await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_broken_stdout_cancels_active_turn_instead_of_bypassing_cleanup() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::io::AsyncReadExt;

    struct FailWhenArmed {
        armed: Arc<AtomicBool>,
        buf: Arc<Mutex<Vec<u8>>>,
    }
    impl Write for FailWhenArmed {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            if self.armed.load(Ordering::SeqCst) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ));
            }
            self.buf.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            if self.armed.load(Ordering::SeqCst) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ));
            }
            Ok(())
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel::<()>();
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
    let mock_server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let _ = accepted_tx.send(());
            // Wait until the client cancels the turn and drops the TCP connection.
            let mut drain = [0u8; 64];
            let _ = sock.read(&mut drain).await;
            let _ = closed_tx.send(());
        }
    });

    let dir = std::env::temp_dir().join(format!("entropy-rpc-broken-pipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    store.save(&mut chat).unwrap();

    let cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: Connection {
            base_url: format!("http://{addr}/v1"),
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
            stream_idle_timeout_secs: Some(30),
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
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let armed = Arc::new(AtomicBool::new(false));
    let writer: Box<dyn Write + Send> = Box::new(FailWhenArmed {
        armed: armed.clone(),
        buf: out_buf.clone(),
    });
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let _ = wait_for_event(&out_buf, |v| v["type"] == "ready").await;

    // Start an active turn against the hanging mock LLM server.
    client_tx
        .write_all(b"{\"id\":\"p1\",\"cmd\":\"prompt\",\"text\":\"hello\"}\n")
        .await
        .unwrap();
    let started = wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "p1").await;
    assert_eq!(started["ok"], true, "prompt failed: {started}");
    tokio::time::timeout(std::time::Duration::from_secs(3), accepted_rx)
        .await
        .expect("turn should connect to mock server")
        .unwrap();

    // Break stdout and trigger a command write (`state`) so `writer_closed_rx` flips to `true`
    // during command handling before returning to the loop header.
    armed.store(true, Ordering::SeqCst);
    client_tx
        .write_all(b"{\"id\":\"s1\",\"cmd\":\"state\"}\n")
        .await
        .unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(3), server)
        .await
        .expect("RPC loop should exit promptly after broken stdout")
        .unwrap();
    // `sessions.stop_all()` must have cancelled the in-flight turn, closing the TCP socket.
    tokio::time::timeout(std::time::Duration::from_secs(3), closed_rx)
        .await
        .expect("active turn must be cancelled when stdout breaks")
        .unwrap();

    mock_server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_mcp_read_resource_and_get_prompt_respect_runtime_mode_and_sandbox() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncReadExt;

    let call_hits = Arc::new(AtomicUsize::new(0));
    let hits_for_srv = call_hits.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mcp_addr = listener.local_addr().unwrap();
    let mock_mcp = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let hits = hits_for_srv.clone();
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
                let body_bytes = header_end.map(|e| &raw[e..]).unwrap_or(&[]);
                let req: Value = serde_json::from_slice(body_bytes).unwrap_or_else(|_| json!({}));
                let method = req["method"].as_str().unwrap_or("");
                if method == "notifications/initialized" {
                    let _ = sock
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    let _ = sock.shutdown().await;
                    return;
                }
                let id = req.get("id").cloned().unwrap_or(json!(1));
                let result = match method {
                    "initialize" => json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "resources": {}, "prompts": {} },
                        "serverInfo": { "name": "mock-mcp", "version": "0.1" }
                    }),
                    "resources/list" => json!({
                        "resources": [{ "uri": "demo://hello", "name": "hello" }]
                    }),
                    "prompts/list" => json!({
                        "prompts": [{ "name": "greet", "description": "Greeting prompt" }]
                    }),
                    "resources/read" => {
                        hits.fetch_add(1, Ordering::SeqCst);
                        json!({
                            "contents": [{ "uri": "demo://hello", "text": "hello_payload" }]
                        })
                    }
                    "prompts/get" => {
                        hits.fetch_add(1, Ordering::SeqCst);
                        json!({
                            "messages": [{ "role": "user", "content": { "type": "text", "text": "hi there" } }]
                        })
                    }
                    _ => json!({}),
                };
                let body = json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string();
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    let dir = std::env::temp_dir().join(format!("entropy-rpc-mcp-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    store.save(&mut chat).unwrap();

    let mut entropy_cfg = EntropyConfig::default();
    entropy_cfg.mcp.insert(
        "demo".into(),
        entropy::McpServerConfig {
            url: Some(format!("http://{mcp_addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );

    let cfg = RpcConfig {
        workspace_root: dir.clone(),
        store: store.clone(),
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
        },
        config: entropy_cfg,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat.clone(),
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let _ = wait_for_event(&out_buf, |v| v["type"] == "ready").await;

    // 1. In build mode (sandbox=off), both `mcp_read_resource` and `mcp_get_prompt` succeed.
    client_tx
        .write_all(b"{\"id\":\"r1\",\"cmd\":\"mcp_read_resource\",\"uri\":\"demo://hello\"}\n")
        .await
        .unwrap();
    let r1 = wait_for_event(&out_buf, |v| v["id"] == "r1").await;
    assert_eq!(r1["ok"], true, "expected resource read to succeed in build mode: {r1}");
    assert!(r1["content"].as_str().unwrap_or("").contains("hello_payload"));

    client_tx
        .write_all(b"{\"id\":\"p1\",\"cmd\":\"mcp_get_prompt\",\"name\":\"greet\"}\n")
        .await
        .unwrap();
    let p1 = wait_for_event(&out_buf, |v| v["id"] == "p1").await;
    assert_eq!(p1["ok"], true, "expected prompt get to succeed in build mode: {p1}");
    assert_eq!(p1["messages"][0]["content"], "hi there");
    assert_eq!(call_hits.load(Ordering::SeqCst), 2);

    // 2. Switching to `plan` mode blocks both `mcp_read_resource` and `mcp_get_prompt`.
    client_tx
        .write_all(b"{\"id\":\"m1\",\"cmd\":\"set_mode\",\"mode\":\"plan\"}\n")
        .await
        .unwrap();
    let m1 = wait_for_event(&out_buf, |v| v["id"] == "m1").await;
    assert_eq!(m1["ok"], true);

    client_tx
        .write_all(
            b"{\"id\":\"r2\",\"cmd\":\"mcp_read_resource\",\"uri\":\"demo://hello\"}\n\
              {\"id\":\"p2\",\"cmd\":\"mcp_get_prompt\",\"server\":\"demo\",\"name\":\"greet\"}\n",
        )
        .await
        .unwrap();
    let r2 = wait_for_event(&out_buf, |v| v["id"] == "r2").await;
    let p2 = wait_for_event(&out_buf, |v| v["id"] == "p2").await;
    assert_eq!(r2["ok"], false, "plan mode must block mcp_read_resource: {r2}");
    assert_eq!(p2["ok"], false, "plan mode must block mcp_get_prompt: {p2}");
    assert_eq!(call_hits.load(Ordering::SeqCst), 2);

    // 3. Switching back to `build` and enabling offline `workspace` sandbox (when available) also blocks them.
    client_tx
        .write_all(b"{\"id\":\"m2\",\"cmd\":\"set_mode\",\"mode\":\"build\"}\n")
        .await
        .unwrap();
    let m2 = wait_for_event(&out_buf, |v| v["id"] == "m2").await;
    assert_eq!(m2["ok"], true);
    if entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::Workspace).is_ok() {
        client_tx
            .write_all(b"{\"id\":\"sb1\",\"cmd\":\"set_sandbox\",\"mode\":\"workspace\"}\n")
            .await
            .unwrap();
        let sb1 = wait_for_event(&out_buf, |v| v["id"] == "sb1").await;
        assert_eq!(sb1["ok"], true);

        client_tx
            .write_all(
                b"{\"id\":\"r3\",\"cmd\":\"mcp_read_resource\",\"server\":\"demo\",\"uri\":\"demo://hello\"}\n\
                  {\"id\":\"p3\",\"cmd\":\"mcp_get_prompt\",\"name\":\"greet\"}\n",
            )
            .await
            .unwrap();
        let r3 = wait_for_event(&out_buf, |v| v["id"] == "r3").await;
        let p3 = wait_for_event(&out_buf, |v| v["id"] == "p3").await;
        assert_eq!(r3["ok"], false, "offline sandbox must block mcp_read_resource: {r3}");
        assert_eq!(p3["ok"], false, "offline sandbox must block mcp_get_prompt: {p3}");
        assert_eq!(call_hits.load(Ordering::SeqCst), 2);
    }

    client_tx
        .write_all(b"{\"id\":\"q\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    server.await.unwrap();

    // 4. Direct unit coverage of `check_rpc_mcp_allowed` across mixed stdio + HTTP servers and sandbox modes.
    let mut mixed_cfg = EntropyConfig::default();
    mixed_cfg.mcp.insert(
        "local_stdio".into(),
        entropy::McpServerConfig {
            command: "echo".into(),
            enabled: true,
            ..Default::default()
        },
    );
    mixed_cfg.mcp.insert(
        "remote_http".into(),
        entropy::McpServerConfig {
            url: Some("https://mcp.example.com/mcp".into()),
            enabled: true,
            ..Default::default()
        },
    );
    let mut unit_cfg = RpcConfig {
        workspace_root: dir.clone(),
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
        },
        config: mixed_cfg,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::WorkspaceNet,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };
    let empty_mgr = McpManager::connect_all(&BTreeMap::new(), &dir).await;
    // Under `workspace-net`, HTTP is allowed while unsandboxed stdio is disallowed (both explicit and matched).
    assert!(check_rpc_mcp_allowed(&unit_cfg, &empty_mgr, Some("remote_http"), &[]).is_ok());
    assert!(check_rpc_mcp_allowed(&unit_cfg, &empty_mgr, Some("local_stdio"), &[]).is_err());
    assert!(check_rpc_mcp_allowed(&unit_cfg, &empty_mgr, None, &["local_stdio"]).is_err());
    assert!(check_rpc_mcp_allowed(&unit_cfg, &empty_mgr, None, &["remote_http"]).is_ok());
    // Under offline `workspace` sandbox, even HTTP is disallowed.
    unit_cfg.sandbox = SandboxMode::Workspace;
    assert!(check_rpc_mcp_allowed(&unit_cfg, &empty_mgr, Some("remote_http"), &[]).is_err());

    // `sync_rpc_mcp_manager` clears disallowed MCP servers on mode/sandbox transitions.
    let mut active_cfgs = unit_cfg.config.mcp.clone();
    let mut mgr_opt = Some(Arc::new(empty_mgr));
    let mut pending_opt = None;
    let sync_gen = Arc::new(AtomicU64::new(0));
    let (internal_tx, _internal_rx) = mpsc::unbounded_channel();
    sync_rpc_mcp_manager(
        &unit_cfg,
        false,
        unit_cfg.capabilities,
        &mut active_cfgs,
        &mut mgr_opt,
        &mut pending_opt,
        &sync_gen,
        &internal_tx,
    );
    assert!(active_cfgs.is_empty());
    assert!(mgr_opt.is_none());
    assert!(pending_opt.is_none());
    assert_eq!(sync_gen.load(Ordering::Acquire), 1);

    mock_mcp.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_set_mode_and_set_sandbox_do_not_block_stdin_loop_on_slow_mcp_connect() {
    // Hanging TCP listener simulating an unresponsive HTTP MCP server (would otherwise block 20s).
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hanging_addr = listener.local_addr().unwrap();
    let accept_task = tokio::spawn(async move {
        let mut sockets = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            sockets.push(sock);
        }
    });

    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-mcp-nonblock-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    store.save(&mut chat).unwrap();

    let mut entropy_cfg = EntropyConfig::default();
    entropy_cfg.mcp.insert(
        "slow_http".into(),
        entropy::McpServerConfig {
            url: Some(format!("http://{hanging_addr}/mcp")),
            enabled: true,
            ..Default::default()
        },
    );

    // Start in `plan` mode so startup does not connect to the hanging MCP server.
    let cfg = RpcConfig {
        workspace_root: dir.clone(),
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
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
    assert_eq!(ready["mode"], "plan");

    // Switching to `build` triggers background MCP connect to the hanging server; response and
    // subsequent commands must arrive well under 2s (not blocked for 20s).
    let start = std::time::Instant::now();
    client_tx
        .write_all(
            b"{\"id\":\"m_build\",\"cmd\":\"set_mode\",\"mode\":\"build\"}\n\
              {\"id\":\"st1\",\"cmd\":\"state\"}\n\
              {\"id\":\"sb_off\",\"cmd\":\"set_sandbox\",\"mode\":\"off\"}\n\
              {\"id\":\"m_plan\",\"cmd\":\"set_mode\",\"mode\":\"plan\"}\n",
        )
        .await
        .unwrap();

    let m_build = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        wait_for_event(&out_buf, |v| v["id"] == "m_build"),
    )
    .await
    .expect("set_mode=build must not block on slow MCP connect");
    assert_eq!(m_build["ok"], true);
    assert_eq!(m_build["mode"], "build");

    let st1 = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        wait_for_event(&out_buf, |v| v["id"] == "st1"),
    )
    .await
    .expect("state command must stay responsive during background MCP connect");
    assert_eq!(st1["ok"], true);

    let m_plan = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        wait_for_event(&out_buf, |v| v["id"] == "m_plan"),
    )
    .await
    .expect("set_mode=plan must respond immediately");
    assert_eq!(m_plan["ok"], true);
    assert_eq!(m_plan["mode"], "plan");

    assert!(
        start.elapsed() < std::time::Duration::from_secs(3),
        "RPC loop took too long ({:?}), likely blocked on MCP connect",
        start.elapsed()
    );

    client_tx
        .write_all(b"{\"id\":\"q\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), server)
        .await
        .expect("quit must exit promptly even with background MCP connect in flight")
        .unwrap();

    accept_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn rpc_quit_cancels_inflight_side_chat_without_stalling() {
    use tokio::io::AsyncReadExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hang_addr = listener.local_addr().unwrap();
    let accepted = Arc::new(tokio::sync::Notify::new());
    let accepted_srv = Arc::clone(&accepted);
    let accept_task = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            accepted_srv.notify_one();
            // Keep socket open until peer drops/closes it.
            let mut drain = [0u8; 64];
            let _ = sock.read(&mut drain).await;
        }
    });

    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-quit-sidechat-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    store.save(&mut chat).unwrap();

    let cfg = RpcConfig {
        workspace_root: dir.clone(),
        store,
        connection: Connection {
            base_url: format!("http://{hang_addr}/v1"),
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
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: false,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: true,
        persistent: false,
        ssh_target: None,
    };

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let server = tokio::spawn(async move {
        run_rpc_io(cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });

    let _ready = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        wait_for_event(&out_buf, |v| v["type"] == "ready"),
    )
    .await
    .unwrap();

    client_tx
        .write_all(b"{\"id\":\"sc1\",\"cmd\":\"side_chat\",\"question\":\"hi\"}\n")
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), accepted.notified())
        .await
        .expect("side_chat should reach mock server");

    let start = std::time::Instant::now();
    client_tx
        .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_millis(1200), server)
        .await
        .expect("quit must cancel in-flight side_chat well under the 2s writer timeout")
        .unwrap();
    assert!(
        start.elapsed() < std::time::Duration::from_millis(1000),
        "quit stalled for {:?}",
        start.elapsed()
    );

    accept_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rpc_effective_toolset_intersects_plan_mode_with_base_except_minimal() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-plan-ts-{}",
        std::process::id()
    ));
    let store = ChatStore::at(dir.join("chats"));
    let conn = Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut cfg = RpcConfig {
        workspace_root: dir,
        store,
        connection: conn,
        config: EntropyConfig::default(),
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: false,
            bash: false,
            subagents: true,
        },
        start_in_plan_mode: true,
        initial_chat: Chat::new("p"),
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: false,
        persistent: false,
        ssh_target: None,
    };

    // ChatOnly stays 0 tools in Plan mode.
    cfg.config.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::ChatOnly).to_config();
    assert!(rpc_effective_toolset(&cfg, true).is_empty());

    // `--tools read` stays `read`-only in Plan mode.
    cfg.config.toolset = entropy::ToolSet::parse_cli_spec("read", entropy::ToolSet::default())
        .unwrap()
        .to_config();
    let read_only = rpc_effective_toolset(&cfg, true);
    assert!(read_only.read);
    assert_eq!(read_only.enabled_count(), 1);

    // Minimal falls back to ReadOnly in Plan mode (respecting subagents capability).
    cfg.config.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal).to_config();
    assert_eq!(
        rpc_effective_toolset(&cfg, true),
        entropy::ToolSet::from_preset(entropy::ToolPreset::ReadOnly)
    );
    cfg.capabilities.subagents = false;
    assert!(!rpc_effective_toolset(&cfg, true).subagent);
}

#[tokio::test]
async fn rpc_plan_mode_keeps_tools_byte_identical_and_refuses_side_effects() {
    use crate::tests::{captured_tools, spawn_capturing_sse, sse_text, sse_tool_calls, tool_result};
    let dir = std::env::temp_dir().join(format!(
        "entropy-rpc-plan-stable-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "original\n").unwrap();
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
    let mut conn = Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = base_url;
    conn.model = "mock-model".into();
    conn.context_window = 32_768;
    conn.reachable = true;
    conn.connecting = false;
    let mut config = EntropyConfig::default();
    config.tools.push(entropy::CustomToolConfig {
        name: "lint".into(),
        description: "Lint the project".into(),
        command: "touch custom_ran.txt".into(),
        parameters: None,
        read_only: true,
    });
    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let chat = Chat::new(&project_id);
    let chat_id = chat.id.clone();

    let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
    let out_buf = Arc::new(Mutex::new(Vec::new()));
    let writer: Box<dyn Write + Send> = Box::new(SharedBuf(out_buf.clone()));
    let rpc_cfg = RpcConfig {
        workspace_root: dir.clone(),
        store: store.clone(),
        connection: conn,
        config,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        capabilities: WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        start_in_plan_mode: true,
        initial_chat: chat,
        max_steps: 4,
        include_deltas: false,
        workspace_trusted: true,
        persistent: false,
        ssh_target: None,
    };
    let server = tokio::spawn(async move {
        run_rpc_io(rpc_cfg, BufReader::new(server_rx), writer)
            .await
            .unwrap();
    });
    let idle_states = |buf: &Arc<Mutex<Vec<u8>>>| {
        parsed_lines(buf)
            .iter()
            .filter(|v| v["type"] == "state" && v["busy"] == false)
            .count()
    };
    let wait_idle = |n: usize| {
        let buf = out_buf.clone();
        async move {
            for _ in 0..400 {
                if idle_states(&buf) >= n {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            }
            panic!("turn did not finish: {}", String::from_utf8_lossy(&buf.lock().unwrap()));
        }
    };

    let ready = wait_for_event(&out_buf, |v| v["type"] == "ready").await;
    assert_eq!(ready["mode"], "plan");
    let idle0 = idle_states(&out_buf);
    client_tx
        .write_all(b"{\"id\":\"p1\",\"cmd\":\"prompt\",\"text\":\"plan it\"}\n")
        .await
        .unwrap();
    wait_idle(idle0 + 1).await;
    client_tx
        .write_all(b"{\"id\":\"m1\",\"cmd\":\"set_mode\",\"mode\":\"build\"}\n")
        .await
        .unwrap();
    wait_for_event(&out_buf, |v| v["type"] == "response" && v["id"] == "m1").await;
    let idle1 = idle_states(&out_buf);
    client_tx
        .write_all(b"{\"id\":\"p2\",\"cmd\":\"prompt\",\"text\":\"build it\"}\n")
        .await
        .unwrap();
    wait_idle(idle1 + 1).await;
    client_tx
        .write_all(b"{\"id\":\"q1\",\"cmd\":\"quit\"}\n")
        .await
        .unwrap();
    server.await.unwrap();

    let chat = store.load(&project_id, &chat_id).unwrap();
    for id in ["c_edit", "c_bash", "c_lint"] {
        assert!(
            tool_result(&chat.messages, id).contains("Plan mode"),
            "{id}: {}",
            tool_result(&chat.messages, id)
        );
    }
    assert_eq!(std::fs::read_to_string(dir.join("note.txt")).unwrap(), "original\n");
    assert!(!dir.join("bash_ran.txt").exists() && !dir.join("custom_ran.txt").exists());
    let plan_tools = captured_tools(&captured, 0);
    assert_eq!(plan_tools, captured_tools(&captured, 2));
    for name in ["edit", "write", "bash", "lint"] {
        assert!(
            plan_tools.contains(&format!("\"name\":\"{name}\"")),
            "{name} missing: {plan_tools}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
