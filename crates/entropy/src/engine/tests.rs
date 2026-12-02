use super::*;
use super::sse::*;
use super::turn::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use serde_json::{Value, json};
use tokio::sync::watch;
use crate::chat::{Chat, ChatStore};
use crate::hooks::HookEvent;
use crate::tools::{OutputCallback, Workspace};

#[test]
fn assembles_streamed_tool_calls_and_usage() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    for delta in [
        json!({"reasoning_content": "Look first."}),
        json!({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read", "arguments": "{\"pa"}}]}),
        json!({"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"x\"}"}}]}),
        json!({"tool_calls": [{"index": 1, "id": "b", "function": {"name": "bash", "arguments": "{}"}}]}),
        json!({"content": "Done."}),
    ] {
        read_delta(&delta, &mut reply, &mut calls);
    }
    assert_eq!((reply.content.as_str(), reply.reasoning.as_str()), ("Done.", "Look first."));
    assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("read", "{\"path\": \"x\"}"));
    assert_eq!(calls[1].id, "b");

    let usage_event = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":300,\"total_tokens\":1500}}";
    consume_sse_event(usage_event, &mut reply, &mut calls).unwrap();
    assert_eq!(reply.usage.unwrap().total_tokens, 1500);
}

#[test]
fn steering_and_follow_up_deliver_messages_into_running_turn() {
    let mgr = SessionManager::new();
    assert!(!mgr.steer("c1", json!({"role": "user", "content": "nope"})));
    assert!(!mgr.follow_up("c1", json!({"role": "user", "content": "nope"})));
    let (_stop, mut steer_rx, mut follow_up_rx) = mgr.begin_turn("c1", "p1").unwrap();
    assert!(mgr.steer("c1", json!({"role": "user", "content": "focus on tests"})));
    assert!(mgr.follow_up("c1", json!({"role": "user", "content": "then format"})));
    let msg = steer_rx.try_recv().unwrap();
    assert_eq!(msg["content"], "focus on tests");
    let fu = follow_up_rx.try_recv().unwrap();
    assert_eq!(fu["content"], "then format");

    // Per-subagent cancel token fires independently.
    let sub_rx = mgr.register_subagent_cancel("sub_1");
    assert!(!*sub_rx.borrow());
    assert!(mgr.cancel_subagent("sub_1"));
    assert!(*sub_rx.borrow());
    mgr.unregister_subagent_cancel("sub_1");
    assert!(!mgr.cancel_subagent("sub_1"));

    mgr.end_turn("c1");
}

#[test]
fn doom_loop_guard_nudges_on_third_identical_call() {
    let mut guard = DoomLoopGuard::default();
    assert!(guard.record("edit", r#"{"path": "a.rs"}"#, "Error: miss").is_none());
    assert!(guard.record("edit", r#"{"path":"a.rs"}"#, "Error: miss").is_none());
    let nudge = guard.record("edit", r#"{"path":"a.rs"}"#, "Error: miss");
    assert!(nudge.is_some());
    assert!(nudge.unwrap().contains("3× in a row"));
    // Changing args resets streak.
    assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_none());
    assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_none());
    assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_some());
}

struct NoopSink;
impl EventSink for NoopSink {
    fn emit(&self, _event: HarnessEvent) {}
}

struct SlowSubagent {
    active: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
}

impl SubagentHandler for SlowSubagent {
    fn run(
        &self,
        _chat_id: String,
        call: ToolCall,
        _cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        Box::pin(async move {
            let cur = self.active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            self.peak.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(60)).await;
            self.active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            format!("sub-result:{}", call.id)
        })
    }
}

async fn spawn_engine_mock_sse(responses: Vec<String>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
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
    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn readonly_batch_executes_concurrently_in_deterministic_order() {
    let dir = std::env::temp_dir().join(format!("entropy-par-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"description\\\":\\\"s1\\\",\\\"prompt\\\":\\\"p1\\\"}\"}},",
        "{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}},",
        "{\"index\":2,\"id\":\"c3\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"description\\\":\\\"s2\\\",\\\"prompt\\\":\\\"p2\\\"}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"All done.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let sub = Arc::new(SlowSubagent {
        active: active.clone(),
        peak: peak.clone(),
    });

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "check"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: false,
        subagents: Some(sub),
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 10,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    // Both subagents ran concurrently!
    assert!(peak.load(std::sync::atomic::Ordering::SeqCst) >= 2);
    // Tool responses preserved exact deterministic call order: c1, c2, c3.
    let tool_ids: Vec<&str> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .filter_map(|m| m["tool_call_id"].as_str())
        .collect();
    assert_eq!(tool_ids, vec!["c1", "c2", "c3"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn mid_batch_steer_skips_remaining_calls_and_followup_waits_for_empty_calls() {
    let dir = std::env::temp_dir().join(format!("entropy-steer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("f.txt"), "hello\n").unwrap();

    // Step 1 issues two mutating write calls; steer is injected right before batch starts
    // so both calls are skipped, and follow-up waits until step 2 finishes with empty calls!
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"w1\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"one.txt\\\",\\\"content\\\":\\\"1\\\"}\"}},",
        "{\"index\":1,\"id\":\"w2\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"two.txt\\\",\\\"content\\\":\\\"2\\\"}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Acknowledged steer.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"Handled follow-up.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "write two files"}));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    // Queue a follow-up right away; it must NOT fire until reply.calls is empty!
    sessions.follow_up(&chat.id, json!({"role": "user", "content": "follow up task"}));

    // Use a custom tool provider that triggers a steer on call #1 so call #2 is skipped mid-batch!
    struct SteerInjectingTool {
        sessions: Arc<SessionManager>,
        chat_id: String,
    }
    impl ToolProvider for SteerInjectingTool {
        fn definitions(&self) -> Vec<Value> {
            vec![]
        }
        fn handles(&self, name: &str) -> bool {
            name == "write"
        }
        fn needs_approval(&self, _name: &str, policy: ApprovalPolicy) -> bool {
            policy != ApprovalPolicy::Never
        }
        fn run(
            &self,
            _name: &str,
            arguments: &str,
            _cancel: watch::Receiver<bool>,
            _on_output: Option<OutputCallback>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            let args = arguments.to_string();
            Box::pin(async move {
                if args.contains("one.txt") {
                    self.sessions.steer(
                        &self.chat_id,
                        json!({"role": "user", "content": "stop writing, pivot now"}),
                    );
                }
                format!("ran:{args}")
            })
        }
    }

    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: false,
        subagents: None,
        extra_tools: vec![Arc::new(SteerInjectingTool {
            sessions: sessions.clone(),
            chat_id: chat.id.clone(),
        })],
        hooks: None,
        max_steps: 10,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    // Call w1 ran, call w2 was skipped due to mid-batch steer!
    let w1 = chat.messages.iter().find(|m| m["tool_call_id"] == "w1").unwrap();
    let w2 = chat.messages.iter().find(|m| m["tool_call_id"] == "w2").unwrap();
    assert!(w1["content"].as_str().unwrap().starts_with("ran:"));
    assert!(w2["content"].as_str().unwrap().contains("Skipped: the user sent a new steering message"));

    // Follow-up appeared AFTER "Acknowledged steer." and was answered with "Handled follow-up."
    let idx_ack = chat
        .messages
        .iter()
        .position(|m| m["content"] == "Acknowledged steer.")
        .unwrap();
    let idx_fu = chat
        .messages
        .iter()
        .position(|m| m["content"] == "follow up task")
        .unwrap();
    let idx_fu_reply = chat
        .messages
        .iter()
        .position(|m| m["content"] == "Handled follow-up.")
        .unwrap();
    assert!(idx_ack < idx_fu && idx_fu < idx_fu_reply);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn approval_policy_matches_tool_kinds() {
    assert!(ApprovalPolicy::Commands.asks("bash") && !ApprovalPolicy::Commands.asks("edit"));
    assert!(ApprovalPolicy::Everything.asks("write") && !ApprovalPolicy::Everything.asks("grep"));
    assert!(!ApprovalPolicy::Never.asks("bash"));
}

#[test]
fn sse_byte_buffer_preserves_split_utf8() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"café — done\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}";
    let mut buffer = Vec::new();
    for chunk in stream.as_bytes().chunks(3) {
        buffer.extend_from_slice(chunk);
        while let Some((start, end)) = find_sse_event_end(&buffer) {
            let event: Vec<u8> = buffer.drain(..end).collect();
            consume_sse_event(&event[..start], &mut reply, &mut calls).unwrap();
        }
    }
    if !buffer.is_empty() {
        consume_sse_event(&buffer, &mut reply, &mut calls).unwrap();
    }
    assert_eq!(reply.content, "café — done!");
}

#[test]
fn captures_cached_tokens_from_openai_and_llamacpp_timings() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let openai_ev = br#"data: {"choices":[],"usage":{"prompt_tokens":2000,"completion_tokens":100,"total_tokens":2100,"prompt_tokens_details":{"cached_tokens":1600}}}"#;
    consume_sse_event(openai_ev, &mut reply, &mut calls).unwrap();
    let u = reply.usage.unwrap();
    assert_eq!(u.cached_tokens, 1600);
    assert_eq!(u.cache_hit_percent(), Some(80));

    let mut llama_reply = StreamReply::default();
    let llama_ev = br#"data: {"choices":[],"timings":{"cache_n":900,"prompt_n":100,"predicted_n":40}}"#;
    consume_sse_event(llama_ev, &mut llama_reply, &mut calls).unwrap();
    let lu = llama_reply.usage.unwrap();
    assert_eq!(lu.prompt_tokens, 1000);
    assert_eq!(lu.cached_tokens, 900);
    assert_eq!(lu.cache_hit_percent(), Some(90));
}

#[tokio::test]
async fn recovers_from_server_context_overflow_and_persists_prune_state() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!("entropy-overflow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_bodies = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_clone = captured_bodies.clone();
    tokio::spawn(async move {
        for attempt in 0..2 {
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
            if let Some(end) = header_end {
                let body = String::from_utf8_lossy(&raw[end..]).into_owned();
                captured_clone.lock().unwrap().push(body);
            }
            let http = if attempt == 0 {
                let body = r#"{"error":{"message":"request exceeds the available context size (n_ctx=8192)"}}"#;
                format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered after pruning.\"}}]}\n\ndata: [DONE]\n\n";
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            };
            let _ = sock.write_all(http.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "inspect"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "t1", "content": "big line\n".repeat(400)}),
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
        json!({"role": "tool", "tool_call_id": "t2", "content": "recent small"}),
        json!({"role": "user", "content": "continue"}),
    ];
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store: store.clone(),
        endpoint: ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "local",
            65_536,
        ),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: false,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 5,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Recovered after pruning.")
    );
    // PruneState persisted on `chat` and on disk so the next turn reuses the pruned prefix!
    assert_eq!(chat.prune_state.pruned_count(), 1);
    let reloaded = store.load("p1", &chat.id).unwrap();
    assert_eq!(reloaded.prune_state.pruned_count(), 1);
    assert_eq!(reloaded.prune_state.epoch, 1);

    let bodies = captured_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[1].contains("Earlier tool output pruned"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn headless_mode_auto_allows_safe_commands_declines_prompted_and_blocks_dangerous() {
    let dir = std::env::temp_dir().join(format!("entropy-headless-auth-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"b1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo safe_ok\\\"}\"}},",
        "{\"index\":1,\"id\":\"b2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"touch should_not_exist.txt\\\"}\"}},",
        "{\"index\":2,\"id\":\"b3\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf /\\\"}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Finished.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "run checks"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner = Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Commands,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 5,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let b1 = chat.messages.iter().find(|m| m["tool_call_id"] == "b1").unwrap()["content"].as_str().unwrap();
    let b2 = chat.messages.iter().find(|m| m["tool_call_id"] == "b2").unwrap()["content"].as_str().unwrap();
    let b3 = chat.messages.iter().find(|m| m["tool_call_id"] == "b3").unwrap()["content"].as_str().unwrap();
    assert!(b1.contains("safe_ok"), "expected safe command to run, got: {b1}");
    assert!(b2.contains("interactive approval is required in headless mode"), "got: {b2}");
    assert!(b3.contains("Blocked by safety rule"), "got: {b3}");
    assert!(!dir.join("should_not_exist.txt").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn batches_post_edit_check_across_contiguous_edits_and_runs_lifecycle_hooks() {
    let dir = std::env::temp_dir().join(format!("entropy-batch-hooks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "a1\n").unwrap();
    std::fs::write(dir.join("b.txt"), "b1\n").unwrap();
    let check_log = dir.join("check_runs.txt");
    let turn_log = dir.join("turn_done.txt");

    // Step 1 issues TWO contiguous edits (`a.txt` and `b.txt`) + one blocked `bash` call.
    // Step 2 edits `a.txt` again AFTER the `post-edit` formatter hook modified it (verifying
    // `refresh_tracked_paths` prevents false stale-file errors!).
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"e1\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"a1\\\",\\\"new_string\\\":\\\"a2\\\"}\"}},",
        "{\"index\":1,\"id\":\"e2\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"b.txt\\\",\\\"old_string\\\":\\\"b1\\\",\\\"new_string\\\":\\\"b2\\\"}\"}},",
        "{\"index\":2,\"id\":\"x1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo blocked\\\"}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"e3\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"formatted\\\",\\\"new_string\\\":\\\"final\\\"}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"All edits verified.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "edit two files"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> = Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap()
    .with_read_tracker(sessions.file_tracker())
    .with_post_edit_check(
        format!("echo check >> \"{}\"", check_log.display()),
        Duration::from_secs(5),
    );

    let hooks = HookRunner::new(
        vec![
            crate::hooks::HookConfig {
                event: HookEvent::PreTool,
                command: "echo no bash allowed && exit 1".into(),
                tools: vec!["bash".into()],
                timeout_secs: Some(5),
                enabled: true,
            },
            // Auto-formatter simulation: appends `formatted` to edited file.
            crate::hooks::HookConfig {
                event: HookEvent::PostEdit,
                command: "echo formatted >> {{path}}".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            },
            crate::hooks::HookConfig {
                event: HookEvent::PostTurn,
                command: format!("echo done > \"{}\"", turn_log.display()),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            },
        ],
        runner,
    );

    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: Some(hooks),
        max_steps: 5,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    // `post_edit_check` ran ONCE for the 2-edit batch in step 1, and ONCE for step 2 = 2 total (not 3!).
    let checks = std::fs::read_to_string(&check_log).unwrap();
    assert_eq!(checks.lines().count(), 2, "expected 2 batched checks, got:\n{checks}");

    // `pre-tool` hook blocked `bash`.
    let x1 = chat.messages.iter().find(|m| m["tool_call_id"] == "x1").unwrap()["content"].as_str().unwrap();
    assert!(x1.contains("Blocked by hook") && x1.contains("no bash allowed"), "got: {x1}");

    // Step 2 edit succeeded on `a.txt` right after `post-edit` formatter mutated it!
    let e3 = chat.messages.iter().find(|m| m["tool_call_id"] == "e3").unwrap()["content"].as_str().unwrap();
    assert!(e3.starts_with("Edited a.txt"), "expected edit after formatter to succeed, got: {e3}");

    // `post-turn` hook ran when the turn finished.
    assert_eq!(std::fs::read_to_string(&turn_log).unwrap().trim(), "done");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn auto_compaction_resets_stale_reported_tokens_and_tracks_files() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!("entropy-compact-reset-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
    std::fs::write(dir.join("b.txt"), "beta\n").unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let compaction_calls = Arc::new(AtomicUsize::new(0));
    let compaction_calls_srv = compaction_calls.clone();

    tokio::spawn(async move {
        let mut stream_step = 0usize;
        loop {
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
            let body_str = header_end
                .map(|e| String::from_utf8_lossy(&raw[e..]).to_string())
                .unwrap_or_default();
            let req_json: Value = serde_json::from_str(&body_str).unwrap_or_default();
            let is_stream = req_json["stream"].as_bool().unwrap_or(false);

            let http = if !is_stream {
                compaction_calls_srv.fetch_add(1, Ordering::SeqCst);
                let json_body = r#"{"choices":[{"message":{"content":"Compacted summary of earlier work."}}]}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    json_body.len(),
                    json_body
                )
            } else {
                stream_step += 1;
                let sse = match stream_step {
                    1 => concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
                        "{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}",
                        "]}}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6600,\"completion_tokens\":200,\"total_tokens\":6800}}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    2 => concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
                        "{\"index\":0,\"id\":\"r2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"b.txt\\\"}\"}}",
                        "]}}]}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    _ => "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n",
                };
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                )
            };
            let _ = sock.write_all(http.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "Inspect notes and edit app.rs"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "h1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"notes.txt"}"#}},
                {"id": "h2", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"app.rs","old_text":"a","new_text":"b"}"#}}
            ]
        }),
        json!({"role": "tool", "tool_call_id": "h1", "content": "notes content"}),
        json!({"role": "tool", "tool_call_id": "h2", "content": "Edited app.rs"}),
        json!({"role": "assistant", "content": "Updated app.rs."}),
        json!({"role": "user", "content": "Now inspect a.txt and b.txt"}),
    ];
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        false,
    )
    .unwrap();

    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "local-12b",
            8_000,
        ),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 5,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(
        compaction_calls.load(Ordering::SeqCst),
        1,
        "expected exactly 1 compaction (stale reported tokens must be cleared after compacting)"
    );
    let comp = chat.compaction.as_ref().expect("expected compaction checkpoint");
    assert_eq!(comp.modified_files, vec!["app.rs"]);
    assert_eq!(comp.read_files, vec!["notes.txt"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn captures_openai_finish_reason_variants_and_preserves_across_usage_chunk() {
    for (raw, expected) in [
        ("stop", StopReason::Stop),
        ("tool_calls", StopReason::ToolCalls),
        ("length", StopReason::Length),
        ("content_filter", StopReason::Other("content_filter".into())),
    ] {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let finish_ev = format!(
            r#"data: {{"choices":[{{"index":0,"delta":{{}},"finish_reason":"{raw}"}}]}}"#
        );
        consume_sse_event(finish_ev.as_bytes(), &mut reply, &mut calls).unwrap();
        assert_eq!(reply.stop_reason, Some(expected.clone()));
        // Trailing usage chunk with empty choices must not clear stop_reason.
        consume_sse_event(
            br#"data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}}"#,
            &mut reply,
            &mut calls,
        )
        .unwrap();
        assert_eq!(reply.stop_reason, Some(expected));
    }
}

async fn spawn_engine_mock_sse_at(
    path: &str,
    responses: Vec<String>,
) -> (String, Arc<Mutex<Vec<String>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_srv = captured.clone();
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
            if let Some(end) = header_end {
                captured_srv
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&raw[end..]).into_owned());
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
    (format!("http://{addr}{path}"), captured)
}

#[tokio::test]
async fn recovers_from_truncated_tool_call_across_all_three_wire_formats() {
    let cases: Vec<(&str, &str, Vec<String>)> = vec![
        (
            "openai",
            "/v1/chat/completions",
            vec![
                concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
                    "{\"index\":0,\"id\":\"e_trunc\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"cut off\"}}",
                    "]},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
                    "{\"index\":0,\"id\":\"e_ok\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}",
                    "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
                )
                .to_string(),
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Patched a.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
            ],
        ),
        (
            "anthropic",
            "/v1/messages",
            vec![
                concat!(
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":50}}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_trunc\",\"name\":\"edit\",\"input\":{}}}\n\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"new_string\\\":\\\"cut\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":200}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":90}}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_ok\",\"name\":\"edit\",\"input\":{}}}\n\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":40}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":120}}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Patched a.txt.\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":10}}\n\n"
                )
                .to_string(),
            ],
        ),
        (
            "responses",
            "/v1/responses",
            vec![
                concat!(
                    "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"fc_trunc\",\"name\":\"edit\",\"arguments\":\"\"}}\n\n",
                    "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"new_string\\\":\\\"cut\"}\n\n",
                    "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":60,\"output_tokens\":180,\"total_tokens\":240}}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"fc_ok\",\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}\n\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":100,\"output_tokens\":40,\"total_tokens\":140}}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Patched a.txt.\"}\n\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":130,\"output_tokens\":12,\"total_tokens\":142}}}\n\n"
                )
                .to_string(),
            ],
        ),
    ];

    for (label, path, responses) in cases {
        let dir = std::env::temp_dir().join(format!(
            "entropy-trunc-tool-{label}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "hello\n").unwrap();

        let (url, captured) = spawn_engine_mock_sse_at(path, responses).await;
        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "patch a.txt"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test-model", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 6,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        let tool_msgs: Vec<&str> = chat
            .messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter_map(|m| m["content"].as_str())
            .collect();
        assert_eq!(tool_msgs.len(), 2, "{label}: expected 2 tool messages");
        assert!(
            tool_msgs[0].contains("truncated") && tool_msgs[0].contains("smaller edit"),
            "{label}: expected truncation guidance, got: {}",
            tool_msgs[0]
        );
        assert!(
            tool_msgs[1].starts_with("Edited a.txt"),
            "{label}: expected retry edit to succeed, got: {}",
            tool_msgs[1]
        );
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "world\n");
        assert_eq!(
            chat.messages.last().unwrap()["content"].as_str(),
            Some("Patched a.txt.")
        );

        // Second outgoing request must carry the synthetic truncation error and valid JSON arguments.
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 3, "{label}: expected 3 LLM requests");
        assert!(bodies[1].contains("truncated"), "{label}: retry request missing synthetic error");
        assert!(
            !bodies[1].contains("cut off"),
            "{label}: truncated raw JSON must be sanitized in outgoing history"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn recovers_from_truncated_mid_text_once_across_wire_formats_and_prunes_near_ceiling() {
    // Part 1: Verify single-shot continuation across OpenAI, Anthropic, and Responses,
    // even if the continuation itself ALSO hits StopReason::Length (must stop after 1 recovery).
    let wire_cases: Vec<(&str, &str, Vec<String>)> = vec![
        (
            "openai",
            "/v1/chat/completions",
            vec![
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"First half of answer...\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n".to_string(),
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Second half still long...\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n".to_string(),
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Should not be requested\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
            ],
        ),
        (
            "anthropic",
            "/v1/messages",
            vec![
                concat!(
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":50}}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Part 1.\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":100}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":80}}}\n\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Part 2.\"}}\n\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":40}}\n\n"
                )
                .to_string(),
            ],
        ),
        (
            "responses",
            "/v1/responses",
            vec![
                concat!(
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Part 1.\"}\n\n",
                    "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":50,\"output_tokens\":100,\"total_tokens\":150}}}\n\n"
                )
                .to_string(),
                concat!(
                    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Part 2.\"}\n\n",
                    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":80,\"output_tokens\":40,\"total_tokens\":120}}}\n\n"
                )
                .to_string(),
            ],
        ),
    ];

    for (label, path, responses) in wire_cases {
        let dir = std::env::temp_dir().join(format!(
            "entropy-trunc-text-{label}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (url, captured) = spawn_engine_mock_sse_at(path, responses).await;
        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "explain architecture"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test-model", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 6,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2, "{label}: expected exactly 2 requests (at most 1 continuation)");
        assert!(
            bodies[1].contains("cut off at the token limit"),
            "{label}: expected continuation prompt in request #2"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Part 2: When near the context ceiling on mid-text truncation, emergency prune runs
    // BEFORE sending the continuation request.
    let dir = std::env::temp_dir().join(format!(
        "entropy-trunc-ceiling-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Halfway through...\"},\"finish_reason\":\"length\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6000,\"completion_tokens\":800,\"total_tokens\":6800}}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Finished cleanly.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "inspect"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"big.rs"}"#}}]}),
        json!({"role": "tool", "tool_call_id": "t1", "content": "big line\n".repeat(400)}),
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"small.rs"}"#}}]}),
        json!({"role": "tool", "tool_call_id": "t2", "content": "recent small"}),
        json!({"role": "user", "content": "summarize everything"}),
    ];
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        false,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "local-12b", 8_000),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 5,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert!(
        chat.prune_state.pruned_count() >= 1,
        "expected emergency prune before continuation when near context ceiling"
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Finished cleanly.")
    );
    let bodies = captured.lock().unwrap();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[1].contains("Earlier tool output pruned"));
    assert!(bodies[1].contains("cut off at the token limit"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn run_turn_replays_safe_tail_calls_and_marks_unsafe_calls_interrupted() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tail-recovery-{}-{}",
        std::process::id(),
        crate::chat::now()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hello.txt"), "hello durable world\n").unwrap();

    let bash_marker = dir.join("bash-should-not-run.txt");
    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Resumed cleanly after reading hello.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    // Simulate a crash right after the model requested both a Safe (`read`) and Unsafe (`bash`) call.
    chat.messages = vec![
        json!({"role": "user", "content": "read hello.txt and run a command"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": { "name": "read", "arguments": r#"{"path":"hello.txt"}"# }
                },
                {
                    "id": "call_bash",
                    "type": "function",
                    "function": { "name": "bash", "arguments": format!(r#"{{"command":"touch {}"}}"#, bash_marker.display()) }
                }
            ]
        }),
    ];
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner = Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "local-12b", 16_384),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 4,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    // `read` was replayed automatically; `bash` was NEVER re-executed!
    assert!(!bash_marker.exists(), "unsafe bash call must not be replayed on recovery");
    assert!(chat.dangling_tool_calls().is_empty());
    assert_eq!(chat.messages[2]["tool_call_id"], "call_read");
    assert!(chat.messages[2]["content"].as_str().unwrap().contains("hello durable world"));
    assert_eq!(chat.messages[3]["tool_call_id"], "call_bash");
    assert!(chat.messages[3]["content"].as_str().unwrap().contains("may have partially executed"));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Resumed cleanly after reading hello.txt.")
    );
    let bodies = captured.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    assert!(bodies[0].contains("hello durable world"));
    assert!(bodies[0].contains("may have partially executed"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn run_turn_reconciles_historical_dangling_calls_before_new_user_prompt() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-history-recovery-{}-{}",
        std::process::id(),
        crate::chat::now()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Got it, moving on.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    // Crash happened mid-edit, then user opened the session and sent a new prompt.
    chat.messages = vec![
        json!({"role": "user", "content": "edit a.rs"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_edit", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
            ]
        }),
        json!({"role": "user", "content": "never mind, just summarize"}),
    ];
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        false,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "local-12b", 16_384),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 4,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert!(chat.dangling_tool_calls().is_empty());
    assert_eq!(chat.messages[2]["role"], "tool");
    assert_eq!(chat.messages[2]["tool_call_id"], "call_edit");
    assert_eq!(chat.messages[3]["role"], "user");
    assert_eq!(chat.messages[4]["content"].as_str(), Some("Got it, moving on."));
    let bodies = captured.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    assert!(bodies[0].contains("call_edit"));
    assert!(bodies[0].contains("may have partially executed"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn turn_metrics_accumulates_throughput_cache_and_cost() {
    let m1 = TurnMetrics {
        steps: 2,
        tool_calls: 1,
        elapsed_ms: 2_500,
        llm_ms: 2_000,
        tool_ms: 500,
        prompt_tokens: 4_000,
        completion_tokens: 100,
        cached_tokens: 3_000,
        cache_write_tokens: 0,
        estimated_cost_usd: Some(0.012),
    };
    assert!((m1.tokens_per_sec().unwrap() - 50.0).abs() < 1e-6);
    assert_eq!(m1.cache_hit_percent(), Some(75));

    let mut session = TurnMetrics::default();
    session.accumulate(&m1);
    session.accumulate(&TurnMetrics {
        steps: 1,
        tool_calls: 0,
        elapsed_ms: 1_000,
        llm_ms: 1_000,
        tool_ms: 0,
        prompt_tokens: 6_000,
        completion_tokens: 200,
        cached_tokens: 5_000,
        cache_write_tokens: 0,
        estimated_cost_usd: Some(0.008),
    });
    assert_eq!(session.steps, 3);
    assert_eq!(session.llm_ms, 3_000);
    assert_eq!(session.tool_ms, 500);
    assert_eq!(session.cache_hit_percent(), Some(80));
    assert!((session.tokens_per_sec().unwrap() - 100.0).abs() < 1e-6);
    assert!((session.estimated_cost_usd.unwrap() - 0.020).abs() < 1e-6);
}

#[tokio::test]
async fn parallel_worktree_subagents_execute_concurrently_and_preserve_order() {
    struct BarrierWorktreeSubagent {
        barrier: Arc<tokio::sync::Barrier>,
    }

    impl SubagentHandler for BarrierWorktreeSubagent {
        fn prefers_sequential(&self) -> bool {
            false
        }

        fn run(
            &self,
            _chat_id: String,
            call: ToolCall,
            _cancel: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            let barrier = self.barrier.clone();
            Box::pin(async move {
                // Both worktree subagents MUST reach this barrier concurrently; sequential
                // execution would time out and fail the test.
                tokio::time::timeout(Duration::from_secs(3), barrier.wait())
                    .await
                    .expect("worktree subagents did not execute concurrently");
                format!("done:{}", call.id)
            })
        }
    }

    let dir = std::env::temp_dir().join(format!("entropy-par-wt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"wt_a\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"mode\\\":\\\"worktree\\\",\\\"description\\\":\\\"Task A\\\",\\\"prompt\\\":\\\"Edit A\\\"}\"}},",
        "{\"index\":1,\"id\":\"wt_b\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"mode\\\":\\\"worktree\\\",\\\"description\\\":\\\"Task B\\\",\\\"prompt\\\":\\\"Edit B\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Both worktrees completed.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();

    let (url, _captured) = spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "Run two parallel worktrees"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test-model", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: Some(Arc::new(BarrierWorktreeSubagent {
            barrier: Arc::new(tokio::sync::Barrier::new(2)),
        })),
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 4,
    };

    run_turn(
        &sessions,
        Arc::new(NoopSink),
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    let tool_results: Vec<(&str, &str)> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| {
            (
                m["tool_call_id"].as_str().unwrap_or(""),
                m["content"].as_str().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(tool_results, vec![("wt_a", "done:wt_a"), ("wt_b", "done:wt_b")]);
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Both worktrees completed.")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chat_scoped_subagent_cancel_isolates_concurrent_chats_with_unique_legacy_fallback() {
    let mgr = SessionManager::new();
    let rx_a = mgr.register_subagent_cancel_for_chat("chat_a", "call_1");
    let rx_b = mgr.register_subagent_cancel_for_chat("chat_b", "call_1");

    // Ambiguous unscoped cancel refuses to guess when two chats share the same call ID.
    assert!(!mgr.cancel_subagent("call_1"));
    assert!(!*rx_a.borrow());
    assert!(!*rx_b.borrow());

    // Scoped cancel targets only `chat_a`.
    assert!(mgr.cancel_subagent_for_chat("chat_a", "call_1"));
    assert!(*rx_a.borrow());
    assert!(!*rx_b.borrow());

    // Once `chat_a` unregisters, legacy unscoped cancel uniquely matches `chat_b`.
    mgr.unregister_subagent_cancel_for_chat("chat_a", "call_1");
    assert!(mgr.cancel_subagent("call_1"));
    assert!(*rx_b.borrow());
    mgr.unregister_subagent_cancel_for_chat("chat_b", "call_1");
    assert!(!mgr.cancel_subagent("call_1"));
}

#[tokio::test]
async fn queued_follow_up_on_final_step_completes_without_max_steps_bail() {
    let dir = std::env::temp_dir().join(format!("entropy-final-fu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Initial answer.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Follow-up answer.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "First question"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    assert!(sessions.follow_up(&chat.id, json!({"role": "user", "content": "One more thing"})));

    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig {
        store,
        endpoint: ModelEndpoint::new(url, "", "test", 32_768),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: true,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        max_steps: 1,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let contents: Vec<&str> = chat
        .messages
        .iter()
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert_eq!(
        contents,
        vec![
            "First question",
            "Initial answer.",
            "One more thing",
            "Follow-up answer.",
        ]
    );

    let _ = std::fs::remove_dir_all(&dir);
}
