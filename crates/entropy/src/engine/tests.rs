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

    // Chat-scoped cancel_all_subagents_for_chat stops only that chat's active sub-agents.
    let a1 = mgr.register_subagent_cancel_for_chat("c1", "s1");
    let a2 = mgr.register_subagent_cancel_for_chat("c1", "s2");
    let b1 = mgr.register_subagent_cancel_for_chat("c2", "s1");
    assert_eq!(mgr.cancel_all_subagents_for_chat("c1"), 2);
    assert!(*a1.borrow() && *a2.borrow());
    assert!(!*b1.borrow(), "other chat's sub-agent must remain untouched");
    // Re-calling returns 0 once already signalled.
    assert_eq!(mgr.cancel_all_subagents_for_chat("c1"), 0);
    assert_eq!(mgr.cancel_all_subagents(), 1);
    assert!(*b1.borrow());
    mgr.unregister_subagent_cancel_for_chat("c1", "s1");
    mgr.unregister_subagent_cancel_for_chat("c1", "s2");
    mgr.unregister_subagent_cancel_for_chat("c2", "s1");

    mgr.end_turn("c1");
}

#[test]
fn discard_queued_follow_ups_drops_pending_follow_ups_but_keeps_steers() {
    let mgr = SessionManager::new();
    assert!(!mgr.discard_queued_follow_ups("c1"), "no running turn yet");
    let (_stop, mut steer_rx, mut follow_up_rx) = mgr.begin_turn("c1", "p1").unwrap();
    assert!(mgr.steer("c1", json!({"role": "user", "content": "steer"})));
    assert!(mgr.follow_up("c1", json!({"role": "user", "content": "follow-up"})));
    assert!(!mgr.follow_ups_discarded("c1"));
    assert!(mgr.discard_queued_follow_ups("c1"));
    assert!(mgr.follow_ups_discarded("c1"));

    let drained = mgr.try_finish_or_drain("c1", &mut steer_rx, &mut follow_up_rx);
    assert_eq!(drained.len(), 1, "only the steer survives: {drained:?}");
    assert_eq!(drained[0]["content"], "steer");
    // Nothing left: channels close atomically so later follow-ups are rejected, not lost.
    assert!(
        mgr.try_finish_or_drain("c1", &mut steer_rx, &mut follow_up_rx)
            .is_empty()
    );
    assert!(!mgr.follow_up("c1", json!({"role": "user", "content": "late"})));
    mgr.end_turn("c1");

    // A fresh turn starts with follow-ups enabled again.
    let (_stop, mut steer_rx, mut follow_up_rx) = mgr.begin_turn("c1", "p1").unwrap();
    assert!(!mgr.follow_ups_discarded("c1"));
    assert!(mgr.follow_up("c1", json!({"role": "user", "content": "kept"})));
    let drained = mgr.try_finish_or_drain("c1", &mut steer_rx, &mut follow_up_rx);
    assert_eq!(drained.len(), 1);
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 10,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 10,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 5,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 5,
        spend: None,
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
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
            // Auto-formatter simulation: appends `formatted` to edited file.
            crate::hooks::HookConfig {
                event: HookEvent::PostEdit,
                command: "echo formatted >> {{path}}".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
            crate::hooks::HookConfig {
                event: HookEvent::PostTurn,
                command: format!("echo done > \"{}\"", turn_log.display()),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 5,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 5,
        spend: None,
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
            compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
            tasks_enabled: true,
            ask_user: false,
        guardian_endpoint: None,
        persistent: false,
            max_steps: 6,
            spend: None,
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
            compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
            tasks_enabled: true,
            ask_user: false,
        guardian_endpoint: None,
        persistent: false,
            max_steps: 6,
            spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 5,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 4,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 4,
        spend: None,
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 4,
        spend: None,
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

    // Nested `::`-namespaced sub-agent IDs (`chat_c:call_parent::call_0`) must not collide with
    // a top-level `call_0` lookup (neither causing false ambiguity nor cancelling the child).
    let rx_top = mgr.register_subagent_cancel_for_chat("chat_c", "call_0");
    let rx_nested = mgr.register_subagent_cancel_for_chat("chat_c", "call_parent::call_0");
    assert!(mgr.cancel_subagent("call_0"));
    assert!(*rx_top.borrow());
    assert!(!*rx_nested.borrow());
    mgr.unregister_subagent_cancel_for_chat("chat_c", "call_0");

    // With only the nested child remaining, cancelling `"call_0"` must not cancel `"call_parent::call_0"`.
    assert!(!mgr.cancel_subagent("call_0"));
    assert!(!*rx_nested.borrow());
    assert!(mgr.cancel_subagent("call_parent::call_0"));
    assert!(*rx_nested.borrow());
    mgr.unregister_subagent_cancel_for_chat("chat_c", "call_parent::call_0");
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
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 1,
        spend: None,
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

struct CollectingSink {
    events: Mutex<Vec<HarnessEvent>>,
}

impl CollectingSink {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    fn notices(&self) -> Vec<String> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter_map(|e| match e {
                HarnessEvent::Notice { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }
}

impl EventSink for CollectingSink {
    fn emit(&self, event: HarnessEvent) {
        self.events.lock().unwrap().push(event);
    }
}

#[test]
fn short_intent_without_action_classifier_handles_positive_and_negative_cases() {
    // Positive: brief narrated intent to act/inspect/run without calling a tool.
    for intent in [
        "Let me inspect `src/main.rs` first.",
        "I'll run the tests now.",
        "I will check Cargo.toml to verify the dependencies.",
        "Sure, I'm going to read `src/lib.rs` first.",
        "First, let me search the codebase for `ContextBudget`.",
        "Checking `src/engine/turn.rs` now...",
        "Inspecting the test failures in `crates/entropy`.",
        "Now I'll edit `src/wire/repair.rs` to fix the bug.",
        "Let me take a look at the project layout.",
    ] {
        assert!(
            is_short_intent_without_action(intent),
            "expected intent-without-action match for: {intent:?}"
        );
    }

    // Negative: answers, questions, offers, completions, summaries, long prose, code blocks.
    for non_intent in [
        "",
        "   ",
        "All done.",
        "Done.",
        "Patched a.txt.",
        "Finished cleanly.",
        "Acknowledged steer.",
        "Handled follow-up.",
        "Got it, moving on.",
        "Would you like me to run the tests?",
        "Should I inspect `src/main.rs` first?",
        "Let me know if you want me to run the tests.",
        "I'll wait for your confirmation before editing.",
        "Happy to check `src/main.rs` once you confirm.",
        "I've inspected `src/main.rs` and fixed the bug.",
        "The bug is on line 42 of `src/main.rs` where the index overflows.",
        "I cannot run shell commands in this environment.",
        "Here is the summary:\n- Fixed A\n- Fixed B",
        "Let me show you:\n```rust\nfn main() {}\n```",
        &format!("Let me inspect the architecture in detail. {}", "word ".repeat(65)),
    ] {
        assert!(
            !is_short_intent_without_action(non_intent),
            "unexpected false positive for: {non_intent:?}"
        );
    }
}

#[tokio::test]
async fn run_turn_nudges_short_intent_once_recovers_and_skips_readonly_turns() {
    // Part 1: Tool-enabled Build turn recovers after narrated intent.
    let dir = std::env::temp_dir().join(format!("entropy-intent-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.txt"), "alpha-value\n").unwrap();

    let responses = vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Let me inspect `a.txt` first.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}",
            "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
        )
        .to_string(),
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Found alpha-value in a.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
    ];
    let (url, captured) = spawn_engine_mock_sse_at("/v1/chat/completions", responses).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "check a.txt"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let sink = Arc::new(CollectingSink::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "qwen4-35b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(6);

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(captured.lock().unwrap().len(), 3);
    assert!(sink.notices().iter().any(|n| n.contains("narrated intent")));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Found alpha-value in a.txt.")
    );
    let _ = std::fs::remove_dir_all(&dir);

    // Part 2: Strictly capped at 1 nudge per turn (never loops even if model keeps narrating).
    let dir2 = std::env::temp_dir().join(format!("entropy-intent-cap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir2);
    std::fs::create_dir_all(&dir2).unwrap();
    let cap_responses = vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Let me inspect `a.txt` first.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"I'll check `a.txt` now.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Should never be requested.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
    ];
    let (url2, captured2) = spawn_engine_mock_sse_at("/v1/chat/completions", cap_responses).await;
    let store2 = ChatStore::at(dir2.join("chats"));
    let mut chat2 = Chat::new("p1");
    chat2.messages.push(json!({"role": "user", "content": "check a.txt"}));
    store2.save(&mut chat2).unwrap();
    let sessions2 = SessionManager::new();
    let (stopped2, steer_rx2, follow_up_rx2) = sessions2.begin_turn(&chat2.id, "p1").unwrap();
    let ws2 = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir2.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg2 = TurnConfig::new(
        store2,
        ModelEndpoint::new(url2, "", "qwen4-35b", 32_768),
        "sys",
        ws2,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(6);

    run_turn(&sessions2, Arc::new(NoopSink), cfg2, &mut chat2, stopped2, steer_rx2, follow_up_rx2)
        .await
        .unwrap();
    sessions2.end_turn(&chat2.id);
    assert_eq!(
        captured2.lock().unwrap().len(),
        2,
        "must stop after at most 1 intent nudge"
    );
    let _ = std::fs::remove_dir_all(&dir2);

    // Part 3: Read-only / Plan mode (`edits: false, runner: None`) NEVER nudges.
    let dir3 = std::env::temp_dir().join(format!("entropy-intent-ro-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir3);
    std::fs::create_dir_all(&dir3).unwrap();
    let ro_responses = vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Let me inspect `a.txt` first.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Should not be requested.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
    ];
    let (url3, captured3) = spawn_engine_mock_sse_at("/v1/chat/completions", ro_responses).await;
    let store3 = ChatStore::at(dir3.join("chats"));
    let mut chat3 = Chat::new("p1");
    chat3.messages.push(json!({"role": "user", "content": "plan changes"}));
    store3.save(&mut chat3).unwrap();
    let sessions3 = SessionManager::new();
    let (stopped3, steer_rx3, follow_up_rx3) = sessions3.begin_turn(&chat3.id, "p1").unwrap();
    let ws3 = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir3.clone(), writable: true }],
        None,
        false,
    )
    .unwrap();
    let cfg3 = TurnConfig::new(
        store3,
        ModelEndpoint::new(url3, "", "qwen4-35b", 32_768),
        "sys",
        ws3,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(6);

    run_turn(&sessions3, Arc::new(NoopSink), cfg3, &mut chat3, stopped3, steer_rx3, follow_up_rx3)
        .await
        .unwrap();
    sessions3.end_turn(&chat3.id);
    assert_eq!(
        captured3.lock().unwrap().len(),
        1,
        "read-only turn must never inject an intent nudge"
    );
    let _ = std::fs::remove_dir_all(&dir3);
}

#[tokio::test]
async fn run_turn_recovers_from_cut_thought_in_reasoning_content_and_unclosed_think() {
    let cases = [
        (
            "reasoning_content",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"The bug is an off-by-one in parse_header.\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
        ),
        (
            "unclosed_think",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<think>The bug is an off-by-one in parse_header.\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
        ),
    ];

    for (label, step1) in cases {
        let dir = std::env::temp_dir().join(format!(
            "entropy-cut-thought-{label}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Fix the off-by-one in parse_header.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let (url, captured) = spawn_engine_mock_sse_at(
            "/v1/chat/completions",
            vec![step1.to_string(), step2.to_string()],
        )
        .await;
        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "find the bug"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let sink = Arc::new(CollectingSink::new());
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig::new(
            store,
            ModelEndpoint::new(url, "", "qwen4-35b", 32_768)
                .with_reasoning_effort(crate::models::ReasoningEffort::High),
            "sys",
            ws,
        )
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(4);

        run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2, "{label}: expected 2 LLM requests");
        // Recovery request carries the interrupted reasoning tail and disables thinking so it
        // produces the final answer directly.
        assert!(
            bodies[1].contains("off-by-one in parse_header"),
            "{label}: recovery prompt should preserve interrupted reasoning tail"
        );
        assert!(
            bodies[1].contains("\"enable_thinking\":false"),
            "{label}: recovery step should disable thinking on local endpoint"
        );
        assert!(
            sink.notices().iter().any(|n| n.contains("mid-thought")),
            "{label}: expected mid-thought recovery notice"
        );
        // Unclosed `<think>` must have been cleanly moved into `reasoning`, leaving content empty
        // on the cut step and delivering the recovered final answer on step 2.
        assert_eq!(chat.messages[1]["content"].as_str(), Some(""));
        assert!(
            chat.messages[1]["reasoning"]
                .as_str()
                .unwrap_or("")
                .contains("off-by-one")
        );
        assert_eq!(
            chat.messages.last().unwrap()["content"].as_str(),
            Some("Fix the off-by-one in parse_header.")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn run_turn_repairs_schema_typed_tool_arguments_and_keeps_security_validation() {
    let dir = std::env::temp_dir().join(format!("entropy-schema-turn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("notes.txt"), "line1\nline2\nline3\n").unwrap();

    // Call 1: stringified integers (`offset: "2"`, `limit: "1"`) + trailing comma.
    // Call 2: bare JSON string argument `"notes.txt"` for single-required-string-param `read`.
    // Call 3: bare JSON string attempting path traversal `"../outside.txt"` -> MUST still be blocked!
    let step1 = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"r_num\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"notes.txt\\\",\\\"offset\\\":\\\"2\\\",\\\"limit\\\":\\\"1\\\",}\"}},",
        "{\"index\":1,\"id\":\"r_bare\",\"function\":{\"name\":\"read\",\"arguments\":\"\\\"notes.txt\\\"\"}},",
        "{\"index\":2,\"id\":\"r_escape\",\"function\":{\"name\":\"read\",\"arguments\":\"\\\"../outside.txt\\\"\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Read complete.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, _captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "read notes"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "qwen4-35b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(4);

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let r_num = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "r_num")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(r_num.contains("line2") && !r_num.contains("line3"), "got: {r_num}");

    let r_bare = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "r_bare")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(r_bare.contains("line1") && r_bare.contains("line3"), "got: {r_bare}");

    let r_escape = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "r_escape")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        r_escape.starts_with("Error:"),
        "path traversal must still be rejected, got: {r_escape}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn run_turn_emits_notice_and_preserves_prefix_on_repetition_abort() {
    let dir = std::env::temp_dir().join(format!("entropy-rep-turn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut sse = String::from(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"First valid observation.\\n\",\"tool_calls\":[{\"index\":0,\"id\":\"bad_partial\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"x.rs\\\"\"}}]}}]}\n\n",
    );
    for _ in 0..10 {
        sse.push_str(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Repeating the exact same stuck sentence over and over again.\\n\"}}]}\n\n",
        );
    }
    sse.push_str("data: [DONE]\n\n");

    let (url, captured) = spawn_engine_mock_sse_at("/v1/chat/completions", vec![sse]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "analyze"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let sink = Arc::new(CollectingSink::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "qwen4-35b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(4);

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(captured.lock().unwrap().len(), 1);
    assert!(
        sink.notices()
            .iter()
            .any(|n| n.contains("degenerate repetition loop")),
        "expected repetition notice, got: {:?}",
        sink.notices()
    );
    let last = chat.messages.last().unwrap();
    assert!(last["content"].as_str().unwrap().starts_with("First valid observation."));
    assert!(
        last.get("tool_calls").is_none(),
        "aborted turn must not persist partial tool calls in history"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn contains_unparsed_tool_call_detects_leaked_calls_without_prose_false_positives() {
    let tools = &["read", "edit", "write", "bash", "grep", "glob"];

    // Unclosed / broken XML or control-token tool call leaks.
    assert!(contains_unparsed_tool_call(
        "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"cargo test\"",
        tools
    ));
    assert!(contains_unparsed_tool_call(
        "<function=bash>\n<parameter=command>ls</parameter>",
        tools
    ));
    assert!(contains_unparsed_tool_call(
        "<invoke name=\"read\"><parameter name=\"path\">Cargo.toml</parameter></invoke>",
        tools
    ));
    assert!(contains_unparsed_tool_call(
        "[TOOL_CALLS] [{\"name\": \"grep\", \"arguments\": {\"pattern\": \"foo\"}}]",
        tools
    ));
    assert!(contains_unparsed_tool_call(
        "<|tool_call|>{\"name\":\"read\"}",
        tools
    ));

    // Bare or fenced JSON tool-call envelope, including truncated JSON missing closing braces.
    assert!(contains_unparsed_tool_call(
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"cargo test\"",
        tools
    ));
    assert!(contains_unparsed_tool_call(
        "```json\n{\"name\": \"read\", \"arguments\": {\"path\": \"src/lib.rs\"}\n```",
        tools
    ));

    // Prose / documentation false-positive guards.
    assert!(!contains_unparsed_tool_call(
        "The parser extracts `<tool_call>` blocks when local servers don't parse them natively.",
        tools
    ));
    assert!(!contains_unparsed_tool_call(
        "Done! I updated `src/lib.rs` and all tests pass.",
        tools
    ));
    assert!(!contains_unparsed_tool_call(
        "{\"name\": \"unknown_tool\", \"arguments\": {\"x\": 1}}",
        tools
    ));
    let long_doc = format!(
        "{}\n```json\n{{\"name\": \"read\", \"arguments\": {{\"path\": \"a.rs\"}}}}\n```",
        "Here is a detailed explanation of the wire protocol schema used by coding agents. ".repeat(5)
    );
    assert!(
        !contains_unparsed_tool_call(&long_doc, tools),
        "long prose tutorial containing an example JSON snippet must not trigger recovery"
    );
    assert!(!contains_unparsed_tool_call(
        "<tool_call>{\"name\":\"read\"}",
        &[]
    ));
}

#[tokio::test]
async fn run_turn_nudges_and_recovers_from_truncated_plain_text_tool_call() {
    let dir = std::env::temp_dir().join(format!("entropy-malformed-tc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello world\n").unwrap();

    // Step 1: model leaks a truncated JSON tool call (missing closing braces) as plain text.
    let sse_leaked = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"name\\\": \\\"read\\\", \\\"arguments\\\": {\\\"path\\\": \\\"note.txt\\\"\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    // Step 2: after the corrective nudge, model invokes `read` properly.
    let sse_call = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();
    // Step 3: model delivers final answer.
    let sse_final = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"The file says hello world.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let (url, captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![sse_leaked, sse_call, sse_final])
            .await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "Read note.txt"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let sink = Arc::new(CollectingSink::new());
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
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "ripple-65b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(5);

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(captured.lock().unwrap().len(), 3);
    assert!(
        sink.notices()
            .iter()
            .any(|n| n.contains("unparsed/malformed tool call")),
        "expected malformed tool-call recovery notice, got: {:?}",
        sink.notices()
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("The file says hello world.")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn run_turn_emits_metrics_when_cancelled_after_completed_step() {
    let dir = std::env::temp_dir().join(format!("entropy-metrics-cancel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello\n").unwrap();

    let sse1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\",\\\"content\\\":\\\"hi\\\"}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"total_tokens\":125}}\n\n",
        "data: [DONE]\n\n"
    );
    let url = spawn_engine_mock_sse(vec![sse1.to_string()]).await;

    let store = ChatStore::at(dir.join("store"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "read note"}));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(CollectingSink::new());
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
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock-model", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Everything)
    .with_max_steps(4);

    let sessions_stop = sessions.clone();
    let chat_id_stop = chat.id.clone();
    let sink_watch = sink.clone();
    let stopper = tokio::spawn(async move {
        for _ in 0..100 {
            if sink_watch
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, HarnessEvent::Approval { .. }))
            {
                sessions_stop.stop(&chat_id_stop);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    stopper.await.unwrap();

    let metrics_events: Vec<_> = sink
        .events
        .lock()
        .unwrap()
        .iter()
        .filter_map(|e| match e {
            HarnessEvent::Metrics { metrics, .. } => Some(metrics.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(metrics_events.len(), 1, "expected 1 Metrics event on cancel after step 0");
    assert_eq!(metrics_events[0].steps, 1);
    assert_eq!(metrics_events[0].prompt_tokens, 100);
    assert_eq!(metrics_events[0].completion_tokens, 25);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn parallel_subagent_batch_honors_mid_batch_steer_during_approvals() {
    let dir = std::env::temp_dir().join(format!("entropy-sub-steer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let sse1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"s1\",\"type\":\"function\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"mode\\\":\\\"worktree\\\",\\\"task\\\":\\\"first\\\"}\"}},",
        "{\"index\":1,\"id\":\"s2\",\"type\":\"function\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"mode\\\":\\\"worktree\\\",\\\"task\\\":\\\"second\\\"}\"}}",
        "]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let sse2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Steered ok.\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let url = spawn_engine_mock_sse(vec![sse1.to_string(), sse2.to_string()]).await;

    let store = ChatStore::at(dir.join("store"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "spawn two"}));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(CollectingSink::new());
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
    let sub = Arc::new(SlowSubagent {
        active: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        peak: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock-model", 32_768),
        "sys",
        ws,
    )
    .with_subagents(sub)
    .with_approvals(ApprovalPolicy::Commands)
    .with_max_steps(4);

    let sessions_bg = sessions.clone();
    let chat_id_bg = chat.id.clone();
    let sink_bg = sink.clone();
    let responder = tokio::spawn(async move {
        for _ in 0..100 {
            let approval_call = sink_bg.events.lock().unwrap().iter().find_map(|e| match e {
                HarnessEvent::Approval { call, .. } => Some(call.clone()),
                _ => None,
            });
            if let Some(call) = approval_call {
                assert!(sessions_bg.steer(
                    &chat_id_bg,
                    json!({"role": "user", "content": "change plans"})
                ));
                sessions_bg.answer(&chat_id_bg, &call, false);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    responder.await.unwrap();

    let approval_count = sink
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|e| matches!(e, HarnessEvent::Approval { .. }))
        .count();
    assert_eq!(approval_count, 1, "second subagent must not emit Approval after steer");
    let s2_msg = chat
        .messages
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == "s2")
        .expect("s2 tool result must exist");
    assert!(
        s2_msg["content"]
            .as_str()
            .unwrap_or("")
            .contains("new steering message"),
        "expected SKIPPED_STEERED for s2, got: {s2_msg}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn queued_follow_up_and_steer_are_preserved_on_early_turn_exit() {
    let dir = std::env::temp_dir().join(format!("entropy-early-drain-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    chat.messages
        .push(json!({"role": "user", "content": "initial prompt"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "proj").unwrap();
    assert!(sessions.steer(&chat.id, json!({"role": "user", "content": "queued steer"})));
    assert!(sessions.follow_up(&chat.id, json!({"role": "user", "content": "queued follow-up"})));
    // Cancel immediately before step 0 runs.
    sessions.stop(&chat.id);

    let workspace = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "m", 8_192),
        "sys",
        workspace,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_max_steps(4);
    let sink = Arc::new(CollectingSink::new());

    run_turn(&sessions, sink, cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();

    // Channels must be closed so subsequent steer/follow_up calls don't return true before end_turn.
    assert!(!sessions.steer(&chat.id, json!({"role": "user", "content": "too late"})));
    assert!(!sessions.follow_up(&chat.id, json!({"role": "user", "content": "too late"})));
    sessions.end_turn(&chat.id);

    let contents: Vec<&str> = chat
        .messages
        .iter()
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert!(contents.contains(&"queued steer"), "missing steer: {contents:?}");
    assert!(contents.contains(&"queued follow-up"), "missing follow-up: {contents:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stop_hook_blocks_completion_feeds_diagnostic_and_caps_retries() {
    // 1. Failing `stop` hook blocks completion -> agent writes missing file -> `stop` passes.
    let dir = std::env::temp_dir().join(format!("entropy-stop-engine-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let step1 = "data: {\"choices\":[{\"delta\":{\"content\":\"All done.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"w1\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"output.txt\\\",\\\"content\\\":\\\"ok\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"Created output.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "produce output.txt"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap();
    let hooks = HookRunner::new(
        vec![crate::hooks::HookConfig {
            event: HookEvent::Stop,
            command: "test -f output.txt || (echo output.txt is missing && exit 1)".into(),
            tools: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
            rewrite: false,
            on_failure: crate::hooks::HookFailurePolicy::Keep,
        }],
        runner.clone(),
    );
    let cfg = TurnConfig::new(
        store.clone(),
        ModelEndpoint::new(url, "", "test", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_hooks(hooks)
    .with_max_steps(6);

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(std::fs::read_to_string(dir.join("output.txt")).unwrap(), "ok");
    assert!(chat.messages.iter().any(|m| {
        m["role"] == "user"
            && m["content"]
                .as_str()
                .unwrap_or("")
                .contains("output.txt is missing")
    }));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Created output.txt.")
    );

    // 2. Persistently failing `stop` hook stops cleanly after 2 retries instead of looping forever.
    let fail_steps = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"Try 1.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"delta\":{\"content\":\"Try 2.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"delta\":{\"content\":\"Try 3.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"delta\":{\"content\":\"Should not run.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
    ];
    let url2 = spawn_engine_mock_sse(fail_steps).await;
    let mut chat2 = Chat::new("p1");
    chat2.messages.push(json!({"role": "user", "content": "do task"}));
    store.save(&mut chat2).unwrap();
    let (stopped2, steer_rx2, follow_up_rx2) = sessions.begin_turn(&chat2.id, "p1").unwrap();
    let ws2 = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap();
    let always_fail_hooks = HookRunner::new(
        vec![crate::hooks::HookConfig {
            event: HookEvent::Stop,
            command: "echo still failing && exit 1".into(),
            tools: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
            rewrite: false,
            on_failure: crate::hooks::HookFailurePolicy::Keep,
        }],
        runner,
    );
    let cfg2 = TurnConfig::new(
        store,
        ModelEndpoint::new(url2, "", "test", 32_768),
        "sys",
        ws2,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_hooks(always_fail_hooks)
    .with_max_steps(8);

    let sink2 = Arc::new(CollectingSink::new());
    run_turn(&sessions, sink2.clone(), cfg2, &mut chat2, stopped2, steer_rx2, follow_up_rx2)
        .await
        .unwrap();
    sessions.end_turn(&chat2.id);

    let stop_nudges = chat2
        .messages
        .iter()
        .filter(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .unwrap_or("")
                    .contains("still failing")
        })
        .count();
    assert_eq!(stop_nudges, 2, "expected stop hook retries to be capped at 2");
    assert_eq!(chat2.messages.last().unwrap()["content"].as_str(), Some("Try 3."));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stop_hook_fires_for_custom_and_mcp_tools_without_regressing_done_check() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-stop-custom-mcp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello\n").unwrap();

    // 1. User `stop` hook targeting an `mcp__*` extra tool fires after that tool executes,
    //    while built-in `done_check` (`["write", "edit", "bash", "lsp", "subagent"]`) does NOT
    //    fire because no mutating built-in ran.
    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"m1\",\"function\":{\"name\":\"mcp__demo__deploy\",\"arguments\":\"{}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Deployed.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"Fixed after mcp stop.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2, step3, "data: {\"choices\":[{\"delta\":{\"content\":\"Final.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string()]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "run mcp deploy"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap();
    let hooks = HookRunner::new(
        vec![
            // Simulated built-in `done_check` — must NOT run on an MCP-only turn.
            crate::hooks::HookConfig {
                event: HookEvent::Stop,
                command: "echo done_check_should_not_run && exit 1".into(),
                tools: vec![
                    "write".into(),
                    "edit".into(),
                    "bash".into(),
                    "lsp".into(),
                    "subagent".into(),
                ],
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
            // User stop hook specifically targeting `mcp__demo__deploy`.
            crate::hooks::HookConfig {
                event: HookEvent::Stop,
                command: "echo mcp_stop_triggered && exit 1".into(),
                tools: vec!["mcp__demo__deploy".into()],
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
        ],
        runner.clone(),
    );
    struct MockMcpTool {
        name: &'static str,
    }
    impl ToolProvider for MockMcpTool {
        fn definitions(&self) -> Vec<Value> {
            vec![]
        }
        fn handles(&self, name: &str) -> bool {
            name == self.name
        }
        fn needs_approval(&self, _name: &str, _policy: ApprovalPolicy) -> bool {
            false
        }
        fn run(
            &self,
            _name: &str,
            _arguments: &str,
            _cancel: watch::Receiver<bool>,
            _on_output: Option<OutputCallback>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            Box::pin(async { "deployed ok".to_string() })
        }
    }
    let mcp_provider: Arc<dyn crate::tools::ToolProvider> = Arc::new(MockMcpTool {
        name: "mcp__demo__deploy",
    });
    let cfg = TurnConfig::new(
        store.clone(),
        ModelEndpoint::new(url, "", "test", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_extra_tool(mcp_provider)
    .with_hooks(hooks)
    .with_max_steps(8);

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert!(
        chat.messages.iter().any(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .unwrap_or("")
                    .contains("mcp_stop_triggered")
        }),
        "expected custom MCP stop hook to fire: {:?}",
        chat.messages
    );
    assert!(
        !chat.messages.iter().any(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .unwrap_or("")
                    .contains("done_check_should_not_run")
        }),
        "built-in done_check must not fire when only MCP tool ran"
    );

    // 2. Pure read-only turn (`read`) must NOT trigger `done_check` or `tools = ["*"]`.
    let ro_step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let ro_step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Read note.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url2 = spawn_engine_mock_sse(vec![ro_step1, ro_step2]).await;

    let mut chat2 = Chat::new("p1");
    chat2.messages.push(json!({"role": "user", "content": "read note"}));
    store.save(&mut chat2).unwrap();
    let (stopped2, steer_rx2, follow_up_rx2) = sessions.begin_turn(&chat2.id, "p1").unwrap();
    let ws2 = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        Some(runner.clone()),
        true,
    )
    .unwrap();
    let ro_hooks = HookRunner::new(
        vec![
            crate::hooks::HookConfig {
                event: HookEvent::Stop,
                command: "echo wildcard_should_not_run && exit 1".into(),
                tools: vec!["*".into()],
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
            crate::hooks::HookConfig {
                event: HookEvent::Stop,
                command: "echo done_check_should_not_run && exit 1".into(),
                tools: vec![
                    "write".into(),
                    "edit".into(),
                    "bash".into(),
                    "lsp".into(),
                    "subagent".into(),
                ],
                timeout_secs: Some(5),
                enabled: true,
                rewrite: false,
                on_failure: crate::hooks::HookFailurePolicy::Keep,
            },
        ],
        runner,
    );
    let cfg2 = TurnConfig::new(
        store,
        ModelEndpoint::new(url2, "", "test", 32_768),
        "sys",
        ws2,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_hooks(ro_hooks)
    .with_max_steps(6);

    run_turn(&sessions, Arc::new(NoopSink), cfg2, &mut chat2, stopped2, steer_rx2, follow_up_rx2)
        .await
        .unwrap();
    sessions.end_turn(&chat2.id);

    assert_eq!(
        chat2.messages.last().unwrap()["content"].as_str(),
        Some("Read note.")
    );
    assert!(
        !chat2.messages.iter().any(|m| {
            m["role"] == "user"
                && (m["content"].as_str().unwrap_or("").contains("wildcard_should_not_run")
                    || m["content"].as_str().unwrap_or("").contains("done_check_should_not_run"))
        }),
        "read-only turn must not trigger wildcard or done_check stop hooks"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doom_loop_guard_detects_two_and_three_step_ping_pong_cycles_without_false_positives() {
    // 1. 2-step cycle (A -> B repeated 3x) triggers on the 6th call with cooldown.
    let mut guard = DoomLoopGuard::default();
    for step in 0..5 {
        let (tool, args) = if step % 2 == 0 {
            ("read", r#"{"path":"a.rs"}"#)
        } else {
            ("edit", r#"{"path":"a.rs","old_string":"x","new_string":"y"}"#)
        };
        assert!(guard.record(tool, args, "Error: mismatch").is_none(), "step {step}");
    }
    let nudge = guard
        .record("edit", r#"{"path":"a.rs","old_string":"x","new_string":"y"}"#, "Error: mismatch")
        .expect("expected 2-step cycle nudge on 6th call");
    assert!(nudge.contains("2-call cycle") && nudge.contains("read → edit"), "{nudge}");

    // Cooldown prevents spamming on the very next call.
    assert!(guard.record("read", r#"{"path":"a.rs"}"#, "ok").is_none());

    // 2. 3-step cycle (A -> B -> C repeated 3x) triggers on the 9th call.
    let mut guard3 = DoomLoopGuard::default();
    let seq = [
        ("glob", r#"{"pattern":"*.rs"}"#),
        ("grep", r#"{"pattern":"foo"}"#),
        ("read", r#"{"path":"src/lib.rs"}"#),
    ];
    for i in 0..8 {
        let (t, a) = seq[i % 3];
        assert!(guard3.record(t, a, "ok").is_none(), "step {i}");
    }
    let nudge3 = guard3
        .record(seq[2].0, seq[2].1, "ok")
        .expect("expected 3-step cycle nudge on 9th call");
    assert!(nudge3.contains("3-call cycle") && nudge3.contains("glob → grep → read"), "{nudge3}");

    // 3. Legitimate alternating read/edit across DIFFERENT files never triggers.
    let mut guard_ok = DoomLoopGuard::default();
    for i in 0..6 {
        let path = format!("file_{i}.rs");
        assert!(guard_ok.record("read", &format!(r#"{{"path":"{path}"}}"#), "ok").is_none());
        assert!(guard_ok.record("edit", &format!(r#"{{"path":"{path}"}}"#), "ok").is_none());
    }
}

#[test]
fn main_step_budget_note_fires_soft_and_final_warnings_once_at_thresholds() {
    // Default 60-step cap: soft nudge at step 54 (55/60, 5 remaining), final nudge at step 58 (59/60, 1 remaining).
    let (mut soft, mut final_n) = (false, false);
    for step in 0..54 {
        assert!(
            super::turn::main_step_budget_note(step, 60, &mut soft, &mut final_n).is_none(),
            "unexpected early nudge at step {step}"
        );
    }
    let (soft_note, soft_notice) = super::turn::main_step_budget_note(54, 60, &mut soft, &mut final_n)
        .expect("expected soft wrap-up nudge at 55/60");
    assert!(soft_note.contains("5 steps remaining"), "{soft_note}");
    assert!(soft_notice.contains("5 steps remaining"), "{soft_notice}");
    assert!(soft && !final_n);

    // Intermediate steps 55..57 stay quiet (no spam).
    for step in 55..58 {
        assert!(
            super::turn::main_step_budget_note(step, 60, &mut soft, &mut final_n).is_none(),
            "unexpected repeat nudge at step {step}"
        );
    }
    let (final_note, final_notice) = super::turn::main_step_budget_note(58, 60, &mut soft, &mut final_n)
        .expect("expected final-step nudge at 59/60");
    assert!(final_note.contains("1 step remaining") && final_note.contains("do NOT call more tools"), "{final_note}");
    assert!(final_notice.contains("final step"), "{final_notice}");
    assert!(final_n);

    // Step 59 (60/60, 0 remaining) returns None.
    assert!(super::turn::main_step_budget_note(59, 60, &mut soft, &mut final_n).is_none());

    // Small cap (max_steps = 3) emits no premature nudge.
    let (mut s3, mut f3) = (false, false);
    for step in 0..3 {
        assert!(super::turn::main_step_budget_note(step, 3, &mut s3, &mut f3).is_none());
    }
}

#[tokio::test]
async fn main_turn_injects_soft_and_final_step_budget_nudges_and_finishes_cleanly() {
    let dir = std::env::temp_dir().join(format!("entropy-step-nudge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello world\n").unwrap();

    // 5 tool-calling steps (steps 0..4) followed by a clean final summary on step 5 (max_steps = 6).
    let mut replies = Vec::new();
    for i in 0..5 {
        replies.push(format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"r{i}\",\"function\":{{\"name\":\"read\",\"arguments\":\"{{\\\"path\\\":\\\"note.txt\\\"}}\"}}}}]}}}}]}}\n\ndata: [DONE]\n\n"
        ));
    }
    replies.push(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Completed summary before cap.\"}}]}\n\ndata: [DONE]\n\n"
            .to_string(),
    );
    let url = spawn_engine_mock_sse(replies).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "inspect note.txt"}));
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
        endpoint: ModelEndpoint::new(url, "", "local", 65_536),
        system_prompt: "sys".into(),
        workspace: ws,
        approvals: ApprovalPolicy::Never,
        approval_rules: ApprovalRules::default(),
        non_interactive: false,
        subagents: None,
        extra_tools: Vec::new(),
        hooks: None,
        compaction: crate::config::CompactionConfig::default(),
        minimal_context: false,
        resource_meter: false,
        tasks_enabled: true,
        ask_user: false,
        guardian_endpoint: None,
        persistent: false,
        max_steps: 6,
        spend: None,
    };

    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .expect("turn should complete cleanly on step 6 after final-step nudge");
    sessions.end_turn(&chat.id);

    let tool_contents: Vec<&str> = chat
        .messages
        .iter()
        .filter(|m| m["role"].as_str() == Some("tool"))
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert_eq!(tool_contents.len(), 5);
    assert!(!tool_contents[0].contains("[Step budget:"));
    assert!(!tool_contents[1].contains("[Step budget:"));
    assert!(!tool_contents[2].contains("[Step budget:"));
    assert!(
        tool_contents[3].contains("2 steps remaining"),
        "expected soft wrap-up note on step 4/6: {}",
        tool_contents[3]
    );
    assert!(
        tool_contents[4].contains("1 step remaining") && tool_contents[4].contains("do NOT call more tools"),
        "expected final-step note on step 5/6: {}",
        tool_contents[4]
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Completed summary before cap.")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn turn_config_tool_definitions_gates_tasks_to_interactive_build_mode() {
    let dir = std::env::temp_dir().join(format!("entropy-tasks-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let ep = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "m", 65_536);

    // Interactive Build mode includes `tasks`.
    let build_ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let interactive_build = TurnConfig::new(store.clone(), ep.clone(), "sys", build_ws);
    let names_interactive: Vec<String> = interactive_build
        .tool_definitions()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .collect();
    assert!(names_interactive.iter().any(|n| n == "tasks"), "{names_interactive:?}");

    // Headless (`non_interactive`) Build mode omits `tasks`.
    let build_ws2 = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let headless_build =
        TurnConfig::new(store.clone(), ep.clone(), "sys", build_ws2).with_non_interactive(true);
    let names_headless: Vec<String> = headless_build
        .tool_definitions()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .collect();
    assert!(!names_headless.iter().any(|n| n == "tasks"), "{names_headless:?}");

    // Interactive Plan (read-only) mode ALSO includes `tasks` so the model can track a plan.
    let plan_ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: false }],
        None,
        false,
    )
    .unwrap();
    let interactive_plan = TurnConfig::new(store, ep, "sys", plan_ws);
    let names_plan: Vec<String> = interactive_plan
        .tool_definitions()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .collect();
    assert!(names_plan.iter().any(|n| n == "tasks"), "{names_plan:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doom_loop_guard_catches_per_file_edit_failure_streaks_and_repeated_error_signatures() {
    // 1. Varying `edit` args failing 3x on the same file (even with `read` in between) triggers nudge,
    //    and a successful edit resets the streak.
    let mut guard = DoomLoopGuard::default();
    assert!(guard.record("edit", r#"{"path":"./src/a.rs","old_string":"v1"}"#, "Error: not found").is_none());
    assert!(guard.record("read", r#"{"path":"src/a.rs"}"#, "fn main() {}").is_none());
    assert!(guard.record("edit", r#"{"path":"src/a.rs","old_string":"v2"}"#, "Error: ambiguous").is_none());
    let edit_nudge = guard
        .record("edit", r#"{"path":"src/a.rs","old_string":"v3"}"#, "Error: not found")
        .expect("expected per-file edit failure streak nudge");
    assert!(edit_nudge.contains("failed 3× on `src/a.rs`"), "{edit_nudge}");
    // Success clears the streak for src/a.rs.
    assert!(guard.record("edit", r#"{"path":"src/a.rs","old_string":"v4"}"#, "Updated src/a.rs").is_none());
    assert!(guard.record("edit", r#"{"path":"src/a.rs","old_string":"v5"}"#, "Error: not found").is_none());

    // 2. Repeated normalized `bash` error signature across edits and shifting line numbers triggers nudge.
    let mut bash_guard = DoomLoopGuard::default();
    assert!(
        bash_guard
            .record(
                "bash",
                r#"{"command":"cargo test"}"#,
                "error[E0308]: mismatched types at src/wal.rs:42:10\n(exit code 101)"
            )
            .is_none()
    );
    assert!(bash_guard.record("edit", r#"{"path":"src/wal.rs"}"#, "Updated src/wal.rs").is_none());
    assert!(
        bash_guard
            .record(
                "bash",
                r#"{"command":"cargo test --lib"}"#,
                "error[E0308]: mismatched types at src/wal.rs:58:14\n(exit code 101)"
            )
            .is_none()
    );
    assert!(bash_guard.record("edit", r#"{"path":"src/wal.rs"}"#, "Updated src/wal.rs").is_none());
    let bash_nudge = bash_guard
        .record(
            "bash",
            r#"{"command":"cargo test wal"}"#,
            "error[E0308]: mismatched types at src/wal.rs:61:5\n(exit code 101)",
        )
        .expect("expected repeated bash error signature nudge");
    assert!(bash_nudge.contains("same error 3× in a row"), "{bash_nudge}");

    // Passing `bash` run resets the streak cleanly.
    assert!(bash_guard.record("bash", r#"{"command":"cargo test"}"#, "ok\n(exit code 0)").is_none());
    assert!(
        bash_guard
            .record(
                "bash",
                r#"{"command":"cargo test"}"#,
                "error[E0308]: mismatched types at src/wal.rs:61:5\n(exit code 101)"
            )
            .is_none()
    );
}

#[tokio::test]
async fn compaction_retries_with_shrunk_transcript_on_context_overflow() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_lengths = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let seen_clone = Arc::clone(&seen_lengths);

    let server = tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                let n = sock.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr = String::from_utf8_lossy(&buf[..pos]);
                    let content_len: usize = hdr
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok()).flatten()
                        })
                        .unwrap_or(0);
                    let body_start = pos + 4;
                    while buf.len() < body_start + content_len {
                        let m = sock.read(&mut tmp).await.unwrap();
                        if m == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..m]);
                    }
                    let body: Value = serde_json::from_slice(&buf[body_start..body_start + content_len]).unwrap();
                    let user_len = body["messages"][1]["content"].as_str().unwrap_or("").len();
                    seen_clone.lock().unwrap().push(user_len);
                    break;
                }
            }
            if attempt == 0 {
                let err_body = r#"{"error":{"message":"prompt exceeds maximum context length"}}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err_body.len(),
                    err_body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            } else {
                let ok_body = r#"{"choices":[{"message":{"content":"- Goal: fix WAL\n- Next: run tests"}}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    ok_body.len(),
                    ok_body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        }
    });

    let dir = std::env::temp_dir().join(format!("entropy-compact-shrink-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "Fix WAL corruption bug"}),
        json!({"role": "assistant", "content": "a".repeat(2_000)}),
        json!({"role": "assistant", "content": "b".repeat(2_000)}),
        json!({"role": "user", "content": "continue"}),
        json!({"role": "assistant", "content": "ok"}),
    ];

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-model",
        16_384,
    );
    let summary = super::compact_chat(&store, &ep, &mut chat, 2)
        .await
        .unwrap()
        .expect("compaction should succeed on shrink retry");
    assert!(summary.contains("Fix WAL") || summary.contains("fix WAL"), "{summary}");
    let lens = seen_lengths.lock().unwrap().clone();
    assert_eq!(lens.len(), 2);
    assert!(lens[1] < lens[0], "second attempt should send shrunk prompt: {lens:?}");

    server.await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doom_loop_guard_ignores_passing_zero_failed_summary_lines() {
    let mut guard = super::DoomLoopGuard::default();
    let run1 = "test result: ok. 10 passed; 0 failed; 0 ignored\nerror[E0308]: mismatched types\n(exit code 101)";
    let run2 = "test result: ok. 10 passed; 0 failed; 0 ignored\nerror[E0425]: cannot find value `x`\n(exit code 101)";
    let run3 = "test result: ok. 10 passed; 0 failed; 0 ignored\nerror[E0599]: no method named `foo`\n(exit code 101)";
    assert!(guard.record("bash", r#"{"command":"cargo test"}"#, run1).is_none());
    assert!(guard.record("bash", r#"{"command":"cargo test --all"}"#, run2).is_none());
    assert!(
        guard.record("bash", r#"{"command":"cargo test --workspace"}"#, run3).is_none(),
        "distinct failures preceded by `0 failed` passing suites must not trigger doom loop"
    );
}

#[tokio::test]
async fn drains_steering_message_queued_during_stage2_compaction_before_next_inference() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!(
        "entropy-steer-compact-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let sessions = Arc::new(SessionManager::new());

    let mut chat = Chat::new("p1");
    // Exceed 80% of a 4,096-token window so Stage 2 compaction fires on step 0.
    chat.messages = vec![
        json!({"role": "user", "content": "Investigate module A."}),
        json!({"role": "assistant", "content": "a".repeat(6_000)}),
        json!({"role": "user", "content": "Now investigate module B."}),
        json!({"role": "assistant", "content": "b".repeat(6_000)}),
        json!({"role": "user", "content": "Summarize both."}),
    ];
    store.save(&mut chat).unwrap();
    let chat_id = chat.id.clone();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let sessions_srv = Arc::clone(&sessions);
    let chat_id_srv = chat_id.clone();
    let saw_steer_in_inference = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_steer_srv = Arc::clone(&saw_steer_in_inference);

    let server = tokio::spawn(async move {
        // Request 1: Stage 2 compaction call (non-streaming JSON). Queue a steering message
        // while compaction is executing.
        let (mut sock1, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let _ = sock1.read(&mut buf).await;
        assert!(
            sessions_srv.steer(&chat_id_srv, json!({"role": "user", "content": "STEER_SWITCH_TO_C"})),
            "steer should enqueue during compaction"
        );
        let compact_body = r#"{"choices":[{"message":{"content":"Compacted summary of A and B."}}]}"#;
        let resp1 = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            compact_body.len(),
            compact_body
        );
        let _ = sock1.write_all(resp1.as_bytes()).await;

        // Request 2: Immediate post-compaction inference call (SSE). Must already contain the steer!
        let (mut sock2, _) = listener.accept().await.unwrap();
        let mut req2 = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            match tokio::time::timeout(Duration::from_millis(200), sock2.read(&mut tmp)).await {
                Ok(Ok(0)) | Err(_) => break,
                Ok(Ok(n)) => {
                    req2.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = req2.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req2[..pos]);
                        let cl = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if req2.len() >= pos + 4 + cl {
                            break;
                        }
                    }
                }
                Ok(Err(_)) => break,
            }
        }
        let body2 = String::from_utf8_lossy(&req2);
        if body2.contains("STEER_SWITCH_TO_C") {
            saw_steer_srv.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Switched to C.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let resp2 = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse.len(),
            sse
        );
        let _ = sock2.write_all(resp2.as_bytes()).await;
    });

    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: false }],
        None,
        false,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(format!("http://{addr}/v1/chat/completions"), "", "local-model", 4_096),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_max_steps(4);
    let sink = Arc::new(CollectingSink::new());
    run_turn(&sessions, sink, cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    server.await.unwrap();

    assert!(
        saw_steer_in_inference.load(std::sync::atomic::Ordering::SeqCst),
        "steering message queued during Stage 2 compaction must appear in the immediate next inference call"
    );
    assert_eq!(chat.messages.last().unwrap()["content"].as_str(), Some("Switched to C."));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn first_step_effort_applies_only_to_initial_inference_request_of_turn() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir = std::env::temp_dir().join(format!(
        "entropy-first-step-effort-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello world\n").unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let sessions = Arc::new(SessionManager::new());

    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "Read note.txt"}));
    store.save(&mut chat).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_efforts: Arc<std::sync::Mutex<Vec<Option<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_srv = Arc::clone(&seen_efforts);

    let server = tokio::spawn(async move {
        let replies = [
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"note.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Read note.txt: hello world.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ];
        for sse in replies {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                match tokio::time::timeout(Duration::from_millis(200), sock.read(&mut tmp)).await {
                    Ok(Ok(0)) | Err(_) => break,
                    Ok(Ok(n)) => {
                        req.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&req[..pos]);
                            let cl = headers
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse::<usize>().ok())
                                        .flatten()
                                })
                                .unwrap_or(0);
                            if req.len() >= pos + 4 + cl {
                                break;
                            }
                        }
                    }
                    Ok(Err(_)) => break,
                }
            }
            if let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n")
                && let Ok(val) = serde_json::from_slice::<Value>(&req[pos + 4..])
            {
                let eff = val["reasoning_effort"].as_str().map(str::to_string);
                seen_srv.lock().unwrap().push(eff);
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: false }],
        None,
        false,
    )
    .unwrap();
    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "qwen4-35b-a3b",
        32_768,
    )
    .with_reasoning_effort(crate::models::ReasoningEffort::Low)
    .with_first_step_effort(crate::models::ReasoningEffort::High);
    let cfg = TurnConfig::new(store, ep, "sys", ws)
        .with_approvals(ApprovalPolicy::Never)
        .with_max_steps(4);
    let sink = Arc::new(CollectingSink::new());
    run_turn(&sessions, sink, cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    server.await.unwrap();

    let recorded = seen_efforts.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![Some("high".to_string()), Some("low".to_string())],
        "step 0 must use first_step_effort (`high`) and tool follow-up step 1 must drop back to `low`"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tasks_tool_does_not_hang_when_existing_task_has_usize_max_id() {
    let mut chat = Chat::new("p_tasks_max");
    let sink = CollectingSink::new();
    let max_id = usize::MAX.to_string();
    let _ = run_tasks_tool(
        &mut chat,
        &serde_json::json!({
            "items": [{ "id": max_id, "title": "extreme id", "status": "pending" }]
        })
        .to_string(),
        &sink,
    );
    assert_eq!(chat.tasks.len(), 1);
    let _ = run_tasks_tool(
        &mut chat,
        &serde_json::json!({
            "update": [{ "title": "auto id after usize::MAX", "status": "in_progress" }]
        })
        .to_string(),
        &sink,
    );
    assert_eq!(chat.tasks.len(), 2);
    assert_eq!(chat.tasks[1].id, "1");
}

#[tokio::test]
async fn run_turn_recovers_from_repetition_abort_inside_inline_think() {
    let dir = std::env::temp_dir().join(format!("entropy-rep-inline-think-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut sse_loop = String::from(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<think>Checking the header parser carefully.\\n\"}}]}\n\n",
    );
    for _ in 0..10 {
        sse_loop.push_str(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Repeating the exact same stuck thought over and over again.\\n\"}}]}\n\n",
        );
    }
    sse_loop.push_str("data: [DONE]\n\n");

    let sse_recovered = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Recovered final answer.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let (url, captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![sse_loop, sse_recovered]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "analyze"}));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let sink = Arc::new(CollectingSink::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "qwen4-35b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(4);

    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let reqs = captured.lock().unwrap();
    assert_eq!(
        reqs.len(),
        2,
        "repetition abort inside inline <think> must trigger single-shot recovery"
    );
    let second_req: Value = serde_json::from_str(&reqs[1]).unwrap();
    assert_eq!(second_req["reasoning_effort"], json!("none"));
    assert!(
        second_req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("reasoning repeated degenerately"))),
        "expected reasoning-repetition recovery nudge in second request: {second_req}"
    );
    let last = chat.messages.last().unwrap();
    assert_eq!(last["role"], json!("assistant"));
    assert_eq!(last["content"], json!("Recovered final answer."));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sse_usage_handles_zero_total_tokens_and_empty_usage_timings_fallback() {
    // 1. Non-zero prompt/completion tokens must not be dropped when a gateway emits `total_tokens: 0`.
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let zero_total = br#"data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":300,"total_tokens":0}}"#;
    consume_sse_event(zero_total, &mut reply, &mut calls).unwrap();
    let u = reply.usage.expect("usage should be preserved when total_tokens is 0");
    assert_eq!(u.prompt_tokens, 1200);
    assert_eq!(u.completion_tokens, 300);
    assert_eq!(u.total_tokens, 1500);

    // 2. Empty/zero `usage` alongside `timings` must fall back to `timings`.
    let mut timings_reply = StreamReply::default();
    let empty_usage_with_timings =
        br#"data: {"choices":[],"usage":{},"timings":{"cache_n":800,"prompt_n":200,"predicted_n":50}}"#;
    consume_sse_event(empty_usage_with_timings, &mut timings_reply, &mut calls).unwrap();
    let tu = timings_reply
        .usage
        .expect("timings fallback should populate usage when usage object is empty");
    assert_eq!(tu.prompt_tokens, 1000);
    assert_eq!(tu.completion_tokens, 50);
    assert_eq!(tu.total_tokens, 1050);
    assert_eq!(tu.cached_tokens, 800);
}

#[test]
fn replay_policy_for_tool_call_fails_closed_on_malformed_subagent_args() {
    let dir = std::env::temp_dir().join(format!("entropy-replay-subagent-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let sub = Arc::new(SlowSubagent {
        active: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        peak: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let cfg = TurnConfig::new(
        ChatStore::at(dir.join("chats")),
        ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "test", 32_768),
        "sys",
        ws,
    )
    .with_subagents(sub);

    for bad_args in [
        "",
        "not json",
        "[]",
        r#"{"prompt":"edit","mode":"workt"#,
        r#"{"prompt":"edit","mode":123}"#,
        r#"{"prompt":"edit","apply_patch":true}"#,
        r#"{"prompt":"edit","mode":"worktree"}"#,
    ] {
        let call = ToolCall {
            id: "s1".into(),
            name: "subagent".into(),
            arguments: bad_args.into(),
        };
        assert_eq!(
            turn::replay_policy_for_tool_call(&call, &cfg),
            crate::tools::ReplayPolicy::Unsafe,
            "expected Unsafe for subagent args: {bad_args}"
        );
    }

    let ok_ro = ToolCall {
        id: "s2".into(),
        name: "subagent".into(),
        arguments: r#"{"prompt":"inspect","mode":"read_only"}"#.into(),
    };
    assert_eq!(
        turn::replay_policy_for_tool_call(&ok_ro, &cfg),
        crate::tools::ReplayPolicy::Safe
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recovery_effort_override_respects_model_capabilities_and_explicit_off() {
    use crate::WireProtocol;
    use crate::models::ReasoningEffort;

    // Non-reasoning OpenAI Responses and non-thinking Gemini models must not receive `Low`.
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::OpenAiResponses,
            "gpt-4o",
            ReasoningEffort::Auto,
            false,
        ),
        None
    );
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::GoogleGenAi,
            "gemini-2.0-flash",
            ReasoningEffort::Auto,
            false,
        ),
        None
    );
    // Explicit `Off` must never be upgraded to `Low` on any protocol.
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::OpenAiResponses,
            "gpt-5",
            ReasoningEffort::Off,
            true,
        ),
        None
    );
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::GoogleGenAi,
            "gemini-2.5-pro",
            ReasoningEffort::Off,
            true,
        ),
        None
    );
    // Reasoning models with Auto/High temper cleanly to Low.
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::OpenAiResponses,
            "gpt-5",
            ReasoningEffort::Auto,
            true,
        ),
        Some(ReasoningEffort::Low)
    );
    assert_eq!(
        turn::recovery_effort_override(
            WireProtocol::GoogleGenAi,
            "gemini-2.5-pro",
            ReasoningEffort::High,
            true,
        ),
        Some(ReasoningEffort::Low)
    );
}

#[test]
fn format_task_list_and_tasks_tool_preserve_real_ids_after_remove_and_for_integer_ids() {
    let mut chat = Chat::new("p1");
    let sink = CollectingSink::new();

    // Create tasks with integer IDs and custom string IDs.
    let out1 = run_tasks_tool(
        &mut chat,
        r#"{"items":[{"id":1,"title":"Step A"},{"id":2,"title":"Step B"},{"id":"tests","title":"Step C"}]}"#,
        &sink,
    );
    assert!(out1.contains("1. [ ] Step A"), "{out1}");
    assert!(out1.contains("2. [ ] Step B"), "{out1}");
    assert!(out1.contains("tests. [ ] Step C"), "{out1}");

    // Removing task "1" must keep displaying "2" (not renumbered "1") and "tests".
    let out2 = run_tasks_tool(&mut chat, r#"{"remove":["1"]}"#, &sink);
    assert!(out2.contains("2. [ ] Step B"), "{out2}");
    assert!(out2.contains("tests. [ ] Step C"), "{out2}");
    assert!(!out2.contains("1. [ ] Step B"), "{out2}");

    // Updating id "2" updates Step B accurately.
    let out3 = run_tasks_tool(
        &mut chat,
        r#"{"update":[{"id":"2","status":"done"}]}"#,
        &sink,
    );
    assert!(out3.contains("2. [x] Step B"), "{out3}");
    assert!(out3.contains("tests. [ ] Step C"), "{out3}");
}

#[test]
fn replay_policy_for_tool_call_treats_mutating_tasks_and_disabled_subagent_as_unsafe() {
    use crate::tools::ReplayPolicy;
    let dir = std::env::temp_dir().join(format!(
        "entropy-replay-tasks-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(&dir);
    let ws = Workspace::new(
        &[crate::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap();
    let ep = ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "m", 8192);
    let cfg = TurnConfig::new(store, ep, "sys", ws);
    let make_call = |name: &str, args: &str| ToolCall {
        id: "call_1".into(),
        name: name.into(),
        arguments: args.into(),
    };

    assert_eq!(
        turn::replay_policy_for_tool_call(&make_call("tasks", r#"{}"#), &cfg),
        ReplayPolicy::Safe
    );
    for mutating in [
        r#"{"clear":true}"#,
        r#"{"items":[{"title":"Step 1"}]}"#,
        r#"{"update":[{"id":"1","status":"done"}]}"#,
        r#"{"remove":["1"]}"#,
        "not json",
    ] {
        assert_eq!(
            turn::replay_policy_for_tool_call(&make_call("tasks", mutating), &cfg),
            ReplayPolicy::Unsafe,
            "mutating/malformed tasks call `{mutating}` must not auto-replay"
        );
    }
    assert_eq!(
        turn::replay_policy_for_tool_call(&make_call("subagent", r#"{"mode":"read_only"}"#), &cfg),
        ReplayPolicy::Unsafe,
        "subagent call must be Unsafe when no subagent handler is configured"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn session_start_hook_does_not_refire_after_compaction_but_fires_after_clear() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-session-start-compact-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let marker = dir.join("fired.log");
    let store = ChatStore::at(dir.join("chats"));
    let sessions = SessionManager::new();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let hooks = HookRunner::new(
        vec![crate::hooks::HookConfig {
            event: HookEvent::SessionStart,
            command: format!("echo fired >> \"{}\"", marker.display()),
            tools: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
            rewrite: false,
            on_failure: crate::hooks::HookFailurePolicy::Keep,
        }],
        runner.clone(),
    );

    // Build a multi-turn chat compacted past all prior user messages, then run another turn.
    let url = spawn_engine_mock_sse(vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"After compact.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
        "data: {\"choices\":[{\"delta\":{\"content\":\"After clear.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
    ])
    .await;
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "turn 1"}));
    chat.messages.push(json!({"role": "assistant", "content": "reply 1"}));
    chat.messages.push(json!({"role": "user", "content": "turn 2"}));
    chat.messages.push(json!({"role": "assistant", "content": "reply 2"}));
    chat.compaction = Some(crate::chat::Compaction {
        summary: "Earlier context".into(),
        before_index: chat.messages.len(),
        created: 1,
        read_files: Vec::new(),
        modified_files: Vec::new(),
        tasks: Vec::new(),
        pinned_user_prompt: None,
        user_constraints: Vec::new(),
    });
    chat.messages.push(json!({"role": "user", "content": "turn 3 after compact"}));
    store.save(&mut chat).unwrap();

    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner.clone()),
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store.clone(),
        ModelEndpoint::new(&url, "", "test", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_hooks(hooks.clone());
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    assert!(
        !marker.exists(),
        "SessionStart must not re-fire mid-session after compaction"
    );

    // After `/clear`, the next user turn IS a fresh logical session and MUST fire SessionStart.
    chat.clear_context();
    chat.messages.push(json!({"role": "user", "content": "fresh after clear"}));
    store.save(&mut chat).unwrap();
    let (stopped2, steer_rx2, follow_up_rx2) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws2 = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap();
    let cfg2 = TurnConfig::new(
        store,
        ModelEndpoint::new(&url, "", "test", 32_768),
        "sys",
        ws2,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_hooks(hooks);
    run_turn(&sessions, Arc::new(NoopSink), cfg2, &mut chat, stopped2, steer_rx2, follow_up_rx2)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    assert!(
        marker.exists(),
        "SessionStart must fire on opening turn after /clear"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn normalize_inline_thinking_splits_prompt_prefilled_closing_tag_without_false_positives() {
    // Qwen3/Qwen4/DeepSeek templates pre-fill `<think>\n` in the prompt so servers without a
    // reasoning parser emit `reasoning...\n</think>\nanswer`.
    let mut reply = StreamReply {
        content: "Checking the files first.\n</think>\n\nThe answer is 42.".into(),
        ..Default::default()
    };
    normalize_inline_thinking(&mut reply);
    assert_eq!(reply.reasoning, "Checking the files first.");
    assert_eq!(reply.content, "The answer is 42.");

    // Must not false-positive when `</think>` is discussed inside inline code, fenced code, quotes,
    // or mid-sentence prose.
    for safe in [
        "Use `</think>` to end reasoning.\n",
        "```xml\n</think>\n```\nDone.",
        "The </think> tag closes reasoning.",
        "The closing tag is \"</think>\"\n",
        "Example: <think>hello</think> in the middle.",
    ] {
        let mut r = StreamReply {
            content: safe.into(),
            ..Default::default()
        };
        normalize_inline_thinking(&mut r);
        assert!(r.reasoning.is_empty(), "unexpected split on {safe:?}");
        assert_eq!(r.content, safe);
    }
}

#[test]
fn sse_empty_reasoning_content_does_not_shadow_reasoning_field() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();
    let payload = format!(
        "data: {}",
        json!({
            "choices": [{
                "delta": {
                    "reasoning_content": "",
                    "reasoning": "step one"
                }
            }]
        })
    );
    crate::engine::sse::consume_sse_event(payload.as_bytes(), &mut reply, &mut calls).unwrap();
    assert_eq!(reply.reasoning, "step one");
}

#[test]
fn stream_reply_detects_thinking_only_and_malformed_tool_call_stops() {
    let thinking_only = StreamReply {
        reasoning: "I should read Cargo.toml next.".into(),
        stop_reason: Some(StopReason::Stop),
        ..Default::default()
    };
    assert!(thinking_only.is_thinking_only_stop());
    assert!(!thinking_only.is_cut_mid_thought());

    let truncated_thought = StreamReply {
        reasoning: "cut off".into(),
        stop_reason: Some(StopReason::Length),
        ..Default::default()
    };
    assert!(!truncated_thought.is_thinking_only_stop());
    assert!(truncated_thought.is_cut_mid_thought());

    let malformed = StreamReply {
        stop_reason: Some(StopReason::Other("MALFORMED_FUNCTION_CALL".into())),
        ..Default::default()
    };
    assert!(malformed.is_malformed_tool_call_stop());
}

#[test]
fn inline_triple_backtick_span_at_line_start_does_not_swallow_think_or_unparsed_tool_call() {
    // 1. Prompt-prefilled closing `</think>` after a line starting with inline triple backticks.
    let mut r = StreamReply {
        content: "```foo``` note\n</think>\nFinal visible answer.".into(),
        ..Default::default()
    };
    normalize_inline_thinking(&mut r);
    assert_eq!(r.reasoning, "```foo``` note");
    assert_eq!(r.content, "Final visible answer.");

    // 2. Unparsed tool-call detection after a line starting with inline triple backticks.
    let leaked = "```foo``` note\n<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>";
    assert!(contains_unparsed_tool_call(leaked, &["read"]));
}

#[test]
fn unmatched_backtick_in_prefilled_thinking_does_not_blind_closing_think_tag() {
    // A single stray backtick in prompt-prefilled thinking must stay literal per CommonMark §6.1.
    let mut r = StreamReply {
        content: "Checking ` stray backtick in reasoning.\n</think>\nFinal visible answer.".into(),
        ..Default::default()
    };
    normalize_inline_thinking(&mut r);
    assert_eq!(r.reasoning, "Checking ` stray backtick in reasoning.");
    assert_eq!(r.content, "Final visible answer.");

    // Matched inline code spans quoting `</think>` still do NOT prematurely split reasoning.
    let mut r2 = StreamReply {
        content: "We should avoid emitting `</think>` prematurely.\n</think>\nReal answer.".into(),
        ..Default::default()
    };
    normalize_inline_thinking(&mut r2);
    assert_eq!(
        r2.reasoning,
        "We should avoid emitting `</think>` prematurely."
    );
    assert_eq!(r2.content, "Real answer.");

    // Pathological input with many distinct unmatched backtick run lengths stays linear time.
    let mut pathological = String::new();
    for len in 1..=200 {
        for _ in 0..len {
            pathological.push('`');
        }
        pathological.push(' ');
    }
    pathological.push_str("\n</think>\nDone.");
    let mut r3 = StreamReply {
        content: pathological,
        ..Default::default()
    };
    normalize_inline_thinking(&mut r3);
    assert_eq!(r3.content, "Done.");
}

#[tokio::test]
async fn doom_loop_circuit_breaker_respects_late_steering_message() {
    let dir = std::env::temp_dir().join(format!("entropy-doom-late-steer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Repeat the identical tool call until the 5th doom-loop nudge (`CIRCUIT_BREAKER_NUDGES = 5`,
    // which fires on the 7th identical call: calls 1..2 ok, calls 3..7 = nudges 1..5).
    // During call #7 (the final single-call batch), inject a user steering message so the turn
    // must reset `doom_guard`, NOT trigger the circuit breaker, and reach step 8.
    let call_step = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"noop\",\"arguments\":\"{\\\"k\\\":1}\"}}]}}]}\n\ndata: [DONE]\n\n".to_string();
    let mut responses: Vec<String> = (0..7).map(|_| call_step.clone()).collect();
    responses.push(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Pivoted after steer.\"}}]}\n\ndata: [DONE]\n\n"
            .to_string(),
    );
    let url = spawn_engine_mock_sse(responses).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "start"}));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();

    struct LateSteerTool {
        sessions: Arc<SessionManager>,
        chat_id: String,
        calls: std::sync::atomic::AtomicUsize,
    }
    impl ToolProvider for LateSteerTool {
        fn definitions(&self) -> Vec<Value> {
            vec![json!({
                "type": "function",
                "function": {
                    "name": "noop",
                    "description": "noop",
                    "parameters": { "type": "object", "properties": {} }
                }
            })]
        }
        fn handles(&self, name: &str) -> bool {
            name == "noop"
        }
        fn needs_approval(&self, _name: &str, _policy: ApprovalPolicy) -> bool {
            false
        }
        fn run(
            &self,
            _name: &str,
            _arguments: &str,
            _cancel: watch::Receiver<bool>,
            _on_output: Option<OutputCallback>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            Box::pin(async move {
                if n == 7 {
                    self.sessions.steer(
                        &self.chat_id,
                        json!({"role": "user", "content": "try a different approach"}),
                    );
                }
                "ok".into()
            })
        }
    }

    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        true,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "test", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(10)
    .with_extra_tools(vec![Arc::new(LateSteerTool {
        sessions: Arc::clone(&sessions),
        chat_id: chat.id.clone(),
        calls: std::sync::atomic::AtomicUsize::new(0),
    })]);

    let sink: Arc<dyn EventSink> = Arc::new(crate::EventLog::new(64));
    run_turn(
        &sessions,
        sink,
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    let last_content = chat
        .messages
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    assert_eq!(
        last_content, "Pivoted after steer.",
        "late steering message must prevent doom-loop circuit breaker from terminating turn: {:?}",
        chat.messages
    );
    assert!(
        !chat.messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("Stopped automatically after repeated tool-call loops"))
        }),
        "circuit breaker stop message must not be emitted when user steered"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_policy_rejects_disabled_extra_tools_and_unavailable_lsp() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-replay-policy-disabled-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: false,
        }],
        None,
        false,
    )
    .unwrap();
    // No extra_tools and no LSP attached.
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new("http://127.0.0.1:9/v1/chat/completions", "", "test", 32_768),
        "sys",
        ws,
    );

    for disabled_tool in [
        "web_fetch",
        "web_search",
        "mcp_discover",
        "mcp_resource",
        "mcp_prompt",
        "lsp",
        "subagent",
    ] {
        let call = ToolCall {
            id: format!("c_{disabled_tool}"),
            name: disabled_tool.into(),
            arguments: r#"{"action":"hover"}"#.into(),
        };
        assert_eq!(
            super::turn::replay_policy_for_tool_call(&call, &cfg),
            crate::tools::ReplayPolicy::Unsafe,
            "disabled tool `{disabled_tool}` must not be classified as safe to replay"
        );
    }

    for builtin_ro in ["read", "glob", "grep", "tasks"] {
        let call = ToolCall {
            id: format!("c_{builtin_ro}"),
            name: builtin_ro.into(),
            arguments: "{}".into(),
        };
        assert_eq!(
            super::turn::replay_policy_for_tool_call(&call, &cfg),
            crate::tools::ReplayPolicy::Safe,
            "built-in read-only tool `{builtin_ro}` should stay replay-safe"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doom_loop_guard_canonicalizes_json_key_order_despite_preserve_order() {
    let mut guard = DoomLoopGuard::default();
    assert!(guard.record("read", r#"{"path":"src/lib.rs","offset":1}"#, "ok").is_none());
    assert!(guard.record("read", r#"{"offset":1,"path":"src/lib.rs"}"#, "ok").is_none());
    assert!(
        guard
            .record("read", r#"{"path":"src/lib.rs","offset":1}"#, "ok")
            .is_some(),
        "identical tool arguments with reordered JSON keys must trigger DoomLoopGuard"
    );
}

#[test]
fn sse_redirected_unnamed_slot_is_not_overwritten_by_named_call_on_that_wire_index() {
    let mut reply = StreamReply::default();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut state = OpenAiStreamState::default();

    // Call 1: unnamed on index 0 with complete JSON args -> slot 0.
    consume_sse_event_with_state(
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#,
        &mut reply,
        &mut calls,
        &mut state,
    )
    .unwrap();
    // Call 2: unnamed on index 0 again with empty args -> redirected to slot 1.
    consume_sse_event_with_state(
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read","arguments":""}}]}}]}"#,
        &mut reply,
        &mut calls,
        &mut state,
    )
    .unwrap();
    // Call 3: named call arriving on wire index 1 must allocate slot 2 rather than overwriting slot 1.
    consume_sse_event_with_state(
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_3","function":{"name":"read","arguments":"{\"path\":\"c.rs\"}"}}]}}]}"#,
        &mut reply,
        &mut calls,
        &mut state,
    )
    .unwrap();

    assert_eq!(calls.len(), 3, "expected 3 distinct tool calls, got {calls:?}");
    assert_eq!(calls[2].id, "call_3");
    assert!(calls[2].arguments.contains("c.rs"));
}

#[tokio::test]
async fn minimal_context_tail_recovery_does_not_replay_disabled_read_tool() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-minctx-recovery-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello\n").unwrap();

    let final_sse =
        "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered cleanly.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
            .to_string();
    let url = spawn_engine_mock_sse(vec![final_sse]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "read note.txt"}));
    chat.messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_read_1",
            "type": "function",
            "function": {"name": "read", "arguments": "{\"path\":\"note.txt\"}"}
        }]
    }));
    store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner),
        true,
    )
    .unwrap()
    .with_bash_only(true);
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "test", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_minimal_context(true);
    let sink = Arc::new(CollectingSink::new());

    run_turn(&sessions, sink, cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let tool_msg = chat
        .messages
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == "call_read_1")
        .expect("expected reconciled tool message");
    let content = tool_msg["content"].as_str().unwrap_or("");
    assert!(
        content.starts_with("Interrupted:"),
        "minimal_context recovery must record an interrupted receipt instead of executing disabled `read`, got: {content}"
    );
    assert!(
        !content.contains("only exposes the `bash` tool"),
        "disabled `read` tool must not be executed during minimal_context recovery: {content}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stray_backtick_in_thinking_prose_does_not_swallow_closing_think_tag() {
    // Explicit `<think>` with a stray backtick in thought prose and inline code in the answer.
    let mut reply = StreamReply {
        content: "<think>\nCheck for a stray ` character in the input.\n</think>\nUpdate `src/lib.rs` to handle it.".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut reply);
    assert!(!reply.cut_mid_thought);
    assert!(reply.reasoning.contains("stray ` character"));
    assert_eq!(reply.content, "Update `src/lib.rs` to handle it.");

    // Prompt-prefilled (unopened) `</think>` with stray backtick in thought prose and backticks in answer.
    let mut prefilled = StreamReply {
        content: "Check for a stray ` character.\n</think>\nRun `cargo test` now.".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut prefilled);
    assert!(!prefilled.cut_mid_thought);
    assert!(prefilled.reasoning.contains("stray ` character"));
    assert_eq!(prefilled.content, "Run `cargo test` now.");
}

#[test]
fn tasks_items_replacement_deduplicates_explicit_and_default_ids() {
    let mut chat = Chat::new("proj");
    let sink = CollectingSink::new();
    let args = json!({
        "items": [
            { "id": "2", "title": "First", "status": "pending" },
            { "title": "Second", "status": "pending" },
            { "id": "2", "title": "Duplicate explicit", "status": "pending" },
            { "title": "Fourth", "status": "pending" }
        ]
    })
    .to_string();
    let _ = run_tasks_tool(&mut chat, &args, &sink);
    let ids: Vec<&str> = chat.tasks.iter().map(|t| t.id.as_str()).collect();
    let unique: std::collections::HashSet<&str> = ids.iter().copied().collect();
    assert_eq!(ids.len(), 4);
    assert_eq!(unique.len(), 4, "task IDs must be unique: {ids:?}");
    assert_eq!(ids[0], "2");
}

#[test]
fn unopened_closing_think_tag_splits_when_adjacent_to_backticks_or_quotes() {
    let mut after_code = StreamReply {
        content: "Check `foo`</think>\nFinal answer.".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut after_code);
    assert_eq!(after_code.reasoning, "Check `foo`");
    assert_eq!(after_code.content, "Final answer.");

    let mut after_quote = StreamReply {
        content: "Return \"ok\"</think>\nok".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut after_quote);
    assert_eq!(after_quote.reasoning, "Return \"ok\"");
    assert_eq!(after_quote.content, "ok");

    let mut before_quote = StreamReply {
        content: "reasoning\n</think>\"Quoted answer\"".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut before_quote);
    assert_eq!(before_quote.reasoning, "reasoning");
    assert_eq!(before_quote.content, "\"Quoted answer\"");

    // Standalone quoted tag on both sides must still be treated as literal prose.
    let mut quoted_both = StreamReply {
        content: "Never emit \"</think>\"\nin prose.".into(),
        ..Default::default()
    };
    crate::engine::sse::normalize_inline_thinking(&mut quoted_both);
    assert!(quoted_both.reasoning.is_empty());
    assert!(quoted_both.content.contains("\"</think>\""));
}

#[test]
fn sse_zero_cached_tokens_does_not_clobber_prior_or_fallback_cache_hits() {
    let mut reply = StreamReply::default();
    let mut calls = Vec::new();

    // Chunk 1 reports cached_tokens = 400; chunk 2 reports cached_tokens = 0 with completion_tokens.
    let ev1 = format!(
        "data: {}\n",
        json!({
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 0,
                "prompt_tokens_details": { "cached_tokens": 400 }
            }
        })
    );
    let ev2 = format!(
        "data: {}\n",
        json!({
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 85,
                "prompt_tokens_details": { "cached_tokens": 0 }
            }
        })
    );
    crate::engine::sse::consume_sse_event(ev1.as_bytes(), &mut reply, &mut calls).unwrap();
    crate::engine::sse::consume_sse_event(ev2.as_bytes(), &mut reply, &mut calls).unwrap();
    let usage = reply.usage.expect("usage recorded");
    assert_eq!(usage.prompt_tokens, 1200);
    assert_eq!(usage.completion_tokens, 85);
    assert_eq!(usage.cached_tokens, 400);

    // Same chunk emitting cached_tokens: 0 alongside timings.cache_n: 1800 falls through to cache_n.
    let mut reply2 = StreamReply::default();
    let mut calls2 = Vec::new();
    let ev3 = format!(
        "data: {}\n",
        json!({
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 50,
                "prompt_tokens_details": { "cached_tokens": 0 }
            },
            "timings": { "cache_n": 1800 }
        })
    );
    crate::engine::sse::consume_sse_event(ev3.as_bytes(), &mut reply2, &mut calls2).unwrap();
    assert_eq!(reply2.usage.expect("usage recorded").cached_tokens, 1800);
}

#[tokio::test]
async fn ask_user_tool_emits_question_waits_for_answer_and_respects_gating() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-ask-user-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Verify TurnConfig::tool_definitions gating for `ask_user`.
    let store = ChatStore::at(dir.join("chats"));
    let mk_ws = || {
        Workspace::new(
            &[crate::tools::WorkspaceFolder {
                path: dir.clone(),
                writable: true,
            }],
            None,
            true,
        )
        .unwrap()
    };
    let base_ep = ModelEndpoint::new("http://127.0.0.1:1/v1/chat/completions", "", "m", 32_768);
    let has_ask = |cfg: &TurnConfig| {
        cfg.tool_definitions()
            .iter()
            .any(|t| t["function"]["name"] == "ask_user")
    };
    assert!(!has_ask(&TurnConfig::new(store.clone(), base_ep.clone(), "sys", mk_ws())));
    assert!(has_ask(
        &TurnConfig::new(store.clone(), base_ep.clone(), "sys", mk_ws()).with_ask_user(true)
    ));
    assert!(!has_ask(
        &TurnConfig::new(store.clone(), base_ep.clone(), "sys", mk_ws())
            .with_ask_user(true)
            .with_non_interactive(true)
    ));
    assert!(!has_ask(
        &TurnConfig::new(store.clone(), base_ep.clone(), "sys", mk_ws())
            .with_ask_user(true)
            .with_minimal_context(true)
    ));

    // 2. End-to-end turn: model invokes `ask_user`, host answers via SessionManager, model finishes.
    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_ask_1\",\"function\":{\"name\":\"ask_user\",\"arguments\":\"{\\\"questions\\\":[{\\\"question\\\":\\\"Choose DB?\\\",\\\"options\\\":[\\\"(Recommended) SQLite\\\",\\\"Postgres\\\"]}]}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Using SQLite as chosen.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let mut chat = Chat::new("proj");
    chat.messages
        .push(crate::attachments::build_user_message("Build storage", &[], None));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    let events = Arc::new(std::sync::Mutex::new(Vec::<HarnessEvent>::new()));
    struct RecordSink {
        events: Arc<std::sync::Mutex<Vec<HarnessEvent>>>,
        sessions: Arc<SessionManager>,
    }
    impl EventSink for RecordSink {
        fn emit(&self, event: HarnessEvent) {
            if let HarnessEvent::UserQuestion {
                ref request_id,
                ref questions,
                ..
            } = event
            {
                assert_eq!(questions.len(), 1);
                assert_eq!(questions[0].question, "Choose DB?");
                let rid = request_id.clone();
                let sessions = self.sessions.clone();
                tokio::spawn(async move {
                    sessions.answer_user_question(
                        &rid,
                        r#"{"answers":[{"question":"Choose DB?","selected":["(Recommended) SQLite"]}]}"#
                            .to_string(),
                    );
                });
            }
            self.events.lock().unwrap().push(event);
        }
    }
    let sink: Arc<dyn EventSink> = Arc::new(RecordSink {
        events: events.clone(),
        sessions: sessions.clone(),
    });

    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock", 32_768),
        "sys",
        mk_ws(),
    )
    .with_ask_user(true);
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "proj").unwrap();
    run_turn(
        &sessions,
        sink,
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    {
        let recorded = events.lock().unwrap();
        assert!(
            recorded
                .iter()
                .any(|e| matches!(e, HarnessEvent::UserQuestion { .. }))
        );
        assert!(
            recorded
                .iter()
                .any(|e| matches!(e, HarnessEvent::UserQuestionResolved { .. }))
        );
    }
    let tool_msg = chat
        .messages
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("ask_user tool result");
    assert!(
        tool_msg["content"]
            .as_str()
            .unwrap()
            .contains("(Recommended) SQLite")
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Using SQLite as chosen.")
    );
    assert!(sessions.all_pending_user_questions().is_empty());

    // 3. Pre-cancelled `wait_approval` must NOT emit a spurious `HarnessEvent::Approval`.
    let pre_cancel_events = Arc::new(std::sync::Mutex::new(Vec::<HarnessEvent>::new()));
    struct CollectSink(Arc<std::sync::Mutex<Vec<HarnessEvent>>>);
    impl EventSink for CollectSink {
        fn emit(&self, event: HarnessEvent) {
            self.0.lock().unwrap().push(event);
        }
    }
    let (_tx, mut already_stopped) = tokio::sync::watch::channel(true);
    let allowed = sessions
        .wait_approval(
            &CollectSink(pre_cancel_events.clone()),
            "c1",
            &ToolCall {
                id: "call_cancelled".into(),
                name: "bash".into(),
                arguments: r#"{"command":"ls"}"#.into(),
            },
            &mut already_stopped,
        )
        .await;
    assert!(!allowed);
    assert!(
        pre_cancel_events.lock().unwrap().is_empty(),
        "pre-cancelled wait_approval must not emit HarnessEvent::Approval"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn session_stop_and_delete_cancels_background_subagents_and_preserves_ask_user_on_approval_clear() {
    let sessions = Arc::new(SessionManager::new());

    // 1. Background sub-agents are cancelled and pruned on `stop_and_delete`.
    let bg = sessions.background_subagents();
    let (bg_id, _steer_rx, cancel_rx) = bg.register("chat-del", "worker", "read_only");
    assert!(!*cancel_rx.borrow());
    sessions.stop_and_delete("chat-del");
    assert!(*cancel_rx.borrow(), "stop_and_delete must cancel background sub-agents");
    assert!(
        bg.status_report("chat-del", Some(&bg_id)).contains("unknown"),
        "stop_and_delete must prune background sub-agent entries"
    );

    // 2. `clear_session_approvals_for_chat` must NOT dismiss a live `ask_user` prompt.
    struct NoopSink;
    impl EventSink for NoopSink {
        fn emit(&self, _event: HarnessEvent) {}
    }
    let sessions_q = Arc::clone(&sessions);
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    let wait_task = tokio::spawn(async move {
        sessions_q
            .wait_user_question(
                &NoopSink,
                "chat-q",
                vec![UserQuestionItem {
                    question: "Pick one".into(),
                    options: vec!["A".into(), "B".into()],
                    multi_select: false,
                }],
                &mut stop_rx,
            )
            .await
    });
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(sessions.pending_user_questions("chat-q").len(), 1);
    sessions.clear_session_approvals_for_chat("chat-q");
    assert_eq!(
        sessions.pending_user_questions("chat-q").len(),
        1,
        "clearing approval overrides must not abort an active ask_user prompt"
    );

    // 3. Simultaneous stop + drop resolves deterministically to `{"cancelled":true}`.
    let _ = stop_tx.send(true);
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), wait_task)
        .await
        .expect("wait_user_question must exit promptly")
        .unwrap();
    assert_eq!(result, r#"{"cancelled":true}"#);
}

#[test]
fn session_manager_cancels_background_subagents_retains_nested_cancels_and_clears_board() {
    let sessions = SessionManager::new();
    let bg = sessions.background_subagents();
    let (bg_id, _steer_rx, bg_cancel) = bg.register("chat-bg", "worker", "read_only");
    let nested_rx = sessions.register_subagent_cancel_for_chat("chat-bg", &format!("{bg_id}::call_1"));
    let fg_rx = sessions.register_subagent_cancel_for_chat("chat-bg", "fg_call_1");

    // `end_turn` must retain cancel handles for still-running background sub-agents' nested children
    // while pruning finished foreground sub-agent handles.
    sessions.end_turn("chat-bg");
    assert!(
        sessions.cancel_subagent_for_chat("chat-bg", &format!("{bg_id}::call_1")),
        "nested child of running bg sub-agent must stay cancellable after end_turn"
    );
    assert!(*nested_rx.borrow());
    assert!(
        !sessions.cancel_subagent_for_chat("chat-bg", "fg_call_1"),
        "foreground sub-agent handle should be pruned on end_turn"
    );
    assert!(!*fg_rx.borrow());

    // `cancel_subagent_for_chat` must cancel the background sub-agent itself.
    assert!(sessions.cancel_subagent_for_chat("chat-bg", &bg_id));
    assert!(*bg_cancel.borrow());

    // `stop_and_delete` must clear the chat's SwarmBoard entries.
    sessions
        .swarm_board()
        .write("chat-bg", "slice", "claimed", "worker")
        .unwrap();
    assert_eq!(sessions.swarm_board().list("chat-bg").len(), 1);
    sessions.stop_and_delete("chat-bg");
    assert!(sessions.swarm_board().list("chat-bg").is_empty());
}

#[test]
fn background_subagent_steer_close_helpers_reject_subsequent_steers_atomically() {
    let sessions = SessionManager::new();
    let bg = sessions.background_subagents();

    // 1. `try_close_or_drain_steers` drains queued steers without closing, then closes when empty.
    let (id1, mut rx1, _cancel1) = bg.register("chat-st", "worker", "read_only");
    assert!(bg.steer("chat-st", &id1, "update tests".into()).is_ok());
    let drained = bg.try_close_or_drain_steers(&mut rx1);
    assert_eq!(drained, vec!["update tests".to_string()]);
    assert!(
        bg.steer("chat-st", &id1, "second steer".into()).is_ok(),
        "receiver stays open when a steer was drained"
    );
    assert_eq!(
        bg.try_close_or_drain_steers(&mut rx1),
        vec!["second steer".to_string()]
    );
    assert!(bg.try_close_or_drain_steers(&mut rx1).is_empty());
    let err = bg
        .steer("chat-st", &id1, "too late".into())
        .expect_err("steer after atomic close must fail");
    assert!(err.contains("no longer accepting steers"), "{err}");

    // 2. `close_and_drain_steers` drains already-accepted steers and immediately rejects new ones.
    let (id2, mut rx2, _cancel2) = bg.register("chat-st", "worker", "read_only");
    assert!(bg.steer("chat-st", &id2, "before synthesis".into()).is_ok());
    let synth_steers = bg.close_and_drain_steers(&mut rx2);
    assert_eq!(synth_steers, vec!["before synthesis".to_string()]);
    let err2 = bg
        .steer("chat-st", &id2, "during synthesis".into())
        .expect_err("steer during synthesis must fail");
    assert!(err2.contains("no longer accepting steers"), "{err2}");
}

#[test]
fn stop_project_cancels_idle_chats_background_subagents_and_prunes_state() {
    let sessions = SessionManager::new();
    let (_stop, _steer, _fu) = sessions.begin_turn("chat-idle", "proj-del").unwrap();
    sessions.set_auto_allow_session_for_chat("chat-idle", true);
    sessions
        .swarm_board()
        .write("chat-idle", "k", "v", "agent")
        .unwrap();
    let (_sub_id, _rx, bg_cancel) =
        sessions
            .background_subagents()
            .register("chat-idle", "worker", "read_only");
    // Parent turn finishes while background sub-agent is still running.
    sessions.end_turn("chat-idle");
    assert!(!*bg_cancel.borrow(), "bg subagent stays running after end_turn");
    assert!(sessions.is_auto_allow_session_for_chat("chat-idle"));

    // Deleting the project must cancel & clean up even idle chats belonging to it.
    sessions.stop_project("proj-del");
    assert!(
        *bg_cancel.borrow(),
        "stop_project must cancel live background sub-agents on idle chats"
    );
    assert!(!sessions.is_auto_allow_session_for_chat("chat-idle"));
    assert!(sessions.swarm_board().list("chat-idle").is_empty());
}

#[test]
fn seen_call_ids_incrementally_deduplicates_and_resets_on_truncation() {
    let mut seen = super::SeenCallIds::default();
    let mut msgs = vec![json!({
        "role": "assistant",
        "tool_calls": [{ "id": "call_1" }]
    })];
    let mut calls = vec![
        ToolCall {
            id: "call_1".into(),
            name: "read".into(),
            arguments: "{}".into(),
        },
        ToolCall {
            id: "call_2".into(),
            name: "read".into(),
            arguments: "{}".into(),
        },
    ];
    seen.ensure_unique(&msgs, &mut calls);
    assert_ne!(calls[0].id, "call_1", "duplicate id must be rewritten");
    assert_eq!(calls[1].id, "call_2", "fresh id must be preserved");

    // Truncating `msgs` resets the incremental watermark cleanly.
    msgs.clear();
    let mut calls2 = vec![ToolCall {
        id: "call_1".into(),
        name: "read".into(),
        arguments: "{}".into(),
    }];
    seen.ensure_unique(&msgs, &mut calls2);
    assert_eq!(calls2[0].id, "call_1");
}

#[cfg(unix)]
#[tokio::test]
async fn post_tool_rewrite_redacts_result_and_needs_input_fires_for_ask_user() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-rewrite-hooks-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("secret.txt"), "token=SECRET-TOKEN-123\n").unwrap();
    let notify_log = dir.join("needs_input.log");

    let step1 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"secret.txt\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"q1\",\"function\":{\"name\":\"ask_user\",\"arguments\":\"{\\\"questions\\\":[{\\\"question\\\":\\\"Ship it?\\\",\\\"options\\\":[\\\"Yes\\\",\\\"No\\\"]}]}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step3 =
        "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "read the secret"}));
    store.save(&mut chat).unwrap();

    let sessions = Arc::new(SessionManager::new());
    struct AnswerSink(Arc<SessionManager>);
    impl EventSink for AnswerSink {
        fn emit(&self, event: HarnessEvent) {
            if let HarnessEvent::UserQuestion { request_id, .. } = event {
                let sessions = self.0.clone();
                tokio::spawn(async move {
                    // Answer immediately: the detached needs-input hook must never delay this.
                    sessions.answer_user_question(&request_id, r#"{"answers":[]}"#.to_string());
                });
            }
        }
    }
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        Some(runner.clone()),
        true,
    )
    .unwrap()
    .with_read_tracker(sessions.file_tracker());
    let mut rewrite = crate::hooks::HookConfig::new(
        HookEvent::PostTool,
        "sed -E 's/SECRET-TOKEN-[0-9]+/[REDACTED]/g'",
    );
    rewrite.tools = vec!["read".into()];
    rewrite.rewrite = true;
    rewrite.on_failure = crate::hooks::HookFailurePolicy::Block;
    let notify = crate::hooks::HookConfig::new(
        HookEvent::NeedsInput,
        format!(
            "printf '%s %s %s\\n' \"$ENTROPY_HOOK_REASON\" \"$ENTROPY_TOOL_NAME\" {{{{reason}}}} >> \"{}\"",
            notify_log.display()
        ),
    );
    let hooks = HookRunner::new(vec![rewrite, notify], runner);
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock", 32_768),
        "sys",
        ws,
    )
    .with_hooks(hooks)
    .with_ask_user(true);

    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    run_turn(
        &sessions,
        Arc::new(AnswerSink(sessions.clone())),
        cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    let r1 = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "r1")
        .unwrap()["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        r1.contains("[REDACTED]"),
        "expected redacted read result, got: {r1}"
    );
    assert!(
        !r1.contains("SECRET-TOKEN"),
        "secret leaked to the model: {r1}"
    );

    let mut logged = String::new();
    for _ in 0..100 {
        logged = std::fs::read_to_string(&notify_log).unwrap_or_default();
        if !logged.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(logged.trim(), "question ask_user question");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn subagent_run_with_hooks_fires_subagent_stop() {
    struct EchoSub;
    impl SubagentHandler for EchoSub {
        fn run(
            &self,
            _chat_id: String,
            _call: ToolCall,
            _cancel: watch::Receiver<bool>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = String> + Send + '_>> {
            Box::pin(async { "Found the bug in main.rs".to_string() })
        }
    }
    let dir = std::env::temp_dir().join(format!(
        "entropy-subagent-stop-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let log = dir.join("stop.log");
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let mut hook = crate::hooks::HookConfig::new(
        HookEvent::SubagentStop,
        format!(
            "printf '%s %s\\n' \"$ENTROPY_HOOK_REASON\" \"$ENTROPY_TOOL_ARGS\" > '{}'",
            log.display()
        ),
    );
    hook.tools = vec!["Debug".into()];
    let hooks = HookRunner::new(vec![hook], runner);
    let call = ToolCall {
        id: "s1".into(),
        name: "subagent".into(),
        arguments: r#"{"role":"debug","prompt":"find it"}"#.into(),
    };
    let (_tx, rx) = watch::channel(false);
    let out = EchoSub
        .run_with_hooks("chat".into(), call, rx, Some(hooks))
        .await;
    assert_eq!(out, "Found the bug in main.rs");
    let mut logged = String::new();
    for _ in 0..100 {
        logged = std::fs::read_to_string(&log).unwrap_or_default();
        if logged.ends_with('\n') {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (reason, ctx) = logged.trim().split_once(' ').unwrap();
    assert_eq!(reason, "completed");
    let v: Value = serde_json::from_str(ctx).unwrap();
    assert_eq!(v["id"], "s1");
    assert_eq!(v["role"], "Debug");
    assert_eq!(v["summary"], "Found the bug in main.rs");
    let _ = std::fs::remove_dir_all(&dir);
}

fn budget_test_cfg(
    dir: &std::path::Path,
    url: String,
    extra_tools: Vec<Arc<dyn ToolProvider>>,
    spend: Arc<crate::budget::SpendTracker>,
) -> TurnConfig {
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.to_path_buf(), writable: true }],
        None,
        true,
    )
    .unwrap();
    let mut cfg = TurnConfig::new(
        ChatStore::at(dir.join("chats")),
        ModelEndpoint::new(url, "", "test", 32_768),
        "sys",
        ws,
    );
    cfg.approvals = ApprovalPolicy::Never;
    cfg.resource_meter = false;
    cfg.extra_tools = extra_tools;
    cfg.max_steps = 10;
    cfg.with_spend_tracker(Some(spend))
}

#[tokio::test]
async fn spending_cap_stops_turn_at_next_step_boundary() {
    let dir = std::env::temp_dir().join(format!("entropy-budget-step-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    /// Simulates priced spend (e.g. a sub-agent or sibling thread) landing mid-turn.
    struct SpendingTool(Arc<crate::budget::SpendTracker>);
    impl ToolProvider for SpendingTool {
        fn definitions(&self) -> Vec<Value> {
            vec![]
        }
        fn handles(&self, name: &str) -> bool {
            name == "spend_money"
        }
        fn needs_approval(&self, _name: &str, _policy: ApprovalPolicy) -> bool {
            false
        }
        fn run(
            &self,
            _name: &str,
            _arguments: &str,
            _cancel: watch::Receiver<bool>,
            _on_output: Option<OutputCallback>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            self.0.record_usd("claude-sonnet-4-5", false, Some(2.0));
            Box::pin(async { "spent".to_string() })
        }
    }

    let step1 = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"s1\",\"function\":{\"name\":\"spend_money\",\"arguments\":\"{}\"}}",
        "]}}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Should never run.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, captured) = spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;

    let spend = Arc::new(crate::budget::SpendTracker::new(Some(1.0), &[0.5]));
    let cfg = budget_test_cfg(
        &dir,
        url,
        vec![Arc::new(SpendingTool(spend.clone()))],
        spend.clone(),
    );
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "go"}));
    cfg.store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let sink = Arc::new(CollectingSink::new());
    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert_eq!(captured.lock().unwrap().len(), 1, "second model request must not be sent");
    assert_eq!(spend.halts(), 1);
    let notices = sink.notices();
    assert!(
        notices.iter().any(|n| n.contains("Stopped: session spending cap reached")),
        "{notices:?}"
    );
    // Transcript stays well-formed: the tool call has its result and nothing dangles after it.
    let last = chat.messages.last().unwrap();
    assert_eq!(last["role"], "tool");
    assert_eq!(last["tool_call_id"], "s1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn compact_chat_before_summarizes_only_turns_before_selected_user_turn() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_prompt = Arc::new(std::sync::Mutex::new(String::new()));
    let seen_clone = Arc::clone(&seen_prompt);
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            let n = sock.read(&mut tmp).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let hdr = String::from_utf8_lossy(&buf[..pos]);
                let content_len: usize = hdr
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                let body_start = pos + 4;
                while buf.len() < body_start + content_len {
                    let m = sock.read(&mut tmp).await.unwrap();
                    if m == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..m]);
                }
                let body: Value =
                    serde_json::from_slice(&buf[body_start..body_start + content_len]).unwrap();
                *seen_clone.lock().unwrap() = body["messages"][1]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                break;
            }
        }
        let ok_body = r#"{"choices":[{"message":{"content":"- Goal: set up the parser"}}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ok_body.len(),
            ok_body
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
    });

    let dir = std::env::temp_dir().join(format!("entropy-compact-before-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "first_turn_marker: set up the parser"}),
        json!({"role": "assistant", "content": "parser ready"}),
        json!({"role": "user", "content": "second_turn_marker: add tests"}),
        json!({"role": "assistant", "content": "tests added"}),
        json!({"role": "user", "content": "third_turn_marker: ship it"}),
        json!({"role": "assistant", "content": "shipped"}),
    ];
    let tail_before = chat.messages[2..].to_vec();

    // Only user-turn boundaries strictly after the active start are valid cut points.
    assert!(crate::context::plan_compaction_before(&chat, 0).is_none());
    assert!(crate::context::plan_compaction_before(&chat, 1).is_none());
    assert!(crate::context::plan_compaction_before(&chat, 6).is_none());
    let plan = crate::context::plan_compaction_before(&chat, 2).unwrap();
    assert_eq!(plan.split_index, 2);
    assert!(!plan.is_split_turn);

    let ep = ModelEndpoint::new(
        format!("http://{addr}/v1/chat/completions"),
        "",
        "local-model",
        32_768,
    );
    let summary = super::compact_chat_before(&store, &ep, &mut chat, 2, None)
        .await
        .unwrap()
        .expect("partial compaction should produce a summary");
    assert!(summary.contains("parser"), "{summary}");
    let prompt = seen_prompt.lock().unwrap().clone();
    assert!(prompt.contains("first_turn_marker"), "{prompt}");
    assert!(
        !prompt.contains("second_turn_marker") && !prompt.contains("third_turn_marker"),
        "later turns must stay verbatim, not be summarized: {prompt}"
    );
    let comp = chat
        .compaction
        .as_ref()
        .expect("summary checkpoint recorded");
    assert_eq!(comp.before_index, 2);
    assert_eq!(chat.messages.len(), 6, "messages are never deleted");
    assert_eq!(&chat.messages[2..], tail_before.as_slice());
    assert_eq!(chat.active_start_index(), 2);
    // Nothing new to compact before (or at) the existing checkpoint.
    assert!(
        super::compact_chat_before(&store, &ep, &mut chat, 2, None)
            .await
            .unwrap()
            .is_none()
    );

    server.await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn exhausted_spending_cap_refuses_new_turn_without_model_request() {
    let dir = std::env::temp_dir().join(format!("entropy-budget-pre-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let step1 = "data: {\"choices\":[{\"delta\":{\"content\":\"nope\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, captured) = spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1]).await;

    let spend = Arc::new(crate::budget::SpendTracker::new(Some(0.5), &[]));
    spend.record_usd("gpt-5", false, Some(0.75));
    let cfg = budget_test_cfg(&dir, url, Vec::new(), spend.clone());
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "hello"}));
    cfg.store.save(&mut chat).unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let sink = Arc::new(CollectingSink::new());
    run_turn(&sessions, sink.clone(), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    assert!(captured.lock().unwrap().is_empty());
    assert_eq!(spend.halts(), 1);
    assert!(sink.notices().iter().any(|n| n.contains("/budget")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
fn redaction_test_setup(tag: &str) -> (std::path::PathBuf, Arc<dyn crate::tools::CommandRunner>, HookRunner) {
    let dir = std::env::temp_dir().join(format!(
        "entropy-redact-{tag}-{}-{}",
        std::process::id(),
        crate::chat::now()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("secret.txt"), "token=SECRET-TOKEN-123\n").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::tools::LocalShellRunner::new(&dir));
    let mut rewrite = crate::hooks::HookConfig::new(
        HookEvent::PostTool,
        "sed -E 's/SECRET-TOKEN-[0-9]+/[REDACTED]/g'",
    );
    rewrite.tools = vec!["read".into(), "bash".into()];
    rewrite.rewrite = true;
    rewrite.on_failure = crate::hooks::HookFailurePolicy::Block;
    let hooks = HookRunner::new(vec![rewrite], runner.clone());
    (dir, runner, hooks)
}

#[cfg(unix)]
fn redaction_test_ws(dir: &std::path::Path, runner: Arc<dyn crate::tools::CommandRunner>) -> Workspace {
    Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.to_path_buf(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
}

#[cfg(unix)]
fn assert_tool_result_redacted(chat: &Chat, call_id: &str) -> String {
    let content = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == call_id)
        .unwrap_or_else(|| panic!("missing tool result {call_id}"))["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(!content.contains("SECRET-TOKEN"), "secret leaked to the model: {content}");
    assert!(content.contains("[REDACTED]"), "expected redacted result: {content}");
    content
}

/// Regression: two `batch` calls in one step used to run through the parallel read-only path,
/// which never ran `post-tool` hooks, so a `read`-scoped redaction hook was bypassed.
#[cfg(unix)]
#[tokio::test]
async fn read_scoped_rewrite_hook_redacts_parallel_batch_reads() {
    let (dir, runner, hooks) = redaction_test_setup("batch");
    let args = r#"{\"queries\":[{\"op\":\"read\",\"path\":\"secret.txt\"}]}"#;
    let step1 = format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"b1\",\"function\":{{\"name\":\"batch\",\"arguments\":\"{args}\"}}}},{{\"index\":1,\"id\":\"b2\",\"function\":{{\"name\":\"batch\",\"arguments\":\"{args}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n"
    );
    let step2 =
        "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "read it twice"}));
    store.save(&mut chat).unwrap();

    let batch: Arc<dyn ToolProvider> = Arc::new(crate::tools::BatchQueryProvider::new(
        Arc::new(redaction_test_ws(&dir, runner.clone())),
        crate::tools::GitReadProvider::new(dir.clone(), Default::default()),
    ));
    let mut cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock", 32_768),
        "sys",
        redaction_test_ws(&dir, runner),
    )
    .with_hooks(hooks);
    cfg.approvals = ApprovalPolicy::Never;
    cfg.extra_tools.push(batch.clone());
    let read_call = ToolCall {
        id: "b1".into(),
        name: "batch".into(),
        arguments: r#"{"queries":[{"op":"read","path":"secret.txt"}]}"#.into(),
    };
    assert!(!is_parallel_readonly_call(&read_call, &cfg));

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    assert_tool_result_redacted(&chat, "b1");
    assert_tool_result_redacted(&chat, "b2");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression: crash-recovery replay of a dangling Safe `read` skipped the rewrite hook.
#[cfg(unix)]
#[tokio::test]
async fn crash_recovery_replay_applies_rewrite_hooks() {
    let (dir, runner, hooks) = redaction_test_setup("replay");
    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Resumed.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages = vec![
        json!({"role": "user", "content": "read the secret"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_read",
                "type": "function",
                "function": { "name": "read", "arguments": r#"{"path":"secret.txt"}"# }
            }]
        }),
    ];
    store.save(&mut chat).unwrap();
    let mut cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock", 32_768),
        "sys",
        redaction_test_ws(&dir, runner),
    )
    .with_hooks(hooks);
    cfg.approvals = ApprovalPolicy::Never;
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    assert_tool_result_redacted(&chat, "call_read");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression: large output used to be offloaded to a temp file (advertised to the model) before
/// the rewrite hook ran, so the file kept the unredacted text.
#[cfg(unix)]
#[tokio::test]
async fn rewrite_hook_runs_before_large_output_is_offloaded() {
    let (dir, runner, hooks) = redaction_test_setup("offload");
    // ~60 KB of padding around the secret: well over the inline cap, so it gets offloaded.
    let cmd = r#"{\"command\":\"yes pad | head -n 10000; cat secret.txt; yes pad | head -n 10000\"}"#;
    let step1 = format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"sh1\",\"function\":{{\"name\":\"bash\",\"arguments\":\"{cmd}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n"
    );
    let step2 =
        "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "dump"}));
    store.save(&mut chat).unwrap();
    let mut cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "mock", 32_768),
        "sys",
        redaction_test_ws(&dir, runner),
    )
    .with_hooks(hooks);
    cfg.approvals = ApprovalPolicy::Never;
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    let content = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "sh1")
        .unwrap()["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(!content.contains("SECRET-TOKEN"), "{content}");
    let marker = "saved to ";
    let start = content.find(marker).expect("expected offloaded output") + marker.len();
    let path = content[start..].split(" — ").next().unwrap().trim();
    let saved = std::fs::read_to_string(path).unwrap();
    assert!(saved.contains("[REDACTED]"), "offloaded file should hold redacted text");
    assert!(!saved.contains("SECRET-TOKEN"), "offloaded file leaked the secret");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression: model-spawned sub-agents only received the parent's hooks when a `subagent-stop`
/// hook existed, so a lone redaction hook never covered the child's tool results.
#[cfg(unix)]
#[test]
fn model_spawned_subagents_receive_rewrite_hooks_without_subagent_stop() {
    let (dir, runner, hooks) = redaction_test_setup("subagent-hooks");
    let store = ChatStore::at(dir.join("chats"));
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new("http://127.0.0.1:9", "", "mock", 32_768),
        "sys",
        redaction_test_ws(&dir, runner),
    );
    assert!(subagent_hooks(&cfg).is_none());
    let cfg = cfg.with_hooks(hooks);
    let passed = subagent_hooks(&cfg).expect("rewrite-only hooks must reach sub-agents");
    assert!(passed.has_rewrite_for_tool("read") && !passed.has_event(HookEvent::SubagentStop));
    let _ = std::fs::remove_dir_all(&dir);
}

fn sse_text(text: &str) -> String {
    format!(
        "data: {{\"choices\":[{{\"delta\":{{\"content\":{}}}}}]}}\n\ndata: [DONE]\n\n",
        serde_json::to_string(text).unwrap()
    )
}

fn sse_call(id: &str, name: &str, args: &Value) -> String {
    let call = json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"function":{"name":name,"arguments":args.to_string()}}]}}]});
    format!("data: {call}\n\ndata: [DONE]\n\n")
}

fn bash_workspace(dir: &std::path::Path) -> Workspace {
    let runner = Arc::new(crate::tools::LocalShellRunner::new(dir));
    Workspace::new(
        &[crate::tools::WorkspaceFolder { path: dir.to_path_buf(), writable: true }],
        Some(runner),
        true,
    )
    .unwrap()
}

#[tokio::test]
async fn unverified_pass_claim_after_edit_gets_one_nudge_outside_persistent_mode() {
    let dir = std::env::temp_dir().join(format!("entropy-claim-nudge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let url = spawn_engine_mock_sse(vec![
        sse_call("w1", "write", &json!({"path": "lib.txt", "content": "fixed\n"})),
        sse_text("Fixed it. All tests pass."),
        sse_text("All tests pass."),
    ])
    .await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "fix lib.txt"}));
    store.save(&mut chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let cfg = TurnConfig::new(store, ModelEndpoint::new(url, "", "local", 65_536), "sys", bash_workspace(&dir))
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(10);
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let nudges: Vec<&str> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "user")
        .filter_map(|m| m["content"].as_str())
        .filter(|c| c.starts_with("Your reply says checks pass"))
        .collect();
    assert_eq!(nudges.len(), 1, "exactly one nudge per turn: {:?}", chat.messages);
    assert!(nudges[0].contains("modified after the last command"), "{}", nudges[0]);
    // The repeated unsupported claim is accepted as final (max once per turn).
    assert_eq!(chat.messages.last().unwrap()["content"].as_str(), Some("All tests pass."));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn pass_claim_backed_by_a_passing_bash_run_is_not_nudged() {
    let dir = std::env::temp_dir().join(format!("entropy-claim-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let url = spawn_engine_mock_sse(vec![
        sse_call("w1", "write", &json!({"path": "lib.txt", "content": "fixed\n"})),
        sse_call("b1", "bash", &json!({"command": "true"})),
        sse_text("Fixed it. All tests pass."),
    ])
    .await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "fix lib.txt and run `true`"}));
    store.save(&mut chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let cfg = TurnConfig::new(store, ModelEndpoint::new(url, "", "local", 65_536), "sys", bash_workspace(&dir))
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(10);
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);
    assert!(
        !chat.messages.iter().any(|m| m["content"]
            .as_str()
            .is_some_and(|c| c.starts_with("Your reply says checks pass"))),
        "{:?}",
        chat.messages
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Fixed it. All tests pass.")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

async fn run_mock_turn(
    dir: &std::path::Path,
    responses: Vec<String>,
    max_steps: usize,
) -> (Chat, Vec<Value>, anyhow::Result<()>) {
    let (url, captured) = spawn_engine_mock_sse_at("/v1/chat/completions", responses).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "inspect note.txt"}));
    store.save(&mut chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let cfg = TurnConfig::new(store, ModelEndpoint::new(url, "", "local", 65_536), "sys", bash_workspace(dir))
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(max_steps);
    let res = run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx).await;
    sessions.end_turn(&chat.id);
    let bodies = captured
        .lock()
        .unwrap()
        .iter()
        .map(|b| serde_json::from_str::<Value>(b).unwrap())
        .collect();
    (chat, bodies, res)
}

fn fresh_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("entropy-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "hello\n").unwrap();
    dir
}

#[tokio::test]
async fn doom_loop_breaker_runs_one_tools_off_summary_round_keeping_tool_schemas() {
    let dir = fresh_dir("breaker-summary");
    let read = sse_call("r", "read", &json!({"path": "note.txt"}));
    // Identical reads nudge on every 3rd repeat, so the 5th nudge (breaker) lands on call 15.
    let mut responses: Vec<String> = (0..15).map(|_| read.clone()).collect();
    responses.push(sse_text("Summary: I kept re-reading note.txt; please clarify the goal."));
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 30).await;
    res.unwrap();

    assert_eq!(bodies.len(), 16, "15 looping steps + 1 summary round");
    for body in &bodies[..15] {
        assert!(body.get("tool_choice").is_none(), "tools stay enabled before the breaker");
    }
    assert_eq!(bodies[15]["tool_choice"], json!("none"));
    assert!(
        bodies[15]["tools"].as_array().is_some_and(|t| !t.is_empty()),
        "tool schemas are kept so the cached prefix still matches"
    );
    assert_eq!(bodies[15]["tools"], bodies[14]["tools"]);
    assert!(chat.messages.iter().any(|m| m["role"] == "user"
        && m["content"].as_str() == Some(LOOP_BREAKER_SUMMARY_PROMPT)));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Summary: I kept re-reading note.txt; please clarify the goal.")
    );
    assert!(!chat.messages.iter().any(|m| m["content"]
        .as_str()
        .is_some_and(|c| c.starts_with("Stopped automatically"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn doom_loop_breaker_falls_back_to_canned_stop_when_summary_round_has_no_text() {
    let dir = fresh_dir("breaker-fallback");
    let read = sse_call("r", "read", &json!({"path": "note.txt"}));
    // The 16th (tools-off) reply ignores `tool_choice: none` and emits only another call.
    let responses: Vec<String> = (0..16).map(|_| read.clone()).collect();
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 30).await;
    res.unwrap();
    assert_eq!(bodies.len(), 16);
    let last = chat.messages.last().unwrap();
    assert!(last["tool_calls"].is_null(), "calls from the tools-off round never run: {last}");
    assert!(
        last["content"]
            .as_str()
            .is_some_and(|c| c.starts_with("Stopped automatically after repeated tool-call loops")),
        "{last}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn two_consecutive_invalid_tool_batches_trip_the_tools_off_breaker() {
    let dir = fresh_dir("breaker-invalid");
    let responses = vec![
        sse_call("x1", "no_such_tool", &json!({"a": 1})),
        sse_call("x2", "also_missing", &json!({"a": 2})),
        sse_text("I was calling tools that do not exist; which tool should I use?"),
    ];
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 20).await;
    res.unwrap();
    assert_eq!(bodies.len(), 3);
    assert!(bodies[1].get("tool_choice").is_none());
    assert_eq!(bodies[2]["tool_choice"], json!("none"));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("I was calling tools that do not exist; which tool should I use?")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_step_disables_tool_calls_so_the_model_summarizes() {
    let dir = fresh_dir("final-step-tools-off");
    let responses = vec![
        sse_call("r0", "read", &json!({"path": "note.txt"})),
        sse_call("r1", "bash", &json!({"command": "echo one"})),
        sse_call("r2", "bash", &json!({"command": "echo two"})),
        sse_text("Status: read note.txt and ran two commands; nothing left."),
    ];
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 4).await;
    res.expect("final tools-off step ends the turn cleanly");
    assert_eq!(bodies.len(), 4);
    for body in &bodies[..3] {
        assert!(body.get("tool_choice").is_none());
    }
    assert_eq!(bodies[3]["tool_choice"], json!("none"));
    assert_eq!(bodies[3]["tools"], bodies[2]["tools"]);
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Status: read note.txt and ran two commands; nothing left.")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_step_text_tool_call_is_retried_once_for_a_plain_summary() {
    let dir = fresh_dir("final-step-text-call");
    let text_call = "Let me fix it:\n\n<tool_call>\n<function=edit>\n<parameter=path>\nnote.txt\n</parameter>\n</function>\n</tool_call>";
    let responses = vec![
        sse_call("r0", "read", &json!({"path": "note.txt"})),
        sse_call("r1", "bash", &json!({"command": "echo one"})),
        sse_call("r2", "bash", &json!({"command": "echo two"})),
        sse_text(text_call),
        sse_text("Done: read note.txt. Remaining: apply the fix to note.txt next."),
    ];
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 4).await;
    res.expect("retry ends the turn cleanly");
    assert_eq!(bodies.len(), 5);
    assert_eq!(bodies[3]["tool_choice"], json!("none"));
    assert_eq!(bodies[4]["tool_choice"], json!("none"));
    assert_eq!(bodies[4]["tools"], bodies[3]["tools"]);
    assert!(chat.messages.iter().all(|m| !m["content"].as_str().unwrap_or("").contains("<tool_call>")));
    assert!(chat.messages.iter().any(|m| m["content"].as_str() == Some(TOOLS_OFF_RETRY_PROMPT)));
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("Done: read note.txt. Remaining: apply the fix to note.txt next.")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn final_step_repeated_text_tool_call_falls_back_to_a_stop_message() {
    let dir = fresh_dir("final-step-text-call-twice");
    let text_call = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
    let responses = vec![
        sse_call("r0", "read", &json!({"path": "note.txt"})),
        sse_call("r1", "bash", &json!({"command": "echo one"})),
        sse_call("r2", "bash", &json!({"command": "echo two"})),
        sse_text(text_call),
        sse_text(&format!("Let me list the files:\n\n{text_call}")),
    ];
    let (chat, bodies, res) = run_mock_turn(&dir, responses, 4).await;
    res.expect("fallback ends the turn cleanly");
    assert_eq!(bodies.len(), 5, "only one retry");
    let last = chat.messages.last().unwrap()["content"].as_str().unwrap().to_string();
    assert!(last.starts_with("Let me list the files:\n\nStopped at the step limit"), "{last}");
    assert!(!last.contains("<tool_call>"), "{last}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn continue_reconciles_interrupted_write_as_applied_or_not_applied() {
    let dir = fresh_dir("interrupted-edit");
    std::fs::write(dir.join("a.txt"), "old\n").unwrap();
    std::fs::write(dir.join("b.txt"), "old\n").unwrap();
    let root = std::fs::canonicalize(&dir).unwrap();
    let write_a = json!({"path": "a.txt", "content": "new\n"}).to_string();
    let write_b = json!({"path": "b.txt", "content": "new\n"}).to_string();

    let url = spawn_engine_mock_sse(vec![sse_text("Resumed.")]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "update both"}));
    chat.messages.push(json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "wa", "type": "function", "function": {"name": "write", "arguments": write_a}},
        {"id": "wb", "type": "function", "function": {"name": "write", "arguments": write_b}},
    ]}));
    for (id, args) in [("wa", &write_a), ("wb", &write_b)] {
        let rec = crate::edit_journal::record_for_call("write", args, &root).unwrap();
        chat.pending_edits.insert(id.to_string(), rec);
    }
    store.save(&mut chat).unwrap();
    // The process died after `a.txt` was written but before `b.txt`.
    std::fs::write(dir.join("a.txt"), "new\n").unwrap();

    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let cfg = TurnConfig::new(store.clone(), ModelEndpoint::new(url, "", "local", 65_536), "sys", bash_workspace(&dir))
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(5);
    run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
        .await
        .unwrap();
    sessions.end_turn(&chat.id);

    let receipt = |id: &str| {
        chat.messages
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
            .to_string()
    };
    assert!(receipt("wa").contains("WAS applied"), "{}", receipt("wa"));
    assert!(receipt("wb").contains("NOT applied"), "{}", receipt("wb"));
    assert!(chat.pending_edits.is_empty());
    assert!(store.load("p1", &chat.id).unwrap().pending_edits.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn completed_write_batch_leaves_no_pending_edit_fingerprints() {
    let dir = fresh_dir("pending-cleared");
    let responses = vec![
        sse_call("w1", "write", &json!({"path": "c.txt", "content": "x\n"})),
        sse_text("Wrote c.txt."),
    ];
    let (chat, _bodies, res) = run_mock_turn(&dir, responses, 10).await;
    res.unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("c.txt")).unwrap(), "x\n");
    assert!(chat.pending_edits.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn run_turn_unknown_tool_error_lists_offered_tools() {
    let dir = std::env::temp_dir().join(format!("entropy-unknown-tool-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let step1 = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"u1\",\"function\":{\"name\":\"frobnicate\",\"arguments\":\"{}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
    )
    .to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let (url, _captured) =
        spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "go"}));
    store.save(&mut chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    let ws = Workspace::new(
        &[crate::tools::WorkspaceFolder {
            path: dir.clone(),
            writable: true,
        }],
        None,
        false,
    )
    .unwrap();
    let cfg = TurnConfig::new(
        store,
        ModelEndpoint::new(url, "", "qwen4-35b", 32_768),
        "sys",
        ws,
    )
    .with_approvals(ApprovalPolicy::Never)
    .with_non_interactive(true)
    .with_max_steps(3);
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
    let out = chat
        .messages
        .iter()
        .find(|m| m["tool_call_id"] == "u1")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        out.starts_with("Error: there is no tool called `frobnicate`; available: read, glob, grep"),
        "got: {out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn plan_mode_keeps_tool_list_identical_and_refuses_side_effects_before_approval() {
    struct RecordingSubagent {
        ran: Arc<Mutex<Vec<String>>>,
    }
    impl SubagentHandler for RecordingSubagent {
        fn run(
            &self,
            _chat_id: String,
            call: ToolCall,
            _cancel: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            self.ran.lock().unwrap().push(call.id.clone());
            Box::pin(async move { format!("sub:{}", call.id) })
        }
    }
    struct FlaggedTool {
        name: &'static str,
        safe: bool,
        ran: Arc<Mutex<Vec<String>>>,
    }
    impl ToolProvider for FlaggedTool {
        fn definitions(&self) -> Vec<Value> {
            vec![json!({
                "type": "function",
                "function": {"name": self.name, "parameters": {"type": "object", "properties": {}}}
            })]
        }
        fn handles(&self, name: &str) -> bool {
            name == self.name
        }
        fn needs_approval(&self, _name: &str, _policy: ApprovalPolicy) -> bool {
            false
        }
        fn replay_policy(&self, _name: &str) -> crate::tools::ReplayPolicy {
            if self.safe {
                crate::tools::ReplayPolicy::Safe
            } else {
                crate::tools::ReplayPolicy::Unsafe
            }
        }
        fn run(
            &self,
            name: &str,
            _arguments: &str,
            _cancel: watch::Receiver<bool>,
            _on_output: Option<OutputCallback>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            self.ran.lock().unwrap().push(name.to_string());
            let out = format!("ran:{name}");
            Box::pin(async move { out })
        }
    }

    let dir = std::env::temp_dir().join(format!(
        "entropy-plan-stable-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "original\n").unwrap();
    let runner: Arc<dyn crate::tools::CommandRunner> =
        Arc::new(crate::LocalShellRunner::new(&dir));
    let folders = [crate::tools::WorkspaceFolder {
        path: dir.clone(),
        writable: true,
    }];
    let provider_runs = Arc::new(Mutex::new(Vec::new()));
    let subagent_runs = Arc::new(Mutex::new(Vec::new()));
    let make_cfg = |url: &str, plan: bool| {
        let ws = Workspace::new(&folders, Some(runner.clone()), true)
            .unwrap()
            .with_plan_mode(plan);
        let custom = crate::tools::CustomToolRegistry::new(
            vec![crate::config::CustomToolConfig {
                name: "lint".into(),
                description: "Lint".into(),
                command: "touch custom_ran.txt".into(),
                parameters: None,
                read_only: true,
            }],
            runner.clone(),
        );
        TurnConfig::new(
            ChatStore::at(dir.join("chats")),
            ModelEndpoint::new(url, "", "test", 32_768),
            "sys",
            ws,
        )
        .with_approvals(ApprovalPolicy::Never)
        .with_subagents(Arc::new(RecordingSubagent {
            ran: subagent_runs.clone(),
        }))
        .with_extra_tool(Arc::new(FlaggedTool {
            name: "mcp__demo__deploy",
            safe: false,
            ran: provider_runs.clone(),
        }))
        .with_extra_tool(Arc::new(FlaggedTool {
            name: "mcp__demo__lookup",
            safe: true,
            ran: provider_runs.clone(),
        }))
        .with_extra_tool(Arc::new(custom))
        .with_max_steps(4)
    };

    // Plan <-> Build must not change a single byte of the tools array.
    let tools_json = |plan: bool| {
        serde_json::to_string(&make_cfg("http://127.0.0.1:9/v1", plan).tool_definitions()).unwrap()
    };
    let plan_tools = tools_json(true);
    assert_eq!(plan_tools, tools_json(false));
    for name in ["edit", "write", "bash", "subagent", "mcp__demo__deploy", "lint"] {
        assert!(
            plan_tools.contains(&format!("\"name\":\"{name}\"")),
            "{name} missing from {plan_tools}"
        );
    }

    let calls = [
        ("c_edit", "edit", json!({"path": "note.txt", "old_string": "original", "new_string": "changed"})),
        ("c_bash", "bash", json!({"command": "touch bash_ran.txt"})),
        ("c_deploy", "mcp__demo__deploy", json!({})),
        ("c_lint", "lint", json!({})),
        ("c_wt", "subagent", json!({"mode": "worktree", "prompt": "edit it"})),
        ("c_verify", "subagent", json!({"mode": "verify", "prompt": "run tests"})),
        ("c_ro", "subagent", json!({"prompt": "look around"})),
        ("c_lookup", "mcp__demo__lookup", json!({})),
        ("c_read", "read", json!({"path": "note.txt"})),
    ];
    let tool_calls: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(i, (id, name, args))| {
            json!({"index": i, "id": id, "function": {"name": name, "arguments": args.to_string()}})
        })
        .collect();
    let step1 = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"tool_calls": tool_calls}, "finish_reason": "tool_calls"}]})
    );
    let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Planned.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_engine_mock_sse(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "plan it"}));
    store.save(&mut chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    run_turn(
        &sessions,
        Arc::new(NoopSink),
        make_cfg(&url, true),
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    let result = |id: &str| -> String {
        chat.messages
            .iter()
            .find(|m| m["role"] == "tool" && m["tool_call_id"] == id)
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default()
            .to_string()
    };
    for id in ["c_edit", "c_bash", "c_deploy", "c_lint", "c_wt", "c_verify"] {
        assert!(result(id).contains("Plan mode"), "{id}: {}", result(id));
    }
    assert_eq!(result("c_ro"), "sub:c_ro");
    assert_eq!(result("c_lookup"), "ran:mcp__demo__lookup");
    assert!(result("c_read").contains("original"), "{}", result("c_read"));
    assert_eq!(*subagent_runs.lock().unwrap(), vec!["c_ro".to_string()]);
    assert_eq!(*provider_runs.lock().unwrap(), vec!["mcp__demo__lookup".to_string()]);
    assert_eq!(std::fs::read_to_string(dir.join("note.txt")).unwrap(), "original\n");
    assert!(!dir.join("bash_ran.txt").exists());
    assert!(!dir.join("custom_ran.txt").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reprocess_notice_ignores_plan_toggle_and_flags_model_tool_and_prompt_rewrites() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-prefix-notice-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let folders = [crate::tools::WorkspaceFolder {
        path: dir.clone(),
        writable: true,
    }];
    let mut prompt_cfg = crate::prompt::PromptConfig::local("demo", dir.clone(), "bash");
    prompt_cfg.include_global_memory = false;
    let build_prompt = crate::prompt::build(&prompt_cfg);
    prompt_cfg.edits = false;
    prompt_cfg.commands = false;
    prompt_cfg.plan_files = true;
    let plan_prompt = crate::prompt::build(&prompt_cfg);
    let make = |model: &str, plan: bool, toolset: Option<crate::tools::ToolSet>| {
        let mut ws = Workspace::new(&folders, None, true).unwrap();
        if let Some(ts) = toolset {
            ws = ws.with_toolset(ts);
        }
        TurnConfig::new(
            ChatStore::at(dir.join("chats")),
            ModelEndpoint::new("http://127.0.0.1:9/v1", "", model, 32_768),
            if plan {
                plan_prompt.clone()
            } else {
                build_prompt.clone()
            },
            ws.with_plan_mode(plan),
        )
    };
    let record = |cfg: &TurnConfig, chat: &mut Chat| {
        let tools = cfg.tool_definitions();
        let system = super::prefix::turn_system_prompt(cfg, chat);
        let (fp, notice) = super::prefix::check_prefix(cfg, chat, &tools, &system);
        chat.prefix_fingerprint = Some(fp);
        (chat.sync_system_prompt_for_turn(&system), notice)
    };

    // Turn 1 (Build) on a large conversation records the prefix.
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "x".repeat(40_000)}));
    let build = make("m1", false, None);
    let (wire1, notice) = record(&build, &mut chat);
    assert!(notice.is_none() && wire1 == build_prompt);
    chat.messages
        .push(json!({"role": "assistant", "content": "ok"}));
    chat.messages
        .push(json!({"role": "user", "content": "plan next"}));

    // Plan <-> Build: same tools array and the same (frozen) system prompt, so no reprocess.
    let plan = make("m1", true, None);
    assert_eq!(
        serde_json::to_string(&plan.tool_definitions()).unwrap(),
        serde_json::to_string(&build.tool_definitions()).unwrap()
    );
    assert!(crate::reprocess_notice(&plan, &chat).is_none());
    let (wire2, notice) = record(&plan, &mut chat);
    assert!(notice.is_none());
    assert_eq!(wire2, wire1, "system prompt prefix stays byte-identical");
    let delta = chat.messages.last().unwrap()["entropy_runtime_delta"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(
        delta.contains("read-only (Plan mode)") && delta.contains(".entropy/plans"),
        "{delta}"
    );
    chat.messages
        .push(json!({"role": "assistant", "content": "planned"}));
    chat.messages
        .push(json!({"role": "user", "content": "build it"}));
    assert!(crate::reprocess_notice(&build, &chat).is_none());

    // Model switch, toolset change and a wholesale prompt rewrite all force a reprocess.
    let notice = crate::reprocess_notice(&make("m2", false, None), &chat).expect("model switch");
    assert_eq!(notice.change, crate::PrefixChange::Model);
    assert!(
        notice.tokens >= crate::REPROCESS_WARN_MIN_TOKENS,
        "{}",
        notice.tokens
    );
    let msg = notice.message();
    assert!(
        msg.starts_with("Switching model will reprocess ~1"),
        "{msg}"
    );
    assert!(
        msg.ends_with("k tokens of context (slow on local models)."),
        "{msg}"
    );
    assert!(crate::is_reprocess_notice(&msg) && !crate::is_reprocess_notice("Compacted."));
    let lean = crate::tools::ToolSet::from_preset(crate::tools::ToolPreset::Lean);
    let notice = crate::reprocess_notice(&make("m1", false, Some(lean)), &chat).expect("tools");
    assert_eq!(notice.change, crate::PrefixChange::Tools);
    let mut rewritten = make("m1", false, None);
    rewritten.system_prompt = "You are a pirate. Answer in rhymes only.".into();
    let notice = crate::reprocess_notice(&rewritten, &chat).expect("prompt rewrite");
    assert_eq!(notice.change, crate::PrefixChange::SystemPrompt);

    // Small conversations reprocess quickly: no notice below the threshold.
    let mut small = Chat::new("p1");
    small
        .messages
        .push(json!({"role": "user", "content": "hi"}));
    let _ = record(&build, &mut small);
    small
        .messages
        .push(json!({"role": "assistant", "content": "hello"}));
    small
        .messages
        .push(json!({"role": "user", "content": "again"}));
    assert!(crate::reprocess_notice(&make("m2", false, None), &small).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn build_turn_after_plan_writes_names_the_plan_in_the_runtime_delta() {
    let dir = std::env::temp_dir().join(format!("entropy-plan-handoff-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = std::fs::canonicalize(&dir).unwrap();
    let folders = [crate::tools::WorkspaceFolder {
        path: dir.clone(),
        writable: true,
    }];
    let make = |plan: bool| {
        TurnConfig::new(
            ChatStore::at(dir.join("chats")),
            ModelEndpoint::new("http://127.0.0.1:9/v1", "", "m", 32_768),
            "You are Entropy.\nTools: read, write, edit.\nWorkspace: /repo.",
            Workspace::new(&folders, None, true)
                .unwrap()
                .with_plan_mode(plan),
        )
    };
    let mut chat = Chat::new("p1");
    chat.messages
        .push(json!({"role": "user", "content": "plan it"}));
    let plan = make(true);
    let sys = super::prefix::turn_system_prompt(&plan, &chat);
    let frozen = chat.sync_system_prompt_for_turn(&sys);
    chat.messages.push(json!({"role": "assistant", "content": "", "tool_calls": [{
        "id": "w1", "type": "function", "function": {"name": "write",
        "arguments": json!({"path": ".entropy/plans/cache/overview.md", "content": "# Plan"}).to_string()}
    }]}));
    chat.messages
        .push(json!({"role": "tool", "tool_call_id": "w1", "content": "Wrote 1 line"}));
    chat.messages
        .push(json!({"role": "assistant", "content": "Plan written."}));
    // Plan mode itself never adds the handoff line.
    assert_eq!(super::prefix::turn_system_prompt(&plan, &chat), sys);

    chat.messages
        .push(json!({"role": "user", "content": "implement it"}));
    let build = make(false);
    let build_sys = super::prefix::turn_system_prompt(&build, &chat);
    assert!(build_sys.contains("`.entropy/plans/cache/`"), "{build_sys}");
    assert_eq!(chat.sync_system_prompt_for_turn(&build_sys), frozen);
    let delta = chat.messages.last().unwrap()["entropy_runtime_delta"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        delta.contains("+ Plan written in Plan mode: `.entropy/plans/cache/`"),
        "{delta}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
