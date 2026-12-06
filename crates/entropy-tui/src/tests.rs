use super::*;
use crossterm::event::KeyEvent;
use entropy::HarnessEvent;
use crate::headless::*;
use crate::input::*;
use std::sync::Mutex;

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

#[test]
fn jsonl_sink_filters_deltas_and_emits_real_usage_summary() {
    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = JsonlSink::with_writer(Box::new(SharedBuf(buf.clone())));

    // Partial delta is skipped.
    sink.emit(HarnessEvent::Delta {
        chat: "c1".into(),
        content: "part".into(),
        reasoning: String::new(),
    });
    // Estimated pre-flight usage is emitted as an event, but NOT summed into real totals.
    sink.emit(HarnessEvent::Usage {
        chat: "c1".into(),
        used: 900,
        size: 65_536,
        prompt: 900,
        completion: 0,
        cached: 0,
        cache_write: 0,
        estimated: true,
    });
    // Real server usage for step 1 & step 2.
    sink.emit(HarnessEvent::Usage {
        chat: "c1".into(),
        used: 1_100,
        size: 65_536,
        prompt: 1_000,
        completion: 100,
        cached: 0,
        cache_write: 800,
        estimated: false,
    });
    sink.emit(HarnessEvent::Message {
        chat: "c1".into(),
        message: serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        }),
    });
    sink.emit(HarnessEvent::Usage {
        chat: "c1".into(),
        used: 2_200,
        size: 65_536,
        prompt: 2_000,
        completion: 200,
        cached: 1_800,
        cache_write: 0,
        estimated: false,
    });
    sink.emit(HarnessEvent::Message {
        chat: "c1".into(),
        message: serde_json::json!({"role": "assistant", "content": "Done."}),
    });
    sink.emit(HarnessEvent::Metrics {
        chat: "c1".into(),
        metrics: entropy::TurnMetrics {
            steps: 2,
            tool_calls: 1,
            elapsed_ms: 420,
            llm_ms: 300,
            tool_ms: 120,
            prompt_tokens: 3_000,
            completion_tokens: 300,
            cached_tokens: 1_800,
            cache_write_tokens: 800,
            estimated_cost_usd: Some(0.0055),
        },
    });

    let conn = Connection::pending(&ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    sink.emit_summary("c1", &conn, Duration::from_millis(420), None);

    let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let lines: Vec<serde_json::Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // 3 usage events + 2 messages + 1 metrics + 1 summary = 7 lines (delta skipped).
    assert_eq!(lines.len(), 7);
    let summary = lines.last().unwrap();
    assert_eq!(summary["type"], "summary");
    assert_eq!(summary["steps"], 2);
    assert_eq!(summary["tool_calls"], 1);
    assert_eq!(summary["llm_ms"], 300);
    assert_eq!(summary["tool_ms"], 120);
    assert!((summary["estimated_cost_usd"].as_f64().unwrap() - 0.0055).abs() < 1e-6);
    assert_eq!(summary["first_prompt_tokens"], 1_000);
    assert_eq!(summary["peak_prompt_tokens"], 2_000);
    assert_eq!(summary["prompt_tokens"], 3_000);
    assert_eq!(summary["completion_tokens"], 300);
    assert_eq!(summary["cached_tokens"], 1_800);
    assert_eq!(summary["cache_write_tokens"], 800);
    assert_eq!(summary["cache_hit_pct"], 60);
    assert_eq!(summary["ok"], true);
}

#[test]
fn alt_shortcuts_handle_alt_chords_and_macos_option_chars() {
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT)),
        Some(AltShortcut::Provider)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::ALT)),
        Some(AltShortcut::Model)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::ALT)),
        Some(AltShortcut::RawScrollback)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::ALT)),
        Some(AltShortcut::WordLeft)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::ALT)),
        Some(AltShortcut::WordRight)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT)),
        Some(AltShortcut::WordLeft)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT)),
        Some(AltShortcut::FollowUpEnter)
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL)),
        None
    );

    #[cfg(target_os = "macos")]
    {
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('π'), KeyModifiers::NONE)),
            Some(AltShortcut::Provider)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('µ'), KeyModifiers::NONE)),
            Some(AltShortcut::Model)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('’'), KeyModifiers::NONE)),
            Some(AltShortcut::Model)
        );
        assert_eq!(
            match_alt_shortcut(KeyEvent::new(KeyCode::Char('®'), KeyModifiers::NONE)),
            Some(AltShortcut::RawScrollback)
        );
    }
}

#[tokio::test]
async fn read_line_limited_enforces_cap_and_recovers_on_next_line() {
    let input = b"0123456789abcdef\nok\n";
    let mut reader = tokio::io::BufReader::new(&input[..]);
    let mut buf = Vec::new();
    let first = crate::acp::read_line_limited(&mut reader, &mut buf, 8).await;
    assert!(matches!(first, Err(crate::acp::ReadLineError::TooLong)));
    let second = crate::acp::read_line_limited(&mut reader, &mut buf, 8)
        .await
        .unwrap();
    assert_eq!(second.as_deref(), Some("ok"));
    let eof = crate::acp::read_line_limited(&mut reader, &mut buf, 8)
        .await
        .unwrap();
    assert_eq!(eof, None);
}

#[tokio::test]
async fn limited_line_reader_is_cancel_safe_across_select_interruptions() {
    use tokio::io::AsyncWriteExt as _;

    let (mut tx, rx) = tokio::io::duplex(64);
    let mut lr = crate::acp::LimitedLineReader::new(tokio::io::BufReader::new(rx), 16);

    // 1. Mid-frame cancellation preserves already-consumed prefix.
    tx.write_all(b"hello ").await.unwrap();
    let (ping_tx, mut ping_rx) = tokio::sync::oneshot::channel::<()>();
    let _ = ping_tx.send(());
    tokio::select! {
        biased;
        _ = &mut ping_rx => {}
        _ = lr.next_line() => panic!("incomplete line should not finish"),
    }
    // Force `lr.next_line()` to consume `"hello "` first, then cancel via short sleep.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(15), lr.next_line()).await;
    tx.write_all(b"world\n").await.unwrap();
    assert_eq!(lr.next_line().await.unwrap().as_deref(), Some("hello world"));

    // 2. Mid-overflow cancellation preserves overflow draining so tail cannot be smuggled.
    tx.write_all(b"0123456789abcdef0123").await.unwrap();
    let _ = tokio::time::timeout(std::time::Duration::from_millis(15), lr.next_line()).await;
    tx.write_all(b"{\"smuggled\":true}\nok\n").await.unwrap();
    assert!(matches!(
        lr.next_line().await,
        Err(crate::acp::ReadLineError::TooLong)
    ));
    assert_eq!(lr.next_line().await.unwrap().as_deref(), Some("ok"));
}

#[test]
fn connect_spec_uses_same_host_config_key_and_restricts_openai_host_fallback() {
    assert!(crate::connect::is_openai_cloud_host("https://api.openai.com/v1"));
    assert!(crate::connect::is_openai_cloud_host("https://api.openai.com:443/v1/responses"));
    assert!(!crate::connect::is_openai_cloud_host("http://api.openai.com/v1"));
    assert!(!crate::connect::is_openai_cloud_host("https://api.openai.com@evil.example/v1"));
    assert!(!crate::connect::is_openai_cloud_host("http://192.168.1.50:8080/v1"));
    assert!(!crate::connect::is_openai_cloud_host("http://127.0.0.2:8080/v1"));
    assert!(!crate::connect::is_openai_cloud_host("https://proxy.example.com/v1"));

    // Same configured host prefers `config.api_key` without falling back to unrelated env keys.
    let cfg = EntropyConfig {
        base_url: Some("https://proxy.example.com/v1".into()),
        api_key: Some("sk-same-host".into()),
        ..Default::default()
    };
    let spec = ConnectionSpec::from_cli_and_config(
        &cfg,
        None,
        None,
        Some("https://proxy.example.com/v1".into()),
        None,
        None,
        None,
        None,
    );
    assert_eq!(spec.api_key.as_deref(), Some("sk-same-host"));

    // Different non-OpenAI custom host does NOT inherit `config.api_key` or `OPENAI_API_KEY`.
    let other_spec = ConnectionSpec::from_cli_and_config(
        &cfg,
        None,
        None,
        Some("https://other.example.com/v1".into()),
        None,
        None,
        None,
        None,
    );
    assert!(other_spec.api_key.is_none());
}

#[tokio::test]
async fn headless_jsonl_emits_terminal_summary_on_early_config_error() {
    let dir = std::env::temp_dir().join(format!("entropy-headless-err-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = Arc::new(JsonlSink::with_writer(Box::new(SharedBuf(buf.clone()))));
    let conn = Connection {
        base_url: "http://127.0.0.1:1/v1".into(),
        api_key: String::new(),
        model: "mock-model".into(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "mock".into(),
        profile: None,
        provider: None,
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: entropy::ReasoningEffort::Auto,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        api_key_env: None,
        reachable: true,
        connecting: false,
        startup_warning: None,
    };
    // Pass a nonexistent workspace root so `build_turn_config` -> `Workspace::new` fails early.
    let missing_ws = dir.join("does_not_exist");
    let store = ChatStore::at(dir.join("chats"));
    let project_id = entropy::project_id_for_path(&missing_ws);
    let chat = Chat::new(&project_id);
    let chat_id = chat.id.clone();
    let res = run_headless_with_jsonl_sink(
        missing_ws,
        store.clone(),
        conn,
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: false,
        },
        chat,
        "hello".into(),
        Vec::new(),
        Some(sink),
        4,
        false,
    )
    .await;
    assert!(res.is_err());
    // Early workspace init failure must roll back the persisted user message.
    let saved = store.load(&project_id, &chat_id).unwrap();
    assert!(saved.messages.is_empty());

    let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let lines: Vec<serde_json::Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0]["type"], "summary");
    assert_eq!(lines[0]["ok"], false);
    assert!(lines[0]["error"].as_str().is_some_and(|s| !s.is_empty()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn overlay_rewind_ignores_alt_r_and_submit_merges_queued_prompts() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let dir = std::env::temp_dir().join(format!("entropy-tui-inp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let conn = Connection {
        base_url: String::new(),
        api_key: String::new(),
        model: String::new(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "local".into(),
        profile: None,
        provider: None,
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: entropy::ReasoningEffort::Auto,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        api_key_env: None,
        reachable: false,
        connecting: true,
        startup_warning: None,
    };
    let project_id = entropy::project_id_for_path(&dir);
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    state.chat.messages.push(serde_json::json!({"role": "user", "content": "turn 1"}));
    state.chat.messages.push(serde_json::json!({"role": "assistant", "content": "reply 1"}));
    state.chat.messages.push(serde_json::json!({"role": "user", "content": "turn 2"}));
    state.open_rewind_overlay();
    let (tx, _rx) = mpsc::unbounded_channel();

    // Alt+R while Overlay::Rewind is open must NOT trigger destructive in-place rewind.
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::ALT),
        &tx,
    );
    assert_eq!(state.chat.messages.len(), 3);
    assert!(matches!(state.overlay, Some(crate::state::Overlay::Rewind { .. })));

    // Submitting twice while still connecting must merge queued prompts instead of overwriting.
    state.overlay = None;
    submit_user_message(&mut state, "first prompt".into(), &tx);
    submit_user_message(&mut state, "second prompt".into(), &tx);
    let qp = state.queued_prompt.as_ref().expect("queued prompt should exist");
    assert_eq!(qp.text, "first prompt\nsecond prompt");

    let _ = std::fs::remove_dir_all(&dir);
}
