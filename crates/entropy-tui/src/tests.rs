use super::*;
use crossterm::event::KeyEvent;
use entropy::HarnessEvent;
use crate::headless::*;
use crate::input::*;
use crate::state::{Overlay, PendingApproval};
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
    sink.emit_summary(
        "c1",
        &conn,
        entropy::TextVerbosity::Auto,
        Duration::from_millis(420),
        None,
    );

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
    // Remappable Alt / F-key shortcuts resolve through the default keymap.
    let keymap = Keymap::default();
    let bound = |key: KeyEvent, opt: bool| keymap.lookup(key, opt).map(|action| action.id);
    for (ch, id) in [
        ('p', "open_provider_picker"),
        ('m', "open_model_picker"),
        ('r', "open_raw_scrollback"),
        ('c', "open_copy_picker"),
        ('t', "open_threads"),
        ('s', "stash_draft"),
        ('v', "enter_copy_mode"),
    ] {
        for opt in [false, true] {
            assert_eq!(
                bound(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::ALT), opt),
                Some(id)
            );
        }
    }
    assert_eq!(
        bound(KeyEvent::new(KeyCode::F(9), KeyModifiers::NONE), false),
        Some("open_threads")
    );
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('†'), KeyModifiers::NONE), true),
        Some("open_threads")
    );
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('†'), KeyModifiers::NONE), false),
        None
    );
    assert_eq!(
        bound(
            KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL),
            false
        ),
        Some("open_command_palette")
    );

    // Built-in (non-remappable) Alt editing chords.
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
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT)),
        None
    );
    assert_eq!(
        match_alt_shortcut(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL)),
        None
    );

    // Non-Alt function-key fallbacks work on every OS regardless of `macos_option_shortcuts`.
    for opt in [false, true] {
        for (f, id) in [
            (2, "open_provider_picker"),
            (3, "open_model_picker"),
            (4, "open_raw_scrollback"),
            (5, "open_copy_picker"),
        ] {
            assert_eq!(
                bound(KeyEvent::new(KeyCode::F(f), KeyModifiers::NONE), opt),
                Some(id)
            );
        }
        assert_eq!(
            bound(KeyEvent::new(KeyCode::F(2), KeyModifiers::CONTROL), opt),
            None
        );
    }

    // Opt-in macOS Option-composed characters: off leaves symbols free to type; on maps shortcuts.
    for ch in ['π', '∏', 'µ', 'μ', '’', '®', '∫', 'ƒ', '∂'] {
        let key = KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE);
        assert_eq!(
            bound(key, false),
            None,
            "{ch} must stay typeable when macos_option_shortcuts is false"
        );
        assert_eq!(match_alt_shortcut_with(key, false), None);
    }
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('π'), KeyModifiers::NONE), true),
        Some("open_provider_picker")
    );
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('µ'), KeyModifiers::NONE), true),
        Some("open_model_picker")
    );
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('®'), KeyModifiers::NONE), true),
        Some("open_raw_scrollback")
    );
    assert_eq!(
        match_alt_shortcut_with(KeyEvent::new(KeyCode::Char('∫'), KeyModifiers::NONE), true),
        Some(AltShortcut::WordLeft)
    );
    assert_eq!(
        match_alt_shortcut_with(KeyEvent::new(KeyCode::Char('ƒ'), KeyModifiers::NONE), true),
        Some(AltShortcut::WordRight)
    );
    assert_eq!(
        match_alt_shortcut_with(KeyEvent::new(KeyCode::Char('∂'), KeyModifiers::NONE), true),
        Some(AltShortcut::DeleteWordForward)
    );
    // Nordic macOS layouts (Norwegian/Swedish/Danish/Finnish) compose Opt+M as `’` (U+2019).
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('’'), KeyModifiers::NONE), true),
        Some("open_model_picker")
    );
    assert_eq!(
        bound(KeyEvent::new(KeyCode::Char('’'), KeyModifiers::ALT), true),
        Some("open_model_picker")
    );
    // `ç` (French/Portuguese/Turkish) and `ß` (German/Austrian QWERTZ primary key) are
    // legitimately typed in prose and must never trigger CopyPicker or StashDraft.
    for ch in ['ç', 'ß'] {
        let key = KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE);
        assert_eq!(bound(key, true), None);
        assert_eq!(match_alt_shortcut_with(key, true), None);
    }

    // Config helper defaults to OS behavior and respects explicit overrides + safe project split.
    let default_cfg = EntropyConfig::default();
    assert_eq!(
        default_cfg.macos_option_shortcuts_enabled(),
        cfg!(target_os = "macos")
    );
    let enabled_cfg = EntropyConfig {
        macos_option_shortcuts: Some(true),
        ..Default::default()
    };
    assert!(enabled_cfg.macos_option_shortcuts_enabled());
    let split = enabled_cfg.split_safe_and_sensitive();
    assert!(!split.has_sensitive());
    assert_eq!(split.safe.macos_option_shortcuts, Some(true));
    let disabled_cfg = EntropyConfig {
        macos_option_shortcuts: Some(false),
        ..Default::default()
    };
    assert!(!disabled_cfg.macos_option_shortcuts_enabled());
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

    // CLI `--stream-idle-timeout` parses both positive values and `0` (disabled), and overrides profiles.
    let cli_custom = Cli::try_parse_from(["entropy", "--stream-idle-timeout", "1200"]).unwrap();
    assert_eq!(cli_custom.stream_idle_timeout, Some(1200));
    let cli_disabled = Cli::try_parse_from(["entropy", "--stream-idle-timeout", "0"]).unwrap();
    assert_eq!(cli_disabled.stream_idle_timeout, Some(0));

    let mut prof_cfg = EntropyConfig::default();
    prof_cfg.profiles.insert(
        "ollama".into(),
        entropy::ProfileConfig {
            provider: Some("ollama".into()),
            stream_idle_timeout_secs: Some(300),
            ..Default::default()
        },
    );
    let overridden = ConnectionSpec::from_cli_and_config(
        &prof_cfg,
        Some("ollama".into()),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .with_stream_idle_timeout_override(Some(1800));
    assert_eq!(overridden.stream_idle_timeout_secs, Some(1800));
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
        false,
        chat,
        "hello".into(),
        Vec::new(),
        Some(sink),
        4,
        false,
        false,
        None,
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
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        first_step_effort: None,
        api_key_env: None,
        reachable: false,
        connecting: true,
        auto_detected: true,
        startup_warning: None,
        external_harness: None,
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

#[test]
fn headless_text_sanitizes_only_on_tty() {
    let raw = "hello \x1b]52;c;AAAA\x07\x1b[31mworld\x1b[0m\nline2";
    let tty_out = format_headless_text(raw, true, true);
    assert!(!tty_out.contains('\x1b') && !tty_out.contains('\x07'));
    assert!(tty_out.contains("hello") && tty_out.contains("world") && tty_out.contains('\n'));
    assert_eq!(format_headless_text(raw, false, true), raw);

    let tty_inline = format_headless_text("tool\x1b[2Jname", true, false);
    assert!(!tty_inline.contains('\x1b'));
    assert_eq!(format_headless_text("tool\x1b[2Jname", false, false), "tool\x1b[2Jname");
}

#[test]
fn enter_on_explicit_slash_args_does_not_overwrite_and_agents_patch_apply_is_guarded() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use crate::state::{ActiveSubagent, AgentDetailView, Overlay};

    let dir = std::env::temp_dir().join(format!("entropy-tui-guards-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "test-model".into(),
        context_window: 32_768,
        available_models: Vec::new(),
        source_label: "local".into(),
        profile: None,
        provider: None,
        wire: entropy::WireProtocol::OpenAiResponses,
        reasoning_effort: entropy::ReasoningEffort::Auto,
        reasoning_summary: entropy::ReasoningSummary::Detailed,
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
    let project_id = entropy::project_id_for_path(&dir);
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: false,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    // 1. Pressing Enter on `/think summary` without navigating must inspect, not reset to `auto`.
    state.composer.text = "/think summary".into();
    state.composer.cursor = state.composer.text.len();
    state.slash_navigated = false;
    state.slash_selected = 0;
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(
        state.connection.reasoning_summary,
        entropy::ReasoningSummary::Detailed,
        "Enter on `/think summary` must not overwrite explicit args with `/think summary auto`"
    );

    // 2. Pressing `y` in Overlay::Agents must refuse when edits are disabled or a turn is busy.
    let patch_path =
        std::env::temp_dir().join(format!("entropy-out-wt-guard-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&patch_path);
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let mut f = opts.open(&patch_path).unwrap();
        f.write_all(b"diff --git a/a.txt b/a.txt\n").unwrap();
    }
    assert!(entropy::is_worktree_patch_file(&patch_path));
    state.subagent_order.push("sub1".into());
    state.active_subagents.insert(
        "sub1".into(),
        ActiveSubagent {
            id: "sub1".into(),
            child_chat_id: None,
            role: "worktree".into(),
            title: "edit file".into(),
            prompt: "edit file".into(),
            model: "test-model".into(),
            status: "done".into(),
            started_at: None,
            elapsed_ms: 10,
            tokens: 0,
            last_usage: entropy::TokenUsage::default(),
            steps: Vec::new(),
            live_text: None,
            live_text_gen: 0,
            result: None,
            patch_path: Some(patch_path.clone()),
            patch_exists: true,
            patch_status: None,
            ..ActiveSubagent::default()
        },
    );
    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: Some(AgentDetailView {
            id: "sub1".into(),
            scroll: 0,
            expanded_steps: std::collections::HashSet::new(),
            focused_step: 0,
            expand_all: false,
        }),
    });

    // Disabled edits (`!state.capabilities.edits`):
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.active_subagents["sub1"].patch_status, None);
    assert!(
        state.notices.iter().any(|n| n.text.contains("edits are disabled")),
        "expected read-only notice: {:?}",
        state.notices
    );

    // Enabled edits, but `busy == true`:
    state.notices.clear();
    state.capabilities.edits = true;
    state.busy = true;
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.active_subagents["sub1"].patch_status, None);
    assert!(
        state.notices.iter().any(|n| n.text.contains("current turn to finish")),
        "expected busy notice: {:?}",
        state.notices
    );

    let _ = std::fs::remove_file(&patch_path);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn composer_undo_redo_visual_wrap_and_kill_to_start() {
    let mut c = crate::state::Composer::default();
    c.insert_str("hello world");
    c.clear();
    assert!(c.text.is_empty());
    assert!(c.undo());
    assert_eq!(c.text, "hello world");
    assert!(c.redo());
    assert!(c.text.is_empty());
    assert!(c.undo());
    assert_eq!(c.text, "hello world");

    // Visual wrap navigation across soft-wrapped rows at width 5: "hello" | " worl" | "d"
    c.cursor = c.text.len(); // row 2, col 1
    assert!(c.move_visual_up(5));
    assert!(c.cursor < 10 && c.cursor >= 5, "cursor should move to row 1: {}", c.cursor);
    assert!(c.move_visual_up(5));
    assert!(c.cursor < 5, "cursor should move to row 0: {}", c.cursor);
    assert!(!c.move_visual_up(5));
    assert!(c.move_visual_down(5));
    assert!(c.cursor >= 5);

    // kill_to_start removes up to line start and is undoable
    c.cursor = c.text.len();
    c.kill_to_start();
    assert!(c.text.is_empty());
    assert!(c.undo());
    assert_eq!(c.text, "hello world");
}

#[test]
fn approval_bar_ignores_enter_supports_full_view_and_scroll() {
    use crate::state::{Overlay, PendingApproval};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    let dir = std::env::temp_dir().join(format!(
        "entropy_approval_keys_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let store = entropy::ChatStore::at(&dir);
    let chat = entropy::Chat::new("p");
    let mut state = AppState::new(
        dir.clone(),
        store,
        connect::Connection::pending(&connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.max_scroll.set(100);
    state.pending_approval = Some(PendingApproval {
        chat: "c1".into(),
        call: "call1".into(),
        name: "bash".into(),
        arguments: r#"{"command":"echo line1\necho line2"}"#.into(),
        diff_preview: Vec::new(),
        ..Default::default()
    });
    let (tx, _rx) = mpsc::unbounded_channel();

    // Enter must NOT accidentally approve the pending tool call.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_some());

    // PageUp scrolls transcript while approval prompt remains active.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE), &tx);
    assert!(state.scroll_from_bottom > 0);
    assert!(state.pending_approval.is_some());

    // `[v]` opens full command preview in Overlay::Diff, and Esc returns to pending approval.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('v'), KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Diff { .. })));
    assert!(state.pending_approval.is_some());
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert!(state.pending_approval.is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn truncate_inline_uses_unicode_display_width() {
    use unicode_width::UnicodeWidthStr;
    // Each CJK char is width 2; max_cols = 5 should fit at most 2 CJK chars (4 cols) + '…' (1 col) = 5 cols.
    let truncated = crate::state::truncate_inline("日本語テスト", 5);
    assert!(truncated.width() <= 5, "width was {}: {truncated}", truncated.width());
    assert!(truncated.ends_with('…'));
}

#[test]
fn inline_approval_feedback_two_step_session_delete_grapheme_composer_and_backslash_enter() {
    use crate::state::{Composer, Overlay, PendingApproval};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    // 1. Grapheme-cluster backspace removes a multi-codepoint ZWJ emoji atomically, and
    // path-aware word deletion stops on `/` boundaries.
    let mut c = Composer::default();
    c.insert_str("hi 👨‍👩‍👧‍👦");
    c.backspace();
    assert_eq!(c.text, "hi ");

    let mut path_c = Composer::default();
    path_c.insert_str("crates/entropy/src/lib.rs");
    path_c.delete_word_back();
    assert_eq!(path_c.text, "crates/entropy/src/lib.");
    path_c.delete_word_back();
    assert_eq!(path_c.text, "crates/entropy/src/");

    // 2. Inline approval feedback keeps pending_approval paused while typing, and Esc cancels.
    let dir = std::env::temp_dir().join(format!("entropy-tui-g5-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut chat = entropy::Chat::new("p1");
    store.save(&mut chat).unwrap();
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = crate::state::AppState::new(
        dir.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat.clone(),
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    // `\` + Enter inserts a newline instead of submitting.
    state.composer.insert_str("first line\\");
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert_eq!(state.composer.text, "first line\n");
    state.composer.clear();

    // `[f]` enters inline feedback mode without immediately denying.
    state.pending_approval = Some(PendingApproval {
        chat: chat.id.clone(),
        call: "c1".into(),
        name: "bash".into(),
        arguments: r#"{"command":"rm foo"}"#.into(),
        diff_preview: Vec::new(),
        ..Default::default()
    });
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_some());
    assert_eq!(state.approval_feedback.as_deref(), Some(""));
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE), &tx);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE), &tx);
    assert_eq!(state.approval_feedback.as_deref(), Some("no"));
    assert!(state.pending_approval.is_some(), "must wait for Enter before denying");
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.approval_feedback.is_none());
    assert!(state.pending_approval.is_some());

    // Submit feedback denies & clears pending_approval.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE), &tx);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE), &tx);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_none());
    assert!(state.approval_feedback.is_none());

    // 3. Two-step Ctrl+D delete confirmation in Overlay::Sessions.
    state.open_sessions_overlay();
    assert!(matches!(state.overlay, Some(Overlay::Sessions { .. })));
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert_eq!(state.confirm_delete_session.as_deref(), Some(chat.id.as_str()));
    assert_eq!(state.store.list(&state.project_id).len(), 1, "first Ctrl+D must only arm confirmation");
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert!(state.confirm_delete_session.is_none());
    assert!(state.store.list(&state.project_id).is_empty(), "second Ctrl+D deletes session");
    state.overlay = None;

    // 4. `q` closes Overlay::Skills.
    state.overlay = Some(Overlay::Skills {
        items: Vec::new(),
        selected: 0,
        detail_scroll: None,
    });
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dismissing_diff_overlay_clears_diff_cache() {
    let dir = std::env::temp_dir().join(format!("entropy-tui-diff-dismiss-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut chat = entropy::Chat::new("pdiffdismiss");
    store.save(&mut chat).unwrap();
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    let seed_diff_cache = |state: &mut AppState, return_to: Option<Box<Overlay>>| {
        state.open_diff_overlay("git diff".into(), vec!["+hello".into()], false, return_to);
        let id = match state.overlay {
            Some(Overlay::Diff { id, .. }) => id,
            _ => panic!("expected Overlay::Diff"),
        };
        let mut cache = state.diff_cache.borrow_mut();
        cache.overlay_id = id;
        cache.width = 80;
        cache.theme_gen = 1;
        cache.rendered = vec![ratatui::text::Line::from("+hello")];
    };

    // 1. Esc without return_to clears diff_cache.
    seed_diff_cache(&mut state, None);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert!(state.diff_cache.borrow().rendered.is_empty());
    assert_eq!(state.diff_cache.borrow().overlay_id, 0);

    // 2. Esc with return_to restores parent overlay AND clears diff_cache.
    seed_diff_cache(&mut state, Some(Box::new(Overlay::Help)));
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Help)));
    assert!(state.diff_cache.borrow().rendered.is_empty());
    assert_eq!(state.diff_cache.borrow().overlay_id, 0);

    // 3. `q` clears diff_cache.
    seed_diff_cache(&mut state, None);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert!(state.diff_cache.borrow().rendered.is_empty());
    assert_eq!(state.diff_cache.borrow().overlay_id, 0);

    // 4. Ctrl+C clears diff_cache.
    seed_diff_cache(&mut state, None);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL), &tx);
    assert!(state.overlay.is_none());
    assert!(state.diff_cache.borrow().rendered.is_empty());
    assert_eq!(state.diff_cache.borrow().overlay_id, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn paste_event_precedence_matches_key_event_priority() {
    let dir = std::env::temp_dir().join(format!("entropy-tui-paste-prec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut chat = entropy::Chat::new("pdiffdismiss");
    store.save(&mut chat).unwrap();
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat.clone(),
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    // Seed both a pending approval AND an active transcript search.
    state.pending_approval = Some(PendingApproval {
        chat: chat.id.clone(),
        call: "c1".into(),
        name: "bash".into(),
        arguments: r#"{"command":"rm foo"}"#.into(),
        diff_preview: Vec::new(),
        ..Default::default()
    });
    state.open_transcript_search();
    state.transcript_search.as_mut().unwrap().query = "orig".into();

    // 1. Pending approval WITHOUT feedback draft ignores paste (never leaks into transcript_search or composer).
    assert!(!handle_paste_event(&mut state, "should_be_ignored", &tx));
    assert_eq!(state.transcript_search.as_ref().unwrap().query, "orig");
    assert!(state.composer.text.is_empty());

    // 2. Pending approval WITH feedback draft captures paste ahead of transcript_search.
    state.start_approval_feedback();
    assert!(handle_paste_event(&mut state, "deny  reason\x1b[31m!", &tx));
    assert_eq!(state.approval_feedback.as_deref(), Some("deny reason!"));
    assert_eq!(state.transcript_search.as_ref().unwrap().query, "orig");

    // 3. Overlay takes highest priority over pending_approval and transcript_search.
    state.overlay = Some(Overlay::HistorySearch {
        query: String::new(),
        selected: 0,
    });
    assert!(handle_paste_event(&mut state, "hist_q", &tx));
    assert_eq!(state.approval_feedback.as_deref(), Some("deny reason!"));
    assert_eq!(state.transcript_search.as_ref().unwrap().query, "orig");
    match &state.overlay {
        Some(Overlay::HistorySearch { query, .. }) => assert_eq!(query, "hist_q"),
        other => panic!("expected Overlay::HistorySearch, got {other:?}"),
    }
    state.overlay = None;

    // 4. Once pending_approval clears, transcript_search receives paste ahead of composer.
    state.pending_approval = None;
    state.approval_feedback = None;
    assert!(handle_paste_event(&mut state, " extra", &tx));
    assert_eq!(state.transcript_search.as_ref().unwrap().query, "origextra");
    assert!(state.composer.text.is_empty());

    // 5. Once transcript_search closes, composer receives paste.
    state.close_transcript_search();
    assert!(handle_paste_event(&mut state, "hello composer", &tx));
    assert_eq!(state.composer.text, "hello composer");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn terminal_restore_emits_end_synchronized_update_first_and_does_not_short_circuit() {
    let mut buf = Vec::new();
    let res = restore_terminal_with(&mut buf, true, false, true, true, || {
        Err(io::Error::other("raw mode failure"))
    });
    assert!(res.is_err(), "expected disable_raw error to be propagated");

    let mut expected_end_sync = Vec::new();
    execute!(&mut expected_end_sync, EndSynchronizedUpdate).unwrap();
    assert!(!expected_end_sync.is_empty());

    // `EndSynchronizedUpdate` must be emitted first.
    assert!(
        buf.starts_with(&expected_end_sync),
        "expected EndSynchronizedUpdate at start of restore sequence, got: {:?}",
        String::from_utf8_lossy(&buf)
    );

    // Even though `disable_raw` failed, all subsequent restore escape sequences must still be
    // emitted. On headless Windows runners without VT console support, `crossterm::execute!`
    // routes several commands through legacy WinAPI (or returns `Unsupported` for
    // `PopKeyboardEnhancementFlags`) instead of writing ANSI bytes to `Vec<u8>`.
    let contains = |haystack: &[u8], needle: &[u8]| {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    };

    let mut expected_pop_kbd = Vec::new();
    let pop_kbd_ok = execute!(&mut expected_pop_kbd, PopKeyboardEnhancementFlags).is_ok();
    #[cfg(unix)]
    assert!(pop_kbd_ok && !expected_pop_kbd.is_empty());
    if pop_kbd_ok && !expected_pop_kbd.is_empty() {
        assert!(
            contains(&buf, &expected_pop_kbd),
            "missing PopKeyboardEnhancementFlags"
        );
    }

    let mut expected_leave_alt = Vec::new();
    let leave_alt_ok = execute!(
        &mut expected_leave_alt,
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    )
    .is_ok();
    #[cfg(unix)]
    assert!(leave_alt_ok && !expected_leave_alt.is_empty());
    if leave_alt_ok && !expected_leave_alt.is_empty() {
        assert!(
            contains(&buf, &expected_leave_alt),
            "missing LeaveAlternateScreen/DisableMouseCapture/DisableBracketedPaste"
        );
    }

    let mut expected_show = Vec::new();
    let show_ok = execute!(&mut expected_show, crossterm::cursor::Show).is_ok();
    #[cfg(unix)]
    assert!(show_ok && !expected_show.is_empty());
    if show_ok && !expected_show.is_empty() {
        assert!(contains(&buf, &expected_show), "missing cursor::Show");
    }
}

#[test]
fn terminal_suspend_recovers_on_partial_suspend_and_restore_failures() {
    #[derive(Default)]
    struct MockSuspendOps {
        log: Vec<&'static str>,
        fail_suspend_modes: bool,
        fail_enable_raw: bool,
        fail_enable_mouse: bool,
    }

    impl TerminalSuspendOps for MockSuspendOps {
        fn pop_kbd(&mut self) {
            self.log.push("pop_kbd");
        }
        fn disable_raw(&mut self) -> io::Result<()> {
            self.log.push("disable_raw");
            Ok(())
        }
        fn suspend_modes(&mut self, _inline_mode: bool) -> io::Result<()> {
            self.log.push("suspend_modes");
            if self.fail_suspend_modes {
                return Err(io::Error::other("suspend failed"));
            }
            Ok(())
        }
        fn enable_raw(&mut self) -> io::Result<()> {
            self.log.push("enable_raw");
            if self.fail_enable_raw {
                return Err(io::Error::other("enable_raw failed"));
            }
            Ok(())
        }
        fn enter_alt(&mut self) -> io::Result<()> {
            self.log.push("enter_alt");
            Ok(())
        }
        fn enable_mouse(&mut self) -> io::Result<()> {
            self.log.push("enable_mouse");
            if self.fail_enable_mouse {
                return Err(io::Error::other("enable_mouse failed"));
            }
            Ok(())
        }
        fn enable_paste(&mut self) -> io::Result<()> {
            self.log.push("enable_paste");
            Ok(())
        }
        fn push_kbd(&mut self) -> io::Result<()> {
            self.log.push("push_kbd");
            Ok(())
        }
        fn clear_terminal(&mut self) -> io::Result<()> {
            self.log.push("clear_terminal");
            Ok(())
        }
    }

    // 1. Post-editor restoration attempts every step without short-circuiting on earlier failures.
    let mut ops = MockSuspendOps {
        fail_enable_raw: true,
        fail_enable_mouse: true,
        ..Default::default()
    };
    let mut ran_editor = false;
    let err = run_with_terminal_suspend(&mut ops, false, true, || {
        ran_editor = true;
    })
    .unwrap_err();
    assert!(ran_editor);
    assert!(err.to_string().contains("enable_raw failed"), "{err}");
    assert_eq!(
        ops.log,
        vec![
            "pop_kbd",
            "disable_raw",
            "suspend_modes",
            "enable_raw",
            "enter_alt",
            "enable_mouse",
            "enable_paste",
            "push_kbd",
            "clear_terminal",
        ]
    );

    // 2. Partial suspend failure after `disable_raw` succeeded runs best-effort restore and skips editor.
    let mut ops = MockSuspendOps {
        fail_suspend_modes: true,
        ..Default::default()
    };
    let mut ran_editor = false;
    let err = run_with_terminal_suspend(&mut ops, false, true, || {
        ran_editor = true;
    })
    .unwrap_err();
    assert!(!ran_editor, "editor must not run when suspend fails");
    assert!(err.to_string().contains("suspend failed"), "{err}");
    assert_eq!(
        ops.log,
        vec![
            "pop_kbd",
            "disable_raw",
            "suspend_modes",
            "enable_raw",
            "enter_alt",
            "enable_mouse",
            "enable_paste",
            "push_kbd",
            "clear_terminal",
        ]
    );

    // 3. Inline mode restoration attempts enable_raw, enable_paste, push_kbd, clear_terminal without alt/mouse.
    let mut ops = MockSuspendOps {
        fail_enable_raw: true,
        ..Default::default()
    };
    let err = run_with_terminal_suspend(&mut ops, true, true, || {}).unwrap_err();
    assert!(err.to_string().contains("enable_raw failed"), "{err}");
    assert_eq!(
        ops.log,
        vec![
            "pop_kbd",
            "disable_raw",
            "suspend_modes",
            "enable_raw",
            "enable_paste",
            "push_kbd",
            "clear_terminal",
        ]
    );
}

#[test]
fn resolve_and_split_editor_command_handles_quotes_spaces_and_windows_paths() {
    // 1. Unix: quoted path with spaces + flags.
    assert_eq!(
        split_editor_args(
            r#""/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" --wait"#,
            false,
        ),
        vec![
            "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code",
            "--wait",
        ]
    );
    // 2. Unix: single-quoted argument containing spaces and backslash-escaped path spaces.
    assert_eq!(
        split_editor_args(
            r#"/Applications/My\ Editor/bin/ed --dir '/tmp/my dir' --flag"#,
            false,
        ),
        vec!["/Applications/My Editor/bin/ed", "--dir", "/tmp/my dir", "--flag"]
    );
    // 3. Windows: quoted path preserves backslashes while stripping surrounding quotes.
    assert_eq!(
        split_editor_args(
            r#""C:\Program Files\Notepad++\notepad++.exe" -multiInst -nosession"#,
            true,
        ),
        vec![
            r"C:\Program Files\Notepad++\notepad++.exe",
            "-multiInst",
            "-nosession",
        ]
    );
    // 4. Windows: unquoted path without spaces keeps backslashes intact.
    assert_eq!(
        split_editor_args(r#"C:\Tools\nvim\bin\nvim.exe -u NONE"#, true),
        vec![r"C:\Tools\nvim\bin\nvim.exe", "-u", "NONE"]
    );
    // 5. Exact existing file path containing spaces (unquoted) resolves as a single program token.
    let dir = std::env::temp_dir().join(format!("entropy-editor-space-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spaced_dir = dir.join("My Editor App");
    std::fs::create_dir_all(&spaced_dir).unwrap();
    let fake_bin = spaced_dir.join("edit bin");
    std::fs::write(&fake_bin, "").unwrap();
    let (prog, args) = resolve_editor_command(&fake_bin.to_string_lossy());
    assert_eq!(prog, fake_bin.to_string_lossy());
    assert!(args.is_empty());
    // 6. Empty-quoted values fall back to default editor instead of returning "".
    let default_ed = if cfg!(windows) { "notepad" } else { "vi" };
    assert_eq!(resolve_editor_command(r#""""#), (default_ed.into(), Vec::new()));
    assert_eq!(resolve_editor_command("''"), (default_ed.into(), Vec::new()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn copy_overlay_shortcut_and_mouse_drag_selection_copy_text() {
    use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
    use ratatui::backend::TestBackend;
    use serde_json::json;

    let dir = std::env::temp_dir().join(format!("entropy-tui-copy-mouse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let conn = Connection::pending(&ConnectionSpec {
        model: Some("test-model".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let project_id = entropy::project_id_for_path(&dir);
    let mut state = AppState::new(
        dir,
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
    state.chat.messages.push(json!({
        "role": "assistant",
        "content": "Try running:\n```bash\ncargo fmt --check\n```\nAnd then:\n```bash\ncargo clippy --workspace\n```",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": "{\"command\":\"git status\"}"
                }
            }
        ]
    }));
    state.chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "On branch main"
    }));
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. `Alt+C` opens the Copy picker on `Bash` tab; `Down` + `Enter` copies the 2nd newest command.
    let eff = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::ALT),
        &tx,
    );
    assert!(matches!(eff, LoopEffect::None));
    assert!(matches!(
        state.overlay,
        Some(crate::state::Overlay::Copy {
            tab: crate::state::CopyFilterTab::Bash,
            ..
        })
    ));

    // Switch tab to Outputs with `Tab`, then back with `BackTab`.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    assert!(matches!(
        state.overlay,
        Some(crate::state::Overlay::Copy {
            tab: crate::state::CopyFilterTab::Outputs,
            ..
        })
    ));
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT),
        &tx,
    );
    assert!(matches!(
        state.overlay,
        Some(crate::state::Overlay::Copy {
            tab: crate::state::CopyFilterTab::Bash,
            ..
        })
    ));

    // Type filter `fmt` -> narrows to `cargo fmt --check`, then `Enter` copies and closes.
    for ch in ['f', 'm', 't'] {
        let _ = handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &tx,
        );
    }
    match handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx) {
        LoopEffect::CopyText { text, .. } => assert_eq!(text, "cargo fmt --check"),
        _ => panic!("expected LoopEffect::CopyText from Copy overlay Enter"),
    }
    assert!(state.overlay.is_none());

    // 2. Render transcript, then simulate mouse Down -> Drag -> Up over `cargo fmt --check`.
    let mut term = Terminal::new(TestBackend::new(80, 24)).unwrap();
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let vp = state.transcript_viewport.get();
    let buf = term.backend().buffer();
    let mut target_pos = None;
    for r in vp.y..(vp.y + vp.height) {
        let mut row_s = String::new();
        for c in vp.x..(vp.x + vp.width) {
            row_s.push_str(buf.cell((c, r)).unwrap().symbol());
        }
        if let Some(byte_idx) = row_s.find("cargo fmt --check") {
            let rel_c = unicode_width::UnicodeWidthStr::width(&row_s[..byte_idx]);
            target_pos = Some((vp.x + rel_c as u16, r));
            break;
        }
    }
    let (start_x, row_y) = target_pos.expect("expected `cargo fmt --check` in transcript");

    let mk_mouse = |kind, column, row| MouseEvent {
        kind,
        column,
        row,
        modifiers: KeyModifiers::NONE,
    };
    assert!(matches!(
        handle_mouse_event(
            &mut state,
            mk_mouse(MouseEventKind::Down(MouseButton::Left), start_x, row_y)
        ),
        MouseEffect::Redraw
    ));
    assert!(matches!(
        handle_mouse_event(
            &mut state,
            mk_mouse(MouseEventKind::Drag(MouseButton::Left), start_x + 17, row_y)
        ),
        MouseEffect::Redraw
    ));
    match handle_mouse_event(
        &mut state,
        mk_mouse(MouseEventKind::Up(MouseButton::Left), start_x + 17, row_y),
    ) {
        MouseEffect::CopyText { text, .. } => assert_eq!(text, "cargo fmt --check"),
        _ => panic!("expected MouseEffect::CopyText on mouse release"),
    }

    // 3. Pressing `Ctrl+C` while a selection is active re-copies & clears selection (doesn't arm quit).
    assert!(state.transcript_selection.is_some());
    match handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
        &tx,
    ) {
        LoopEffect::CopyText { text, .. } => assert_eq!(text, "cargo fmt --check"),
        _ => panic!("expected Ctrl+C to copy active selection"),
    }
    assert!(state.transcript_selection.is_none());
    assert!(state.last_ctrl_c_at.is_none());
    assert!(!state.should_quit);

    // 4. Pressing `Esc` clears an active selection without touching the composer.
    state.composer.insert_str("keep draft");
    state.transcript_selection = Some(crate::state::TranscriptSelection {
        anchor: crate::state::SelectionPoint { line: 0, col: 0 },
        head: crate::state::SelectionPoint { line: 0, col: 5 },
        dragging: false,
        mode: crate::state::SelectionMode::Char,
    });
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.transcript_selection.is_none());
    assert_eq!(state.composer.text, "keep draft");

    let _ = std::fs::remove_dir_all(&state.workspace_root);
}

#[test]
fn backward_word_and_line_mouse_drag_preserves_anchor_unit_and_pop_grapheme_is_atomic() {
    use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let root = std::env::temp_dir().join(format!("entropy-tui-back-drag-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let conn = Connection::pending(&ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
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
    state.chat.messages.push(serde_json::json!({
        "role": "assistant",
        "content": "alpha beta gamma\nsecond line here\nthird line here"
    }));

    let mut term = Terminal::new(TestBackend::new(80, 20)).unwrap();
    term.draw(|f| ui::draw(f, &state)).unwrap();

    let vp = state.transcript_viewport.get();
    let buf = term.backend().buffer();
    let find_text = |needle: &str| -> (u16, u16) {
        for r in vp.y..(vp.y + vp.height) {
            let mut row_s = String::new();
            for c in vp.x..(vp.x + vp.width) {
                row_s.push_str(buf.cell((c, r)).unwrap().symbol());
            }
            if let Some(byte_idx) = row_s.find(needle) {
                let rel_c = unicode_width::UnicodeWidthStr::width(&row_s[..byte_idx]);
                return (vp.x + rel_c as u16, r);
            }
        }
        panic!("expected `{needle}` in rendered transcript");
    };

    let (alpha_x, line1_y) = find_text("alpha");
    let (gamma_x, _) = find_text("gamma");
    let (third_x, line3_y) = find_text("third");

    let mk_mouse = |kind, column, row| MouseEvent {
        kind,
        column,
        row,
        modifiers: KeyModifiers::NONE,
    };

    // 1. Double-click on `gamma`, then drag BACKWARD onto `alpha` -> `gamma` stays selected!
    state.last_mouse_click = None;
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Down(MouseButton::Left), gamma_x + 1, line1_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Up(MouseButton::Left), gamma_x + 1, line1_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Down(MouseButton::Left), gamma_x + 1, line1_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Drag(MouseButton::Left), alpha_x + 1, line1_y));
    match handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Up(MouseButton::Left), alpha_x + 1, line1_y)) {
        MouseEffect::CopyText { text, .. } => assert_eq!(text, "alpha beta gamma"),
        _ => panic!("expected CopyText with full range including anchor word"),
    }

    // 2. Triple-click on line 3 (`third line here`), then drag BACKWARD up to line 1 -> line 3 stays selected!
    state.last_mouse_click = None;
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Down(MouseButton::Left), third_x, line3_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Up(MouseButton::Left), third_x, line3_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Down(MouseButton::Left), third_x, line3_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Up(MouseButton::Left), third_x, line3_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Down(MouseButton::Left), third_x, line3_y));
    let _ = handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Drag(MouseButton::Left), alpha_x, line1_y));
    match handle_mouse_event(&mut state, mk_mouse(MouseEventKind::Up(MouseButton::Left), alpha_x, line1_y)) {
        MouseEffect::CopyText { text, .. } => {
            assert_eq!(text, "alpha beta gamma\n  second line here\n  third line here");
        }
        _ => panic!("expected CopyText with all 3 lines including anchor line"),
    }

    // 3. `pop_grapheme` deletes multi-codepoint emoji / combining clusters atomically on Backspace.
    let mut filter = String::from("hi 👨‍👩‍👧‍👦");
    crate::input::pop_grapheme(&mut filter);
    assert_eq!(filter, "hi ");
    filter.push_str("e\u{0301}");
    crate::input::pop_grapheme(&mut filter);
    assert_eq!(filter, "hi ");

    let _ = std::fs::remove_dir_all(&state.workspace_root);
}

#[test]
fn context_overlay_stays_open_on_navigation_clears_screen_selection_and_cli_flags_parse() {
    let root = std::env::temp_dir().join(format!("entropy-tui-ctx-key-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let conn = Connection::pending(&ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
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
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. `/context` stays open on Down/Up/j/k/r and clears any active screen_selection.
    let _ = state.handle_slash_command("/context");
    assert!(matches!(state.overlay, Some(Overlay::Context { .. })));
    state.overlay_max_scroll.set(10);
    state.screen_selection = Some(crate::state::ScreenSelection {
        anchor: (1, 1),
        head: (5, 1),
        dragging: false,
    });
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    assert!(
        matches!(state.overlay, Some(Overlay::Context { scroll: 1, .. })),
        "Down must scroll Overlay::Context without closing it"
    );
    assert!(state.screen_selection.is_none());

    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE), &tx);
    assert!(
        matches!(state.overlay, Some(Overlay::Context { scroll: 0, .. })),
        "`r` must refresh Overlay::Context without closing it"
    );

    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());

    // 2. CLI accepts `--think xhigh` and rejects `--minimal --no-edits`.
    let parsed = Cli::try_parse_from(["entropy", "--think", "xhigh"]).expect("--think xhigh must parse");
    assert!(matches!(parsed.think, Some(ThinkArg::XHigh)));
    assert!(
        Cli::try_parse_from(["entropy", "--minimal", "--no-edits"]).is_err(),
        "--minimal must conflict with --no-edits"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn skills_reader_and_bounded_context_overrides_work_end_to_end() {
    let root = std::env::temp_dir().join(format!(
        "entropy-skills-ctx-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let skill_dir_a = root.join(".entropy/skills/audit");
    let skill_dir_b = root.join(".entropy/skills/deploy");
    std::fs::create_dir_all(&skill_dir_a).unwrap();
    std::fs::create_dir_all(&skill_dir_b).unwrap();
    std::fs::write(
        skill_dir_a.join("SKILL.md"),
        "---\nname: audit\ndescription: \"Security audit checklist\"\n---\n\n# Audit\n\n1. Check auth\x1b[31mred\x1b[0m\n2. Check inputs\n",
    )
    .unwrap();
    std::fs::write(
        skill_dir_b.join("SKILL.md"),
        "---\nname: deploy\ndescription: \"Release checklist\"\n---\n\nRun tests before tagging.\n",
    )
    .unwrap();

    let project_id = project_id_for_path(&root);
    let store = ChatStore::at(root.join("sessions"));
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "qwen3-32b".into(),
        context_window: 65_536,
        available_models: vec![
            entropy::ModelInfo::new("qwen3-32b", Some(65_536))
                .with_max_context_window(Some(262_144)),
        ],
        source_label: "llama-server".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: None,
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };
    let mut state = AppState::new(
        root.clone(),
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
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. `/skills` -> Space opens scrollable reader, Down scrolls, `]` switches skill, Esc returns to list.
    state.skills = entropy::skills::discover_in(Some(&root), &[]);
    state.overlay = Some(Overlay::Skills {
        items: state.skills.clone(),
        selected: 0,
        detail_scroll: None,
    });
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE), &tx);
    assert!(matches!(
        state.overlay,
        Some(Overlay::Skills {
            selected: 0,
            detail_scroll: Some(0),
            ..
        })
    ));

    // Render reader view and ensure instructions render cleanly without leaking ANSI escapes.
    let mut term = Terminal::new(ratatui::backend::TestBackend::new(100, 28)).unwrap();
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let buf = term.backend().buffer().clone();
    let reader_screen: String = (0..buf.area.height)
        .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        reader_screen.contains("Skill · /audit") && reader_screen.contains("Check auth"),
        "expected rendered skill reader:\n{reader_screen}"
    );
    assert!(
        !reader_screen.contains('\x1b'),
        "ANSI escape leaked into skill reader:\n{reader_screen:?}"
    );

    state.overlay_max_scroll.set(12);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    assert!(matches!(
        state.overlay,
        Some(Overlay::Skills {
            detail_scroll: Some(1),
            ..
        })
    ));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE), &tx);
    assert!(matches!(
        state.overlay,
        Some(Overlay::Skills {
            selected: 1,
            detail_scroll: Some(0),
            ..
        })
    ));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(
        matches!(
            state.overlay,
            Some(Overlay::Skills {
                selected: 1,
                detail_scroll: None,
                ..
            })
        ),
        "Esc inside skill reader must return to skills list"
    );
    // Right arrow opens reader for selected skill (`deploy`), Enter inserts `/deploy `.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Right, KeyModifiers::NONE), &tx);
    assert!(matches!(
        state.overlay,
        Some(Overlay::Skills {
            selected: 1,
            detail_scroll: Some(0),
            ..
        })
    ));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert_eq!(state.composer.text, "/deploy ");

    // 2. Bounded `/context <size|auto>` overrides & `[` / `]` / `a` modal keys.
    let _ = state.handle_slash_command("/context 32k");
    assert_eq!(state.connection.context_window, 32_768);
    assert_eq!(state.usage_size, 32_768);

    // Requesting above model max capability (`262_144`) clamps to `262_144` and includes server hint.
    let _ = state.handle_slash_command("/context 1m");
    assert_eq!(state.connection.context_window, 262_144);
    let last_notice = state.notices.last().map(|n| n.text.as_str()).unwrap_or("");
    assert!(
        last_notice.contains("clamped") && last_notice.contains("llama-server -c 262144"),
        "expected capability clamp + llama-server hint, got: {last_notice}"
    );

    // `/context auto` restores backend-detected default (`65_536`).
    let _ = state.handle_slash_command("/context auto");
    assert_eq!(state.connection.context_window, 65_536);

    // Inside `/context` overlay: `]` steps up bounded by 262_144, `[` steps down, `a` resets.
    let _ = state.handle_slash_command("/context");
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE), &tx);
    assert_eq!(state.connection.context_window, 131_072);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE), &tx);
    assert_eq!(state.connection.context_window, 200_000);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE), &tx);
    assert_eq!(state.connection.context_window, 262_144);
    // Stepping up again must never exceed model capability.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE), &tx);
    assert_eq!(state.connection.context_window, 262_144);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE), &tx);
    assert_eq!(state.connection.context_window, 65_536);

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn provider_picker_prompts_for_missing_api_key_inline_with_masking_and_paste() {
    let root = std::env::temp_dir().join(format!(
        "entropy-provider-apikey-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let project_id = project_id_for_path(&root);
    let store = ChatStore::at(root.join("sessions"));
    let mut cfg = EntropyConfig::default();
    cfg.profiles.insert(
        "cloud-no-key".into(),
        entropy::ProfileConfig {
            provider: Some("anthropic".into()),
            api_key_env: Some("ENTROPY_TEST_UNSET_KEY_VAR_999".into()),
            model: Some("claude-sonnet-4-5".into()),
            ..Default::default()
        },
    );
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "local-test".into(),
        context_window: 65_536,
        available_models: Vec::new(),
        source_label: "llama-server".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: None,
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // Open `/provider`, select the profile missing its API key, and press Enter.
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.target == "cloud-no-key")
            .expect("profile should be listed");
    }
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(
        matches!(
            &state.overlay,
            Some(Overlay::Providers {
                api_key_prompt: Some(p),
                ..
            }) if p.option.target == "cloud-no-key"
                && p.env_var.as_deref() == Some("ENTROPY_TEST_UNSET_KEY_VAR_999")
                && !p.save_to_global
                && !p.reveal
        ),
        "Enter on provider without API key must open inline API key dialog"
    );
    assert!(!state.connection.connecting);

    // Pressing Enter while empty shows an inline validation error and stays in the dialog.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            api_key_prompt: Some(p),
            ..
        }) if p.error.is_some()
    ));

    // Bracketed paste inserts the key while stripping whitespace/newlines, and Debug redacts it.
    assert!(handle_overlay_paste(&mut state, "  sk-ant-test-secret-1234\n", &tx));
    let dbg_str = format!("{:?}", state.overlay);
    assert!(
        !dbg_str.contains("sk-ant-test-secret-1234") && dbg_str.contains("[REDACTED]"),
        "ProviderApiKeyPrompt Debug must redact key: {dbg_str}"
    );

    // Rendering masks the API key by default and reveals it only after Ctrl+R.
    let mut term = Terminal::new(ratatui::backend::TestBackend::new(100, 26)).unwrap();
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let masked_screen: String = {
        let buf = term.backend().buffer();
        (0..buf.area.height)
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        masked_screen.contains("API Key · cloud-no-key")
            && masked_screen.contains("••••")
            && !masked_screen.contains("sk-ant-test-secret-1234"),
        "API key must be masked by default:\n{masked_screen}"
    );

    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
        &tx,
    );
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let revealed_screen: String = {
        let buf = term.backend().buffer();
        (0..buf.area.height)
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        revealed_screen.contains("sk-ant-test-secret-1234"),
        "Ctrl+R must reveal API key preview:\n{revealed_screen}"
    );

    // Esc returns to the provider list without closing the overlay.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            api_key_prompt: None,
            ..
        })
    ));

    // Re-open with Enter, paste key, toggle save via Tab, and submit with Enter.
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(&mut state, "sk-ant-live-key", &tx));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert!(state.connection.connecting);
    let intent = state
        .pending_connect_persist
        .get(&state.connect_seq)
        .copied()
        .expect("expected per-seq persist intent");
    assert!(intent.persist_provider);
    assert!(intent.persist_api_key);
    assert!(!state.persist_after_connect);
    assert!(!state.persist_api_key_after_connect);
    assert!(
        state
            .notices
            .iter()
            .all(|n| !n.text.contains("sk-ant-live-key")),
        "API key must never appear in transcript notices"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn review_regressions_session_key_carryover_persistence_sanitization_and_context_bounds() {
    let root = std::env::temp_dir().join(format!(
        "entropy-review-regressions-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let project_id = project_id_for_path(&root);
    let store = ChatStore::at(root.join("sessions"));
    let mut cfg = EntropyConfig::default();
    cfg.profiles.insert(
        "proj-only".into(),
        entropy::ProfileConfig {
            base_url: Some("http://127.0.0.1:1/v1".into()),
            api_key_env: Some("ENTROPY_TEST_UNSET_KEY_VAR_998\x1b[31m".into()),
            model: Some("claude-sonnet-4-5\x1b[32m".into()),
            ..Default::default()
        },
    );
    let conn = Connection {
        base_url: "http://127.0.0.1:114340/v1/:11434".into(),
        api_key: "sk-session-only-key".into(),
        model: "mega-2m".into(),
        context_window: 1_048_576,
        available_models: vec![
            entropy::ModelInfo::new("mega-2m", Some(1_048_576))
                .with_max_context_window(Some(2_000_000)),
        ],
        source_label: "proj-only".into(),
        profile: Some("proj-only".into()),
        provider: Some("anthropic".into()),
        wire: entropy::WireProtocol::AnthropicMessages,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: Some("ENTROPY_TEST_UNSET_KEY_VAR_998".into()),
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };
    assert!(
        !conn.is_ollama(),
        "port 114340 or path :11434 must not be misidentified as Ollama"
    );
    let mut ollama_conn = conn.clone();
    ollama_conn.base_url = "http://127.0.0.1:11434/v1".into();
    assert!(ollama_conn.is_ollama());

    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. Active profile with session-only API key shows key_ready and persists only when profile exists in global config.
    let opts = state.provider_options();
    let proj_opt = opts.iter().find(|p| p.target == "proj-only").unwrap();
    assert!(proj_opt.is_active);
    assert!(proj_opt.key_ready);
    assert_eq!(proj_opt.status, "✓ key set");

    let global_cfg_path = root.join("global-config.toml");
    assert!(
        !state.persist_global_api_key_to(&global_cfg_path).unwrap(),
        "project-only profile absent from global config must report false"
    );

    // When profile exists in global config, persist_global_api_key_to writes its key.
    std::fs::write(
        &global_cfg_path,
        "[profiles.proj-only]\nprovider = \"anthropic\"\n",
    )
    .unwrap();
    assert!(state.persist_global_api_key_to(&global_cfg_path).unwrap());
    let reloaded = EntropyConfig::load_file(&global_cfg_path).unwrap();
    assert_eq!(
        reloaded
            .profiles
            .get("proj-only")
            .and_then(|p| p.api_key.as_deref()),
        Some("sk-session-only-key")
    );

    // 2. `/connect` and `/provider <target>` must clear stale `persist_api_key_after_connect`.
    state.persist_api_key_after_connect = true;
    let _ = state.handle_slash_command("/connect http://127.0.0.1:8080/v1");
    assert!(!state.persist_api_key_after_connect);
    state.persist_api_key_after_connect = true;
    let _ = state.handle_slash_command("/provider local");
    assert!(!state.persist_api_key_after_connect);

    // 3. Re-selecting active provider with session-only key in `/provider` carries over its key (does not drop it).
    state.connection.connecting = false;
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.target == "proj-only")
            .unwrap();
    }
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(
        state.overlay.is_none(),
        "Enter on active profile with session key should reconnect directly instead of prompting"
    );
    let connected_evt = tokio::time::timeout(std::time::Duration::from_secs(3), rx.recv())
        .await
        .expect("connect event should arrive")
        .expect("channel should stay open");
    match connected_evt {
        crate::state::TuiEvent::Connected { connection, .. } => {
            assert_eq!(
                connection.api_key, "sk-session-only-key",
                "re-selecting active provider must preserve session-only API key"
            );
        }
        other => panic!("expected TuiEvent::Connected, got {other:?}"),
    }

    // 4. Inline API key dialog sanitizes ANSI escapes from profile detail/env_var.
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.target == "proj-only")
            .unwrap();
    }
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL),
        &tx,
    );
    let mut term = Terminal::new(ratatui::backend::TestBackend::new(90, 24)).unwrap();
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let buf = term.backend().buffer();
    let screen: String = (0..buf.area.height)
        .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !screen.contains('\x1b'),
        "ANSI escapes must be sanitized in API key dialog:\n{screen:?}"
    );
    state.overlay = None;

    // 5. `parse_context_window_arg` rejects tiny positive decimals that round to 0.
    assert_eq!(crate::state::parse_context_window_arg("0.0001k"), None);
    assert_eq!(crate::state::parse_context_window_arg("1e-9m"), None);
    assert_eq!(crate::state::parse_context_window_arg("64k"), Some(65_536));
    // Durations just under a minute must not round up to `60.0s`.
    assert_eq!(crate::state::fmt_duration_ms(59_949), "59.9s");
    assert_eq!(crate::state::fmt_duration_ms(59_999), "1m 00s");
    assert_eq!(crate::state::fmt_duration_ms(61_700), "1m 01s");

    // 6. `step_context_window` reaches capabilities above 1M and handles models smaller than 4k.
    let (next_up, _) = state.step_context_window(true);
    assert_eq!(next_up, 2_000_000);
    state.connection.model = "tiny-2k".into();
    state.connection.context_window = 2_048;
    state.connection.available_models = vec![
        entropy::ModelInfo::new("tiny-2k", Some(2_048)).with_max_context_window(Some(2_048)),
    ];
    let (next_down, msg_down) = state.step_context_window(false);
    assert_eq!(next_down, 2_048);
    assert!(
        !msg_down.contains("clamped"),
        "stepping down on <4k model should not emit a bogus clamp warning: {msg_down}"
    );

    // 7. `parse_mcp_prompt_cli_args` preserves a trailing backslash.
    let parsed = crate::input::parse_mcp_prompt_cli_args(r"path=foo\", None);
    assert_eq!(parsed["path"], serde_json::json!(r"foo\"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn pending_http_mcp_provider_not_in_config_survives_no_bash_turn_1() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-pending-http-mcp-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = "http://127.0.0.1:8080/v1".into();
    conn.model = "local-model".into();
    conn.context_window = 32_768;

    let (_tx, rx) = tokio::sync::watch::channel(None);
    let pending_http = Arc::new(
        entropy::PendingMcpProvider::new(vec!["acp_remote_http".into()], rx.clone())
            .with_all_http(true),
    );
    let pending_stdio = Arc::new(
        entropy::PendingMcpProvider::new(vec!["acp_remote_stdio".into()], rx)
            .with_all_http(false),
    );

    let no_bash_caps = state::WorkspaceCapabilities {
        edits: true,
        bash: false,
        subagents: false,
    };

    // Client-supplied HTTP MCP server (absent from config.mcp) MUST stay active under `--no-bash` + `workspace-net`.
    let turn_http = crate::build_turn_config_with_host(
        "proj",
        "proj_id",
        &dir,
        store.clone(),
        &conn,
        &entropy::EntropyConfig::default(),
        None,
        None,
        None,
        &[],
        entropy::ApprovalPolicy::Commands,
        entropy::SandboxMode::WorkspaceNet,
        no_bash_caps,
        None,
        None,
        None,
        true,
        crate::TurnHostOverrides {
            pending_mcp: Some(pending_http),
            ..Default::default()
        },
    )
    .expect("turn config with pending HTTP MCP should build");
    let http_defs = turn_http.tool_definitions();
    let http_tool_names: Vec<&str> = http_defs
        .iter()
        .filter_map(|d| d["function"]["name"].as_str())
        .collect();
    assert!(
        http_tool_names.contains(&"mcp_discover"),
        "expected pending client-supplied HTTP MCP to expose mcp_discover under --no-bash: {http_tool_names:?}"
    );

    // Non-HTTP pending MCP server (absent from config.mcp) must still be withheld under `--no-bash`.
    let turn_stdio = crate::build_turn_config_with_host(
        "proj",
        "proj_id",
        &dir,
        store,
        &conn,
        &entropy::EntropyConfig::default(),
        None,
        None,
        None,
        &[],
        entropy::ApprovalPolicy::Commands,
        entropy::SandboxMode::WorkspaceNet,
        no_bash_caps,
        None,
        None,
        None,
        true,
        crate::TurnHostOverrides {
            pending_mcp: Some(pending_stdio),
            ..Default::default()
        },
    )
    .expect("turn config with pending stdio MCP should build");
    let stdio_defs = turn_stdio.tool_definitions();
    let stdio_tool_names: Vec<&str> = stdio_defs
        .iter()
        .filter_map(|d| d["function"]["name"].as_str())
        .collect();
    assert!(
        !stdio_tool_names.contains(&"mcp_discover"),
        "non-HTTP pending MCP must remain blocked under --no-bash: {stdio_tool_names:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn minimal_mode_defers_mcp_and_omits_headless_bash_description() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-minimal-improvements-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut chat = entropy::Chat::new("pminimal");
    store.save(&mut chat).unwrap();
    let mut cfg = entropy::EntropyConfig {
        minimal_context: Some(true),
        resource_meter: Some(false),
        ..Default::default()
    };
    cfg.mcp.insert(
        "remote".into(),
        entropy::McpServerConfig {
            url: Some("https://mcp.example.com/mcp".into()),
            enabled: true,
            ..Default::default()
        },
    );
    let mut conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = "http://127.0.0.1:8080/v1".into();
    conn.model = "local-model".into();
    conn.context_window = 32_768;

    let caps = state::WorkspaceCapabilities {
        edits: true,
        bash: true,
        subagents: true,
    };
    let mut state = AppState::new(
        dir.clone(),
        store.clone(),
        conn.clone(),
        cfg.clone(),
        entropy::ApprovalPolicy::Never,
        caps,
        chat,
    );
    assert!(state.minimal_context);

    // 1. `spawn_mcp_connect_with_pending` skips connecting MCP while minimal mode is active.
    let (tx, _rx) = mpsc::unbounded_channel();
    crate::spawn_mcp_connect_with_pending(&mut state, &tx);
    assert!(
        state.mcp_pending.is_none() && state.mcp_manager.is_none(),
        "minimal mode must defer MCP startup"
    );

    // 2. `/minimal off` requests MCP reconnect when MCP servers are configured.
    let action = state.handle_slash_command("/minimal off");
    assert!(!state.minimal_context);
    assert!(
        matches!(action, crate::state::CommandAction::McpReconnect),
        "exiting minimal mode must reconnect deferred MCP servers"
    );

    // 3. Headless minimal TurnConfig omits `bash.description` and reflects disabled resource_meter
    //    and 45s silent-idle timeout (no stale 15s/30s prompt text).
    let turn_headless = crate::build_turn_config_with_host(
        "proj",
        "proj_id",
        &dir,
        store.clone(),
        &conn,
        &cfg,
        None,
        None,
        None,
        &[],
        entropy::ApprovalPolicy::Never,
        entropy::SandboxMode::Off,
        caps,
        None,
        None,
        None,
        true,
        crate::TurnHostOverrides {
            minimal_context: true,
            ..Default::default()
        },
    )
    .expect("headless minimal turn config should build");
    let headless_defs = turn_headless.tool_definitions();
    assert_eq!(headless_defs.len(), 1);
    assert!(headless_defs[0]["function"]["parameters"]["properties"]["description"].is_null());
    assert!(
        turn_headless.system_prompt.contains(">45s")
            && !turn_headless.system_prompt.contains("15s")
            && !turn_headless.system_prompt.contains("[ctx: ...]"),
        "unexpected headless minimal prompt: {}",
        turn_headless.system_prompt
    );

    // 4. Interactive minimal TurnConfig keeps `bash.description` for TUI tool cards.
    let turn_interactive = crate::build_turn_config_with_host(
        "proj",
        "proj_id",
        &dir,
        store,
        &conn,
        &cfg,
        None,
        None,
        None,
        &[],
        entropy::ApprovalPolicy::Never,
        entropy::SandboxMode::Off,
        caps,
        None,
        None,
        None,
        false,
        crate::TurnHostOverrides {
            minimal_context: true,
            ..Default::default()
        },
    )
    .expect("interactive minimal turn config should build");
    let interactive_defs = turn_interactive.tool_definitions();
    assert!(interactive_defs[0]["function"]["parameters"]["properties"]["description"].is_object());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn per_chat_auto_allow_cleared_and_plan_toggle_and_compact_usage_reset() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-state-fixes-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = entropy::ChatStore::at(dir.join("chats"));
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut cfg = entropy::EntropyConfig {
        minimal_context: Some(true),
        ..Default::default()
    };
    cfg.headers
        .insert("cf-aig-authorization".into(), "Bearer old-gateway-token".into());
    let mut state = crate::state::AppState::new(
        dir.clone(),
        store,
        conn,
        cfg,
        entropy::ApprovalPolicy::Commands,
        crate::state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        entropy::Chat::new("p1"),
    );

    // 1. Per-chat `[a]` auto-allow must be cleared when `set_auto_allow_session(false)` runs
    //    (e.g. `/approvals everything`, `/approvals commands`, `/minimal off`).
    let chat_id = state.chat.id.clone();
    state.sessions.set_auto_allow_session_for_chat(&chat_id, true);
    assert!(state.sessions.is_auto_allow_session_for_chat(&chat_id));
    state.sessions.set_auto_allow_session(false);
    assert!(!state.sessions.is_auto_allow_session_for_chat(&chat_id));

    // 2. Explicit `/minimal off` must NOT be silently re-enabled by Plan -> Build toggle even
    //    when `config.minimal_context = true`.
    state.minimal_context = true;
    state.disable_minimal_context();
    assert!(!state.minimal_context);
    assert_eq!(state.approvals, entropy::ApprovalPolicy::Commands);
    state.toggle_plan_mode();
    assert!(state.plan_mode);
    state.toggle_plan_mode();
    assert!(!state.plan_mode);
    assert!(
        !state.minimal_context,
        "Plan -> Build must honor explicit `/minimal off`"
    );
    assert_eq!(state.approvals, entropy::ApprovalPolicy::Commands);

    // 3. `TuiEvent::CompactFinished` must reset stale `usage_used` / `usage_cached` / `usage_cache_write`.
    state.usage_used = 95_000;
    state.usage_cached = 70_000;
    state.usage_cache_write = 12_000;
    let seq = state.compact_seq;
    state.apply_event(crate::state::TuiEvent::CompactFinished {
        seq,
        chat_id: state.chat.id.clone(),
        result: Ok(Some("summary".into())),
    });
    assert_eq!(state.usage_used, 0);
    assert_eq!(state.usage_cached, 0);
    assert_eq!(state.usage_cache_write, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn custom_endpoint_editor_tui_overlay_slash_commands_and_cli_persistence() {
    let root = std::env::temp_dir().join(format!(
        "entropy-custom-endpoint-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let cfg_path = root.join("global-config.toml");

    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let mut cfg = EntropyConfig::default();
    cfg.profiles.insert(
        "existing-local".into(),
        entropy::ProfileConfig {
            base_url: Some("http://127.0.0.1:8080/v1".into()),
            model: Some("qwen3-coder".into()),
            temperature: Some(0.35),
            stream_idle_timeout_secs: Some(900),
            ..Default::default()
        },
    );
    cfg.save_file(&cfg_path).unwrap();

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: Vec::new(),
            source_label: "existing-local".into(),
            profile: Some("existing-local".into()),
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: ReasoningEffort::Auto,
            first_step_effort: None,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. `/provider` includes `+ Add custom endpoint…`, and Enter opens CustomEndpointEditor.
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.kind == crate::state::ProviderTarget::AddCustom)
            .expect("+ Add custom endpoint row should be listed");
    }
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            endpoint_editor: Some(ed),
            ..
        }) if ed.original_name.is_none() && ed.active_field == crate::ui::EndpointField::Name
    ));

    // 2. Typing Name -> Enter advances to BaseUrl; pasting Anthropic URL auto-infers wire protocol.
    for ch in "work-gw".chars() {
        let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE), &tx);
    }
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(
        &mut state,
        "https://gateway.example.com/v1/messages",
        &tx
    ));
    if let Some(Overlay::Providers {
        endpoint_editor: Some(ed),
        ..
    }) = &state.overlay
    {
        assert_eq!(ed.wire, entropy::WireProtocol::AnthropicMessages);
    } else {
        panic!("expected endpoint editor to remain open");
    }

    // 3. Switch Auth to ApiKey, paste secret key, add auth header, verify masking + Debug redaction.
    // Tab: BaseUrl -> Wire -> AuthMode
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    // Left on AuthMode: None -> ApiKey
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), &tx);
    // Tab -> AuthValue
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(&mut state, "sk-custom-endpoint-secret", &tx));
    // Tab -> Model -> ContextWindow -> Headers
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(&mut state, "claude-sonnet-4-5", &tx));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(&mut state, "200k", &tx));
    let _ = handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    assert!(handle_overlay_paste(
        &mut state,
        "cf-aig-authorization: Bearer gw-secret-token\nX-Title: Entropy",
        &tx
    ));

    let dbg_str = format!("{:?}", state.overlay);
    assert!(
        !dbg_str.contains("sk-custom-endpoint-secret")
            && !dbg_str.contains("gw-secret-token")
            && dbg_str.contains("[REDACTED]"),
        "CustomEndpointEditor Debug must redact secrets: {dbg_str}"
    );

    let mut term = Terminal::new(ratatui::backend::TestBackend::new(110, 30)).unwrap();
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let masked_screen: String = {
        let buf = term.backend().buffer();
        (0..buf.area.height)
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        masked_screen.contains("Add Custom API Endpoint")
            && !masked_screen.contains("sk-custom-endpoint-secret")
            && !masked_screen.contains("gw-secret-token")
            && masked_screen.contains("X-Title: Entropy"),
        "API key and auth header values must be masked by default:\n{masked_screen}"
    );

    // Ctrl+R reveals masked secrets in the preview.
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
        &tx,
    );
    term.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let revealed_screen: String = {
        let buf = term.backend().buffer();
        (0..buf.area.height)
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(revealed_screen.contains("sk-custom-endpoint-secret"));

    // 4. Probe event updates live status inside the editor.
    state.endpoint_probe_seq = 42;
    if let Some(Overlay::Providers {
        endpoint_editor: Some(ed),
        ..
    }) = &mut state.overlay
    {
        ed.probe = crate::ui::EndpointProbeState::Probing { seq: 42 };
    }
    state.apply_event(crate::state::TuiEvent::EndpointProbed {
        seq: 42,
        result: Ok((vec!["claude-sonnet-4-5".into()], Some(200_000))),
    });
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            endpoint_editor: Some(ed),
            ..
        }) if matches!(ed.probe, crate::ui::EndpointProbeState::Ok { model_count: 1, .. })
    ));

    // 5. Ctrl+S saves profile into state.config and starts connection without leaking key to notices.
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(state.overlay.is_none());
    assert!(state.connection.connecting);
    let saved_prof = state
        .config
        .profiles
        .get("work-gw")
        .expect("saved profile should exist");
    assert_eq!(
        saved_prof.base_url.as_deref(),
        Some("https://gateway.example.com/v1/messages")
    );
    assert_eq!(saved_prof.wire, Some(entropy::WireProtocol::AnthropicMessages));
    assert_eq!(saved_prof.api_key.as_deref(), Some("sk-custom-endpoint-secret"));
    assert_eq!(saved_prof.model.as_deref(), Some("claude-sonnet-4-5"));
    assert_eq!(saved_prof.context_window, Some(204_800));
    assert_eq!(
        saved_prof.headers.get("X-Title").map(String::as_str),
        Some("Entropy")
    );
    assert!(
        state
            .notices
            .iter()
            .all(|n| !n.text.contains("sk-custom-endpoint-secret")
                && !n.text.contains("gw-secret-token")),
        "secrets must never appear in notices"
    );

    // 6. Editing an existing profile preserves untouched advanced TOML fields (`temperature`, `stream_idle_timeout_secs`)
    //    and persists cleanly on rename to disk.
    state.save_custom_endpoint_profile_to(
        &cfg_path,
        Some("existing-local"),
        "renamed-local".into(),
        {
            let orig = state.config.profiles.get("existing-local").unwrap();
            let mut ed = crate::ui::CustomEndpointEditor::from_profile(
                "existing-local",
                orig,
                state.config.profiles.keys().cloned().collect(),
                false,
                true,
            );
            ed.name = "renamed-local".into();
            ed.base_url = ":8009".into();
            ed.build_profile().unwrap().1
        },
    )
    .unwrap();
    let reloaded = EntropyConfig::load_file(&cfg_path).unwrap();
    assert!(!reloaded.profiles.contains_key("existing-local"));
    let renamed = reloaded.profiles.get("renamed-local").unwrap();
    assert_eq!(renamed.base_url.as_deref(), Some("http://127.0.0.1:8009/v1"));
    assert_eq!(renamed.temperature, Some(0.35));
    assert_eq!(renamed.stream_idle_timeout_secs, Some(900));

    // 7. Two-press Ctrl+D inside `/provider` deletes a profile after confirmation.
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.kind == crate::state::ProviderTarget::Profile("work-gw".into()))
            .unwrap();
    }
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(state.config.profiles.contains_key("work-gw"));
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            confirm_delete_profile: Some(n),
            ..
        }) if n == "work-gw"
    ));
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(!state.config.profiles.contains_key("work-gw"));

    // 8. Slash commands: `/provider add <name> <url> [model] --context 128k --header "X-Env: dev"`
    let act = state.handle_slash_command(
        "/provider add lan-vllm 192.168.1.40:8001 qwen3 --context 128k --header \"X-Env: dev\"",
    );
    assert!(matches!(act, crate::state::CommandAction::Connect(_)));
    let lan_prof = state.config.profiles.get("lan-vllm").unwrap();
    assert_eq!(lan_prof.base_url.as_deref(), Some("http://192.168.1.40:8001/v1"));
    assert_eq!(lan_prof.model.as_deref(), Some("qwen3"));
    assert_eq!(lan_prof.context_window, Some(131_072));
    assert_eq!(lan_prof.headers.get("X-Env").map(String::as_str), Some("dev"));

    // Duplicate `/provider add` refuses without clobbering.
    let dup = state.handle_slash_command("/provider add lan-vllm :9000");
    assert!(matches!(dup, crate::state::CommandAction::None));
    assert_eq!(
        state.config.profiles.get("lan-vllm").unwrap().base_url.as_deref(),
        Some("http://192.168.1.40:8001/v1")
    );

    // `/provider add <url>` opens modal prefilled with suggested name & URL.
    let open_url = state.handle_slash_command("/provider add :8123");
    assert!(matches!(open_url, crate::state::CommandAction::None));
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            endpoint_editor: Some(ed),
            ..
        }) if ed.name == "local-8123" && ed.base_url == ":8123"
    ));

    // Composer history redacts `--api-key` and `--header` on `/provider add` while preserving safe args.
    state.composer.clear();
    state
        .composer
        .insert_str("/provider add corp https://api.corp.dev/v1 --api-key sk-secret-xyz --header \"Authorization: Bearer abc\"");
    let _ = state.composer.take_and_record();
    let hist = state.composer.history.last().map(String::as_str).unwrap_or("");
    assert!(
        hist.contains("/provider add corp https://api.corp.dev/v1")
            && !hist.contains("sk-secret-xyz")
            && !hist.contains("Bearer"),
        "history must strip secrets while keeping safe /provider add args: {hist:?}"
    );

    // 9. CLI `--save-profile` & `--remove-profile` helpers persist and remove cleanly.
    let mut cli_hdrs = std::collections::BTreeMap::new();
    cli_hdrs.insert("X-Team".into(), "infra".into());
    let summary = crate::save_profile_cli_to(
        &cfg_path,
        "cli-box",
        None,
        Some(":9090"),
        Some(entropy::WireProtocol::OpenAiResponses),
        None,
        Some("CLI_BOX_KEY"),
        Some("gpt-5"),
        Some(128_000),
        Some(ReasoningEffort::Medium),
        Some(600),
        cli_hdrs,
    )
    .unwrap();
    assert_eq!(summary.name, "cli-box");
    assert_eq!(summary.base_url.as_deref(), Some("http://127.0.0.1:9090/v1"));
    assert_eq!(summary.wire, entropy::WireProtocol::OpenAiResponses);
    assert_eq!(summary.api_key_env.as_deref(), Some("CLI_BOX_KEY"));
    assert!(!summary.has_api_key);
    assert!(crate::remove_profile_cli_from(&cfg_path, "cli-box").unwrap());
    assert!(!crate::remove_profile_cli_from(&cfg_path, "cli-box").unwrap());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn slash_export_writes_markdown_and_json_with_secret_masking() {
    let dir = std::env::temp_dir().join(format!("entropy-tui-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let cfg = EntropyConfig {
        api_key: Some("sk-export-secret-987654321".into()),
        ..Default::default()
    };
    let mut state = AppState::new(
        dir.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: Vec::new(),
            source_label: "local".into(),
            profile: None,
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: ReasoningEffort::Auto,
            first_step_effort: None,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    state.chat.title = "Session export test".into();
    state
        .chat
        .messages
        .push(serde_json::json!({"role": "user", "content": "check sk-export-secret-987654321"}));
    state
        .chat
        .messages
        .push(serde_json::json!({"role": "assistant", "content": "done"}));

    // Explicit JSON path inferred from `.json` extension.
    let act = state.handle_slash_command("/export transcript.json");
    assert!(matches!(act, crate::state::CommandAction::None));
    let json_path = dir.join("transcript.json");
    let raw_json = std::fs::read_to_string(&json_path).unwrap();
    assert!(!raw_json.contains("sk-export-secret-987654321"), "{raw_json}");
    let parsed: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(parsed["messages"].as_array().unwrap().len(), 2);

    // Explicit Markdown format with custom relative path.
    let act_md = state.handle_slash_command("/export md notes/session.md");
    assert!(matches!(act_md, crate::state::CommandAction::None));
    let md_path = dir.join("notes").join("session.md");
    let raw_md = std::fs::read_to_string(&md_path).unwrap();
    assert!(raw_md.contains("# Session export test"), "{raw_md}");
    assert!(!raw_md.contains("sk-export-secret-987654321"), "{raw_md}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_workspace_session_falls_back_and_forks_into_current_project() {
    let base = std::env::temp_dir().join(format!(
        "entropy-missing-ws-resume-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let deleted_dir = base.join("deleted-worktree");
    // Without `--session`, a missing directory still returns an error.
    assert!(crate::resolve_cli_workspace_root(Some(&deleted_dir), false).is_err());
    // With `--session`, a missing directory falls back gracefully with a clear notice.
    let (resolved, notice) = crate::resolve_cli_workspace_root(Some(&deleted_dir), true).unwrap();
    assert!(resolved.is_dir());
    assert!(
        notice.as_deref().unwrap_or("").contains("no longer exists"),
        "{notice:?}"
    );

    // Cross-project recovery forks into the target project while preserving the original.
    let store = ChatStore::at(base.join("chats"));
    let mut orig = Chat::new("oldprojectslug");
    orig.title = "Archived worktree session".into();
    orig.messages
        .push(serde_json::json!({"role": "user", "content": "resume me"}));
    store.save(&mut orig).unwrap();

    let (forked, migrated) =
        crate::load_or_fork_session_for_workspace(&store, "newprojectslug", &orig.id, &resolved)
            .unwrap();
    assert_eq!(forked.project, "newprojectslug");
    assert_eq!(forked.parent_id.as_deref(), Some(orig.id.as_str()));
    assert_eq!(forked.messages.len(), 1);
    assert!(
        migrated.as_deref().unwrap_or("").contains("forked into"),
        "{migrated:?}"
    );
    assert!(store.load("oldprojectslug", &orig.id).is_ok());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn queued_compact_while_busy_and_cancel_all_subagents_hotkey() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-queued-compact-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut state = AppState::new(
        dir.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: Vec::new(),
            source_label: "local".into(),
            profile: None,
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: ReasoningEffort::Auto,
            first_step_effort: None,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );

    // 1. `/compact [focus]` while busy queues compaction instead of rejecting it.
    state.busy = true;
    let act = state.handle_slash_command("/compact keep test failures");
    assert!(matches!(act, crate::state::CommandAction::None));
    assert_eq!(
        state.queued_compact,
        Some(Some("keep test failures".to_string()))
    );

    // `/compact cancel` clears the queued compaction.
    let cancel_act = state.handle_slash_command("/compact cancel");
    assert!(matches!(cancel_act, crate::state::CommandAction::None));
    assert_eq!(state.queued_compact, None);

    // Re-queue without focus and verify Esc while busy cancels the queued compaction too.
    let _ = state.handle_slash_command("/compact");
    assert_eq!(state.queued_compact, Some(None));
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let _ = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(crossterm::event::KeyCode::Esc, crossterm::event::KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.queued_compact, None);

    // 2. Pressing `X` in `Overlay::Agents` cancels all running sub-agents for the active chat.
    let chat_id = state.chat.id.clone();
    let rx1 = state.sessions.register_subagent_cancel_for_chat(&chat_id, "sub_a");
    let rx2 = state.sessions.register_subagent_cancel_for_chat(&chat_id, "sub_b");
    state.subagent_order = vec!["sub_a".into(), "sub_b".into()];
    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: None,
    });
    let _ = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(
            crossterm::event::KeyCode::Char('X'),
            crossterm::event::KeyModifiers::SHIFT,
        ),
        &tx,
    );
    assert!(*rx1.borrow(), "first sub-agent should be cancelled by X");
    assert!(*rx2.borrow(), "second sub-agent should be cancelled by X");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_cli_images_enforces_limit_and_resolves_relative_to_caller_workspace() {
    let dir = std::env::temp_dir().join(format!("entropy-cli-img-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let png_bytes = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0];
    std::fs::write(dir.join("shot.png"), png_bytes).unwrap();

    let loaded = load_cli_images(&[PathBuf::from("shot.png")], &dir, Some(2048)).unwrap();
    assert_eq!(loaded.len(), 1);

    let too_many: Vec<PathBuf> = (0..=entropy::MAX_IMAGES_PER_MESSAGE)
        .map(|_| PathBuf::from("shot.png"))
        .collect();
    let err = load_cli_images(&too_many, &dir, Some(2048)).unwrap_err();
    assert!(
        err.to_string().contains("Too many `--image` attachments"),
        "unexpected error: {err:#}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn profile_wire_override_persists_and_clears_stale_fields_across_save_paths() {
    let root = std::env::temp_dir().join(format!(
        "entropy-tui-wire-override-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let cfg_path = root.join("config.toml");

    // 1. Explicit `--wire openai-completions` on `openai` preset must persist and reload as
    //    `OpenAiCompletions` (not revert to `OpenAiResponses`).
    let saved = crate::save_profile_cli_to(
        &cfg_path,
        "oai-compat",
        Some("openai"),
        None,
        Some(entropy::WireProtocol::OpenAiCompletions),
        None,
        None,
        Some("gpt-4o"),
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(saved.wire, entropy::WireProtocol::OpenAiCompletions);
    let reloaded = EntropyConfig::load_file(&cfg_path).unwrap();
    let prof = reloaded.profiles.get("oai-compat").unwrap();
    assert_eq!(prof.wire, Some(entropy::WireProtocol::OpenAiCompletions));
    assert_eq!(
        reloaded.resolve_endpoint(Some("oai-compat"), None).wire,
        Some(entropy::WireProtocol::OpenAiCompletions)
    );

    // 2. Updating an existing custom `anthropic-messages` profile to `--provider openai` clears
    //    stale `base_url` and `wire`; updating to a generic completions URL clears stale `wire`;
    //    metadata-only `--model` updates preserve wire and report accurate `SavedProfileSummary.wire`.
    crate::save_profile_cli_to(
        &cfg_path,
        "switchable",
        None,
        Some("https://old.example/v1/messages"),
        Some(entropy::WireProtocol::AnthropicMessages),
        None,
        None,
        None,
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    let to_openai = crate::save_profile_cli_to(
        &cfg_path,
        "switchable",
        Some("openai"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(to_openai.base_url, None);
    assert_eq!(to_openai.wire, entropy::WireProtocol::OpenAiResponses);
    let cfg_after_openai = EntropyConfig::load_file(&cfg_path).unwrap();
    let sw = cfg_after_openai.profiles.get("switchable").unwrap();
    assert_eq!(sw.base_url, None);
    assert_eq!(sw.wire, None);

    let url_inferred = crate::save_profile_cli_to(
        &cfg_path,
        "switchable",
        None,
        Some("https://api.openai.com/v1"),
        None,
        None,
        None,
        Some("gpt-5"),
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        url_inferred.wire,
        entropy::WireProtocol::OpenAiResponses,
        "saving https://api.openai.com/v1 without --wire must infer and report openai-responses"
    );

    // Switch back to anthropic-messages, then overwrite with a plain local completions URL.
    crate::save_profile_cli_to(
        &cfg_path,
        "switchable",
        Some("anthropic"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    let to_local = crate::save_profile_cli_to(
        &cfg_path,
        "switchable",
        None,
        Some("http://127.0.0.1:8080/v1"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(to_local.wire, entropy::WireProtocol::OpenAiCompletions);
    let cfg_after_local = EntropyConfig::load_file(&cfg_path).unwrap();
    let sw_local = cfg_after_local.profiles.get("switchable").unwrap();
    assert_eq!(sw_local.provider, None);
    assert_eq!(sw_local.wire, None);

    // 3. `ProfileConfig::effective_wire` and `CustomEndpointEditor::from_profile`/`build_profile`
    //    honor `find_provider_by_url` inference and preserve explicit `OpenAiCompletions` overrides.
    let inferred_prof = entropy::ProfileConfig {
        base_url: Some("https://api.openai.com/v1".into()),
        ..Default::default()
    };
    assert_eq!(
        inferred_prof.effective_wire(),
        entropy::WireProtocol::OpenAiResponses
    );
    let mut ed = crate::ui::CustomEndpointEditor::from_profile(
        "oai-url",
        &inferred_prof,
        vec![],
        false,
        true,
    );
    assert_eq!(ed.wire, entropy::WireProtocol::OpenAiResponses);
    ed.wire = entropy::WireProtocol::OpenAiCompletions;
    let (_, built) = ed.build_profile().unwrap();
    assert_eq!(
        built.wire,
        Some(entropy::WireProtocol::OpenAiCompletions),
        "explicit OpenAiCompletions on https://api.openai.com/v1 must be persisted"
    );

    // 4. `/provider add` with explicit `--wire openai-completions` on a Responses URL preserves it,
    //    and `/config save` + `/config project` preserve `--wire` overrides on preset providers.
    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:11434/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: Vec::new(),
            source_label: "Ollama".into(),
            profile: None,
            provider: Some("ollama".into()),
            wire: entropy::WireProtocol::AnthropicMessages,
            reasoning_effort: ReasoningEffort::Auto,
            first_step_effort: None,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
            cli_headers: Default::default(),
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    let _ = state.handle_slash_command(
        "/provider add oai-chat https://api.openai.com/v1 gpt-4o --wire openai-completions",
    );
    assert_eq!(
        state.config.profiles.get("oai-chat").and_then(|p| p.wire),
        Some(entropy::WireProtocol::OpenAiCompletions)
    );

    // Preset provider with explicit wire override persisted by global and project config saves.
    state.save_global_config_to(&cfg_path);
    let saved_global = EntropyConfig::load_file(&cfg_path).unwrap();
    assert_eq!(
        saved_global.wire,
        Some(entropy::WireProtocol::AnthropicMessages)
    );
    let _ = state.handle_slash_command("/config project");
    let saved_project = EntropyConfig::load_file(&root.join(".entropy").join("config.toml")).unwrap();
    assert_eq!(
        saved_project.wire,
        Some(entropy::WireProtocol::AnthropicMessages)
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn validate_session_exists_before_worktree_rejects_missing_and_accepts_existing() {
    let root = std::env::temp_dir().join(format!(
        "entropy-validate-sess-before-wt-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let ws = root.join("ws");
    std::fs::create_dir_all(&ws).unwrap();
    let store = ChatStore::at(root.join("chats"));

    // Missing session fails before any worktree would be created.
    assert!(
        crate::validate_session_exists_before_worktree(&store, &ws, "does-not-exist").is_err()
    );

    // Session in the same project succeeds.
    let pid = project_id_for_path(&ws);
    let mut chat_same = Chat::new(&pid);
    store.save(&mut chat_same).unwrap();
    crate::validate_session_exists_before_worktree(&store, &ws, &chat_same.id).unwrap();

    // Session under another project slug (e.g. an existing worktree or moved directory) also succeeds.
    let other_pid = project_id_for_path(&root.join("other_worktree"));
    let mut chat_other = Chat::new(&other_pid);
    store.save(&mut chat_other).unwrap();
    crate::validate_session_exists_before_worktree(&store, &ws, &chat_other.id).unwrap();

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn save_profile_clears_stale_credentials_on_target_change_and_rename_rewrites_refs() {
    let root = std::env::temp_dir().join(format!(
        "entropy-profile-cred-rename-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let cfg_path = root.join("config.toml");

    // 1. Seed a cloud profile with API key and custom header, then update it to a local URL.
    crate::save_profile_cli_to(
        &cfg_path,
        "work",
        Some("openai"),
        None,
        None,
        Some("sk-live-secret"),
        None,
        Some("gpt-5"),
        Some(128_000),
        None,
        None,
        std::collections::BTreeMap::from([("OpenAI-Organization".into(), "org-123".into())]),
    )
    .unwrap();

    // Updating only the model on the same provider preserves credentials and headers.
    crate::save_profile_cli_to(
        &cfg_path,
        "work",
        Some("openai"),
        None,
        None,
        None,
        None,
        Some("gpt-5.1"),
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let same_target = EntropyConfig::load_file(&cfg_path).unwrap();
    let same_prof = same_target.profiles.get("work").unwrap();
    assert_eq!(same_prof.api_key.as_deref(), Some("sk-live-secret"));
    assert_eq!(
        same_prof.headers.get("OpenAI-Organization").map(String::as_str),
        Some("org-123")
    );

    // Switching the same profile name to a different URL must clear stale key, headers, model, and context_window.
    crate::save_profile_cli_to(
        &cfg_path,
        "work",
        None,
        Some("http://127.0.0.1:8001/v1"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let switched = EntropyConfig::load_file(&cfg_path).unwrap();
    let switched_prof = switched.profiles.get("work").unwrap();
    assert!(switched_prof.api_key.is_none());
    assert!(switched_prof.api_key_env.is_none());
    assert!(switched_prof.headers.is_empty());
    assert!(switched_prof.model.is_none());
    assert!(switched_prof.context_window.is_none());

    // 2. Renaming a profile rewrites `[modes]`, `[subagent]`, and `[oracle]` references on disk and in memory.
    let mut cfg = switched;
    cfg.profile = Some("work".into());
    cfg.modes.plan_profile = Some("work".into());
    cfg.modes.build_profile = Some("work".into());
    cfg.subagent.profile = Some("work".into());
    cfg.oracle.profile = Some("work".into());
    cfg.save_file(&cfg_path).unwrap();

    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8001/v1".into(),
            api_key: String::new(),
            model: "local".into(),
            context_window: 32_768,
            available_models: Vec::new(),
            source_label: "work".into(),
            profile: Some("work".into()),
            provider: None,
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: ReasoningEffort::Auto,
            first_step_effort: None,
            reasoning_summary: entropy::ReasoningSummary::Auto,
            cache_warming: entropy::CacheWarmingMode::Off,
            stream_idle_timeout_secs: None,
            request_overrides: entropy::RequestOverrides::default(),
            cli_headers: Default::default(),
            api_key_env: None,
            reachable: true,
            connecting: false,
            auto_detected: false,
            startup_warning: None,
            external_harness: None,
        },
        cfg.clone(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    state
        .save_custom_endpoint_profile_to(
            &cfg_path,
            Some("work"),
            "work-v2".into(),
            cfg.profiles.get("work").unwrap().clone(),
        )
        .unwrap();

    assert_eq!(state.config.modes.plan_profile.as_deref(), Some("work-v2"));
    assert_eq!(state.config.modes.build_profile.as_deref(), Some("work-v2"));
    assert_eq!(state.config.subagent.profile.as_deref(), Some("work-v2"));
    assert_eq!(state.config.oracle.profile.as_deref(), Some("work-v2"));

    let reloaded = EntropyConfig::load_file(&cfg_path).unwrap();
    assert_eq!(reloaded.modes.plan_profile.as_deref(), Some("work-v2"));
    assert_eq!(reloaded.modes.build_profile.as_deref(), Some("work-v2"));
    assert_eq!(reloaded.subagent.profile.as_deref(), Some("work-v2"));
    assert_eq!(reloaded.oracle.profile.as_deref(), Some("work-v2"));

    // 3. Ctrl+C while busy clears queued `/compact` and restores queued prompt to composer.
    state.busy = true;
    state.queued_compact = Some(Some("focus".into()));
    state.queued_prompt = Some(crate::state::QueuedPrompt {
        text: "follow up".into(),
        images: Vec::new(),
    });
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let _ = handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(state.queued_compact.is_none());
    assert!(state.queued_prompt.is_none());
    assert_eq!(state.composer.text, "follow up");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn spawn_mcp_connect_clears_stale_mcp_statuses_when_disconnected_by_mode_or_sandbox() {
    let root = std::env::temp_dir().join(format!(
        "entropy-tui-mcp-status-clear-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let project_id = project_id_for_path(&root);
    let mut cfg = EntropyConfig::default();
    cfg.mcp.insert(
        "demo".into(),
        entropy::McpServerConfig {
            command: "echo".into(),
            ..Default::default()
        },
    );
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: String::new(),
            model: "local".into(),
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
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new(&project_id),
    );
    state.mcp_statuses = vec![entropy::McpServerStatus {
        name: "demo".into(),
        command: "echo".into(),
        connected: true,
        tools: vec!["tool_a".into()],
        resources: 0,
        prompts: 0,
        protocol: None,
        error: None,
    }];
    state.sandbox = SandboxMode::Workspace;

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    spawn_mcp_connect_with_pending(&mut state, &tx);

    assert!(state.mcp_manager.is_none());
    assert!(state.mcp_pending.is_none());
    assert!(
        state.mcp_statuses.is_empty(),
        "stale MCP statuses must be cleared when sandbox/minimal/plan disables all MCP servers"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn save_profile_cli_clears_stale_extra_body_when_target_changes() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-save-profile-extra-body-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
[profiles.work]
provider = "openrouter"
model = "anthropic/claude-sonnet-4"

[profiles.work.extra_body]
min_p = 0.05
"#,
    )
    .unwrap();

    save_profile_cli_to(
        &cfg_path,
        "work",
        Some("anthropic"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();

    let saved = EntropyConfig::load_file(&cfg_path).unwrap();
    let prof = saved.profiles.get("work").unwrap();
    assert_eq!(prof.provider.as_deref(), Some("anthropic"));
    assert!(
        prof.extra_body.is_empty(),
        "switching profile target must clear stale extra_body: {:?}",
        prof.extra_body
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_profile_cli_preserves_custom_wire_on_same_target_metadata_update() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-save-profile-wire-preserve-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("config.toml");

    // 1. Save an OpenAI profile with explicit `--wire openai-completions`.
    save_profile_cli_to(
        &cfg_path,
        "oai-compat",
        Some("openai"),
        None,
        Some(entropy::WireProtocol::OpenAiCompletions),
        None,
        None,
        Some("gpt-4o"),
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let saved1 = EntropyConfig::load_file(&cfg_path).unwrap();
    assert_eq!(
        saved1.profiles.get("oai-compat").unwrap().wire,
        Some(entropy::WireProtocol::OpenAiCompletions)
    );

    // 2. Updating model on the same target without re-passing `--wire` must preserve `wire`.
    save_profile_cli_to(
        &cfg_path,
        "oai-compat",
        Some("openai"),
        None,
        None,
        None,
        None,
        Some("gpt-4o-mini"),
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let saved2 = EntropyConfig::load_file(&cfg_path).unwrap();
    let prof2 = saved2.profiles.get("oai-compat").unwrap();
    assert_eq!(prof2.model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(
        prof2.wire,
        Some(entropy::WireProtocol::OpenAiCompletions),
        "same-target metadata update must preserve existing custom wire override"
    );

    // 3. Changing target to a different provider without `--wire` still clears stale wire.
    save_profile_cli_to(
        &cfg_path,
        "oai-compat",
        Some("anthropic"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let saved3 = EntropyConfig::load_file(&cfg_path).unwrap();
    assert_eq!(saved3.profiles.get("oai-compat").unwrap().wire, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn doctor_context_window_uses_connection_spec_without_leaking_top_level_local_context() {
    let mut cfg = EntropyConfig {
        base_url: Some("http://127.0.0.1:8080/v1".into()),
        context_window: Some(16_384),
        model: Some("tiny-local".into()),
        ..Default::default()
    };
    cfg.profiles.insert(
        "claude".into(),
        entropy::ProfileConfig {
            provider: Some("anthropic".into()),
            model: Some("claude-sonnet-4-5".into()),
            ..Default::default()
        },
    );

    // Selecting `--profile claude` must not inherit top-level local `context_window = 16384`.
    let spec_prof = ConnectionSpec::from_cli_and_config(
        &cfg,
        Some("claude".into()),
        None,
        None,
        None,
        None,
        None,
        None,
    );
    let ctx_prof = spec_prof
        .context_window
        .or_else(|| spec_prof.model.as_deref().and_then(entropy::infer_context_window))
        .unwrap_or(connect::DEFAULT_CONTEXT_WINDOW);
    assert_eq!(ctx_prof, 200_000);

    // Selecting `--url https://api.openai.com/v1 --model gpt-5` must infer gpt-5's window.
    let spec_url = ConnectionSpec::from_cli_and_config(
        &cfg,
        None,
        None,
        Some("https://api.openai.com/v1".into()),
        None,
        Some("gpt-5".into()),
        None,
        None,
    );
    let ctx_url = spec_url
        .context_window
        .or_else(|| spec_url.model.as_deref().and_then(entropy::infer_context_window))
        .unwrap_or(connect::DEFAULT_CONTEXT_WINDOW);
    assert!(
        ctx_url >= 200_000,
        "expected gpt-5 context window, got {ctx_url}"
    );
}

#[test]
fn delete_confirmations_clear_on_esc_reopen_scroll_and_paste() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};

    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-confirm-clear-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut chat1 = entropy::Chat::new("pconfirm");
    chat1.title = "First".into();
    store.save(&mut chat1).unwrap();
    let mut chat2 = entropy::Chat::new("pconfirm");
    chat2.title = "Second".into();
    store.save(&mut chat2).unwrap();

    let mut cfg = entropy::EntropyConfig::default();
    cfg.profiles.insert(
        "custom-a".into(),
        entropy::ProfileConfig {
            base_url: Some("http://127.0.0.1:8081/v1".into()),
            ..Default::default()
        },
    );
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        cfg,
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat1,
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    // 1. Sessions: first Esc clears delete confirmation without closing overlay.
    state.open_sessions_overlay();
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert!(state.confirm_delete_session.is_some());
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.confirm_delete_session.is_none());
    assert!(matches!(state.overlay, Some(Overlay::Sessions { .. })));

    // 2. Sessions: mouse scroll clears delete confirmation.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert!(state.confirm_delete_session.is_some());
    let scroll_down = MouseEvent {
        kind: MouseEventKind::ScrollDown,
        column: 10,
        row: 10,
        modifiers: KeyModifiers::NONE,
    };
    let _ = input::handle_mouse_event(&mut state, scroll_down);
    assert!(state.confirm_delete_session.is_none());

    // 3. Sessions: paste into filter clears delete confirmation.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert!(state.confirm_delete_session.is_some());
    let _ = crate::handle_paste_event(&mut state, "First", &tx);
    assert!(state.confirm_delete_session.is_none());

    // 4. Sessions: reopening overlay clears any stale confirmation.
    state.confirm_delete_session = Some("stale".into());
    state.open_sessions_overlay();
    assert!(state.confirm_delete_session.is_none());

    // 5. Providers: mouse scroll and paste clear `confirm_delete_profile`.
    state.open_providers_overlay();
    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.kind == crate::state::ProviderTarget::Profile("custom-a".into()))
            .unwrap();
    }
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            confirm_delete_profile: Some(n),
            ..
        }) if n == "custom-a"
    ));
    let _ = input::handle_mouse_event(&mut state, scroll_down);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            confirm_delete_profile: None,
            ..
        })
    ));

    if let Some(Overlay::Providers {
        items, selected, ..
    }) = &mut state.overlay
    {
        *selected = items
            .iter()
            .position(|p| p.kind == crate::state::ProviderTarget::Profile("custom-a".into()))
            .unwrap();
    }
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL), &tx);
    let _ = crate::handle_paste_event(&mut state, "custom", &tx);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Providers {
            confirm_delete_profile: None,
            ..
        })
    ));

    // 6. `/mcp` server list: mouse scroll clears a pending "press x again" removal.
    state.overlay = Some(Overlay::Mcp(crate::state::McpOverlayState {
        confirm_delete: Some("docs".into()),
        ..Default::default()
    }));
    let _ = input::handle_mouse_event(&mut state, scroll_down);
    assert!(matches!(
        &state.overlay,
        Some(Overlay::Mcp(m)) if m.confirm_delete.is_none()
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn button_mouse_capture_omits_any_event_hover_tracking() {
    let mut ansi = String::new();
    crossterm::Command::write_ansi(&crate::platform::EnableButtonMouseCapture, &mut ansi).unwrap();
    assert!(ansi.contains("\x1b[?1000h"), "expected button click tracking: {ansi:?}");
    assert!(ansi.contains("\x1b[?1002h"), "expected button-held drag tracking: {ansi:?}");
    assert!(ansi.contains("\x1b[?1006h"), "expected SGR mouse coords: {ansi:?}");
    assert!(
        !ansi.contains("\x1b[?1003h"),
        "must not enable any-event hover tracking (?1003h) which wakes idle TUI on cursor movement: {ansi:?}"
    );
}

#[test]
fn parse_review_overrides_extracts_effort_summary_and_verbosity() {
    let (rest, effort, summary, verbosity) = input::parse_review_overrides(
        "--effort=high --summary=detailed --verbosity=low staged check auth",
    );
    assert_eq!(rest, "staged check auth");
    assert_eq!(effort, Some(entropy::ReasoningEffort::High));
    assert_eq!(summary, Some(entropy::ReasoningSummary::Detailed));
    assert_eq!(verbosity, Some(entropy::TextVerbosity::Low));

    let (rest2, effort2, summary2, verbosity2) =
        input::parse_review_overrides("--think medium --reasoning-summary concise HEAD~1");
    assert_eq!(rest2, "HEAD~1");
    assert_eq!(effort2, Some(entropy::ReasoningEffort::Medium));
    assert_eq!(summary2, Some(entropy::ReasoningSummary::Concise));
    assert_eq!(verbosity2, None);
}

#[test]
fn extract_link_from_line_handles_urls_workspace_files_and_rejects_escape() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-link-extract-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(dir.join("src/auth.rs"), "pub fn check() {}\n").unwrap();

    // URL extraction
    let url = crate::platform::extract_link_from_line(
        "See docs at https://example.com/guide, thanks!",
        Some(15),
        &dir,
        false,
    );
    assert_eq!(
        url,
        Some(crate::platform::OpenLinkTarget::Url(
            "https://example.com/guide".into()
        ))
    );

    // Workspace file with `:line` and `@file#start-end`
    let file_hit = crate::platform::extract_link_from_line(
        "Bug in `src/auth.rs:42:5` found",
        None,
        &dir,
        true,
    );
    assert!(matches!(
        file_hit,
        Some(crate::platform::OpenLinkTarget::File {
            line: Some(42),
            ..
        })
    ));

    let pinned_hit = crate::platform::extract_link_from_line(
        "Check @src/auth.rs#10-20 for details",
        None,
        &dir,
        true,
    );
    assert!(matches!(
        pinned_hit,
        Some(crate::platform::OpenLinkTarget::File {
            line: Some(10),
            ..
        })
    ));

    // Must not open files outside workspace_root
    let outside = crate::platform::extract_link_from_line("Inspect /etc/hosts", None, &dir, true);
    assert_eq!(outside, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vim_copy_mode_navigates_selects_and_yanks_transcript_text() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-vim-copy-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = entropy::ChatStore::at(dir.join("chats"));
    let chat = entropy::Chat::new("p1");
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.chat.messages.push(serde_json::json!({
        "role": "assistant",
        "content": "Alpha line one\nBeta line two\nGamma line three"
    }));
    // Render once into a test buffer to populate transcript viewport/line metrics.
    let backend = ratatui::backend::TestBackend::new(80, 24);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &state)).unwrap();

    let (tx, _rx) = mpsc::unbounded_channel();
    // Enter Vim copy mode via Alt+V
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('v'), KeyModifiers::ALT),
        &tx,
    );
    assert!(state.transcript_copy_mode.is_some());

    // Enter visual-line mode (`V`), move up (`k`), and yank (`y`).
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('V'), KeyModifiers::SHIFT),
        &tx,
    );
    input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE),
        &tx,
    );
    let eff = input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &tx,
    );
    assert!(state.transcript_copy_mode.is_none());
    match eff {
        input::LoopEffect::CopyText { text, .. } => {
            assert!(!text.trim().is_empty(), "expected non-empty yanked text");
        }
        _ => panic!("expected LoopEffect::CopyText from Vim yank"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pending_question_card_handles_single_multi_custom_and_approval_priority_over_vim_copy() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-ask-user-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    chat.messages.push(serde_json::json!({
        "role": "assistant",
        "content": "Long line with many columns 0123456789abcdefghijklmnopqrstuvwxyz\n\nHi"
    }));
    let mut state = AppState::new(
        dir.clone(),
        store,
        crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default()),
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    let backend = ratatui::backend::TestBackend::new(90, 28);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &state)).unwrap();

    let (tx, _rx) = mpsc::unbounded_channel();

    // 1. Vim copy mode must yield to a pending tool approval (pressing `n` denies approval instead of no-oping).
    state.enter_transcript_copy_mode();
    assert!(state.transcript_copy_mode.is_some());
    state.apply_event(TuiEvent::Harness {
        turn_id: 0,
        event: HarnessEvent::Approval {
            chat: state.chat.id.clone(),
            call: "call_1".into(),
            name: "bash".into(),
            arguments: r#"{"command":"echo hi"}"#.into(),
        },
    });
    assert!(
        state.transcript_copy_mode.is_none(),
        "incoming Approval must exit Vim copy mode"
    );
    assert!(state.pending_approval.is_some());
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_none());

    // 2. Interactive `ask_user` card: render & complete a 2-question flow (single-select + custom Other).
    state.apply_event(TuiEvent::Harness {
        turn_id: 0,
        event: HarnessEvent::UserQuestion {
            chat: state.chat.id.clone(),
            request_id: "ask-1".into(),
            questions: vec![
                entropy::UserQuestionItem {
                    question: "Pick framework?".into(),
                    options: vec!["(Recommended) Ratatui".into(), "Raw ANSI".into()],
                    multi_select: false,
                },
                entropy::UserQuestionItem {
                    question: "Extra notes?".into(),
                    options: vec!["None".into(), "Strict".into()],
                    multi_select: true,
                },
            ],
        },
    });
    assert!(state.pending_question.is_some());
    terminal.draw(|f| crate::ui::draw(f, &state)).unwrap();

    // Press `1` to pick first option on Q1 and auto-advance to Q2.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE), &tx);
    assert_eq!(state.pending_question.as_ref().unwrap().current_q, 1);

    // Move to "Other…" (index 2), press Enter to edit, type "fast", press Enter to submit.
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.pending_question.as_ref().unwrap().editing_custom);
    for ch in "fast".chars() {
        input::handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &tx,
        );
    }
    let resp = state.pending_question.as_ref().unwrap().build_response_json();
    assert!(resp.contains("(Recommended) Ratatui"), "{resp}");
    assert!(resp.contains("\"custom\":\"fast\""), "{resp}");
    input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.pending_question.is_none());

    // 3. Link opener preserves balanced parentheses in Wikipedia URLs.
    let wiki = crate::platform::extract_link_from_line(
        "See (https://en.wikipedia.org/wiki/Rust_(programming_language)).",
        None,
        &dir,
        true,
    );
    assert_eq!(
        wiki,
        Some(crate::platform::OpenLinkTarget::Url(
            "https://en.wikipedia.org/wiki/Rust_(programming_language)".into()
        ))
    );

    // 4. `Connection::endpoint_for_config` honors top-level and profile `verbosity`.
    let mut cfg = EntropyConfig {
        verbosity: Some(entropy::TextVerbosity::Low),
        ..Default::default()
    };
    let mut conn =
        crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    assert_eq!(
        conn.endpoint_for_config(&cfg).text_verbosity,
        entropy::TextVerbosity::Low
    );
    conn.profile = Some("p1".into());
    cfg.profiles.insert(
        "p1".into(),
        entropy::ProfileConfig {
            verbosity: Some(entropy::TextVerbosity::High),
            ..Default::default()
        },
    );
    assert_eq!(
        conn.endpoint_for_config(&cfg).text_verbosity,
        entropy::TextVerbosity::High
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn background_thread_flushes_queued_compact_then_prompt_and_handles_stop_and_external_harness()
{
    let dir = std::env::temp_dir().join(format!(
        "entropy-bg-queued-flush-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let ready_conn = Connection {
        base_url: "http://127.0.0.1:1/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![entropy::ModelInfo::new("qwen3-coder", Some(65_536))],
        source_label: "Local".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: None,
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };

    let mut chat_a = Chat::new("pbgq");
    chat_a.title = "Thread A".into();
    chat_a.messages = vec![
        serde_json::json!({"role": "user", "content": "initial"}),
        serde_json::json!({"role": "assistant", "content": "done"}),
    ];
    let id_a = chat_a.id.clone();

    let mut state = AppState::new(
        dir.clone(),
        store,
        ready_conn.clone(),
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat_a,
    );
    let (tx, mut rx) = mpsc::unbounded_channel();

    // 1. Thread A is busy with BOTH queued_compact and queued_prompt, then parked.
    let turn_a = state.allocate_turn_id();
    state.busy = true;
    state.queued_compact = Some(Some("keep tests".into()));
    state.queued_prompt = Some(QueuedPrompt {
        text: "follow up after compact".into(),
        images: Vec::new(),
    });
    state.open_new_thread(true);
    let fg_id = state.chat.id.clone();
    let fg_turn_before = state.active_turn_id;
    let fg_compact_before = state.compact_seq;

    // Activity detail on parked Thread A shows queued compact indicator while busy.
    assert!(
        state
            .background_threads
            .get(&id_a)
            .unwrap()
            .activity_detail()
            .contains("+compact")
    );

    // TurnFinished on parked Thread A transitions it idle; flush_queued_work launches compact FIRST.
    state.apply_event(TuiEvent::TurnFinished {
        project_id: state.project_id.clone(),
        chat_id: id_a.clone(),
        turn_id: turn_a,
        error: None,
        checkpoint: None,
        chat: None,
    });
    flush_queued_work(&mut state, &tx);

    let compact_seq_a = {
        let bg = state.background_threads.get(&id_a).expect("Thread A parked");
        assert!(bg.busy, "queued /compact should auto-launch on parked Thread A");
        assert_eq!(bg.busy_label.as_deref(), Some("compacting…"));
        assert!(bg.queued_compact.is_none());
        assert!(
            bg.queued_prompt.is_some(),
            "queued_prompt must wait until queued /compact finishes"
        );
        assert_ne!(bg.compact_seq, 0);
        bg.compact_seq
    };
    assert_eq!(state.compact_seq, fg_compact_before, "foreground compact_seq untouched");
    assert_eq!(state.active_turn_id, fg_turn_before, "foreground active_turn_id untouched");
    assert!(
        state
            .active_toast()
            .is_some_and(|(m, _)| m.contains("queued `/compact`")),
        "toast should announce queued compaction launch, got {:?}",
        state.active_toast()
    );

    // Stop the spawned background compact task cleanly and apply CompactFinished.
    state.sessions.stop(&id_a);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(ev) = rx.recv().await {
            if let TuiEvent::CompactFinished { chat_id, seq, .. } = &ev
                && chat_id == &id_a
                && *seq == compact_seq_a
            {
                state.apply_event(ev);
                break;
            }
        }
    })
    .await;
    assert!(
        !state.background_threads.get(&id_a).unwrap().busy,
        "CompactFinished should clear bg.busy"
    );

    // Now flush_queued_work launches the waiting queued_prompt on parked Thread A.
    flush_queued_work(&mut state, &tx);
    {
        let bg = state.background_threads.get(&id_a).expect("Thread A parked");
        assert!(bg.busy, "queued_prompt should auto-launch after compaction finishes");
        assert!(bg.queued_prompt.is_none());
        assert_ne!(bg.active_turn_id, turn_a);
        assert_eq!(
            bg.chat.messages.last().and_then(|m| m["content"].as_str()),
            Some("follow up after compact")
        );
    }
    assert_eq!(state.active_turn_id, fg_turn_before, "foreground turn ID untouched");
    // Cancel the spawned turn on Thread A and drain its end.
    state.sessions.stop(&id_a);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(ev) = rx.recv().await {
            if let TuiEvent::TurnFinished { chat_id, .. } = &ev
                && chat_id == &id_a
            {
                state.apply_event(ev);
                break;
            }
        }
    })
    .await;

    // 2. Empty thread with a queued_prompt (submitted while connecting) is preserved when opening
    //    another thread, and if backend finishes connecting unready, restores draft cleanly.
    state.connection.connecting = true;
    state.queued_prompt = Some(QueuedPrompt {
        text: "startup prompt".into(),
        images: Vec::new(),
    });
    let id_unready = state.chat.id.clone();
    assert_eq!(id_unready, fg_id);
    state.open_new_thread(false);
    assert!(
        state.background_threads.contains_key(&id_unready),
        "empty thread with queued_prompt must be parked instead of discarded"
    );
    assert!(
        state
            .background_threads
            .get(&id_unready)
            .unwrap()
            .activity_detail()
            .contains("queued prompt")
    );
    let mut offline_conn = ready_conn.clone();
    offline_conn.reachable = false;
    offline_conn.model.clear();
    offline_conn.base_url.clear();
    state.apply_event(TuiEvent::Connected {
        seq: state.connect_seq,
        chat_id: None,
        connection: Box::new(offline_conn),
    });
    flush_queued_work(&mut state, &tx);
    {
        let bg = state.background_threads.get(&id_unready).unwrap();
        assert!(!bg.busy);
        assert!(bg.queued_prompt.is_none());
        assert_eq!(bg.composer_draft, "startup prompt");
        assert!(bg.unread);
    }

    // 3. `stop_thread` on a busy parked thread cancels queued_compact and restores queued_prompt
    //    to composer_draft so TurnFinished does not immediately auto-launch queued work.
    {
        let bg = state.background_threads.get_mut(&id_a).unwrap();
        bg.busy = true;
        bg.active_turn_id = 42;
        bg.queued_compact = Some(None);
        bg.queued_prompt = Some(QueuedPrompt {
            text: "do not run after stop".into(),
            images: Vec::new(),
        });
    }
    assert!(state.stop_thread(&id_a));
    {
        let bg = state.background_threads.get(&id_a).unwrap();
        assert!(bg.queued_compact.is_none());
        assert!(bg.queued_prompt.is_none());
        assert!(bg.composer_draft.contains("do not run after stop"));
    }

    // 4. External-harness background thread routes ExternalCompactFinished strictly to that thread
    //    (never leaking a notice into foreground) and then clears bg.busy.
    let mut ext_conn = ready_conn.clone();
    ext_conn.external_harness = Some(Box::new(entropy::ExternalHarnessSpec {
        kind: entropy::ExternalHarnessKind::ClaudeCode,
        command: "claude".into(),
        args: Vec::new(),
        env: Default::default(),
    }));
    {
        let bg = state.background_threads.get_mut(&id_a).unwrap();
        bg.busy = false;
        bg.connection = ext_conn;
        bg.queued_compact = Some(None);
        bg.notices.clear();
    }
    let fg_notices_before = state.notices.len();
    flush_queued_work(&mut state, &tx);
    let ext_seq = state.background_threads.get(&id_a).unwrap().compact_seq;
    assert!(state.background_threads.get(&id_a).unwrap().busy);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(ev) = rx.recv().await {
            if let TuiEvent::ExternalCompactFinished { chat_id, seq, .. } = &ev
                && chat_id == &id_a
                && *seq == ext_seq
            {
                state.apply_event(ev);
                break;
            }
        }
    })
    .await;
    assert_eq!(
        state.notices.len(),
        fg_notices_before,
        "external-harness background compaction notice must not leak into foreground thread"
    );
    let bg = state.background_threads.get(&id_a).unwrap();
    assert!(!bg.busy);
    assert!(
        bg.notices
            .iter()
            .any(|n| n.is_error && n.text.contains("Claude Code CLI")),
        "expected Claude Code compaction error notice on background thread, got: {:?}",
        bg.notices
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_mode_flags_conflict_save_profile_clears_harness_and_minimal_clears_model_tools() {
    use clap::Parser as _;

    // 1. Primary execution modes (--acp, --rpc, -p) must be mutually exclusive.
    assert!(Cli::try_parse_from(["entropy", "--acp", "-p", "hi"]).is_err());
    assert!(Cli::try_parse_from(["entropy", "--rpc", "-p", "hi"]).is_err());
    assert!(Cli::try_parse_from(["entropy", "--acp", "--rpc"]).is_err());

    // 2. CliConfigOverrides with minimal_context must clear cfg.model_tools.
    let mut cfg = EntropyConfig::default();
    cfg.model_tools.insert(
        "qwen3".into(),
        entropy::ToolSet::from_preset(entropy::ToolPreset::Lean).to_config(),
    );
    let overrides = crate::state::CliConfigOverrides {
        minimal_context: true,
        ..Default::default()
    };
    overrides.apply(&mut cfg);
    assert!(
        cfg.model_tools.is_empty(),
        "minimal_context CLI override must clear [model_tools]"
    );
    assert!(cfg.effective_toolset(None, Some("qwen3")).is_bash_only());

    // 3. --save-profile overwriting an external-harness profile with --url must clear harness fields.
    let dir = std::env::temp_dir().join(format!(
        "entropy-save-profile-clear-harness-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
[profiles.work]
harness = "acp"
command = "goose"
args = ["acp"]
[profiles.work.env]
FOO = "bar"
"#,
    )
    .unwrap();
    save_profile_cli_to(
        &cfg_path,
        "work",
        None,
        Some("http://127.0.0.1:8001/v1"),
        None,
        None,
        None,
        Some("qwen3"),
        None,
        None,
        None,
        std::collections::BTreeMap::new(),
    )
    .unwrap();
    let updated = EntropyConfig::load_file(&cfg_path).unwrap();
    let prof = updated.profiles.get("work").expect("work profile");
    assert!(prof.harness.is_none());
    assert!(prof.command.is_none());
    assert!(prof.args.is_empty());
    assert!(prof.env.is_empty());
    assert!(prof.external_harness_spec().is_none());
    assert_eq!(prof.base_url.as_deref(), Some("http://127.0.0.1:8001/v1"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_cli_toolset_preserves_web_fetch_and_web_search_flags() {
    use clap::Parser;

    let cfg = EntropyConfig::default();

    // --tool-preset lean --web-fetch --web-search must enable both web tools.
    let cli = Cli::try_parse_from(["entropy", "--tool-preset", "lean", "--web-fetch", "--web-search"])
        .unwrap();
    let ts = resolve_cli_toolset(&cli, &cfg).unwrap().expect("toolset");
    assert!(ts.web_fetch, "--web-fetch must survive --tool-preset lean");
    assert!(ts.web_search, "--web-search must survive --tool-preset lean");
    assert!(ts.read && ts.bash && !ts.subagent);

    // --tools +lsp --web-fetch must enable both lsp and web_fetch.
    let cli2 = Cli::try_parse_from(["entropy", "--tools", "+lsp", "--web-fetch"]).unwrap();
    let ts2 = resolve_cli_toolset(&cli2, &cfg).unwrap().expect("toolset");
    assert!(ts2.lsp);
    assert!(ts2.web_fetch, "--web-fetch must survive --tools +lsp");

    // Explicit negation `-web_fetch` in `--tools` still wins.
    let cli3 = Cli::try_parse_from(["entropy", "--tools=-web_fetch", "--web-fetch"]).unwrap();
    let ts3 = resolve_cli_toolset(&cli3, &cfg).unwrap().expect("toolset");
    assert!(!ts3.web_fetch, "explicit -web_fetch must negate web_fetch");
}

#[test]
fn parse_mcp_command_line_keeps_windows_paths_and_empty_args() {
    use crate::state::parse_mcp_command_line as parse;
    let owned = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    assert_eq!(
        parse(r"C:\tools\mcp.exe --stdio"),
        Some((r"C:\tools\mcp.exe".into(), owned(&["--stdio"])))
    );
    assert_eq!(
        parse(r#""C:\Program Files\nodejs\node.exe" server.js"#),
        Some((r"C:\Program Files\nodejs\node.exe".into(), owned(&["server.js"])))
    );
    assert_eq!(
        parse(r"\\server\share\mcp.exe"),
        Some((r"\\server\share\mcp.exe".into(), vec![]))
    );
    // Explicit empty arguments survive; POSIX-style escapes of spaces and quotes still work.
    assert_eq!(
        parse(r#"uvx srv --prefix "" ''"#),
        Some(("uvx".into(), owned(&["srv", "--prefix", "", ""])))
    );
    assert_eq!(
        parse(r#"my\ server --name "say \"hi\"" 'it''s'"#),
        Some(("my server".into(), owned(&["--name", r#"say "hi""#, "its"])))
    );
    assert_eq!(
        parse("npx -y @modelcontextprotocol/server-filesystem ."),
        Some((
            "npx".into(),
            owned(&["-y", "@modelcontextprotocol/server-filesystem", "."])
        ))
    );
    // An empty command is still rejected.
    assert_eq!(parse(""), None);
    assert_eq!(parse(r#""" arg"#), None);
}

#[test]
fn submit_is_refused_and_prompt_restored_when_spending_cap_is_exhausted() {
    let dir = std::env::temp_dir().join(format!("entropy-budget-submit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = EntropyConfig::default();
    config.budget.session_usd = Some(1.0);
    let conn = Connection::pending(&ConnectionSpec {
        url: Some("https://api.anthropic.com/v1".into()),
        model: Some("claude-sonnet-4-5".into()),
        ..Default::default()
    });
    let mut state = AppState::new(
        dir.clone(),
        ChatStore::at(dir.join("chats")),
        conn,
        config,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );
    state.spend.record_usd("claude-sonnet-4-5", false, Some(1.5));
    let (tx, _rx) = mpsc::unbounded_channel();
    submit_user_message(&mut state, "keep going".into(), &tx);
    assert!(state.chat.messages.is_empty(), "no user message may be appended");
    assert!(state.queued_prompt.is_none());
    assert_eq!(state.composer.text, "keep going");
    let notice = state.notices.last().expect("refusal notice");
    assert!(notice.is_error && notice.text.contains("spending cap"), "{}", notice.text);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn headless_summary_reports_budget_and_finished_reason() {
    use crate::headless::headless_finished_reason;
    assert_eq!(headless_finished_reason(None, false), "completed");
    assert_eq!(headless_finished_reason(Some("interrupted"), false), "interrupted");
    assert_eq!(headless_finished_reason(Some("boom"), false), "error");
    assert_eq!(headless_finished_reason(Some("cap"), true), "budget_exhausted");

    let buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    struct SharedBuf(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for SharedBuf {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let sink = JsonlSink::with_writer(Box::new(SharedBuf(buf.clone())));
    let spend = Arc::new(entropy::SpendTracker::new(Some(1.0), &[]));
    spend.record_usd("claude-sonnet-4-5", false, Some(1.25));
    let _ = spend.note_halt();
    sink.set_spend_tracker(spend);
    let conn = Connection::pending(&ConnectionSpec {
        model: Some("claude-sonnet-4-5".into()),
        ..Default::default()
    });
    sink.emit_summary(
        "c1",
        &conn,
        entropy::TextVerbosity::Auto,
        Duration::from_millis(5),
        Some("session spending cap reached"),
    );
    let raw = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let summary: serde_json::Value = serde_json::from_str(raw.lines().last().unwrap()).unwrap();
    assert_eq!(summary["finished_reason"], "budget_exhausted");
    assert_eq!(summary["ok"], false);
    assert_eq!(summary["budget"]["limit_usd"], 1.0);
    assert_eq!(summary["budget"]["exhausted"], true);
    assert!((summary["budget"]["spent_usd"].as_f64().unwrap() - 1.25).abs() < 1e-9);
}

#[test]
fn max_cost_flag_parses_usd_and_overrides_config_budget() {
    let cli = Cli::try_parse_from(["entropy", "--max-cost", "$2.50"]).unwrap();
    assert_eq!(cli.max_cost, Some(2.5));
    assert!(Cli::try_parse_from(["entropy", "--max-cost", "lots"]).is_err());
    assert!(Cli::try_parse_from(["entropy", "--max-cost", "-1"]).is_err());

    let mut cfg = EntropyConfig::default();
    cfg.budget.session_usd = Some(10.0);
    let overrides = crate::state::CliConfigOverrides {
        max_cost_usd: Some(0.0),
        ..Default::default()
    };
    overrides.apply(&mut cfg);
    assert_eq!(cfg.budget.effective_session_usd(), None, "--max-cost 0 disables the cap");
}

#[tokio::test]
async fn flush_drops_empty_send_now_prompt_and_keeps_image_overflow_in_composer() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-send-now-flush-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ready_conn = Connection {
        base_url: "http://127.0.0.1:1/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![entropy::ModelInfo::new("qwen3-coder", Some(65_536))],
        source_label: "Local".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: None,
        reachable: true,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };
    let mut state = AppState::new(
        dir.clone(),
        ChatStore::at(dir.join("chats")),
        ready_conn,
        EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p-send-now"),
    );
    let (tx, _rx) = mpsc::unbounded_channel();

    // A send-now whose only follow-up the engine already consumed leaves an empty placeholder:
    // flushing it must not start an empty turn (or sweep up the user's draft attachments).
    let img = |i: usize| entropy::ImageAttachment {
        name: format!("shot{i}.png"),
        mime: "image/png".into(),
        base64: "iVBORw0KGgo=".into(),
        size_bytes: 8,
        path: None,
        dimensions: None,
        resized_from: None,
    };
    state.pending_images.push(img(99));
    state.queued_prompt = Some(QueuedPrompt {
        text: "  ".into(),
        images: Vec::new(),
    });
    flush_queued_work(&mut state, &tx);
    assert!(state.queued_prompt.is_none());
    assert!(!state.busy, "an empty send-now must not start a turn");
    assert!(state.chat.messages.is_empty());
    assert_eq!(state.pending_images.len(), 1);
    state.pending_images.clear();

    // Merged follow-ups carrying more than MAX_IMAGES_PER_MESSAGE images: the first six are sent,
    // the rest stay as composer attachments with a notice instead of being silently dropped.
    let max = entropy::MAX_IMAGES_PER_MESSAGE;
    state.queued_prompt = Some(QueuedPrompt {
        text: "look at these".into(),
        images: (0..max + 2).map(img).collect(),
    });
    flush_queued_work(&mut state, &tx);
    assert!(state.busy, "queued prompt should launch a turn");
    let sent = state.chat.messages.last().expect("user message appended");
    let sent_images = sent["content"]
        .as_array()
        .expect("multimodal content")
        .iter()
        .filter(|part| part["type"] != "text")
        .count();
    assert_eq!(sent_images, max);
    let kept: Vec<_> = state.pending_images.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(kept, [format!("shot{max}.png"), format!("shot{}.png", max + 1)]);
    let notice = state.notices.last().expect("overflow notice");
    assert!(!notice.is_error && notice.text.contains("2 more images"), "{}", notice.text);

    state.sessions.stop(&state.chat.id);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn queued_work_waits_for_commit_split_verification() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-split-verify-hold-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    // Not reachable, so a flushed prompt is restored to the composer instead of starting a turn.
    let conn = Connection {
        base_url: "http://127.0.0.1:1/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![entropy::ModelInfo::new("qwen3-coder", Some(65_536))],
        source_label: "Local".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: ReasoningEffort::Auto,
        first_step_effort: None,
        reasoning_summary: entropy::ReasoningSummary::Auto,
        cache_warming: entropy::CacheWarmingMode::Off,
        stream_idle_timeout_secs: None,
        request_overrides: entropy::RequestOverrides::default(),
        cli_headers: Default::default(),
        api_key_env: None,
        reachable: false,
        connecting: false,
        auto_detected: false,
        startup_warning: None,
        external_harness: None,
    };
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
        Chat::new("psplit"),
    );
    let (tx, _rx) = mpsc::unbounded_channel();
    let chat_id = state.chat.id.clone();
    state.queued_prompt = Some(QueuedPrompt {
        text: "now refactor the parser".into(),
        images: Vec::new(),
    });
    state.commit_split_verifying = Some(chat_id.clone());
    flush_queued_work(&mut state, &tx);
    assert!(
        state.queued_prompt.is_some(),
        "queued follow-up must wait until /commit split verification finishes"
    );

    state.apply_event(TuiEvent::CommitSplitVerified {
        chat_id,
        message: "verified".into(),
        is_error: false,
    });
    assert!(state.commit_split_verifying.is_none());
    flush_queued_work(&mut state, &tx);
    assert!(state.queued_prompt.is_none(), "released after verification");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mock OpenAI-compatible SSE endpoint that answers requests with `responses` in order and
/// records every request body, so tests can compare the exact `tools` array sent to the model.
pub(crate) async fn spawn_capturing_sse(
    responses: Vec<String>,
) -> (String, Arc<Mutex<Vec<serde_json::Value>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(responses)));
    let captured = Arc::new(Mutex::new(Vec::new()));
    let captured_srv = captured.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let queue = queue.clone();
            let captured = captured_srv.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = vec![0u8; 64 * 1024];
                let body_start = loop {
                    let Ok(n) = stream.read(&mut chunk).await else { return };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&buf[..body_start]).to_ascii_lowercase();
                let len = headers
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                while buf.len() < body_start + len {
                    let Ok(n) = stream.read(&mut chunk).await else { return };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                if let Ok(v) = serde_json::from_slice(&buf[body_start..]) {
                    captured.lock().unwrap().push(v);
                }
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
    (format!("http://{addr}/v1"), captured)
}

/// One SSE step in which the model requests `calls` (`(id, name, args)`).
pub(crate) fn sse_tool_calls(calls: &[(&str, &str, serde_json::Value)]) -> String {
    let tool_calls: Vec<serde_json::Value> = calls
        .iter()
        .enumerate()
        .map(|(i, (id, name, args))| {
            serde_json::json!({
                "index": i,
                "id": id,
                "function": {"name": name, "arguments": args.to_string()}
            })
        })
        .collect();
    format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({
            "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": "tool_calls"}]
        })
    )
}

/// One SSE step in which the model answers with `text` and stops.
pub(crate) fn sse_text(text: &str) -> String {
    format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]
        })
    )
}

/// Serialized `tools` array of captured request `idx` (byte-level comparison target).
pub(crate) fn captured_tools(captured: &Arc<Mutex<Vec<serde_json::Value>>>, idx: usize) -> String {
    let reqs = captured.lock().unwrap();
    let req = reqs
        .get(idx)
        .unwrap_or_else(|| panic!("request {idx} not captured ({} total)", reqs.len()));
    serde_json::to_string(&req["tools"]).unwrap()
}

/// Content of the tool result for `call_id` in `messages`.
pub(crate) fn tool_result(messages: &[serde_json::Value], call_id: &str) -> String {
    messages
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == call_id)
        .and_then(|m| m["content"].as_str())
        .unwrap_or_default()
        .to_string()
}

struct NullSink;
impl entropy::EventSink for NullSink {
    fn emit(&self, _event: HarnessEvent) {}
}

/// Appends `prompt` to `chat` and runs one engine turn with `cfg`.
async fn run_mock_turn(
    cfg: entropy::TurnConfig,
    store: &entropy::ChatStore,
    chat: &mut entropy::Chat,
    prompt: &str,
) {
    chat.messages
        .push(serde_json::json!({"role": "user", "content": prompt}));
    store.save(chat).unwrap();
    let sessions = SessionManager::new();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
    entropy::run_turn(
        &sessions,
        Arc::new(NullSink),
        cfg,
        chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
}

/// Builds a foreground TUI turn config exactly like `spawn_turn_task`/cache warming do.
fn tui_foreground_turn_config(state: &AppState) -> entropy::TurnConfig {
    build_turn_config_with_host(
        &state.project_name,
        &state.project_id,
        &state.workspace_root,
        state.store.clone(),
        &state.connection,
        &state.config,
        state.post_edit_check.as_deref(),
        state.mcp_manager.clone(),
        state.lsp_manager.clone(),
        &state.skills,
        state.approvals,
        state.sandbox,
        state.turn_capabilities(),
        Some(state.sessions.clone()),
        None,
        None,
        false,
        TurnHostOverrides {
            workspace_trusted: state.is_workspace_trusted(),
            pending_mcp: state.mcp_pending.clone(),
            minimal_context: state.minimal_context,
            toolset: Some(state.effective_toolset()),
            chat_id: Some(state.chat.id.clone()),
            plan_mode: state.plan_mode,
            ..Default::default()
        },
    )
    .expect("TUI turn config")
}

#[tokio::test]
async fn tui_plan_toggle_keeps_tools_byte_identical_and_refuses_side_effects() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-plan-stable-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "original\n").unwrap();

    let (url, captured) = spawn_capturing_sse(vec![
        sse_tool_calls(&[
            (
                "c_edit",
                "edit",
                serde_json::json!({"path": "note.txt", "old_string": "original", "new_string": "changed"}),
            ),
            ("c_bash", "bash", serde_json::json!({"command": "touch bash_ran.txt"})),
            ("c_lint", "lint", serde_json::json!({})),
            ("c_read", "read", serde_json::json!({"path": "note.txt"})),
            (
                "c_plan",
                "write",
                serde_json::json!({"path": ".entropy/plans/demo/overview.md", "content": "# Plan\n"}),
            ),
        ]),
        sse_text("Here is the plan."),
        sse_text("Build turn."),
    ])
    .await;
    let mut conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = url;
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
    let store = entropy::ChatStore::at(dir.join("chats"));
    let mut state = AppState::new(
        dir.clone(),
        store.clone(),
        conn,
        config,
        ApprovalPolicy::Never,
        state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        entropy::Chat::new("p1"),
    );

    // Shift+Tab into Plan mode, then run a turn whose model tries to edit, run bash and call a
    // (`read_only`-declared) custom shell tool under `approvals = "never"`.
    let build_cfg_tools =
        serde_json::to_string(&tui_foreground_turn_config(&state).tool_definitions()).unwrap();
    let _ = state.toggle_plan_mode();
    assert!(state.plan_mode);
    let plan_cfg = tui_foreground_turn_config(&state);
    assert!(plan_cfg.workspace.is_plan_mode() && plan_cfg.hooks.is_none());
    let mut chat = state.chat.clone();
    run_mock_turn(plan_cfg, &store, &mut chat, "plan the change").await;
    for id in ["c_edit", "c_bash", "c_lint"] {
        assert!(
            tool_result(&chat.messages, id).contains("Plan mode"),
            "{id}: {}",
            tool_result(&chat.messages, id)
        );
    }
    assert!(tool_result(&chat.messages, "c_read").contains("original"));
    assert_eq!(std::fs::read_to_string(dir.join("note.txt")).unwrap(), "original\n");
    assert!(!dir.join("bash_ran.txt").exists() && !dir.join("custom_ran.txt").exists());
    // ... but the plan itself may be written, and is git-ignored.
    assert!(!tool_result(&chat.messages, "c_plan").starts_with("Error"));
    assert_eq!(
        std::fs::read_to_string(dir.join(".entropy/plans/demo/overview.md")).unwrap(),
        "# Plan\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join(".entropy/plans/.gitignore")).unwrap(),
        "*\n"
    );

    // Back to Build: the tools array sent to the model is byte-identical.
    let _ = state.toggle_plan_mode();
    assert!(!state.plan_mode);
    run_mock_turn(tui_foreground_turn_config(&state), &store, &mut chat, "do it").await;
    let plan_tools = captured_tools(&captured, 0);
    assert_eq!(plan_tools, captured_tools(&captured, 2));
    assert_eq!(plan_tools, build_cfg_tools);
    // So is the system prompt; the mode change and the plan handoff ride on the new user turn.
    {
        let reqs = captured.lock().unwrap();
        let system = |i: usize| serde_json::to_string(&reqs[i]["messages"][0]).unwrap();
        assert_eq!(system(0), system(2));
        assert!(
            system(0).contains(".entropy/plans/<name>/"),
            "{}",
            system(0)
        );
        let last_user = reqs[2]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|m| m["role"] == "user")
            .map(|m| serde_json::to_string(m).unwrap())
            .unwrap();
        assert!(last_user.contains("<runtime_update>"), "{last_user}");
        assert!(last_user.contains("`.entropy/plans/demo/`"), "{last_user}");
    }
    for name in ["edit", "write", "bash", "lint", "subagent", "tasks"] {
        assert!(
            plan_tools.contains(&format!("\"name\":\"{name}\"")),
            "{name} missing: {plan_tools}"
        );
    }

    // Background threads resolve the same Plan toolset.
    state.plan_mode = true;
    let (bg_ts, bg_minimal, _) = state.resolved_turn_policy_for_connection(&state.connection);
    assert_eq!(bg_ts, state.effective_toolset());
    assert!(!bg_minimal && bg_ts.write && bg_ts.bash);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn headless_plan_run_keeps_tools_byte_identical_and_refuses_side_effects() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-headless-plan-stable-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("note.txt"), "original\n").unwrap();
    let (url, captured) = spawn_capturing_sse(vec![
        sse_tool_calls(&[
            (
                "c_write",
                "write",
                serde_json::json!({"path": "note.txt", "content": "changed\n"}),
            ),
            ("c_bash", "bash", serde_json::json!({"command": "touch bash_ran.txt"})),
            ("c_lint", "lint", serde_json::json!({})),
        ]),
        sse_text("Plan ready."),
        sse_text("Built."),
    ])
    .await;
    let mut conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = url;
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
    let caps = state::WorkspaceCapabilities {
        edits: true,
        bash: true,
        subagents: false,
    };
    let store = entropy::ChatStore::at(dir.join("chats"));
    let project_id = entropy::project_id_for_path(&dir);
    let chat = entropy::Chat::new(&project_id);
    let chat_id = chat.id.clone();
    let sink = || {
        Some(Arc::new(JsonlSink::with_writer(Box::new(SharedBuf(Arc::new(Mutex::new(
            Vec::new(),
        )))))))
    };

    // `entropy -p --plan` with `approvals = "never"`.
    run_headless_with_jsonl_sink(
        dir.clone(),
        store.clone(),
        conn.clone(),
        config.clone(),
        ApprovalPolicy::Never,
        caps,
        true,
        chat,
        "plan it".into(),
        Vec::new(),
        sink(),
        4,
        true,
        false,
        None,
    )
    .await
    .unwrap();
    let chat = store.load(&project_id, &chat_id).unwrap();
    for id in ["c_write", "c_bash", "c_lint"] {
        assert!(
            tool_result(&chat.messages, id).contains("Plan mode"),
            "{id}: {}",
            tool_result(&chat.messages, id)
        );
    }
    assert_eq!(std::fs::read_to_string(dir.join("note.txt")).unwrap(), "original\n");
    assert!(!dir.join("bash_ran.txt").exists() && !dir.join("custom_ran.txt").exists());

    // Same session without `--plan`: identical tools array.
    run_headless_with_jsonl_sink(
        dir.clone(),
        store.clone(),
        conn,
        config,
        ApprovalPolicy::Never,
        caps,
        false,
        chat,
        "build it".into(),
        Vec::new(),
        sink(),
        4,
        true,
        false,
        None,
    )
    .await
    .unwrap();
    let plan_tools = captured_tools(&captured, 0);
    assert_eq!(plan_tools, captured_tools(&captured, 2));
    for name in ["write", "edit", "bash", "lint"] {
        assert!(
            plan_tools.contains(&format!("\"name\":\"{name}\"")),
            "{name} missing: {plan_tools}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reprocess_warning_blocks_the_first_send_and_confirms_on_the_second() {
    let dir = std::env::temp_dir().join(format!(
        "entropy-tui-reprocess-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mut conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.base_url = "http://127.0.0.1:9/v1".into();
    conn.model = "mock-model".into();
    conn.context_window = 131_072;
    conn.reachable = true;
    conn.connecting = false;
    let mut state = AppState::new(
        dir.clone(),
        entropy::ChatStore::at(dir.join("chats")),
        conn,
        EntropyConfig::default(),
        ApprovalPolicy::Never,
        state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        entropy::Chat::new("p1"),
    );
    let cfg = tui_foreground_turn_config(&state);
    // No recorded prefix yet (fresh chat): nothing to warn about.
    assert!(confirm_prefix_reprocess(&mut state, &cfg));

    // A large conversation whose last request used another model.
    state.chat.messages.extend([
        serde_json::json!({"role": "user", "content": "x".repeat(60_000)}),
        serde_json::json!({"role": "assistant", "content": "ok"}),
        serde_json::json!({"role": "user", "content": "continue"}),
    ]);
    let mut old = cfg.endpoint.clone();
    old.model = "other-model".into();
    state.chat.prefix_fingerprint = Some(entropy::PrefixFingerprint::compute(
        &old,
        &cfg.tool_definitions(),
        &cfg.system_prompt,
    ));
    let notices = state.notices.len();
    assert!(
        !confirm_prefix_reprocess(&mut state, &cfg),
        "first send warns"
    );
    let notice = &state.notices.last().unwrap().text;
    assert!(state.notices.len() == notices + 1 && !state.notices.last().unwrap().is_error);
    assert!(
        notice.starts_with("Switching model will reprocess ~1")
            && notice.ends_with("Press Enter again to send."),
        "{notice}"
    );
    assert!(
        confirm_prefix_reprocess(&mut state, &cfg),
        "second send confirms"
    );
    assert!(state.pending_reprocess_confirm.is_none());
    // The confirmed prefix is recorded, so neither the TUI nor the engine warns again.
    assert!(entropy::reprocess_notice(&cfg, &state.chat).is_none());
    assert!(confirm_prefix_reprocess(&mut state, &cfg));
    let _ = std::fs::remove_dir_all(&dir);
}
