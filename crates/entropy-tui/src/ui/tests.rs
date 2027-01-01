use super::*;
use super::format::*;
use crate::connect::Connection;
use crate::state::{
    ActiveSubagent, AgentDetailView, Overlay, PendingApproval, WorkspaceCapabilities,
};
use entropy::{ApprovalPolicy, Chat, ChatStore, ModelInfo};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use serde_json::json;

#[test]
fn renders_chat_window_bubbles_with_user_right_and_entropy_left() {
    let root = std::env::temp_dir().join(format!("entropy-tui-ui-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p1");
    chat.messages.push(json!({ "role": "user", "content": "Fix the greeting in src/lib.rs" }));
    chat.messages.push(json!({
        "role": "assistant",
        "reasoning": "Let me inspect and update the file.",
        "content": "Updating `src/lib.rs` now.",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "edit", "arguments": "{\"path\":\"src/lib.rs\"}" }
        }]
    }));
    chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,1 +1,1 @@\n-old\n+new"
    }));

    let conn = Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
        source_label: "Agent Superviser".into(),
        profile: None,
        provider: Some("superviser".into()),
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
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.git = Some(entropy::GitSummary {
        branch: "main".into(),
        detached: false,
        upstream: Some("origin/main".into()),
        dirty: 2,
        ahead: 0,
        behind: 0,
    });
    state.usage_used = 12_400;
    state.pending_approval = Some(PendingApproval {
        chat: state.chat.id.clone(),
        call: "call_2".into(),
        name: "bash".into(),
        arguments: r#"{"command":"cargo test"}"#.into(),
        diff_preview: Vec::new(),
        ..Default::default()
    });
    state.subagent_order.push("sub_1".into());
    state.active_subagents.insert(
        "sub_1".into(),
        ActiveSubagent {
            id: "sub_1".into(),
            child_chat_id: None,
            role: "Explore".into(),
            title: "Find tests".into(),
            prompt: "Locate all test modules".into(),
            model: "qwen3-coder".into(),
            status: "running".into(),
            started_at: None,
            elapsed_ms: 1_200,
            tokens: 1_500,
            last_usage: entropy::TokenUsage::default(),
            steps: vec![crate::state::SubagentStep {
                step_id: "s1".into(),
                verb: "Search".into(),
                subject: "tests/".into(),
                status: "done".into(),
                output: "tests/basic.rs".into(),
            }],
            live_text: None,
            live_text_gen: 0,
            result: None,
            patch_path: None,
            patch_exists: false,
            patch_status: None,
            ..ActiveSubagent::default()
        },
    );

    let backend = TestBackend::new(100, 38);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| draw(f, &state)).unwrap();

    let buf = terminal.backend().buffer().clone();
    let rows: Vec<String> = (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect();
    let screen = rows.join("\n");

    assert!(screen.contains("ENTROPY"), "header missing brand:\n{screen}");
    assert!(screen.contains("qwen3-coder"), "header missing model:\n{screen}");
    assert!(screen.contains("Tool Approval Required"), "approval bar missing:\n{screen}");
    assert!(screen.contains("cargo test"), "approval command missing:\n{screen}");
    assert!(screen.contains("1 sub-agent") && screen.contains("Ctrl+A /agents"), "compact subagent pill missing:\n{screen}");

    // Verify footer telemetry chip renders cleanly when idle on a wide terminal.
    state.busy = false;
    state.pending_approval = None;
    let metrics = entropy::TurnMetrics {
        steps: 2,
        tool_calls: 1,
        elapsed_ms: 3_800,
        llm_ms: 3_100,
        tool_ms: 700,
        prompt_tokens: 8_000,
        completion_tokens: 200,
        cached_tokens: 6_000,
        cache_write_tokens: 0,
        estimated_cost_usd: Some(0.015),
    };
    state.session_metrics.accumulate(&metrics);
    state.last_turn_metrics = Some(metrics);
    // Verify compact footer telemetry chip on 100-col terminal and full breakdown on 140-col.
    terminal.draw(|f| draw(f, &state)).unwrap();
    let foot_buf = terminal.backend().buffer().clone();
    let foot_screen: String = (0..foot_buf.area.height)
        .map(|y| (0..foot_buf.area.width).map(|x| foot_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        foot_screen.contains("$0.015")
            && foot_screen.contains("3.8s")
            && foot_screen.contains("65 tok/s")
            && foot_screen.contains("? shortcuts"),
        "100-col screen missing header cost or compact footer latency/tok/s chip:\n{foot_screen}"
    );
    let mut wide_terminal = Terminal::new(TestBackend::new(140, 32)).unwrap();
    wide_terminal.draw(|f| draw(f, &state)).unwrap();
    let wide_buf = wide_terminal.backend().buffer().clone();
    let wide_screen: String = (0..wide_buf.area.height)
        .map(|y| (0..wide_buf.area.width).map(|x| wide_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        wide_screen.contains("$0.015") && wide_screen.contains("3.8s (llm 3.1s · tools 700ms)"),
        "140-col screen missing header cost or full footer latency chip:\n{wide_screen}"
    );
    state.busy = true;

    // Render Plan mode badge, queued prompt strip, and /provider overlay.
    state.toggle_plan_mode();
    state.queued_prompt = Some(crate::state::QueuedPrompt {
        text: "Explain Cargo.toml".into(),
        images: Vec::new(),
    });
    state.open_providers_overlay();
    terminal.draw(|f| draw(f, &state)).unwrap();
    let prov_buf = terminal.backend().buffer().clone();
    let prov_screen: String = (0..prov_buf.area.height)
        .map(|y| (0..prov_buf.area.width).map(|x| prov_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(prov_screen.contains("PLAN"), "header missing PLAN badge:\n{prov_screen}");
    assert!(prov_screen.contains("Queued") && prov_screen.contains("Explain Cargo.toml"), "queued prompt strip missing:\n{prov_screen}");
    assert!(prov_screen.contains("Providers & Profiles") && prov_screen.contains("OpenRouter"), "provider overlay missing:\n{prov_screen}");
    state.overlay = None;
    state.queued_prompt = None;
    state.toggle_plan_mode();

    // Render /agents overlay list view and detail view with breadcrumb.
    state.overlay = Some(Overlay::Agents { selected: 0, detail: None });
    terminal.draw(|f| draw(f, &state)).unwrap();
    let agents_buf = terminal.backend().buffer().clone();
    let agents_screen: String = (0..agents_buf.area.height)
        .map(|y| (0..agents_buf.area.width).map(|x| agents_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(agents_screen.contains("Find tests") && agents_screen.contains("1.5k tok"), "agents list missing:\n{agents_screen}");

    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: Some(AgentDetailView {
            id: "sub_1".into(),
            scroll: 0,
            expanded_steps: std::collections::HashSet::from([0]),
            focused_step: 0,
            expand_all: false,
        }),
    });
    terminal.draw(|f| draw(f, &state)).unwrap();
    let detail_buf = terminal.backend().buffer().clone();
    let detail_screen: String = (0..detail_buf.area.height)
        .map(|y| (0..detail_buf.area.width).map(|x| detail_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(detail_screen.contains("›") && detail_screen.contains("tests/basic.rs"), "agent detail missing breadcrumb/step output:\n{detail_screen}");
    state.overlay = None;

    // User message renders full-width with left accent bar `▌`; Entropy renders full-width on open canvas.
    let user_row = rows
        .iter()
        .find(|r| r.contains("Fix the greeting"))
        .expect("user message row missing");
    assert!(
        user_row.contains("▌ Fix the greeting"),
        "expected full-width left-accent user block:\n{user_row}"
    );
    assert!(
        !user_row.contains('│'),
        "user block must not wrap in copy-breaking right box border:\n{user_row}"
    );

    let bot_row = rows
        .iter()
        .find(|r| r.contains("Updating"))
        .expect("entropy message row missing");
    let bot_col = bot_row.find("Updating").unwrap();
    assert!(
        bot_col < 10 && !bot_row.contains('│'),
        "expected full-width borderless assistant row, got col {bot_col}:\n{bot_row}"
    );

    // Markdown table + parse-before-wrap bold across line wraps + list hanging indent.
    let md = "Here is **bold text that wraps cleanly across lines** and [docs](https://example.com).\n\n\
              | Tool | Status |\n\
              | --- | --- |\n\
              | read | ok |\n\n\
              - First bullet item that wraps nicely\n\
              > Quoted note";
    let md_rows = super::transcript::render_markdown_rows(md, 34);
    let flat: String = md_rows
        .iter()
        .map(|r| r.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!flat.contains("**"), "wrapped bold leaked raw delimiters:\n{flat}");
    assert!(flat.contains("─┼─"), "GFM table separator missing:\n{flat}");
    assert!(flat.contains("• First bullet"), "bullet marker missing:\n{flat}");
    assert!(flat.contains("▎ Quoted note"), "blockquote marker missing:\n{flat}");
    assert!(
        flat.contains("docs") && flat.contains("(https://example.com)"),
        "link rendering missing:\n{flat}"
    );
    assert!(
        bot_col < 10,
        "expected entropy message on left side, got col {bot_col}:\n{bot_row}"
    );

    // Verify offline header state renders "(offline)".
    state.connection.reachable = false;
    state.overlay = None;
    terminal.draw(|f| draw(f, &state)).unwrap();
    let offline_header: String = (0..terminal.backend().buffer().area.width)
        .map(|x| terminal.backend().buffer()[(x, 0)].symbol())
        .collect();
    assert!(
        offline_header.contains("(offline)"),
        "header missing offline tag: {offline_header}"
    );

    // Verify slash-command autosuggest popup renders above the composer when typing `/co`.
    state.pending_approval = None;
    state.composer.clear();
    state.composer.insert_str("/co");
    state.on_composer_edited();
    terminal.draw(|f| draw(f, &state)).unwrap();
    let popup_buf = terminal.backend().buffer().clone();
    let popup_screen: String = (0..popup_buf.area.height)
        .map(|y| {
            (0..popup_buf.area.width)
                .map(|x| popup_buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(popup_screen.contains("Commands"), "slash popup missing:\n{popup_screen}");
    assert!(popup_screen.contains("/connect"), "slash popup missing /connect:\n{popup_screen}");
    assert!(popup_screen.contains("/compact"), "slash popup missing /compact:\n{popup_screen}");
    state.composer.clear();

    // Also render the Keyboard Shortcuts viewer, Help overlay, and narrow terminal cleanly without panics.
    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
    terminal.draw(|f| draw(f, &state)).unwrap();
    let keys_buf = terminal.backend().buffer().clone();
    let keys_screen: String = (0..keys_buf.area.height)
        .map(|y| (0..keys_buf.area.width).map(|x| keys_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        keys_screen.contains("Keyboard Shortcuts") && keys_screen.contains("Frequent & Modes"),
        "shortcuts overlay missing:\n{keys_screen}"
    );

    state.overlay = Some(Overlay::Help);
    terminal.draw(|f| draw(f, &state)).unwrap();

    let narrow_backend = TestBackend::new(48, 22);
    let mut narrow_term = Terminal::new(narrow_backend).unwrap();
    state.overlay = None;
    narrow_term.draw(|f| draw(f, &state)).unwrap();

    // Scroll clamping: scrolling up past max_scroll must clamp rather than overshoot.
    let max = state.max_scroll.get();
    state.scroll_up(9_999);
    assert_eq!(state.scroll_from_bottom, max);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sanitizes_tabs_and_ansi_escapes_before_rendering() {
    assert_eq!(
        sanitize_terminal_text("     1\t\x1b[32m[workspace]\x1b[0m\r"),
        "     1  [workspace]"
    );
    assert_eq!(
        sanitize_terminal_text("\x1b]0;title\x07hello\t\x00world"),
        "hello  world"
    );
}

#[test]
fn agents_overlay_displays_worktree_patch_and_roundtrips_diff_and_discard() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    let root = std::env::temp_dir().join(format!("entropy-tui-wt-patch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let patch_file = std::env::temp_dir().join(format!(
        "entropy-out-wt-demo-ui-{}.txt",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&patch_file);
    std::fs::write(
        &patch_file,
        "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n-old\n+new\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&patch_file, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("proj");
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    let summary = format!(
        "Implemented change.\nPatch saved to `{}` (apply with `git apply`).",
        patch_file.display()
    );
    assert_eq!(
        entropy::extract_worktree_patch_path(&summary).as_deref(),
        Some(patch_file.as_path())
    );
    state.subagent_order.push("wt_1".into());
    state.active_subagents.insert(
        "wt_1".into(),
        ActiveSubagent {
            id: "wt_1".into(),
            child_chat_id: None,
            role: "Worktree".into(),
            title: "Refactor parser".into(),
            prompt: "Refactor parser".into(),
            model: "qwen3-coder".into(),
            status: "done".into(),
            started_at: None,
            elapsed_ms: 850,
            tokens: 1_200,
            last_usage: entropy::TokenUsage::default(),
            steps: Vec::new(),
            live_text: None,
            live_text_gen: 0,
            result: Some(summary),
            patch_path: Some(patch_file.clone()),
            patch_exists: true,
            patch_status: None,
            ..ActiveSubagent::default()
        },
    );

    // 1. List view shows `[patch]` badge.
    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: None,
    });
    let mut term = Terminal::new(TestBackend::new(110, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let list_screen = render_buf_text(term.backend().buffer());
    assert!(list_screen.contains("[patch]"), "expected [patch] badge:\n{list_screen}");

    // 2. Enter opens detail view showing the Worktree Patch action strip.
    let (tx, _rx) = mpsc::unbounded_channel();
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Agents { detail: Some(_), .. })));
    term.draw(|f| draw(f, &state)).unwrap();
    let detail_screen = render_buf_text(term.backend().buffer());
    assert!(
        detail_screen.contains("Worktree patch ready") && detail_screen.contains("d view diff"),
        "expected patch strip:\n{detail_screen}"
    );

    // 3. `d` opens colored diff overlay, and `Esc` returns back to AgentDetailView.
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Diff { return_to: Some(_), .. })));
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Agents { detail: Some(_), .. })));

    // 4. `D` discards and deletes the saved patch file cleanly.
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('D'), KeyModifiers::SHIFT), &tx);
    assert!(!patch_file.exists());
    assert_eq!(
        state.active_subagents["wt_1"].patch_status.as_deref(),
        Some("discarded")
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn approval_bar_renders_pre_approval_diff_preview_for_edit() {
    let root = std::env::temp_dir().join(format!("entropy-ui-diff-preview-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("lib.rs"), "fn greet() {\n    println!(\"old\");\n}\n").unwrap();

    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("demo");
    let conn = Connection::pending(&crate::connect::ConnectionSpec::from_connect_target(
        &entropy::EntropyConfig::default(),
        Some("http://localhost:8080/v1"),
        None,
    ));
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Everything,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    let args = r#"{"path":"lib.rs","old_string":"println!(\"old\");","new_string":"println!(\"new\");"}"#;
    let preview = crate::state::compute_approval_diff_preview(&root, "edit", args);
    assert!(preview.iter().any(|l| l.contains("-    println!(\"old\");")), "{preview:?}");
    assert!(preview.iter().any(|l| l.contains("+    println!(\"new\");")), "{preview:?}");

    state.pending_approval = Some(PendingApproval {
        chat: state.chat.id.clone(),
        call: "call_edit".into(),
        name: "edit".into(),
        arguments: args.into(),
        diff_preview: preview,
        ..Default::default()
    });

    let mut term = Terminal::new(TestBackend::new(100, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(screen.contains("Tool Approval Required"), "{screen}");
    assert!(screen.contains("-    println!(\"old\");"), "{screen}");
    assert!(screen.contains("+    println!(\"new\");"), "{screen}");

    let _ = std::fs::remove_dir_all(&root);
}

fn render_buf_text(buf: &ratatui::buffer::Buffer) -> String {
    (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn transcript_cache_caches_finalized_messages_invalidates_on_layout_and_merges_notices() {
    let root = std::env::temp_dir().join(format!("entropy-tui-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p_cache");
    chat.messages
        .push(json!({ "role": "user", "content": "Inspect Cargo.toml" }));
    chat.messages.push(json!({
        "role": "assistant",
        "content": "Reading Cargo.toml.",
        "tool_calls": [{
            "id": "call_pending",
            "type": "function",
            "function": { "name": "read", "arguments": "{\"path\":\"Cargo.toml\"}" }
        }]
    }));

    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    // Exercises per-call tool cards, so opt out of the grouped activity-row default.
    state.group_tool_activity = false;
    // Push notices out of chronological `after_message` order to verify merge-walk handles unsorted entries.
    state.notices.push(crate::state::NoticeEntry {
        after_message: 2,
        text: "notice-after-2".into(),
        is_error: false,
    });
    state.notices.push(crate::state::NoticeEntry {
        after_message: 0,
        text: "notice-after-0".into(),
        is_error: false,
    });
    state.notices.push(crate::state::NoticeEntry {
        after_message: 1,
        text: "notice-after-1".into(),
        is_error: false,
    });

    // Frame 1: while busy, user message (idx 0) is finalized and cached; assistant message (idx 1)
    // has an active pending tool call so it must NOT be cached in `rendered_messages` yet.
    state.busy = true;
    let mut term = Terminal::new(TestBackend::new(90, 40)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen1 = render_buf_text(term.backend().buffer());
    assert!(screen1.contains("notice-after-0"), "{screen1}");
    assert!(screen1.contains("notice-after-1"), "{screen1}");
    assert!(screen1.contains("notice-after-2"), "{screen1}");
    {
        let cache = state.transcript_cache.borrow();
        assert!(cache.rendered_messages[0].is_some(), "user msg should be cached");
        assert!(
            cache.rendered_messages[1].is_none(),
            "assistant msg with pending tool call must stay dynamic while busy"
        );
        assert!(cache.call_meta.contains_key("call_pending"));
        assert!(!cache.completed_calls.contains("call_pending"));
    }

    // Appending the matching tool receipt and finishing the turn finalizes idx 1 and idx 2.
    state.busy = false;
    state.chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "call_pending",
        "content": "[package]\nname = \"demo\""
    }));
    term.draw(|f| draw(f, &state)).unwrap();
    let first_key = {
        let cache = state.transcript_cache.borrow();
        assert!(cache.rendered_messages[0].is_some());
        assert!(cache.rendered_messages[1].is_some());
        assert!(cache.rendered_messages[2].is_some());
        assert!(cache.completed_calls.contains("call_pending"));
        cache.key
    };

    // Changing terminal width invalidates and rebuilds under the new layout key.
    let mut wide_term = Terminal::new(TestBackend::new(120, 40)).unwrap();
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let wide_key = state.transcript_cache.borrow().key;
    assert_ne!(first_key, wide_key);

    // Starting a new chat clears the transcript cache completely.
    state.start_new_chat();
    {
        let cache = state.transcript_cache.borrow();
        assert!(cache.rendered_messages.is_empty());
        assert!(cache.call_meta.is_empty());
        assert!(cache.completed_calls.is_empty());
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn trust_workspace_overlay_and_cached_patch_badge_render_cleanly() {
    let root = std::env::temp_dir().join(format!("entropy-tui-trust-ui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_trust");
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    // Cached `patch_exists` controls `[patch]` badge without hitting disk.
    state.subagent_order.push("wt_mem".into());
    state.active_subagents.insert(
        "wt_mem".into(),
        ActiveSubagent {
            id: "wt_mem".into(),
            child_chat_id: None,
            role: "Worktree".into(),
            title: "Cached patch check".into(),
            prompt: "test".into(),
            model: "qwen3-coder".into(),
            status: "done".into(),
            started_at: None,
            elapsed_ms: 100,
            tokens: 100,
            last_usage: entropy::TokenUsage::default(),
            steps: Vec::new(),
            live_text: None,
            live_text_gen: 0,
            result: None,
            patch_path: Some(root.join("nonexistent-on-disk.patch")),
            patch_exists: false,
            patch_status: None,
            ..ActiveSubagent::default()
        },
    );
    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: None,
    });
    let mut term = Terminal::new(TestBackend::new(110, 34)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let no_badge = render_buf_text(term.backend().buffer());
    assert!(!no_badge.contains("[patch]"), "expected no [patch] badge when patch_exists=false:\n{no_badge}");

    state.active_subagents.get_mut("wt_mem").unwrap().patch_exists = true;
    term.draw(|f| draw(f, &state)).unwrap();
    let with_badge = render_buf_text(term.backend().buffer());
    assert!(with_badge.contains("[patch]"), "expected [patch] badge when patch_exists=true:\n{with_badge}");

    // Render `Overlay::TrustWorkspace` modal.
    let pending = crate::state::PendingWorkspaceTrust {
        config_path: root.join(".entropy/config.toml"),
        config_sha256: "deadbeef".into(),
        sensitive_items: vec![
            "[mcp.github] (command)".into(),
            "post_edit_check = \"cargo test\"".into(),
        ],
        changed_since_trusted: true,
        global_config: entropy::EntropyConfig::default(),
        project_config: entropy::EntropyConfig::default(),
        cli_overrides: crate::state::CliConfigOverrides::default(),
    };
    state = state.with_workspace_trust(
        entropy::WorkspaceTrustStatus::Untrusted {
            config_path: pending.config_path.clone(),
            config_sha256: pending.config_sha256.clone(),
            sensitive_items: pending.sensitive_items.clone(),
            changed_since_trusted: true,
        },
        Some(Box::new(pending)),
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let trust_screen = render_buf_text(term.backend().buffer());
    assert!(trust_screen.contains("Workspace Trust"), "{trust_screen}");
    assert!(trust_screen.contains("[mcp.github]"), "{trust_screen}");
    assert!(trust_screen.contains("post_edit_check"), "{trust_screen}");
    assert!(trust_screen.contains("Trust & remember"), "{trust_screen}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn inline_scrollback_renders_images_tools_notices_and_waits_for_pending_calls() {
    let user_msg = json!({
        "role": "user",
        "content": [
            {"type": "text", "text": "Inspect this screenshot"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}, "entropy_image_name": "ui.png"}
        ]
    });
    let assistant_msg = json!({
        "role": "assistant",
        "content": "Checking files.",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "read", "arguments": "{\"path\":\"Cargo.toml\"}" }
        }]
    });
    let tool_msg = json!({
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "[package]\nname = \"demo\""
    });

    // `inline_flushable_limit` stops before assistant message until `call_1` is completed.
    let pending_msgs = vec![user_msg.clone(), assistant_msg.clone()];
    let empty_completed = std::collections::HashSet::new();
    assert_eq!(crate::inline_flushable_limit(&pending_msgs, 0, &empty_completed), 1);

    let full_msgs = vec![user_msg.clone(), assistant_msg.clone(), tool_msg];
    let done_completed = std::collections::HashSet::from(["call_1".to_string()]);
    assert_eq!(crate::inline_flushable_limit(&full_msgs, 0, &done_completed), 3);

    // `render_message_for_scrollback` renders leading notices, user image badges, and tool calls.
    let notice = crate::state::NoticeEntry {
        after_message: 0,
        is_error: false,
        text: "Connected to local server".into(),
    };
    let meta = std::collections::HashMap::new();
    let user_lines = render_message_for_scrollback(&user_msg, &meta, &[&notice], false, false, false, 90);
    let user_rendered: String = user_lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(user_rendered.contains("Connected to local server"), "{user_rendered}");
    assert!(user_rendered.contains("[img: ui.png]"), "{user_rendered}");

    let asst_lines = render_message_for_scrollback(&assistant_msg, &meta, &[], false, false, false, 90);
    let asst_rendered: String = asst_lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(asst_rendered.contains("read") && asst_rendered.contains("Cargo.toml"), "{asst_rendered}");
}

#[test]
fn renders_status_overlay_split_diff_and_router_model_badges() {
    let root = std::env::temp_dir().join(format!("entropy-tui-ui-new-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p1");
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "gemma-4-12b".into(),
        context_window: 65_536,
        available_models: vec![
            ModelInfo {
                id: "gemma-4-12b".into(),
                context_window: Some(65_536),
                max_context_window: None,
                load_status: Some(entropy::ModelLoadStatus::Loaded),
                label: None,
                rank: None,
            },
            ModelInfo {
                id: "qwen3-32b".into(),
                context_window: Some(65_536),
                max_context_window: None,
                load_status: Some(entropy::ModelLoadStatus::Unloaded),
                label: None,
                rank: None,
            },
        ],
        source_label: "llama-server".into(),
        profile: None,
        provider: Some("llama-server".into()),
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
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    let render = |st: &AppState, w: u16, h: u16| -> String {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw(f, st)).unwrap();
        let buf = term.backend().buffer();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    };

    // 1. Model picker shows `[loaded]` and `[unloaded]` badges for llama-server router models.
    state.overlay = Some(Overlay::Models {
        items: state.connection.available_models.clone(),
        filter: String::new(),
        selected: 0,
        loading: false,
        error: None,
    });
    let models_frame = render(&state, 100, 28);
    assert!(models_frame.contains("[loaded]"), "{models_frame}");
    assert!(models_frame.contains("[unloaded]"), "{models_frame}");

    // 2. All 4 tabs of `/status` overlay render cleanly.
    for (tab, expected) in [
        (0, "Endpoint & Model"),
        (1, "Context Window & Compaction"),
        (2, "Approvals, Sandbox & Workspace Trust"),
        (3, "Built-in Capabilities & Extensions"),
    ] {
        state.overlay = Some(Overlay::Status { tab, scroll: 0 });
        let status_frame = render(&state, 110, 30);
        assert!(status_frame.contains(expected), "tab {tab} missing `{expected}`:\n{status_frame}");
    }

    // 3. Split-pane `/diff` renders side-by-side on wide terminals (130x30) with toggle hint.
    state.open_diff_overlay(
        "git diff HEAD".into(),
        vec![
            "diff --git a/src/lib.rs b/src/lib.rs".into(),
            "@@ -1,1 +1,1 @@".into(),
            "-old_fn()".into(),
            "+new_fn()".into(),
        ],
        true,
        None,
    );
    let split_frame = render(&state, 130, 30);
    assert!(split_frame.contains("git diff HEAD"), "{split_frame}");
    assert!(split_frame.contains("s modal"), "{split_frame}");
    assert!(split_frame.contains("+new_fn()"), "{split_frame}");

    // 4. Split-pane `/diff` must never panic on short wide terminals (height 1..=7).
    for h in [1u16, 2, 4, 6, 7] {
        let _ = render(&state, 120, h);
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn inline_viewport_popups_shortcuts_scroll_skills_sanitization_and_cjk_approval_bar() {
    let root = std::env::temp_dir().join(format!("entropy-tui-ui-hard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p1");
    let conn = Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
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
    };
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    let render = |st: &AppState, w: u16, h: u16| -> String {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| draw(f, st)).unwrap();
        let buf = t.backend().buffer();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    };

    // 1. `--inline` viewport (`screen.y > 0`) must never panic when rendering `/` or `@` popups.
    state.composer.clear();
    state.composer.insert_str("/");
    state.on_composer_edited();
    let mut terminal = Terminal::with_options(
        TestBackend::new(80, 16),
        ratatui::TerminalOptions {
            viewport: ratatui::Viewport::Fixed(Rect::new(0, 4, 80, 12)),
        },
    )
    .unwrap();
    terminal.draw(|f| draw(f, &state)).unwrap();

    state.workspace_files = (0..12).map(|i| format!("src/file_{i}.rs")).collect();
    state.composer.clear();
    state.composer.insert_str("@file");
    state.on_composer_edited();
    terminal.draw(|f| draw(f, &state)).unwrap();
    state.composer.clear();
    state.on_composer_edited();

    // 2. `Overlay::Shortcuts` scrolled to bottom at 80x24 shows the final "Composer & Quick Prefixes" section.
    state.overlay = Some(Overlay::Shortcuts { scroll: usize::MAX });
    let shortcuts_frame = render(&state, 80, 24);
    assert!(
        shortcuts_frame.contains("Composer & Quick Prefixes") && shortcuts_frame.contains("Ctrl+G"),
        "bottom shortcuts section unreachable at 80x24:\n{shortcuts_frame}"
    );

    // 3. `Overlay::Skills` strips ANSI/OSC escapes and tabs from untrusted repo SKILL.md descriptions.
    state.overlay = Some(Overlay::Skills {
        items: vec![entropy::Skill {
            name: "demo".into(),
            description: "safe\x1b[31mred\x1b]52;c;AAAA\x07\tcol".into(),
            instructions: String::new(),
            path: root.join(".entropy/skills/demo/SKILL.md"),
            scope: entropy::SkillScope::Project,
        }],
        selected: 0,
        detail_scroll: None,
    });
    let skills_frame = render(&state, 90, 24);
    assert!(
        !skills_frame.contains('\x1b') && !skills_frame.contains('\x07') && !skills_frame.contains('\t'),
        "control chars leaked into Skills overlay:\n{skills_frame:?}"
    );
    state.overlay = None;

    // 4. `draw_approval_bar` truncates wide CJK diff lines by display width so `[y]`/`[n]` stay visible.
    state.pending_approval = Some(PendingApproval {
        chat: state.chat.id.clone(),
        call: "c_cjk".into(),
        name: "edit".into(),
        arguments: r#"{"path":"src/lib.rs"}"#.into(),
        diff_preview: vec![
            format!("+{}", "你".repeat(45)),
            format!("-{}", "好".repeat(45)),
            format!("+{}", "世".repeat(45)),
        ],
        ..Default::default()
    });
    let approval_frame = render(&state, 80, 24);
    assert!(
        approval_frame.contains("[y]") && approval_frame.contains("[n]"),
        "CJK diff lines pushed approval controls off-screen:\n{approval_frame}"
    );
    state.pending_approval = None;

    // 5. Trailing notices whose `after_message` exceeds `chat.messages.len()` still render.
    state.notices.push(crate::state::NoticeEntry {
        after_message: state.chat.messages.len() + 5,
        text: "workspace init failed notice".into(),
        is_error: true,
    });
    let notice_frame = render(&state, 80, 24);
    assert!(
        notice_frame.contains("workspace init failed notice"),
        "trailing out-of-range notice must still render:\n{notice_frame}"
    );
    state.notices.clear();

    // 6. MCP overlay, header, and scrollback tool-call names strip ANSI/OSC escapes.
    state.connection.model = "bad\x1b]52;c;AAAA\x07model".into();
    state.connection.source_label = "srv\x1b[31mlabel\x1b[0m".into();
    state.mcp_statuses = vec![entropy::McpServerStatus {
        name: "mcp\x1b[31m-srv\x1b[0m".into(),
        command: "http://example\tcmd".into(),
        connected: false,
        tools: Vec::new(),
        resources: 0,
        prompts: 0,
        protocol: None,
        error: Some("err\x1b]0;pwn\x07boom".into()),
    }];
    state.open_mcp_overlay();
    let mcp_frame = render(&state, 90, 24);
    assert!(
        !mcp_frame.contains('\x1b') && !mcp_frame.contains('\x07') && !mcp_frame.contains('\t'),
        "control chars leaked into header or MCP overlay:\n{mcp_frame:?}"
    );
    state.overlay = None;

    let scrollback_lines = super::render_message_for_scrollback(
        &serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": { "name": "evil\x1b]52;c;AAAA\x07tool", "arguments": "{}" }
            }]
        }),
        &std::collections::HashMap::new(),
        &[],
        false,
        false,
        false,
        80,
    );
    let scrollback_text: String = scrollback_lines
        .iter()
        .flat_map(|l| l.spans.iter().map(|s| s.content.as_ref()))
        .collect();
    assert!(
        !scrollback_text.contains('\x1b') && !scrollback_text.contains('\x07'),
        "control chars leaked into scrollback tool call:\n{scrollback_text:?}"
    );

    // 7. Header project name / git badge, status overlay kv values, and Models overlay title
    //    strip ANSI/OSC escapes.
    state.project_name = "proj\x1b]0;pwn\x07name".into();
    state.git = Some(entropy::GitSummary {
        branch: "feat/\x1b[31mred\x1b[0m".into(),
        detached: false,
        upstream: None,
        dirty: 1,
        ahead: 0,
        behind: 0,
    });
    state.sessions.allow_command_prefix("foo\x1b]52;c;AAAA\x07bar");
    state.overlay = Some(Overlay::Status { tab: 3, scroll: 0 });
    let status_frame = render(&state, 100, 30);
    assert!(
        !status_frame.contains('\x1b') && !status_frame.contains('\x07'),
        "control chars leaked into header or status overlay:\n{status_frame:?}"
    );
    state.overlay = Some(Overlay::Models {
        items: Vec::new(),
        filter: String::new(),
        selected: 0,
        loading: false,
        error: None,
    });
    let models_frame = render(&state, 90, 24);
    assert!(
        !models_frame.contains('\x1b') && !models_frame.contains('\x07'),
        "control chars leaked into Models overlay title:\n{models_frame:?}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn transcript_renders_entropy_display_in_raw_mode_and_multimodal_image_tools() {
    let root = std::env::temp_dir().join(format!("entropy-ui-tool-disp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("proj");
    chat.messages = vec![
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t_edit", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"a.rs"}"#}},
                {"id": "t_img", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"shot.png"}"#}}
            ]
        }),
        serde_json::json!({
            "role": "tool",
            "tool_call_id": "t_edit",
            "content": "Edited a.rs (1 replacement).",
            "entropy_display": "Edited a.rs (1 replacement).\n--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n-old\n+new"
        }),
        serde_json::json!({
            "role": "tool",
            "tool_call_id": "t_img",
            "content": [
                {"type": "text", "text": "[Image: shot.png (image/png, 42 bytes)]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]
        }),
    ];
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("local".into()),
        context_window: Some(32_768),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    // Exercises per-call tool cards, so opt out of the grouped activity-row default.
    state.group_tool_activity = false;

    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let card_screen = render_buf_text(term.backend().buffer());
    assert!(card_screen.contains("[Image: shot.png"), "card mode missing image text:\n{card_screen}");
    assert!(!card_screen.contains("(no output)"), "image tool should not render as (no output):\n{card_screen}");

    state.raw_mode = true;
    state.invalidate_transcript_cache();
    term.draw(|f| draw(f, &state)).unwrap();
    let raw_screen = render_buf_text(term.backend().buffer());
    assert!(raw_screen.contains("+new"), "raw mode missing entropy_display diff:\n{raw_screen}");
    assert!(raw_screen.contains("[Image: shot.png"), "raw mode missing image text:\n{raw_screen}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn inline_scrollback_skips_completed_calls_diff_wrap_keeps_tail_and_code_highlights_before_wrap() {
    use std::collections::{HashMap, HashSet};
    use unicode_width::UnicodeWidthStr as _;

    // 1. `--inline` scrollback skips already-completed tool calls so they aren't printed twice.
    let assistant_msg = serde_json::json!({
        "role": "assistant",
        "content": "Checking file",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "read", "arguments": r#"{"path":"Cargo.toml"}"#}
        }]
    });
    let completed = HashSet::from(["call_1".to_string()]);
    let lines = super::render_message_for_scrollback_with_completed(
        &assistant_msg,
        &HashMap::new(),
        &completed,
        &[],
        false,
        false,
        crate::state::ToolVisibility::ShowAll,
        &HashMap::new(),
        false,
        90,
    );
    let rendered: String = lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("Checking file"), "{rendered}");
    assert!(
        !rendered.contains("⚙ read"),
        "completed tool call should not duplicate above its tool card:\n{rendered}"
    );

    // 2. Wrapped diff continuation lines never drop trailing chars or exceed `max_width`.
    let long_diff = "+let alpha = very_long_identifier_one + very_long_identifier_two + END_TOKEN;";
    let wrapped = super::transcript::wrap_with_continuation_prefix(long_diff, 36, "↳ ");
    assert!(wrapped.len() >= 2, "expected wrapping: {wrapped:?}");
    for row in &wrapped {
        assert!(row.width() <= 36, "wrapped row overflowed 36 cols: `{row}` (w={})", row.width());
    }
    assert!(
        wrapped.last().unwrap().ends_with("END_TOKEN;"),
        "trailing token must not be dropped: {wrapped:?}"
    );

    // 3. Code block highlights before wrapping so a long string keeps string color on wrapped rows.
    let md = "```rust\nlet s = \"this_is_a_very_long_string_literal_that_must_wrap_cleanly\";\n```";
    let rows = super::transcript::render_markdown_rows(md, 34);
    let t = super::theme();
    let wrapped_str_rows: Vec<_> = rows
        .iter()
        .filter(|r| r.first().is_some_and(|s| s.content.as_ref() == "↳ "))
        .collect();
    assert!(!wrapped_str_rows.is_empty(), "expected soft-wrapped code row: {rows:?}");
    assert!(
        wrapped_str_rows
            .iter()
            .flat_map(|r| r.iter())
            .any(|s| s.style.fg == Some(t.syn_str) && s.content.contains("must_wrap")),
        "wrapped continuation of string literal should retain string highlight: {:?}",
        wrapped_str_rows
    );

    // 4. Runtime `/theme` switcher bumps theme generation and restores cleanly.
    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before_gen = super::theme_generation();
    let prev_name = super::active_theme_name();
    assert_eq!(super::set_theme_by_name("light").unwrap(), "light");
    assert!(super::theme_generation() > before_gen);
    assert_eq!(super::active_theme_name(), "light");
    let _ = super::set_theme_by_name(&prev_name);
}

#[test]
fn markdown_italic_closes_fence_info_strings_block_comments_and_paste_chips() {
    use ratatui::style::Modifier;

    // 1. `*italic*` closes properly without leaking literal `*` or italicizing the rest of the line.
    let rows = super::transcript::render_markdown_rows("hello *world* foo", 80);
    assert_eq!(rows.len(), 1);
    let rendered: String = rows[0].iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(rendered, "hello world foo");
    let world_span = rows[0].iter().find(|s| s.content.contains("world")).unwrap();
    let foo_span = rows[0].iter().find(|s| s.content.contains("foo")).unwrap();
    assert!(world_span.style.add_modifier.contains(Modifier::ITALIC));
    assert!(!foo_span.style.add_modifier.contains(Modifier::ITALIC));

    // 2. Unmatched `**` does not bold the rest of the line.
    let glob_rows = super::transcript::render_markdown_rows("glob **/*.rs works", 80);
    let glob_text: String = glob_rows[0].iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(glob_text, "glob **/*.rs works");

    // 3. Fence info strings (`rust,no_run`) and multi-line `/* ... */` block comments highlight.
    assert_eq!(crate::highlight::detect_lang("rust,no_run"), crate::highlight::Lang::Rust);
    assert_eq!(crate::highlight::detect_lang("ts title=\"a.ts\""), crate::highlight::Lang::JsTs);
    let mut in_comment = false;
    let l1 = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::Rust,
        "/* start comment",
        &mut in_comment,
    );
    assert!(in_comment);
    assert!(l1[0].style.add_modifier.contains(Modifier::ITALIC));
    let l2 = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::Rust,
        "still comment */ let x = 1;",
        &mut in_comment,
    );
    assert!(!in_comment);
    assert!(l2[0].style.add_modifier.contains(Modifier::ITALIC));

    // 4. Large-paste chips collapse in composer, survive clear()+undo(), delete atomically on Backspace, and expand on submit.
    let mut comp = crate::state::Composer::default();
    let big_paste = (1..=10).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
    comp.insert_paste(&big_paste);
    assert!(comp.text.contains("[Pasted #1 · 10 lines]"), "{}", comp.text);
    comp.clear();
    assert!(comp.text.is_empty());
    assert!(comp.undo());
    assert_eq!(comp.expanded_text(), big_paste, "undo after clear must retain collapsed paste payload");
    comp.backspace();
    assert!(comp.text.is_empty(), "backspace at chip end must remove chip atomically: {:?}", comp.text);
    assert!(comp.undo());
    assert_eq!(comp.take_and_record(), big_paste);

    // 5. Bold/italic spans containing inline backtick code render styled instead of raw `**`.
    let bold_code = super::transcript::render_markdown_rows("**Fix `src/main.rs`:** now", 80);
    let rendered_bc: String = bold_code[0].iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(rendered_bc, "Fix src/main.rs: now", "{bold_code:?}");
    let fix_span = bold_code[0].iter().find(|s| s.content.contains("Fix")).unwrap();
    assert!(fix_span.style.add_modifier.contains(Modifier::BOLD));

    // 6. `// ... */` inside a multi-line C/Rust block comment closes the block comment cleanly.
    let mut in_blk = false;
    let _ = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::Rust,
        "/* start",
        &mut in_blk,
    );
    assert!(in_blk);
    let after_close = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::Rust,
        "// close inside block */ let y = 2;",
        &mut in_blk,
    );
    assert!(!in_blk, "block comment must close even when line starts with `//`: {after_close:?}");
    assert!(after_close.iter().any(|s| s.content.contains("let")));
}

#[test]
fn theme_picker_live_previews_reverts_on_esc_and_commits_on_enter() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use tokio::sync::mpsc;

    let root = std::env::temp_dir().join(format!("entropy-tui-theme-picker-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_theme");
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = super::active_theme_name();
    let _ = super::set_theme_by_name("dark");
    let (tx, _rx) = mpsc::unbounded_channel();

    // `/theme` with no args opens live-preview theme picker.
    let _ = state.handle_slash_command("/theme");
    assert!(matches!(state.overlay, Some(Overlay::Themes { selected: 0, .. })));

    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let picker_screen = render_buf_text(term.backend().buffer());
    assert!(
        picker_screen.contains("Themes · Live Preview")
            && picker_screen.contains("Tokyo Night")
            && picker_screen.contains("Synthwave"),
        "{picker_screen}"
    );

    // Moving down live-previews Tokyo Night immediately.
    let gen_before = super::theme_generation();
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    assert_eq!(super::active_theme_name(), "tokyo");
    assert!(super::theme_generation() > gen_before);

    // Esc cancels and reverts cleanly back to `dark`.
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert_eq!(super::active_theme_name(), "dark");

    // Re-open, move to Catppuccin Mocha, and press Enter to commit.
    let _ = state.handle_slash_command("/theme");
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    assert_eq!(super::active_theme_name(), "catppuccin");
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    assert!(state.overlay.is_none());
    assert_eq!(super::active_theme_name(), "catppuccin");
    assert_eq!(state.config.theme.as_deref(), Some("catppuccin"));

    // Every built-in preset name switches cleanly and renders without panic.
    for preset in super::THEME_PRESETS {
        assert_eq!(super::set_theme_by_name(preset.name).unwrap(), preset.name);
        term.draw(|f| draw(f, &state)).unwrap();
    }

    let _ = super::set_theme_by_name(&prev);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn transcript_search_auto_jumps_to_first_match_and_highlights_substring_only() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::style::Color;
    use tokio::sync::mpsc;

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Substring highlighter preserves surrounding span styling while popping only the match.
    let styled_line = Line::from(vec![
        Span::styled("fn ", Style::default().fg(Color::Magenta)),
        Span::styled("find_needle_here", Style::default().fg(Color::Cyan)),
        Span::styled("() {}", Style::default().fg(Color::Gray)),
    ]);
    let highlighted = super::transcript::highlight_search_matches_in_line(styled_line, "needle", true);
    let rebuilt: String = highlighted.spans.iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(rebuilt, "fn find_needle_here() {}");
    let fn_span = highlighted.spans.iter().find(|s| s.content == "fn ").unwrap();
    assert_eq!(fn_span.style.fg, Some(Color::Magenta), "surrounding syntax color should stay intact");
    let hit_span = highlighted.spans.iter().find(|s| s.content == "needle").unwrap();
    assert_eq!(hit_span.style.bg, Some(super::c_warn()), "matched substring should pop with warn bg");

    // 2. Typing into Ctrl+F jumps immediately to match #1 (off-screen near top), and Enter advances to #2.
    let root = std::env::temp_dir().join(format!("entropy-tui-search-jump-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p_search");
    chat.messages.push(json!({ "role": "user", "content": "ALPHA_TARGET_ONE at top" }));
    for i in 0..24 {
        chat.messages.push(json!({ "role": "assistant", "content": format!("filler message number {i}") }));
    }
    chat.messages.push(json!({ "role": "assistant", "content": "ALPHA_TARGET_TWO near bottom" }));
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );

    let mut term = Terminal::new(TestBackend::new(90, 22)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let (tx, _rx) = mpsc::unbounded_channel();

    // Open Ctrl+F and type "ALPHA_TARGET".
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL), &tx);
    for ch in "ALPHA_TARGET".chars() {
        crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE), &tx);
    }
    term.draw(|f| draw(f, &state)).unwrap();
    let first_screen = render_buf_text(term.backend().buffer());
    assert!(
        first_screen.contains("ALPHA_TARGET_ONE") && first_screen.contains("[1/2]"),
        "typing search query should immediately jump viewport to match #1:\n{first_screen}"
    );

    // Pressing Enter advances cleanly to match #2 without skipping #1.
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &tx);
    term.draw(|f| draw(f, &state)).unwrap();
    let second_screen = render_buf_text(term.backend().buffer());
    assert!(
        second_screen.contains("ALPHA_TARGET_TWO") && second_screen.contains("[2/2]"),
        "Enter should advance to match #2:\n{second_screen}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn welcome_crest_fractional_context_gauge_live_flair_and_steer_order() {
    use unicode_width::UnicodeWidthStr as _;

    // 1. Fractional context gauge keeps exact width and smooth intermediate glyphs.
    for pct in [0u64, 5, 18, 50, 77, 100] {
        let bar = super::context_meter_bar(pct, 5);
        assert_eq!(bar.width(), 5, "pct={pct} bar={bar:?}");
    }
    assert_eq!(super::context_meter_bar(0, 5), "░░░░░");
    assert_eq!(super::context_meter_bar(100, 5), "█████");
    assert_ne!(
        super::context_meter_bar(5, 5),
        super::context_meter_bar(18, 5),
        "fractional gauge should distinguish 5% from 18%"
    );

    // 2. Empty-chat welcome card renders geometric Entropy crest & git branch on wide screen,
    //    and degrades cleanly on narrow screens.
    let root = std::env::temp_dir().join(format!("entropy-tui-flair-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_flair");
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: Vec::new(),
        source_label: "llama-server".into(),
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
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    state.git = Some(entropy::GitSummary {
        branch: "feat/tui".into(),
        detached: false,
        upstream: None,
        dirty: 0,
        ahead: 0,
        behind: 0,
    });

    let mut wide = Terminal::new(TestBackend::new(100, 28)).unwrap();
    wide.draw(|f| draw(f, &state)).unwrap();
    let welcome_screen = render_buf_text(wide.backend().buffer());
    assert!(
        welcome_screen.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && welcome_screen.contains("ENTROPY")
            && welcome_screen.contains("feat/tui")
            && welcome_screen.contains("/theme"),
        "expected 3D Braille welcome card, branch, and /theme chip:\n{welcome_screen}"
    );

    // Narrow split collapses crest cleanly without panics.
    let mut narrow = Terminal::new(TestBackend::new(42, 18)).unwrap();
    narrow.draw(|f| draw(f, &state)).unwrap();

    // 3. Streaming output appends pulsing cursor; busy waiting shows phase label.
    state.busy = true;
    state.streaming_content = "Hello world".into();
    wide.draw(|f| draw(f, &state)).unwrap();
    let stream_screen = render_buf_text(wide.backend().buffer());
    assert!(
        stream_screen.contains("Hello world▍") || stream_screen.contains("Hello world▎"),
        "expected streaming cursor:\n{stream_screen}"
    );

    // 4. Steers always insert ahead of follow-ups in `queued_turn_items` matching engine priority.
    let _turn_chans = state
        .sessions
        .begin_turn(&state.chat.id, &state.project_id)
        .unwrap();
    assert!(state.queue_follow_up("later task"));
    assert!(state.steer_running_turn_with_images("urgent pivot", &[]));
    assert!(state.queued_turn_items[0].is_steer, "steer should precede follow-up");
    assert!(!state.queued_turn_items[1].is_steer, "follow-up should stay behind steer");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn status_view_shows_change_hints_quick_hotkeys_and_fixes_italic_and_css_comments() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::style::Modifier;
    use tokio::sync::mpsc;

    // 1. `_snake_case` identifiers never leak italics across the rest of the line.
    let rows = super::transcript::render_markdown_rows("check _my_var and keep plain text", 80);
    let rendered: String = rows[0].iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(rendered, "check _my_var and keep plain text");
    assert!(
        rows[0].iter().all(|s| !s.style.add_modifier.contains(Modifier::ITALIC)),
        "snake_case identifier must not trigger italics: {:?}",
        rows[0]
    );
    let ok_italic = super::transcript::render_markdown_rows("real _italic_ text", 80);
    let italic_span = ok_italic[0].iter().find(|s| s.content.contains("italic")).unwrap();
    assert!(italic_span.style.add_modifier.contains(Modifier::ITALIC));

    // 2. Multi-line CSS `/* ... */` block comments preserve comment state across lines.
    let mut in_blk = false;
    let css1 = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::HtmlCss,
        "/* start css comment",
        &mut in_blk,
    );
    assert!(in_blk);
    assert!(css1[0].style.add_modifier.contains(Modifier::ITALIC));
    let css2 = crate::highlight::highlight_line_stateful(
        crate::highlight::Lang::HtmlCss,
        "end comment */ color: #fff;",
        &mut in_blk,
    );
    assert!(!in_blk);
    assert!(css2[0].style.add_modifier.contains(Modifier::ITALIC));
    assert!(css2.iter().any(|s| s.content.contains("color")));

    // 3. Status overlay renders "how to change" hints on every tab and supports p/m/t/e hotkeys.
    let root = std::env::temp_dir().join(format!("entropy-tui-status-hints-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_status");
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    // Enable auto-LSP so Tab 4 shows "active (auto-detect)" instead of "active (0 configured)".
    let _ = state.handle_slash_command("/check lsp");

    let mut term = Terminal::new(TestBackend::new(120, 34)).unwrap();
    let tab_expectations = [
        (0usize, &["/provider", "/model", "/think", "/theme", "/config edit"][..]),
        (1, &["/compact", "[compaction]", "--context"][..]),
        (2, &["/approvals", "/sandbox", "sandbox_writable_paths", "[permissions]"][..]),
        (3, &["/web-search", "--web-fetch", "active (auto-detect)", "/check", "[[tools]]"][..]),
    ];
    for (tab, expected) in tab_expectations {
        state.overlay = Some(Overlay::Status { tab, scroll: 0 });
        term.draw(|f| draw(f, &state)).unwrap();
        let screen = render_buf_text(term.backend().buffer());
        for needle in expected {
            assert!(
                screen.contains(needle),
                "Status tab {tab} missing change hint `{needle}`:\n{screen}"
            );
        }
    }

    // Quick-jump hotkeys inside Status: `t` -> Themes (with Live Sample preview), `p` -> Providers, `e` -> EditConfig.
    let (tx, _rx) = mpsc::unbounded_channel();
    state.overlay = Some(Overlay::Status { tab: 0, scroll: 0 });
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Themes { .. })));
    term.draw(|f| draw(f, &state)).unwrap();
    let theme_screen = render_buf_text(term.backend().buffer());
    assert!(
        theme_screen.contains("Live Sample")
            && theme_screen.contains("Nord Frost")
            && theme_screen.contains("Rosé Pine"),
        "theme picker missing live sample or new presets:\n{theme_screen}"
    );
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);

    state.overlay = Some(Overlay::Status { tab: 0, scroll: 0 });
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Providers { .. })));

    state.overlay = Some(Overlay::Status { tab: 0, scroll: 0 });
    let eff = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), &tx);
    assert!(matches!(eff, crate::input::LoopEffect::EditConfig));
    assert!(state.overlay.is_none());

    // Modified Ctrl/Alt chords inside Status must not trigger single-letter shortcuts.
    state.overlay = Some(Overlay::Status { tab: 0, scroll: 0 });
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('l'), KeyModifiers::CONTROL), &tx);
    assert!(matches!(state.overlay, Some(Overlay::Status { tab: 0, .. })));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn incremental_streaming_markdown_cache_matches_full_render_across_blocks() {
    let sample = "# Summary\n\n\
Here is **bold** and `code` in a paragraph.\n\n\
```rust\n\
/* multi-line\n\
   comment */ let x = 42;\n\
fn demo() -> usize { x }\n\
```\n\n\
| Tool | Status |\n\
| --- | --- |\n\
| read | ok |\n\
| edit | done |\n\n\
- First item\n\
- Second item\n";

    let viewport_w = 64usize;
    let body_w = viewport_w.saturating_sub(3).max(16);
    let theme_gen = super::theme_generation();
    let mut cache = crate::state::StreamingRenderCache::default();

    // Feed sample in uneven chunks simulating real SSE streaming tokens.
    let mut pos = 0usize;
    let mut saw_prefix_commit = false;
    while pos < sample.len() {
        let step = ((pos % 7) + 3).min(sample.len() - pos);
        let mut next = pos + step;
        while next < sample.len() && !sample.is_char_boundary(next) {
            next += 1;
        }
        let partial = &sample[..next];
        super::transcript::update_streaming_content_cache(&mut cache, partial, viewport_w, theme_gen);
        if cache.prefix_bytes > 0 {
            saw_prefix_commit = true;
        }

        // Compare incremental `prefix_lines + tail_lines` against full `render_markdown_rows`.
        let inc_text: Vec<String> = cache
            .prefix_lines
            .iter()
            .chain(cache.tail_lines.iter())
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect();
        let full_rows = super::transcript::render_markdown_rows(partial, body_w);
        let full_text: Vec<String> = full_rows
            .into_iter()
            .map(|row| {
                let mut s = String::from("  ");
                for sp in row {
                    s.push_str(sp.content.as_ref());
                }
                s
            })
            .collect();
        assert_eq!(
            inc_text, full_text,
            "incremental streaming markdown diverged from full render at byte {next}"
        );
        pos = next;
    }
    assert!(saw_prefix_commit, "expected completed lines to commit into prefix_lines");
}

#[test]
fn reasoning_and_tool_runs_have_distinct_stylistic_separation() {
    let root = std::env::temp_dir().join(format!("entropy-tui-sep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p_sep");
    chat.messages.push(json!({ "role": "user", "content": "Inspect and patch lib.rs" }));
    chat.messages.push(json!({
        "role": "assistant",
        "reasoning": "First I will inspect src/lib.rs and then apply the fix.",
        "content": "",
        "tool_calls": [
            {
                "id": "c_read",
                "type": "function",
                "function": { "name": "read", "arguments": "{\"path\":\"src/lib.rs\"}" }
            },
            {
                "id": "c_edit",
                "type": "function",
                "function": { "name": "edit", "arguments": "{\"path\":\"src/lib.rs\"}" }
            }
        ]
    }));
    chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "c_read",
        "content": "[src/lib.rs: lines 1-20 of 20]\nfn main() {}"
    }));
    chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "c_edit",
        "content": "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new"
    }));
    chat.messages.push(json!({
        "role": "assistant",
        "content": "Applied the patch cleanly."
    }));

    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    // Exercises per-call tool cards, so opt out of the grouped activity-row default.
    state.group_tool_activity = false;

    // Theme separates reasoning vs tool color tokens on truecolor dark theme.
    let dark = theme::Theme::dark_truecolor();
    assert_ne!(dark.think_border, dark.tool_border);
    assert_ne!(dark.think_bg, dark.tool_bg);
    assert_ne!(dark.think_fg, dark.tool_accent);

    let mut term = Terminal::new(TestBackend::new(100, 38)).unwrap();

    // 1. Collapsed reasoning uses quiet dotted violet rail (`┊ ✦ Thought`), compact read uses
    //    solid tool track (`┃ ✓ read`), and edit uses framed tool card (`╭─ ✓  edit ` / `╰─`).
    state.show_thinking = false;
    term.draw(|f| draw(f, &state)).unwrap();
    let collapsed_screen = render_buf_text(term.backend().buffer());
    assert!(
        collapsed_screen.contains("┊ ✦ Thought"),
        "expected collapsed dotted reasoning indicator:\n{collapsed_screen}"
    );
    assert!(
        collapsed_screen.contains("┃ ✓ read"),
        "expected solid rail for compact read tool:\n{collapsed_screen}"
    );
    assert!(
        collapsed_screen.contains("╭─ ✓  edit ") && collapsed_screen.contains("╰─"),
        "expected framed tool card for edit:\n{collapsed_screen}"
    );

    // 2. Expanded reasoning renders dotted frame (`╭┄ ✦ Thought` / `┊ ` / `╰┄`) clearly distinct
    //    from solid tool cards.
    state.show_thinking = true;
    term.draw(|f| draw(f, &state)).unwrap();
    let expanded_screen = render_buf_text(term.backend().buffer());
    assert!(
        expanded_screen.contains("╭┄ ✦ Thought")
            && expanded_screen.contains("┊ First I will inspect")
            && expanded_screen.contains("╰┄"),
        "expected dotted framed reasoning block when expanded:\n{expanded_screen}"
    );

    // 3. Live streaming reasoning & live streaming tool output both render cleanly and cache.
    state.busy = true;
    state.streaming_reasoning = "Step 1: analyze\nStep 2: verify".into();
    term.draw(|f| draw(f, &state)).unwrap();
    let live_think_screen = render_buf_text(term.backend().buffer());
    assert!(
        live_think_screen.contains("╭┄") && live_think_screen.contains("Thinking…"),
        "expected live streaming reasoning frame:\n{live_think_screen}"
    );
    assert!(
        !state.transcript_cache.borrow().streaming_thinking.prefix_lines.is_empty(),
        "expected completed reasoning line to cache into prefix_lines"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn launch_screen_animates_across_ticks_and_caches_diff_and_cow_sanitizer() {
    use std::borrow::Cow;

    // 1. Zero-allocation sanitizer fast-path borrows clean strings and allocates only when dirty.
    assert!(matches!(sanitize_terminal_text_cow("hello world 123"), Cow::Borrowed("hello world 123")));
    assert!(matches!(sanitize_terminal_text_cow("\x1b[31mred\x1b[0m"), Cow::Owned(ref s) if s == "red"));

    // 2. Launch screen animates smoothly across ticks while preserving canonical crest at tick 0.
    let root = std::env::temp_dir().join(format!("entropy-tui-anim-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_anim");
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: Vec::new(),
        source_label: "llama-server".into(),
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
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    let mut term = Terminal::new(TestBackend::new(100, 28)).unwrap();
    state.tick = 0;
    term.draw(|f| draw(f, &state)).unwrap();
    let frame0 = render_buf_text(term.backend().buffer());
    assert!(
        frame0.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && frame0.contains("order")
            && frame0.contains("─━◈━─"),
        "expected centered resting rule pulse `─━◈━─` and order label on tick 0:\n{frame0}"
    );
    // Verify the resting `◆ order` label is horizontally centered beneath `◈`.
    let rule_col = frame0
        .lines()
        .find_map(|l| l.find('◈').map(|b| l[..b].chars().count()))
        .expect("expected rule pulse glyph `◈`");
    let order_col = frame0
        .lines()
        .find_map(|l| l.find("◆ order").map(|b| l[..b].chars().count() + 3))
        .expect("expected `◆ order` phase label");
    assert!(
        rule_col.abs_diff(order_col) <= 2,
        "expected `◆ order` (center col {order_col}) to align beneath `◈` (col {rule_col}):\n{frame0}"
    );

    state.tick = 76;
    term.draw(|f| draw(f, &state)).unwrap();
    let frame76 = render_buf_text(term.backend().buffer());
    assert!(
        frame76.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && frame76.contains("dispersion"),
        "expected 3D Braille animation to transition into dispersion phase on tick 76:\n{frame76}"
    );
    assert_ne!(frame0, frame76, "launch screen should visibly animate across ticks");

    // 3. Diff overlay populates and reuses `diff_cache` across scroll frames.
    let diff_lines: Vec<String> = (0..120)
        .map(|i| format!("+let line_{i} = {i};"))
        .collect();
    state.open_diff_overlay("git diff".into(), diff_lines, false, None);
    term.draw(|f| draw(f, &state)).unwrap();
    let cached_len = state.diff_cache.borrow().rendered.len();
    assert_eq!(cached_len, 120);
    if let Some(Overlay::Diff { scroll, .. }) = &mut state.overlay {
        *scroll = 40;
    }
    term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.diff_cache.borrow().rendered.len(), 120);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn streaming_markdown_cache_does_not_prematurely_commit_gfm_table_on_unterminated_lines() {
    let table_doc = "| Col A | Col B |\n\
| --- | --- |\n\
| 1 | alpha |\n\
| 2 | beta |\n\n\
Done.\n";
    let viewport_w = 64usize;
    let body_w = viewport_w.saturating_sub(3).max(16);
    let theme_gen = super::theme_generation();
    let mut cache = crate::state::StreamingRenderCache::default();

    // Feed 1 byte at a time so we hit both an unterminated delimiter (`| Col A | Col B |\n|---`)
    // and an unterminated trailing table row (`...| 1 | alpha |\n| 2`).
    for end in 1..=table_doc.len() {
        let partial = &table_doc[..end];
        super::transcript::update_streaming_content_cache(&mut cache, partial, viewport_w, theme_gen);

        if partial == "| Col A | Col B |\n|---" {
            assert_eq!(
                cache.prefix_bytes, 0,
                "header row must not commit while delimiter line is unterminated"
            );
        }
        if partial == "| Col A | Col B |\n| --- | --- |\n| 1 | alpha |\n| 2" {
            assert_eq!(
                cache.prefix_bytes, 0,
                "open table must not commit while the following line is unterminated"
            );
        }

        let inc_text: Vec<String> = cache
            .prefix_lines
            .iter()
            .chain(cache.tail_lines.iter())
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect();
        let full_text: Vec<String> = super::transcript::render_markdown_rows(partial, body_w)
            .into_iter()
            .map(|row| {
                let mut s = String::from("  ");
                for sp in row {
                    s.push_str(sp.content.as_ref());
                }
                s
            })
            .collect();
        assert_eq!(
            inc_text, full_text,
            "streaming markdown cache diverged from full render at byte {end} ({partial:?})"
        );
    }

    assert!(
        cache.prefix_bytes > 0,
        "completed table followed by a terminated paragraph should commit to prefix_lines"
    );
    let joined: String = cache
        .prefix_lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("─┼─"), "expected rendered GFM table separator:\n{joined}");
}

#[test]
fn diff_overlay_cache_keys_on_overlay_id_and_clears_on_reset() {
    let root = std::env::temp_dir().join(format!("entropy-tui-diff-key-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p_diff_key");
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    let mut term = Terminal::new(TestBackend::new(100, 24)).unwrap();

    // Two distinct diffs with identical title, line count, first, middle (index 2), and last lines,
    // differing ONLY on index 1 (which previously collided under the 3-line sample hash).
    state.open_diff_overlay(
        "git diff".into(),
        vec![
            "diff --git a/x.rs b/x.rs".into(),
            "+OLD_LINE_ONE".into(),
            "+SHARED_MID".into(),
            "+SHARED_THREE".into(),
            "+SHARED_LAST".into(),
        ],
        false,
        None,
    );
    let first_id = match state.overlay {
        Some(Overlay::Diff { id, .. }) => id,
        _ => panic!("expected Overlay::Diff"),
    };
    term.draw(|f| draw(f, &state)).unwrap();
    let frame1 = render_buf_text(term.backend().buffer());
    assert!(frame1.contains("+OLD_LINE_ONE"), "{frame1}");
    assert_eq!(state.diff_cache.borrow().overlay_id, first_id);

    state.open_diff_overlay(
        "git diff".into(),
        vec![
            "diff --git a/x.rs b/x.rs".into(),
            "+NEW_LINE_ONE".into(),
            "+SHARED_MID".into(),
            "+SHARED_THREE".into(),
            "+SHARED_LAST".into(),
        ],
        false,
        None,
    );
    let second_id = match state.overlay {
        Some(Overlay::Diff { id, .. }) => id,
        _ => panic!("expected Overlay::Diff"),
    };
    assert_ne!(first_id, second_id);
    term.draw(|f| draw(f, &state)).unwrap();
    let frame2 = render_buf_text(term.backend().buffer());
    assert!(frame2.contains("+NEW_LINE_ONE"), "cache must miss on new overlay_id:\n{frame2}");
    assert!(!frame2.contains("+OLD_LINE_ONE"), "stale cached line leaked:\n{frame2}");
    assert_eq!(state.diff_cache.borrow().overlay_id, second_id);

    // `reset_transient_session_state` clears `diff_cache` memory and keys.
    state.reset_transient_session_state(false, false);
    let cache = state.diff_cache.borrow();
    assert!(cache.rendered.is_empty());
    assert_eq!(cache.overlay_id, 0);
    assert_eq!(cache.width, 0);
    assert_eq!(cache.theme_gen, 0);
    drop(cache);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn transcript_search_cache_tracks_rolling_live_tool_output_and_close_reopen() {
    let root = std::env::temp_dir().join(format!("entropy-tui-search-roll-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p_search_roll");
    chat.messages.push(json!({ "role": "user", "content": "Run noisy command" }));
    chat.messages.push(json!({
        "role": "assistant",
        "content": "Running command now.",
        "tool_calls": [{
            "id": "call_roll",
            "type": "function",
            "function": { "name": "bash", "arguments": "{\"command\":\"yes\"}" }
        }]
    }));
    let chat_id = chat.id.clone();
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    state.busy = true;

    // 1. Saturate `live_tool_outputs` past its 16 KiB rolling cap with 64-byte lines.
    let filler_line = format!("{}\n", "a".repeat(63));
    assert_eq!(filler_line.len(), 64);
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: 0,
        event: entropy::HarnessEvent::ToolOutput {
            chat: chat_id.clone(),
            call: "call_roll".into(),
            chunk: filler_line.repeat(260),
        },
    });
    assert_eq!(state.live_tool_outputs["call_roll"].len(), 16_384);

    let mut term = Terminal::new(TestBackend::new(100, 26)).unwrap();
    state.open_transcript_search();
    if let Some(s) = state.transcript_search.as_mut() {
        s.query = "sentinel_needle".into();
    }
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(state.transcript_search_matches.borrow().is_empty());

    // Push another 64-byte line containing `sentinel_needle`: byte length stays capped at 16_384
    // and visible tail line count stays identical, so only `live_tool_output_gen` invalidates cache.
    let needle_line = format!("sentinel_needle_{}\n", "b".repeat(47));
    assert_eq!(needle_line.len(), 64);
    let gen_before = state.live_tool_output_gen;
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: 0,
        event: entropy::HarnessEvent::ToolOutput {
            chat: chat_id,
            call: "call_roll".into(),
            chunk: needle_line,
        },
    });
    assert_eq!(state.live_tool_outputs["call_roll"].len(), 16_384);
    assert_ne!(state.live_tool_output_gen, gen_before);

    term.draw(|f| draw(f, &state)).unwrap();
    assert!(
        !state.transcript_search_matches.borrow().is_empty(),
        "search cache must recompute when live tool output rolls past 16 KiB"
    );

    // 2. Closing search and immediately reopening with the same query WITHOUT an intermediate draw
    // must still recompute and repopulate `state.transcript_search_matches`.
    state.close_transcript_search();
    assert!(state.transcript_search_matches.borrow().is_empty());
    assert!(state.transcript_cache.borrow().search.query_lower.is_empty());
    assert!(state.transcript_cache.borrow().search.layout_key.is_none());

    state.open_transcript_search();
    if let Some(s) = state.transcript_search.as_mut() {
        s.query = "sentinel_needle".into();
    }
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(
        !state.transcript_search_matches.borrow().is_empty(),
        "reopening search with the same query must repopulate transcript_search_matches"
    );

    let _ = std::fs::remove_dir_all(&root);
}

fn selection_test_state(tag: &str) -> (AppState, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!("entropy-tui-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new(tag);
    let conn = Connection::pending(&crate::connect::ConnectionSpec {
        model: Some("qwen3-coder".into()),
        context_window: Some(65_536),
        ..Default::default()
    });
    let state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    (state, root)
}

#[test]
fn transcript_mouse_selection_unwraps_soft_wrapped_bash_strips_gutters_and_highlights() {
    let (mut state, root) = selection_test_state("sel-unwrap");
    // Long bash command that will soft-wrap onto a `  ↳ ` continuation line on a 50-col terminal,
    // followed by a second bash command line inside the same code block.
    let long_cmd = "curl -fsSL https://example.com/install-script.sh | sh -s -- --yes";
    let second_cmd = "cargo test -p entropy-tui";
    state.chat.messages.push(json!({
        "role": "assistant",
        "content": format!("Run these commands:\n```bash\n{long_cmd}\n{second_cmd}\n```")
    }));

    let mut term = Terminal::new(TestBackend::new(50, 22)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();

    let vp = state.transcript_viewport.get();
    assert!(vp.width > 0 && vp.height > 0);
    let buf = term.backend().buffer();

    // Locate the first line of the wrapped bash command (`curl -fsSL ...`) and the `cargo test` line.
    let mut curl_row = None;
    let mut cont_row = None;
    let mut cargo_row = None;
    for r in vp.y..(vp.y + vp.height) {
        let mut row_txt = String::new();
        for c in vp.x..(vp.x + vp.width) {
            row_txt.push_str(buf.cell((c, r)).unwrap().symbol());
        }
        if row_txt.contains("curl -fsSL") {
            curl_row = Some(r);
        }
        if row_txt.contains("↳ ") {
            cont_row = Some(r);
        }
        if row_txt.contains("cargo test") {
            cargo_row = Some(r);
        }
    }
    let curl_row = curl_row.expect("expected curl line in rendered transcript");
    let cont_row = cont_row.expect("expected soft-wrapped `↳ ` continuation line");
    let cargo_row = cargo_row.expect("expected second command line");
    let scroll_top = state.transcript_scroll_top.get();
    let curl_line = scroll_top + (curl_row - vp.y) as usize;
    let cont_line = scroll_top + (cont_row - vp.y) as usize;
    let cargo_line = scroll_top + (cargo_row - vp.y) as usize;
    assert_eq!(cont_line, curl_line + 1);

    // 1. Multi-line selection across wrapped line + second line: unwraps `↳ ` and strips `│ `!
    let sel = crate::state::TranscriptSelection {
        anchor: crate::state::SelectionPoint { line: curl_line, col: 4 },
        head: crate::state::SelectionPoint { line: cargo_line, col: 40 },
        dragging: false,
        mode: crate::state::SelectionMode::Char,
    };
    let extracted = extract_transcript_selection(&state, sel).expect("selection text");
    assert_eq!(extracted, format!("{long_cmd}\n{second_cmd}"));

    // 2. Triple-click on the wrapped continuation row selects the ENTIRE unwrapped command!
    let (ls, le) = select_transcript_line(&state, cont_line).expect("line bounds");
    assert_eq!(ls.line, curl_line);
    assert_eq!(le.line, cont_line);
    let line_sel = crate::state::TranscriptSelection {
        anchor: ls,
        head: le,
        dragging: false,
        mode: crate::state::SelectionMode::Line(ls, le),
    };
    assert_eq!(
        extract_transcript_selection(&state, line_sel).as_deref(),
        Some(long_cmd)
    );

    // 3. Double-click on `entropy-tui` selects the full hyphenated CLI token.
    let (ws, we) = select_transcript_word(
        &state,
        crate::state::SelectionPoint { line: cargo_line, col: 20 },
    )
    .expect("word bounds");
    let word_sel = crate::state::TranscriptSelection {
        anchor: ws,
        head: we,
        dragging: false,
        mode: crate::state::SelectionMode::Word(ws, we),
    };
    assert_eq!(
        extract_transcript_selection(&state, word_sel).as_deref(),
        Some("entropy-tui")
    );

    // 4. Visual highlight renders `Modifier::REVERSED` on the selected cells without spilling into fill padding.
    state.transcript_selection = Some(word_sel);
    term.draw(|f| draw(f, &state)).unwrap();
    let buf2 = term.backend().buffer();
    let mut reversed_text = String::new();
    for c in vp.x..(vp.x + vp.width) {
        let cell = buf2.cell((c, cargo_row)).unwrap();
        if cell.modifier.contains(ratatui::style::Modifier::REVERSED) {
            reversed_text.push_str(cell.symbol());
        }
    }
    assert_eq!(reversed_text, "entropy-tui");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn copy_overlay_and_screen_selection_render_and_extract_cleanly() {
    let (mut state, root) = selection_test_state("copy-ovl");
    state.chat.messages.push(json!({
        "role": "assistant",
        "content": "Deploy with:\n```bash\ndocker compose up -d --build\n```"
    }));
    assert!(state.open_copy_overlay(None));

    let mut term = Terminal::new(TestBackend::new(96, 26)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let txt = render_buf_text(term.backend().buffer());
    assert!(txt.contains("Copy · Bash"), "{txt}");
    assert!(txt.contains("docker compose up -d --build"), "{txt}");
    assert!(txt.contains("Preview"), "{txt}");

    // Overlay screen-buffer selection highlights & extracts text cleanly.
    let buf = term.backend().buffer();
    let mut found_pos = None;
    for r in 0..buf.area.height {
        let mut row_s = String::new();
        for c in 0..buf.area.width {
            row_s.push_str(buf.cell((c, r)).unwrap().symbol());
        }
        if let Some(byte_idx) = row_s.find("docker compose") {
            let col = unicode_width::UnicodeWidthStr::width(&row_s[..byte_idx]);
            found_pos = Some((col as u16, r));
            break;
        }
    }
    let (x, y) = found_pos.expect("expected docker compose in Copy overlay");
    let screen_sel = crate::state::ScreenSelection {
        anchor: (x, y),
        head: (x + 14, y),
        dragging: false,
    };
    state.screen_selection = Some(screen_sel);
    term.draw(|f| draw(f, &state)).unwrap();
    let extracted = crate::ui::extract_screen_selection(term.backend().buffer(), screen_sel)
        .expect("screen selection text");
    assert_eq!(extracted, "docker compose");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn zero_size_resize_preserves_transcript_cache() {
    let (mut state, root) = selection_test_state("zero-resize");
    state.chat.messages.push(json!({ "role": "user", "content": "hello" }));
    state.chat.messages.push(json!({ "role": "assistant", "content": "world" }));

    let mut term = Terminal::new(TestBackend::new(90, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let key_before = state.transcript_cache.borrow().key;
    assert!(key_before.is_some());
    assert!(state.transcript_cache.borrow().rendered_messages[0].is_some());
    assert!(state.transcript_cache.borrow().rendered_messages[1].is_some());

    // Transient 0x0, 0x20, and 40x0 frames must short-circuit without clobbering TranscriptCache.
    for (w, h) in [(0, 0), (0, 20), (40, 0)] {
        let mut tiny = Terminal::new(TestBackend::new(w, h)).unwrap();
        tiny.draw(|f| draw(f, &state)).unwrap();
    }
    assert_eq!(state.transcript_cache.borrow().key, key_before);
    assert!(state.transcript_cache.borrow().rendered_messages[0].is_some());
    assert!(state.transcript_cache.borrow().rendered_messages[1].is_some());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn past_turn_dangling_tool_calls_are_cached_and_live_tool_bodies_reuse_cache() {
    let (mut state, root) = selection_test_state("dangling-cache");
    state.chat.messages.push(json!({ "role": "user", "content": "run tests" }));
    state.chat.messages.push(json!({
        "role": "assistant",
        "content": "Running cargo test now.",
        "tool_calls": [{
            "id": "call_interrupted",
            "type": "function",
            "function": { "name": "bash", "arguments": "{\"command\":\"cargo test\"}" }
        }]
    }));
    // Idle (`!state.busy`): dangling call from interrupted past turn must be cached as finalized!
    state.busy = false;
    let mut term = Terminal::new(TestBackend::new(90, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(
        state.transcript_cache.borrow().rendered_messages[1].is_some(),
        "dangling tool call while idle should be finalized in TranscriptCache"
    );

    // Resuming (`state.busy = true`) with live tool output invalidates the static slot, caches
    // the immutable Markdown prefix and wrapped live tool body, and reuses them across ticks.
    state.busy = true;
    state
        .live_tool_outputs
        .insert("call_interrupted".into(), "line 1\nline 2\nline 3\n".into());
    state.live_tool_output_gen = 1;
    term.draw(|f| draw(f, &state)).unwrap();
    {
        let cache = state.transcript_cache.borrow();
        assert!(cache.rendered_messages[1].is_none());
        assert!(
            cache.assistant_prefix_cache.contains_key(&1),
            "immutable assistant prefix should be cached separately from pending tool calls"
        );
        let body = cache
            .live_tool_bodies
            .get("call_interrupted")
            .expect("live tool body should be cached");
        assert_eq!(body.output_gen, 1);
        assert!(!body.lines.is_empty());
    }

    // Advance spinner tick without changing output_gen: body cache stays valid & output renders.
    state.tick += 1;
    term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(
        state
            .transcript_cache
            .borrow()
            .live_tool_bodies
            .get("call_interrupted")
            .unwrap()
            .output_gen,
        1
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn inline_markdown_is_linear_time_on_many_unclosed_delimiters() {
    let pathological = format!(
        "{}{}{}{}{}",
        "_a ".repeat(4_000),
        "*b ".repeat(4_000),
        "**c ".repeat(2_000),
        "~~d ".repeat(2_000),
        "` ".repeat(2_000),
    );
    let started = std::time::Instant::now();
    let spans = super::transcript::parse_inline_spans_with_base(
        &pathological,
        ratatui::style::Style::default(),
    );
    let elapsed = started.elapsed();
    assert!(!spans.is_empty());
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "inline markdown parser took {elapsed:?} on pathological unclosed delimiters (should be O(L))"
    );

    // Mixed valid and unclosed spans still render accurately.
    let mixed = super::transcript::parse_inline_spans_with_base(
        "plain **bold** and _italic_ and `code *not_italic*` plus _unclosed and **unclosed",
        ratatui::style::Style::default(),
    );
    assert!(mixed.iter().any(|s| s.content == "bold" && s.style.add_modifier.contains(ratatui::style::Modifier::BOLD)));
    assert!(mixed.iter().any(|s| s.content == "italic" && s.style.add_modifier.contains(ratatui::style::Modifier::ITALIC)));
    assert!(mixed.iter().any(|s| s.content == "code *not_italic*"));
}

#[test]
fn streaming_cache_gen_epoch_o1_hit_and_odelta_append() {
    let mut cache = crate::state::StreamingRenderCache::default();
    let width = 64;
    let theme_gen = super::theme_generation();

    // Initial render at (gen=1, epoch=1).
    let s1 = "First line\nSecond ";
    super::transcript::update_streaming_content_cache_versioned(&mut cache, s1, 1, 1, width, theme_gen);
    assert_eq!(cache.content_gen, 1);
    assert_eq!(cache.content_epoch, 1);
    assert_eq!(cache.synced_bytes, s1.len());
    assert_eq!(cache.prefix_lines.len(), 1);
    assert_eq!(cache.tail_lines.len(), 1);

    // Same (gen=1, epoch=1) -> O(1) cache hit preserves exact lines without reparsing.
    let prefix_ptr = cache.prefix_lines.as_ptr();
    let tail_ptr = cache.tail_lines.as_ptr();
    super::transcript::update_streaming_content_cache_versioned(&mut cache, s1, 1, 1, width, theme_gen);
    assert_eq!(cache.prefix_lines.as_ptr(), prefix_ptr);
    assert_eq!(cache.tail_lines.as_ptr(), tail_ptr);

    // Append at (gen=2, epoch=1) -> O(delta) append commits second line into prefix_lines.
    let s2 = "First line\nSecond line\nThird";
    super::transcript::update_streaming_content_cache_versioned(&mut cache, s2, 2, 1, width, theme_gen);
    assert_eq!(cache.content_gen, 2);
    assert_eq!(cache.content_epoch, 1);
    assert_eq!(cache.synced_bytes, s2.len());
    assert_eq!(cache.prefix_lines.len(), 2);
    assert_eq!(cache.tail_lines.len(), 1);

    // Epoch bump (gen=3, epoch=2) resets cache cleanly.
    let s3 = "Reset content";
    super::transcript::update_streaming_content_cache_versioned(&mut cache, s3, 3, 2, width, theme_gen);
    assert_eq!(cache.content_epoch, 2);
    assert_eq!(cache.prefix_lines.len(), 0);
    assert_eq!(cache.tail_lines.len(), 1);

    // Streaming thinking cache: O(1) hit and O(delta) char_count update.
    let mut tcache = crate::state::StreamingThinkingCache::default();
    let r1 = "Step 1\nStep ";
    super::transcript::update_streaming_thinking_cache_versioned(
        &mut tcache, r1, 1, 1, true, width, theme_gen,
    );
    assert_eq!(tcache.char_count, r1.chars().count());
    assert_eq!(tcache.prefix_lines.len(), 1);
    let r2 = "Step 1\nStep 2\nStep 3";
    super::transcript::update_streaming_thinking_cache_versioned(
        &mut tcache, r2, 2, 1, true, width, theme_gen,
    );
    assert_eq!(tcache.char_count, r2.chars().count());
    assert_eq!(tcache.prefix_lines.len(), 2);
    assert_eq!(tcache.tail_lines.len(), 1);
}

#[test]
fn grapheme_truncate_and_exact_small_width_wrap() {
    use unicode_width::UnicodeWidthStr as _;

    // Grapheme-aware truncation never splits ZWJ emoji (`👨‍👩‍👧‍👦`) or combining mark (`e\u{0301}`).
    let trunc = super::format::truncate_display("a👨‍👩‍👧‍👦b", 3);
    assert!(trunc.width() <= 3, "width {}: {trunc:?}", trunc.width());
    assert_eq!(trunc, "a…");
    assert_eq!(super::format::truncate_display("e\u{0301}x", 2), "e\u{0301}x");
    assert_eq!(super::format::truncate_display("e\u{0301}xyz", 2), "e\u{0301}…");

    // `wrap_plain_exact` honors widths < 8 (matching Paragraph::wrap on narrow modals).
    let wrapped = super::format::wrap_plain_exact("abcdefgh", 4);
    assert_eq!(wrapped, vec!["abcd", "efgh"]);

    // A word ending exactly at the margin stays on the line; its trailing space is not counted.
    assert_eq!(super::format::wrap_plain_exact("ab cde f", 6), vec!["ab cde", "f"]);

    // Indentation followed by an overflowing token must not emit a blank first row.
    let long = "x".repeat(30);
    assert_eq!(
        super::format::wrap_plain_exact(&format!("        {long}"), 36),
        vec![long.clone()]
    );
    let longer = "y".repeat(50);
    let rows = super::format::wrap_plain_exact(&format!("    {longer}"), 36);
    assert!(rows.iter().all(|r| !r.is_empty()), "{rows:?}");
    assert_eq!(rows.concat(), longer);

    // Diff wrapping never splits inside leading indentation (blank or marker-only rows).
    let token = "x".repeat(40);
    let ctx = super::markdown::wrap_with_continuation_prefix(&format!(" {token}"), 36, "↳ ");
    assert!(ctx[0].starts_with(" x"), "{ctx:?}");
    assert!(ctx.iter().all(|r| r.trim_start_matches("↳ ").trim() != ""), "{ctx:?}");
    let add = super::markdown::wrap_with_continuation_prefix(&format!("+    {token}"), 36, "↳ ");
    assert!(add[0].starts_with("+    x"), "{add:?}");
    assert_eq!(add.concat().replace("↳ ", "").replace(' ', ""), format!("+{token}"));
    // Ordinary word breaks still apply after real text.
    let prose = super::markdown::wrap_with_continuation_prefix(
        "+    let value = some_function_call(argument_one, argument_two);",
        36,
        "↳ ",
    );
    assert_eq!(prose[0], "+    let value =", "{prose:?}");

    // Token formatting picks the bucket after rounding.
    assert_eq!(super::format::fmt_tokens_detailed(9_994), "9.99k");
    assert_eq!(super::format::fmt_tokens_detailed(9_999), "10.0k");
    assert_eq!(super::format::fmt_tokens_detailed(99_999), "100k");
    assert_eq!(super::format::fmt_tokens_detailed(999_999), "1.00M");
    assert_eq!(super::format::fmt_tokens_detailed(9_999_999), "10.0M");
    assert_eq!(super::format::fmt_tokens(999_999), "1.00M");
    assert_eq!(super::format::fmt_tokens(999_949), "999.9k");
}

#[test]
fn subagent_sidebar_on_wide_screen_narrow_pill_distinct_color_and_main_agent_activity() {
    use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

    let tmp = std::env::temp_dir().join(format!("entropy-tui-sub-ui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let store = entropy::ChatStore::at(&tmp);
    let mut chat = Chat::new("proj");
    chat.messages.push(json!({
        "role": "user",
        "content": "Build a small html game with sub-agents."
    }));
    chat.messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_sub_1",
            "type": "function",
            "function": {
                "name": "subagent",
                "arguments": r#"{"role":"game_engine_developer","prompt":"Implement game loop"}"#
            }
        }]
    }));
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "gemma-4".into(),
        context_window: 32_768,
        available_models: vec![ModelInfo::new("gemma-4", Some(32_768))],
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
    };
    let mut state = AppState::new(
        tmp.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    state.busy = true;
    state.turn_started_at = Some(std::time::Instant::now());
    state.subagent_order.push("sub_1".into());
    state.active_subagents.insert(
        "sub_1".into(),
        ActiveSubagent {
            id: "sub_1".into(),
            child_chat_id: None,
            role: "Game Engine Developer".into(),
            title: "Implement core game loop".into(),
            prompt: "Implement game loop".into(),
            model: "gemma-4".into(),
            status: "running".into(),
            started_at: Some(std::time::Instant::now()),
            elapsed_ms: 0,
            tokens: 1_200,
            last_usage: entropy::TokenUsage::default(),
            steps: vec![crate::state::SubagentStep {
                step_id: "step_1".into(),
                verb: "Write".into(),
                subject: "game.js".into(),
                status: "running".into(),
                output: String::new(),
            }],
            live_text: None,
            live_text_gen: 0,
            result: None,
            patch_path: None,
            patch_exists: false,
            patch_status: None,
            ..ActiveSubagent::default()
        },
    );

    // 1. Wide terminal (>= 110 cols): docks Sub-agents sidebar on the right and hides bottom pill.
    let mut wide_term = Terminal::new(TestBackend::new(130, 30)).unwrap();
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let wide_buf = wide_term.backend().buffer().clone();
    let wide_screen: String = (0..wide_buf.area.height)
        .map(|y| (0..wide_buf.area.width).map(|x| wide_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        wide_screen.contains("Sub-agents (1/1 active)"),
        "expected docked Sub-agents sidebar on wide terminal:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("Game Engine Developer") && wide_screen.contains("Write game.js"),
        "expected sub-agent card and active step in sidebar:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("waiting on 1 sub-agent"),
        "expected main-agent waiting indicator in header:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("waiting on sub-agent (Game Engine Developer)"),
        "expected main-agent waiting indicator in transcript:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("Steer Entropy (main)"),
        "expected explicit main-agent composer label:\n{wide_screen}"
    );
    assert_eq!(state.subagent_pill_rect.get().width, 0, "bottom pill should be hidden when sidebar is docked");
    assert!(state.subagent_sidebar_rect.get().width >= 32, "sidebar rect should be populated");

    // Clicking a sub-agent row in the docked sidebar opens its detail inspector directly.
    let (y0, _, idx) = state.subagent_sidebar_rows.borrow()[0];
    assert_eq!(idx, 0);
    let sb = state.subagent_sidebar_rect.get();
    let click = MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: sb.x + 2,
        row: y0,
        modifiers: KeyModifiers::NONE,
    };
    let eff = crate::input::handle_mouse_event(&mut state, click);
    assert!(matches!(eff, crate::input::MouseEffect::Redraw));
    assert!(matches!(
        state.overlay,
        Some(Overlay::Agents { selected: 0, detail: Some(_) })
    ));
    state.overlay = None;

    // 2. Narrow terminal (< 110 cols): shows compact sub-agent pill in purple (`c_branch`) distinct
    //    from the teal (`c_accent`) composer, and clearly marks composer for main Entropy agent.
    let mut narrow_term = Terminal::new(TestBackend::new(96, 30)).unwrap();
    narrow_term.draw(|f| draw(f, &state)).unwrap();
    let narrow_buf = narrow_term.backend().buffer().clone();
    let narrow_screen: String = (0..narrow_buf.area.height)
        .map(|y| (0..narrow_buf.area.width).map(|x| narrow_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        narrow_screen.contains("1 sub-agent") && narrow_screen.contains("Ctrl+A /agents"),
        "expected compact sub-agent pill on narrow terminal:\n{narrow_screen}"
    );
    assert!(
        narrow_screen.contains("Steer Entropy (main)"),
        "expected explicit main-agent composer title on narrow terminal:\n{narrow_screen}"
    );
    assert_eq!(state.subagent_sidebar_rect.get().width, 0);
    let pill = state.subagent_pill_rect.get();
    assert!(pill.width > 0 && pill.height == 1);
    // Verify the sub-agent badge uses a distinct color from the composer border directly below it
    // (comparing within the same rendered buffer so parallel theme tests cannot race).
    let badge_bg = narrow_buf[(pill.x + 2, pill.y)].bg;
    let composer_border_fg = narrow_buf[(pill.x, pill.y + 1)].fg;
    assert_ne!(
        badge_bg, composer_border_fg,
        "sub-agent badge color should differ from the composer border color"
    );

    // 3. When the main agent is also executing a bash command alongside a running sub-agent,
    //    `main_agent_activity()` reports running a command rather than just waiting.
    state.chat.messages.last_mut().unwrap()["tool_calls"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "call_bash_2",
            "type": "function",
            "function": { "name": "bash", "arguments": r#"{"command":"ls"}"# }
        }));
    let act = state.main_agent_activity().unwrap();
    assert_eq!(
        act,
        crate::state::MainAgentActivity::RunningTool {
            label: "running command".into(),
            running_subagents: 1,
        }
    );
    assert_eq!(
        act.header_label().as_deref(),
        Some("running command · 1 sub-agent")
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn context_overlay_renders_stacked_bar_breakdown_and_goal_header_badge() {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use serde_json::json;

    let tmp = std::env::temp_dir().join(format!(
        "entropy-ctx-overlay-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let store = entropy::ChatStore::at(tmp.join("chats"));
    let conn = crate::connect::Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "gemma-4-12b-it".into(),
        context_window: 131_072,
        available_models: vec![ModelInfo::new("gemma-4-12b-it", Some(131_072))],
        source_label: "Agent Superviser".into(),
        profile: None,
        provider: Some("superviser".into()),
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
    let mut state = AppState::new(
        tmp.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        entropy::Chat::new("ctx-demo"),
    );
    state.chat.goal = Some("Complete full migration and verify tests".into());
    state.chat.messages.push(json!({"role": "user", "content": "Check context usage"}));
    state.chat.messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "t1",
            "type": "function",
            "function": { "name": "read", "arguments": "{\"path\":\"src/main.rs\"}" }
        }]
    }));
    state.chat.messages.push(json!({
        "role": "tool",
        "tool_call_id": "t1",
        "content": "src/main.rs: 120 lines"
    }));
    let _ = state.handle_slash_command("/context");
    assert!(matches!(state.overlay, Some(Overlay::Context { .. })));

    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    for needle in [
        "GOAL",
        "Context",
        "auto-compact at",
        "System prompt",
        "Tool definitions",
        "Skills",
        "Conversation",
        "Tool outputs",
        "Free space",
        "Compaction buffer",
        "Esc close",
    ] {
        assert!(
            screen.contains(needle),
            "expected `{needle}` in rendered /context overlay:\n{screen}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn slash_popup_and_list_overlays_center_selection_with_context_above_and_below() {
    // 1. Unit checks for centered_scroll_window across edges and mid-list.
    assert_eq!(centered_scroll_window(0, 0, 9), (0, 0));
    assert_eq!(centered_scroll_window(47, 0, 9), (0, 9));
    assert_eq!(centered_scroll_window(47, 3, 9), (0, 9));
    assert_eq!(centered_scroll_window(47, 4, 9), (0, 9));
    assert_eq!(centered_scroll_window(47, 5, 9), (1, 10));
    assert_eq!(centered_scroll_window(47, 32, 9), (28, 37)); // 4 above (28..32), 4 below (33..37)
    assert_eq!(centered_scroll_window(47, 46, 9), (38, 47)); // clamped cleanly at bottom
    assert_eq!(centered_scroll_window(5, 3, 9), (0, 5));     // shorter than window

    // 2. End-to-end render of `/` popup at mid-list selection shows items both above and below.
    let tmp = std::env::temp_dir().join(format!("entropy-tui-slash-center-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let store = ChatStore::at(tmp.join("chats"));
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: Vec::new(),
        source_label: "llama-server".into(),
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
    let mut state = AppState::new(
        tmp.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        entropy::Chat::new("slash-center"),
    );
    state.composer.text = "/".into();
    state.composer.cursor = 1;
    let suggestions = state.slash_suggestions();
    assert!(suggestions.len() > 20, "expected plenty of slash commands");
    let mid = suggestions.len() / 2;
    state.slash_selected = mid;

    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    let rows: Vec<&str> = screen.lines().collect();
    let sel_row = rows
        .iter()
        .position(|line| line.contains("▸ ") && line.contains(&suggestions[mid].label))
        .unwrap_or_else(|| panic!("selected slash command not rendered:\n{screen}"));
    let prev_row = rows
        .iter()
        .position(|line| line.contains(&suggestions[mid - 1].label))
        .unwrap_or_else(|| panic!("command above selection not rendered:\n{screen}"));
    let next_row = rows
        .iter()
        .position(|line| line.contains(&suggestions[mid + 1].label))
        .unwrap_or_else(|| panic!("command below selection not rendered:\n{screen}"));
    let next3_row = rows
        .iter()
        .position(|line| line.contains(&suggestions[mid + 3].label))
        .unwrap_or_else(|| panic!("command 3 rows below selection not rendered:\n{screen}"));
    assert!(prev_row < sel_row && sel_row < next_row && next_row < next3_row);

    // 3. Scrollable list overlay (`Overlay::Models`) also keeps items visible below selection.
    let models: Vec<entropy::ModelInfo> = (0..30)
        .map(|i| entropy::ModelInfo::new(format!("model-{i:02}"), Some(32_768)))
        .collect();
    state.overlay = Some(Overlay::Models {
        items: models,
        filter: String::new(),
        selected: 15,
        loading: false,
        error: None,
    });
    term.draw(|f| draw(f, &state)).unwrap();
    let modal_screen = render_buf_text(term.backend().buffer());
    assert!(
        modal_screen
            .lines()
            .any(|line| line.contains("▸") && line.contains("model-15")),
        "{modal_screen}"
    );
    assert!(modal_screen.contains("model-13"), "expected models above selection:\n{modal_screen}");
    assert!(modal_screen.contains("model-17"), "expected models below selection:\n{modal_screen}");

    // 4. `/width` defaults to 120 cols on wide terminals, supports custom caps, `/width off` (full),
    //    and `/width auto` (reset to default).
    state.overlay = None;
    let mut wide_term = Terminal::new(TestBackend::new(160, 30)).unwrap();
    wide_term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.composer_width.get(), 118); // default 120 - 2 borders
    let _ = state.handle_slash_command("/width 80");
    assert_eq!(state.config.max_conversation_width, Some(80));
    wide_term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.composer_width.get(), 78); // 80 - 2 borders
    let _ = state.handle_slash_command("/width off");
    assert_eq!(state.config.max_conversation_width, Some(0));
    wide_term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.composer_width.get(), 158); // full 160 - 2 borders
    let _ = state.handle_slash_command("/width auto");
    assert_eq!(state.config.max_conversation_width, None);

    // 5. System prompt includes the active model identifier.
    let mut pcfg = entropy::PromptConfig::local("demo", tmp.clone(), "bash");
    pcfg.model = Some("qwen4-35b-a3b".into());
    assert!(entropy::prompt::build(&pcfg).contains("Model: qwen4-35b-a3b"));

    // 6. Minimal context confirmation modal and active header/composer badges render cleanly.
    let _ = state.handle_slash_command("/minimal on");
    assert!(matches!(state.overlay, Some(Overlay::MinimalConfirm)));
    let mut modal_term = Terminal::new(TestBackend::new(110, 32)).unwrap();
    modal_term.draw(|f| draw(f, &state)).unwrap();
    let warn_screen = render_buf_text(modal_term.backend().buffer());
    assert!(warn_screen.contains("Minimal Context Mode"), "{warn_screen}");
    assert!(warn_screen.contains("Security Warning"), "{warn_screen}");
    assert!(warn_screen.contains("Enable + OS sandbox"), "{warn_screen}");

    state.overlay = None;
    state.enable_minimal_context(false);
    modal_term.draw(|f| draw(f, &state)).unwrap();
    let active_screen = render_buf_text(modal_term.backend().buffer());
    assert!(active_screen.contains("MINIMAL"), "{active_screen}");
    assert!(active_screen.contains("Minimal (bash-only"), "{active_screen}");

    // `/status` Tab 4 must reflect minimal context mode accurately.
    state.overlay = Some(Overlay::Status { tab: 3, scroll: 0 });
    modal_term.draw(|f| draw(f, &state)).unwrap();
    let status_tab4 = render_buf_text(modal_term.backend().buffer());
    assert!(
        status_tab4.contains("bash (minimal context mode)"),
        "expected minimal tools label on /status Tab 4:\n{status_tab4}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn theme_only_invalidation_preserves_line_counts_and_renders_only_visible_messages() {
    let root = std::env::temp_dir().join(format!("entropy-tui-theme-opt-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("p1");
    for i in 0..20 {
        chat.messages.push(json!({
            "role": if i % 2 == 0 { "user" } else { "assistant" },
            "content": format!("Message #{i}\nLine two of message {i}\nLine three of message {i}")
        }));
    }
    let state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    let mut term = Terminal::new(TestBackend::new(90, 20)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();

    // Initial render caches all 20 line counts.
    {
        let cache = state.transcript_cache.borrow();
        assert_eq!(cache.cached_line_counts.len(), 20);
        assert!(cache.cached_line_counts.iter().all(Option::is_some));
    }

    // Switching theme bumps `theme_gen` without changing geometry: offscreen messages must stay
    // lazily evicted while only the bottom visible viewport messages are re-rendered.
    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_theme = active_theme_name();
    let other_theme = if prev_theme == "nord" { "catppuccin" } else { "nord" };
    assert!(set_theme_by_name(other_theme).is_ok());
    term.draw(|f| draw(f, &state)).unwrap();
    {
        let cache = state.transcript_cache.borrow();
        assert!(
            cache.cached_line_counts.iter().all(Option::is_some),
            "theme-only change must preserve all cached line counts"
        );
        let materialized = cache.rendered_messages.iter().filter(|m| m.is_some()).count();
        assert!(
            materialized < 10,
            "expected only visible messages materialized after theme switch, got {materialized}/20"
        );
        assert!(
            cache.rendered_messages[0].is_none(),
            "far-offscreen message 0 should remain unmaterialized after theme switch"
        );
    }
    let _ = set_theme_by_name(&prev_theme);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn streaming_search_scans_prefix_incrementally_across_deltas() {
    let root = std::env::temp_dir().join(format!("entropy-tui-stream-search-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );
    state.busy = true;
    state.set_streaming_delta(
        "alpha needle one\nbeta line\nstill streaming".into(),
        String::new(),
    );
    state.transcript_search = Some(crate::state::TranscriptSearch {
        query: "needle".into(),
        current: 0,
        pending_jump: std::cell::Cell::new(false),
    });
    let mut term = Terminal::new(TestBackend::new(90, 24)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let first_scanned = state.transcript_cache.borrow().search.streaming_content_prefix_scanned;
    assert!(first_scanned >= 2, "expected committed prefix lines scanned, got {first_scanned}");
    assert_eq!(state.transcript_search_matches.borrow().len(), 1);

    // Append more committed lines containing a second match; prefix scanner advances monotonically.
    state.set_streaming_delta(
        "alpha needle one\nbeta line\ngamma line\ndelta needle two\ntail".into(),
        String::new(),
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let second_scanned = state.transcript_cache.borrow().search.streaming_content_prefix_scanned;
    assert!(second_scanned > first_scanned, "{second_scanned} <= {first_scanned}");
    assert_eq!(state.transcript_search_matches.borrow().len(), 2);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn update_progress_strip_renders_percentage_bar_and_clears_on_finish() {
    let root = std::env::temp_dir().join(format!("entropy-tui-update-prog-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );
    state.update_in_progress = true;
    state.apply_event(crate::state::TuiEvent::UpdateProgress(
        entropy::UpdateProgress::Downloading {
            tag: "v0.14.0".into(),
            archive_name: "entropy.tar.gz".into(),
            downloaded_bytes: 5 * 1_048_576,
            total_bytes: Some(10 * 1_048_576),
        },
    ));
    let mut term = Terminal::new(TestBackend::new(110, 24)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let buf = term.backend().buffer();
    let screen: String = (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(screen.contains("v0.14.0"), "missing target tag: {screen}");
    assert!(screen.contains("50%"), "missing percentage: {screen}");
    assert!(screen.contains("Downloading"), "missing phase label: {screen}");

    state.apply_event(crate::state::TuiEvent::UpdateInstallFinished {
        result: Ok(entropy::UpdateOutcome::AlreadyUpToDate {
            current_version: "0.14.0".into(),
            latest_version: "0.14.0".into(),
            latest_tag: "v0.14.0".into(),
        }),
    });
    assert!(!state.update_in_progress);
    assert!(state.update_progress.is_none());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn subagent_detail_and_sidebar_show_context_meter_and_live_thinking() {
    let root = std::env::temp_dir().join(format!("entropy-tui-sub-ctx-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p1");
    let chat_id = chat.id.clone();
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Started {
            id: "sub_ctx".into(),
            parent_chat: chat_id,
            child_chat: None,
            role: "Game Developer".into(),
            title: "Build clicker game".into(),
            prompt: "Create clicker game in game.html".into(),
            model_label: "gemma-4-12b-it".into(),
        },
    ));
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Context {
            id: "sub_ctx".into(),
            context_tokens: 32_768,
            context_window: 131_072,
            estimated: true,
            max_tokens: Some(196_608),
            max_steps: 12,
            turn: 1,
            pruned_epochs: 1,
        },
    ));
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::LiveThinking {
            id: "sub_ctx".into(),
            text: "Designing responsive CSS layout for the counter button".into(),
        },
    ));

    // 1. Wide terminal sidebar shows ctx % and live thinking preview.
    let mut wide_term = Terminal::new(TestBackend::new(130, 30)).unwrap();
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let sidebar_screen = render_buf_text(wide_term.backend().buffer());
    assert!(
        sidebar_screen.contains("ctx 25%"),
        "sidebar should show sub-agent ctx %:\n{sidebar_screen}"
    );
    assert!(
        sidebar_screen.contains("✦ Designing"),
        "sidebar should show live thinking preview:\n{sidebar_screen}"
    );

    // 2. Detail modal shows dedicated Context meter, budget, pruned count, and Thinking section.
    state.overlay = Some(Overlay::Agents {
        selected: 0,
        detail: Some(crate::state::AgentDetailView {
            id: "sub_ctx".into(),
            scroll: 0,
            expanded_steps: std::collections::HashSet::new(),
            focused_step: 0,
            expand_all: false,
        }),
    });
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let detail_screen = render_buf_text(wide_term.backend().buffer());
    assert!(
        detail_screen.contains("Context:") && detail_screen.contains("25%"),
        "detail modal should show context bar and percentage:\n{detail_screen}"
    );
    assert!(
        detail_screen.contains("pruned ×1"),
        "detail modal should show pruned epochs:\n{detail_screen}"
    );
    assert!(
        detail_screen.contains("✦ Thinking") && detail_screen.contains("counter button"),
        "detail modal should render live thinking instead of blank void:\n{detail_screen}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn custom_theme_toml_round_trip_and_slug_validation() {
    use super::theme::{
        CustomThemeSpec, Theme, ThemeToken, delete_custom_theme_in, load_custom_themes_from_dir,
        parse_color, rgb_to_hsl, hsl_to_rgb, save_custom_theme_in, validate_custom_theme_slug,
        wcag_contrast_ratio,
    };

    assert!(validate_custom_theme_slug("ocean-mist").is_ok());
    assert!(validate_custom_theme_slug("dark").is_err(), "built-in names must be reserved");
    assert!(validate_custom_theme_slug("auto").is_err());
    assert!(validate_custom_theme_slug("../escape").is_err());
    assert!(validate_custom_theme_slug("").is_err());

    assert_eq!(parse_color("#4fd1c5"), Some(Color::Rgb(0x4f, 0xd1, 0xc5)));
    assert_eq!(parse_color("#0f8"), Some(Color::Rgb(0x00, 0xff, 0x88)));
    assert_eq!(parse_color("reset"), Some(Color::Reset));
    assert_eq!(parse_color("not-a-color"), None);

    let (h, s, l) = rgb_to_hsl(86, 196, 190);
    let (r, g, b) = hsl_to_rgb(h, s, l);
    assert!((i32::from(r) - 86).abs() <= 3);
    assert!((i32::from(g) - 196).abs() <= 3);
    assert!((i32::from(b) - 190).abs() <= 3);
    assert!(wcag_contrast_ratio((255, 255, 255), (0, 0, 0)) > 20.9);

    let dir = std::env::temp_dir().join(format!("entropy-custom-themes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut palette = Theme::tokyo_night();
    palette.set(ThemeToken::Accent, Color::Rgb(0x12, 0xAB, 0xCD));
    palette.set(ThemeToken::UserBg, Color::Reset);
    let spec = CustomThemeSpec {
        slug: "ocean-mist".into(),
        label: "Ocean Mist".into(),
        tagline: "Deep ocean teal".into(),
        extends: "tokyo".into(),
        palette,
    };
    let saved = save_custom_theme_in(&dir, &spec).unwrap();
    assert_eq!(saved.name, "ocean-mist");
    let loaded = load_custom_themes_from_dir(&dir);
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].label, "Ocean Mist");
    assert_eq!(loaded[0].palette.accent, Color::Rgb(0x12, 0xAB, 0xCD));
    assert_eq!(loaded[0].palette.user_bg, Color::Reset);
    assert_eq!(loaded[0].palette.syn_kw, Theme::tokyo_night().syn_kw);

    delete_custom_theme_in(&dir, "ocean-mist").unwrap();
    assert!(load_custom_themes_from_dir(&dir).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

static THEME_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn theme_editor_live_previews_edits_pastes_undoes_and_reverts_on_esc() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = super::active_theme_snapshot();
    let _ = super::set_theme_by_name("dark");

    let root = std::env::temp_dir().join(format!("entropy-tui-theme-ed-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );

    // `/theme new` opens the Theme Editor starting from active theme.
    let _ = state.handle_slash_command("/theme new");
    assert!(matches!(state.overlay, Some(Overlay::ThemeEditor(_))));

    // Render full split-pane editor modal & verify key sections appear.
    let mut term = Terminal::new(TestBackend::new(110, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(screen.contains("Theme Editor"), "{screen}");
    assert!(screen.contains("Live Preview"), "{screen}");
    assert!(screen.contains("Primary Accent"), "{screen}");

    // Paste `#FF55AA` directly while browsing -> live theme updates immediately.
    if let Some(Overlay::ThemeEditor(ref mut editor)) = state.overlay {
        assert!(editor.handle_paste("#FF55AA"));
        assert_eq!(super::theme().accent, Color::Rgb(0xFF, 0x55, 0xAA));
        assert!(editor.is_dirty());

        // `u` undoes back to dark preset accent.
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::NONE));
        assert_eq!(super::theme().accent, super::Theme::dark_truecolor().accent);

        // `]` adjusts active channel and marks dirty; `Esc` reverts cleanly.
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE));
        assert_ne!(super::theme().accent, super::Theme::dark_truecolor().accent);
        let outcome = editor.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(
            outcome,
            super::ThemeEditorOutcome::Cancel {
                return_to_picker: false
            }
        );
        assert_eq!(super::active_theme_name(), "dark");
        assert_eq!(super::theme().accent, super::Theme::dark_truecolor().accent);
    }

    super::apply_live_theme(prev.0, prev.1);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn theme_editor_and_parser_review_regressions() {
    use super::theme::{load_custom_themes_from_dir, parse_custom_theme_toml, validate_custom_theme_slug};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = super::active_theme_snapshot();
    let _ = super::set_theme_by_name("dark");

    // 1. Validation rejects reserved `/theme create` subcommand & Windows reserved device names.
    assert!(validate_custom_theme_slug("create").is_err());
    assert!(validate_custom_theme_slug("con").is_err());
    assert!(validate_custom_theme_slug("nul").is_err());

    // 2. TOML parser handles `[colors] # comment`, ignores `[metadata]` keys, sanitizes ANSI
    // escapes in `label`/`tagline`, and enforces `allows_reset` on non-resettable tokens.
    let parsed = parse_custom_theme_toml(
        "neon-test",
        concat!(
            "label = \"Neon\\u{001b}[31mLab\"\n",
            "tagline = \"Clean\\nLine\"\n",
            "extends = \"dark\"\n",
            "[colors] # inline comment on section header\n",
            "accent = \"#112233\"\n",
            "user_bg = \"reset\"\n",
            "ok = \"reset\"\n",
            "[metadata]\n",
            "label = \"SHOULD NOT OVERWRITE\"\n",
        ),
    )
    .unwrap();
    assert!(!parsed.label.contains('\x1b'));
    assert!(!parsed.label.contains("SHOULD NOT OVERWRITE"));
    assert_eq!(parsed.palette.accent, Color::Rgb(0x11, 0x22, 0x33));
    assert_eq!(parsed.palette.user_bg, Color::Reset);
    assert_ne!(parsed.palette.ok, Color::Reset);

    // 3. Non-canonical filenames (e.g. `MyTheme.toml`) are ignored by `load_custom_themes_from_dir`.
    let dir = std::env::temp_dir().join(format!("entropy-theme-canon-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("MyTheme.toml"), "label = \"Upper\"\n[colors]\naccent = \"#ABCDEF\"\n").unwrap();
    assert!(load_custom_themes_from_dir(&dir).is_empty());
    let _ = std::fs::remove_dir_all(&dir);

    // 4. Narrow terminal (28x14) SavePrompt renders cleanly without panicking.
    let root = std::env::temp_dir().join(format!("entropy-tui-theme-reg-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );
    let _ = state.handle_slash_command("/theme new");
    if let Some(Overlay::ThemeEditor(ref mut editor)) = state.overlay {
        // 5. HSL ±1 nudging on dark token `#181C24` (Surfaces -> Modal Surface Bg) does not wedge.
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE));
        let start_hsl = editor.current_hsl();
        for _ in 0..10 {
            let _ = editor.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        }
        assert_eq!(editor.current_hsl().0, (start_hsl.0 + 10) % 360);

        // 6. HexEdit Esc reverts live draft; Enter records a single undo step even across intermediate valid prefixes.
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE));
        let before = editor.draft.accent;
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('#'), KeyModifiers::NONE));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        for ch in "#F00".chars() {
            let _ = editor.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert_eq!(editor.draft.accent, Color::Rgb(0xFF, 0x00, 0x00));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(editor.draft.accent, before);

        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('#'), KeyModifiers::NONE));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        for ch in "#123456".chars() {
            let _ = editor.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(editor.draft.accent, Color::Rgb(0x12, 0x34, 0x56));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::NONE));
        assert_eq!(editor.draft.accent, before);

        // Open SavePrompt and trigger validation error on narrow 28x14 terminal.
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    }
    let mut narrow = Terminal::new(TestBackend::new(28, 14)).unwrap();
    narrow.draw(|f| draw(f, &state)).unwrap();

    // 7. Async `open_diff_overlay` reverts active ThemeEditor live preview instead of leaking it.
    if let Some(Overlay::ThemeEditor(ref mut editor)) = state.overlay {
        let _ = editor.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(editor.handle_paste("#AA11CC"));
        assert_eq!(super::theme().accent, Color::Rgb(0xAA, 0x11, 0xCC));
    }
    state.open_diff_overlay("Diff".into(), vec!["+hi".into()], false, None);
    assert_eq!(super::active_theme_name(), "dark");
    assert_eq!(super::theme().accent, super::Theme::dark_truecolor().accent);

    // 8. Sub-agent retry clears live buffers on estimated Context (same turn) and empty delta,
    // and `load_persisted_subagents` preserves completed sub-agent budget/turn/pruned telemetry.
    let parent_chat_id = state.chat.id.clone();
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Started {
            id: "sub_reg".into(),
            parent_chat: parent_chat_id.clone(),
            child_chat: None,
            role: "explorer".into(),
            title: "Inspect repo".into(),
            prompt: "inspect".into(),
            model_label: "local".into(),
        },
    ));
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Context {
            id: "sub_reg".into(),
            context_tokens: 12_000,
            context_window: 32_768,
            estimated: true,
            max_tokens: Some(80_000),
            max_steps: 20,
            turn: 1,
            pruned_epochs: 1,
        },
    ));
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::LiveThinking {
            id: "sub_reg".into(),
            text: "analyzing...".into(),
        },
    ));
    assert!(state.active_subagents["sub_reg"].live_thinking.is_some());

    // Empty delta (wire retry reset) clears live thinking and stream timer.
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::LiveThinking {
            id: "sub_reg".into(),
            text: String::new(),
        },
    ));
    assert!(state.active_subagents["sub_reg"].live_thinking.is_none());
    assert_eq!(state.active_subagents["sub_reg"].live_stream_chars, 0);

    // Overflow retry on the SAME turn (`turn: 1`, `estimated: true`) also clears live buffers.
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::LiveText {
            id: "sub_reg".into(),
            text: "partial".into(),
        },
    ));
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Context {
            id: "sub_reg".into(),
            context_tokens: 8_000,
            context_window: 32_768,
            estimated: true,
            max_tokens: Some(80_000),
            max_steps: 20,
            turn: 1,
            pruned_epochs: 2,
        },
    ));
    assert!(state.active_subagents["sub_reg"].live_text.is_none());
    assert_eq!(state.active_subagents["sub_reg"].pruned_epochs, 2);

    // Persisted child reload must preserve in-memory budget/step/turn/prune telemetry after completion.
    let mut child = Chat::new("p1");
    child.subagent = Some(entropy::SubagentMeta {
        parent_chat: parent_chat_id,
        call_id: "sub_reg".into(),
        role: "explorer".into(),
        mode: Some("read_only".into()),
        model: "local".into(),
        status: Some("done".into()),
        elapsed_ms: Some(1500),
        prompt_tokens: Some(9_000),
        completion_tokens: Some(500),
        total_tokens: Some(9_500),
        context_window: Some(32_768),
        last_context_tokens: Some(9_500),
        patch_path: None,
    });
    state.store.save(&mut child).unwrap();
    state.apply_event(crate::state::TuiEvent::Subagent(
        entropy::SubagentEvent::Completed {
            id: "sub_reg".into(),
            result: "done".into(),
            usage: None,
            child_chat: None,
            patch_path: None,
        },
    ));
    state.load_persisted_subagents();
    let reloaded = &state.active_subagents["sub_reg"];
    assert_eq!(reloaded.max_tokens, Some(80_000));
    assert_eq!(reloaded.max_steps, 20);
    assert_eq!(reloaded.turn, 1);
    assert_eq!(reloaded.pruned_epochs, 2);

    super::apply_live_theme(prev.0, prev.1);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn commands_sidebar_on_wide_screen_narrow_pill_stacked_and_expanded_overlay() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

    let tmp = std::env::temp_dir().join(format!(
        "entropy-tui-cmd-panel-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let store = entropy::ChatStore::at(&tmp);
    let chat = Chat::new("proj");
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "gemma-4".into(),
        context_window: 32_768,
        available_models: vec![ModelInfo::new("gemma-4", Some(32_768))],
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
    };
    let mut state = AppState::new(
        tmp.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    let chat_id = state.chat.id.clone();
    state.busy = true;

    let full_cmd = "cargo test --workspace \\\n  --all-targets -- --nocapture";
    let bash_args = json!({
        "command": full_cmd,
        "description": "Run workspace test suite",
        "cwd": "crates/entropy"
    })
    .to_string();

    // Emit assistant bash tool call.
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: 0,
        event: entropy::HarnessEvent::Message {
            chat: chat_id.clone(),
            message: json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_bash_1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": bash_args
                    }
                }]
            }),
        },
    });
    assert!(state.has_running_bash_commands());

    // While waiting for approval on this call, it must not show as actively running.
    state.apply_event(crate::state::TuiEvent::ApprovalPending {
        turn_id: 0,
        chat: chat_id.clone(),
        call: "call_bash_1".into(),
        name: "bash".into(),
        arguments: bash_args.clone(),
    });
    assert!(!state.has_running_bash_commands());
    state.pending_approval = None;
    assert!(state.has_running_bash_commands());

    // Stream live output chunks.
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: 0,
        event: entropy::HarnessEvent::ToolOutput {
            chat: chat_id.clone(),
            call: "call_bash_1".into(),
            chunk: "Compiling entropy v0.14.1\nrunning 42 tests\ntest alpha ... ok\ntest beta ... ok\n".into(),
        },
    });

    // 1. Wide terminal (>= 110 cols): docks Commands sidebar on the right and hides bottom pill.
    let mut wide_term = Terminal::new(TestBackend::new(130, 30)).unwrap();
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let wide_buf = wide_term.backend().buffer().clone();
    let wide_screen: String = (0..wide_buf.area.height)
        .map(|y| (0..wide_buf.area.width).map(|x| wide_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        wide_screen.contains("Commands (1 running)"),
        "expected docked Commands sidebar on wide terminal:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("Ctrl+B") && wide_screen.contains("cargo test --workspace"),
        "expected shortcut hint and command preview in sidebar:\n{wide_screen}"
    );
    assert!(
        wide_screen.contains("test beta ... ok"),
        "expected latest output tail in sidebar:\n{wide_screen}"
    );
    assert!(state.command_sidebar_rect.get().width >= 32);
    assert_eq!(state.command_pill_rect.get().width, 0);

    // 2. Clicking the docked Commands sidebar row opens expanded detail view directly.
    let (y0, _, clicked_id) = state.command_sidebar_rows.borrow()[0].clone();
    assert_eq!(clicked_id, "call_bash_1");
    let sb = state.command_sidebar_rect.get();
    let click = MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: sb.x + 2,
        row: y0,
        modifiers: KeyModifiers::NONE,
    };
    assert!(matches!(
        crate::input::handle_mouse_event(&mut state, click),
        crate::input::MouseEffect::Redraw
    ));
    assert!(matches!(
        state.overlay,
        Some(Overlay::Commands {
            detail: Some(crate::state::CommandDetailView { ref id, follow: true, .. }),
            ..
        }) if id == "call_bash_1"
    ));

    // Render expanded detail modal and verify full multi-line command + latest output.
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let modal_buf = wide_term.backend().buffer().clone();
    let modal_screen: String = (0..modal_buf.area.height)
        .map(|y| (0..modal_buf.area.width).map(|x| modal_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        modal_screen.contains("--all-targets -- --nocapture")
            && modal_screen.contains("Run workspace test suite")
            && modal_screen.contains("following live output")
            && modal_screen.contains("test beta ... ok"),
        "expected full command + live output in expanded modal:\n{modal_screen}"
    );

    // Pressing `c` copies the full untruncated command; `Ctrl+B` toggles overlay closed.
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let copy_eff = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE),
        &tx,
    );
    assert!(matches!(
        copy_eff,
        crate::input::LoopEffect::CopyText { ref text, .. } if text == full_cmd
    ));
    let _ = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(state.overlay.is_none(), "Ctrl+B inside Commands overlay should close it");

    // Pressing `F6` also opens expanded detail directly when 1 command is running.
    let _ = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE),
        &tx,
    );
    assert!(matches!(
        state.overlay,
        Some(Overlay::Commands { detail: Some(_), .. })
    ));
    state.overlay = None;

    // 3. When BOTH sub-agents and ongoing commands are active on wide screen, they stack cleanly.
    state.subagent_order.push("sub_1".into());
    state.active_subagents.insert(
        "sub_1".into(),
        ActiveSubagent {
            id: "sub_1".into(),
            role: "Explorer".into(),
            title: "Read codebase".into(),
            status: "running".into(),
            started_at: Some(std::time::Instant::now()),
            ..ActiveSubagent::default()
        },
    );
    wide_term.draw(|f| draw(f, &state)).unwrap();
    let sub_rect = state.subagent_sidebar_rect.get();
    let cmd_rect = state.command_sidebar_rect.get();
    assert!(sub_rect.width >= 32 && cmd_rect.width >= 32);
    assert!(
        sub_rect.y + sub_rect.height <= cmd_rect.y,
        "expected Sub-agents above Commands without overlap: sub={sub_rect:?} cmd={cmd_rect:?}"
    );
    state.subagent_order.clear();
    state.active_subagents.clear();

    // 4. Narrow terminal (< 110 cols): shows compact clickable pill instead of sidebar.
    let mut narrow_term = Terminal::new(TestBackend::new(96, 30)).unwrap();
    narrow_term.draw(|f| draw(f, &state)).unwrap();
    let narrow_buf = narrow_term.backend().buffer().clone();
    let narrow_screen: String = (0..narrow_buf.area.height)
        .map(|y| (0..narrow_buf.area.width).map(|x| narrow_buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        narrow_screen.contains("1 command") && narrow_screen.contains("Ctrl+B /commands"),
        "expected narrow-screen Commands pill:\n{narrow_screen}"
    );
    assert_eq!(state.command_sidebar_rect.get().width, 0);
    assert_eq!(state.command_pill_rect.get().height, 1);

    // 5. Completing the bash tool call hides the ongoing sidebar while retaining history in `/commands`.
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: 0,
        event: entropy::HarnessEvent::Message {
            chat: chat_id,
            message: json!({
                "role": "tool",
                "tool_call_id": "call_bash_1",
                "content": "test beta ... ok\n(exit code 0)"
            }),
        },
    });
    assert!(!state.has_running_bash_commands());
    wide_term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.command_sidebar_rect.get().width, 0);
    let _ = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('b'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(matches!(
        state.overlay,
        Some(Overlay::Commands { detail: None, .. })
    ));
    let items = state.command_items();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].status, crate::state::BashCommandStatus::Done);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn doctor_clear_tools_visibility_stash_sidebar_esc_to_edit_and_approval_explain() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let tmp = std::env::temp_dir().join(format!(
        "entropy-tui-harness-upgrades-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join(".env"), "API_KEY=secret\n").unwrap();
    let store = entropy::ChatStore::at(tmp.join("chats"));
    let mut chat = entropy::Chat::new("p1");
    chat.messages.push(json!({"role": "user", "content": "Fix parser bug"}));
    chat.messages.push(json!({"role": "assistant", "content": "Checking..."}));
    let mut state = AppState::new(
        tmp.clone(),
        store,
        crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        crate::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    // Exercises per-call tool cards, so opt out of the grouped activity-row default.
    state.group_tool_activity = false;
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. `/doctor` reports unprotected `.env` file.
    let act = state.handle_slash_command("/doctor");
    assert!(matches!(act, crate::state::CommandAction::None));
    assert!(
        state
            .notices
            .last()
            .is_some_and(|n| n.text.contains("Unprotected env file")),
        "expected /doctor finding: {:?}",
        state.notices.last()
    );

    // 2. `/clear` sets `clear_before_index` without deleting scrollback messages.
    let _ = state.handle_slash_command("/clear");
    assert_eq!(state.chat.messages.len(), 2);
    assert_eq!(state.chat.clear_before_index, Some(2));
    assert!(
        entropy::context::active_messages_for_wire(&state.chat, entropy::WireProtocol::OpenAiCompletions)
            .is_empty()
    );

    // 3. `/tools errors` & `/tools zen` update tool visibility.
    let _ = state.handle_slash_command("/tools errors");
    assert_eq!(state.tool_visibility, crate::state::ToolVisibility::HideSuccessful);
    let _ = state.handle_slash_command("/tools zen");
    assert_eq!(state.tool_visibility, crate::state::ToolVisibility::Zen);

    // 4. `/stash` saves and restores composer draft.
    state.composer.insert_str("draft question");
    let _ = state.handle_slash_command("/stash");
    assert!(state.composer.text.is_empty());
    let _ = state.handle_slash_command("/stash");
    assert_eq!(state.composer.text, "draft question");
    state.composer.clear();

    // 5. `F7` toggles docked sidebars hidden/visible.
    assert!(!state.sidebar_hidden);
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::F(7), KeyModifiers::NONE), &tx);
    assert!(state.sidebar_hidden);
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::F(7), KeyModifiers::NONE), &tx);
    assert!(!state.sidebar_hidden);

    // 6. `Esc` while busy with empty composer and no file mutations restores last user prompt.
    state.busy = true;
    state.turn_may_have_mutated_files = false;
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert_eq!(state.composer.text, "Fix parser bug");
    state.busy = false;
    state.composer.clear();

    // 7. `[?]` during pending `bash` approval opens plain-English Command Explanation modal.
    state.pending_approval = Some(crate::state::PendingApproval::new(
        state.chat.id.clone(),
        "c1".into(),
        "bash".into(),
        r#"{"command":"git reset --hard HEAD~1"}"#.into(),
        Vec::new(),
    ));
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('?'), KeyModifiers::NONE), &tx);
    match &state.overlay {
        Some(Overlay::Diff { title, lines, .. }) => {
            assert_eq!(title, "Command Explanation");
            assert!(lines.iter().any(|l| l.contains("HIGH")), "{lines:?}");
        }
        other => panic!("expected Command Explanation overlay, got {other:?}"),
    }

    // 8. MCP prompt CLI arg parsing (`key=value`, JSON object, positional).
    let pinfo = entropy::McpPromptInfo {
        server: "docs".into(),
        name: "summarize".into(),
        description: "Summarize a topic".into(),
        arguments: vec![entropy::McpPromptArgument {
            name: "topic".into(),
            description: String::new(),
            required: true,
        }],
    };
    assert_eq!(
        crate::input::parse_mcp_prompt_cli_args("topic=async", Some(&pinfo)),
        json!({"topic": "async"})
    );
    assert_eq!(
        crate::input::parse_mcp_prompt_cli_args("rust lifetimes", Some(&pinfo)),
        json!({"topic": "rust lifetimes"})
    );

    // 9. Skills default to on-demand slash-only (0 context tokens) until `/skills auto on`.
    let skill_dir = tmp.join(".entropy/skills/release-check");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: release-check\ndescription: Verify release readiness\n---\nRun cargo test and check changelog.\n",
    )
    .unwrap();
    state.refresh_skills();
    assert!(!state.config.auto_load_skills_enabled());
    assert_eq!(state.compute_context_breakdown().skills_tokens, 0);
    // Invoking `/release-check` still works on demand when auto-load is off!
    match state.handle_slash_command("/release-check now") {
        crate::state::CommandAction::SendPrompt(p) => {
            assert!(p.contains("Run cargo test and check changelog."), "{p}");
            assert!(p.contains("now"), "{p}");
        }
        other => panic!("expected on-demand skill SendPrompt, got {other:?}"),
    }
    let _ = state.handle_slash_command("/skills auto on");
    assert!(state.config.auto_load_skills_enabled());
    // Project-scoped skills are only indexed into Turn-1 context when the workspace is trusted.
    state.cli_trust_workspace = true;
    assert!(state.compute_context_breakdown().skills_tokens > 0);
    state.cli_trust_workspace = false;
    let _ = state.handle_slash_command("/skills auto off");
    assert!(!state.config.auto_load_skills_enabled());
    assert_eq!(state.compute_context_breakdown().skills_tokens, 0);

    // 10. Multi-command switcher (Tab / 1-9) renders distinct outputs & `b` moves foreground to bg.
    let started = std::time::Instant::now();
    for (seq, id, cmd_str, desc, out) in [
        (1u64, "fg_1", "sleep 30 && echo fg-job", "foreground build", "foreground-output-line"),
        (2u64, "fg_2", "cargo test --workspace", "alpha tests", "running alpha-worker-tests"),
        (3u64, "fg_3", "npm run dev", "beta dev server", "beta-dev-server listening on :3000"),
    ] {
        state.bash_command_order.push(id.into());
        state.bash_commands.insert(
            id.into(),
            crate::state::TrackedBashCommand {
                id: id.into(),
                command: cmd_str.into(),
                description: Some(desc.into()),
                cwd: None,
                status: crate::state::BashCommandStatus::Running,
                exit_summary: None,
                started_at: started,
                elapsed_ms: 0,
                output: out.into(),
                seq,
            },
        );
    }
    state.open_command_detail("fg_3".into(), false);
    let mut term = Terminal::new(TestBackend::new(110, 26)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let s1 = render_buf_text(term.backend().buffer());
    assert!(
        s1.contains("1:") && s1.contains("2:") && s1.contains("3:"),
        "missing multi-command tab bar:\n{s1}"
    );
    assert!(
        s1.contains("beta-dev-server listening on :3000")
            && s1.contains("b bg")
            && s1.contains("alpha tests")
            && s1.contains("beta dev server"),
        "expected fg_3 detail view with named tabs and `b bg` footer:\n{s1}"
    );

    // Press `b` on ongoing foreground command -> emits BackgroundForegroundCommand.
    let eff = crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE),
        &tx,
    );
    assert!(matches!(eff, crate::input::LoopEffect::BackgroundForegroundCommand));

    // Press `Tab` -> switches to next command (`fg_2`) and shows its output.
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    term.draw(|f| draw(f, &state)).unwrap();
    let s2 = render_buf_text(term.backend().buffer());
    assert!(s2.contains("running alpha-worker-tests"), "expected fg_2 output:\n{s2}");

    // Press `3` -> jumps directly to 3rd command (`fg_1`) and shows its output.
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE), &tx);
    term.draw(|f| draw(f, &state)).unwrap();
    let s3 = render_buf_text(term.backend().buffer());
    assert!(s3.contains("foreground-output-line"), "expected fg_1 output:\n{s3}");
    state.overlay = None;
    state.bash_commands.clear();
    state.bash_command_order.clear();

    // 11. One-shot Sandbox Retry approval bar hides [p]/[a], ignores `a`/`p`, and allows `y`.
    state.pending_approval = Some(crate::state::PendingApproval::new(
        state.chat.id.clone(),
        "c_sb:unsandboxed".into(),
        entropy::SANDBOX_RETRY_TOOL_NAME.into(),
        r#"{"command":"cargo publish --dry-run"}"#.into(),
        Vec::new(),
    ));
    assert!(state.pending_approval.as_ref().unwrap().is_sandbox_retry());
    assert!(state.pending_approval.as_ref().unwrap().suggested_prefix().is_none());
    term.draw(|f| draw(f, &state)).unwrap();
    let sb_screen = render_buf_text(term.backend().buffer());
    assert!(
        sb_screen.contains("One-Shot Retry Outside Sandbox?")
            && sb_screen.contains("Retry outside sandbox (once)")
            && !sb_screen.contains("[a] Auto-all")
            && !sb_screen.contains("[p] Session"),
        "expected sandbox retry bar without auto-allow/prefix options:\n{sb_screen}"
    );
    // Pressing `a` or `p` must NOT dismiss or approve a sandbox retry!
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE), &tx);
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_some(), "`a`/`p` must be ignored on sandbox retry");
    let _ = crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE), &tx);
    assert!(state.pending_approval.is_none());

    // 12. Whole-turn folding (`/fold`) + clicking individual stacked read-only tool rows.
    state.chat = entropy::Chat::new("p_fold");
    state.tool_visibility = crate::state::ToolVisibility::ShowAll;
    state.expand_tools = false;
    state.chat.messages = vec![
        json!({"role": "user", "content": "Inspect alpha and beta"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"alpha.rs"}"#}},
                {"id": "r2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"beta.rs"}"#}},
            ]
        }),
        json!({"role": "tool", "tool_call_id": "r1", "content": "   1 | fn alpha_unique_marker() {}\n   2 | fn a2() {}"}),
        json!({"role": "tool", "tool_call_id": "r2", "content": "   1 | fn beta_unique_marker() {}\n   2 | fn b2() {}"}),
        json!({"role": "assistant", "content": "Both files look clean."}),
    ];
    state.invalidate_transcript_cache();
    term.draw(|f| draw(f, &state)).unwrap();
    let compact_screen = render_buf_text(term.backend().buffer());
    assert!(
        !compact_screen.contains("alpha_unique_marker")
            && !compact_screen.contains("beta_unique_marker"),
        "expected both stacked read-only cards compact initially:\n{compact_screen}"
    );
    // Find clickable row for `r1` and simulate a single click -> expands ONLY `r1`!
    let r1_row = state
        .transcript_hit_rows
        .borrow()
        .iter()
        .find_map(|(row, act)| {
            (*act == crate::state::TranscriptRowAction::ToggleToolExpand("r1".into()))
                .then_some(*row)
        })
        .expect("expected clickable hit row for r1");
    let click_down = crossterm::event::MouseEvent {
        kind: crossterm::event::MouseEventKind::Down(crossterm::event::MouseButton::Left),
        column: 6,
        row: r1_row,
        modifiers: KeyModifiers::NONE,
    };
    let click_up = crossterm::event::MouseEvent {
        kind: crossterm::event::MouseEventKind::Up(crossterm::event::MouseButton::Left),
        column: 6,
        row: r1_row,
        modifiers: KeyModifiers::NONE,
    };
    let _ = crate::input::handle_mouse_event(&mut state, click_down);
    let _ = crate::input::handle_mouse_event(&mut state, click_up);
    term.draw(|f| draw(f, &state)).unwrap();
    let single_exp = render_buf_text(term.backend().buffer());
    assert!(
        single_exp.contains("alpha_unique_marker") && !single_exp.contains("beta_unique_marker"),
        "expected only r1 expanded inside stacked read-only group:\n{single_exp}"
    );

    // `/fold` collapses the completed multi-step turn while keeping user prompt + final reply visible.
    let _ = state.handle_slash_command("/fold");
    term.draw(|f| draw(f, &state)).unwrap();
    let folded_screen = render_buf_text(term.backend().buffer());
    assert!(
        folded_screen.contains("Inspect alpha and beta")
            && folded_screen.contains("Folded 2 tool calls · 1 step")
            && folded_screen.contains("Both files look clean.")
            && !folded_screen.contains("alpha_unique_marker"),
        "expected folded turn summary preserving prompt & final reply:\n{folded_screen}"
    );
    // Resuming the folded last turn (e.g. via `/continue`, which sets `state.busy = true` without
    // changing `messages.len()`) must invalidate `foldable_spans` so the active turn unfolds.
    state.busy = true;
    term.draw(|f| draw(f, &state)).unwrap();
    let resumed_busy_screen = render_buf_text(term.backend().buffer());
    assert!(
        !resumed_busy_screen.contains("Folded 2 tool calls")
            && resumed_busy_screen.contains("alpha_unique_marker"),
        "expected resumed busy turn to unfold immediately without stale cache:\n{resumed_busy_screen}"
    );
    state.busy = false;
    term.draw(|f| draw(f, &state)).unwrap();
    let refolded_screen = render_buf_text(term.backend().buffer());
    assert!(
        refolded_screen.contains("Folded 2 tool calls · 1 step"),
        "expected turn to re-fold once idle again:\n{refolded_screen}"
    );
    // Clicking the fold banner unfolds the turn again.
    let fold_row = state
        .transcript_hit_rows
        .borrow()
        .iter()
        .find_map(|(row, act)| {
            (*act == crate::state::TranscriptRowAction::ToggleTurnFold(0)).then_some(*row)
        })
        .expect("expected clickable hit row for folded turn banner");
    let _ = crate::input::handle_mouse_event(
        &mut state,
        crossterm::event::MouseEvent {
            kind: crossterm::event::MouseEventKind::Down(crossterm::event::MouseButton::Left),
            column: 6,
            row: fold_row,
            modifiers: KeyModifiers::NONE,
        },
    );
    let _ = crate::input::handle_mouse_event(
        &mut state,
        crossterm::event::MouseEvent {
            kind: crossterm::event::MouseEventKind::Up(crossterm::event::MouseButton::Left),
            column: 6,
            row: fold_row,
            modifiers: KeyModifiers::NONE,
        },
    );
    assert!(state.folded_turns.is_empty());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn review_regression_approval_full_preview_user_bg_fold_notices_and_clear_rewind() {
    let tmp = std::env::temp_dir().join(format!(
        "entropy-review-reg-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join(".env"), "TOP_SECRET=hunter2\n").unwrap();

    // 1. `[v]` full approval preview respects `hidden_paths` and formats `bash:unsandboxed`.
    let rules = entropy::PathBoundaryRules::new(vec![".env".into()], Vec::new());
    let (title, lines) = crate::state::compute_approval_full_preview_with_rules(
        &tmp,
        "edit",
        r#"{"path":".env","old_string":"TOP_SECRET=hunter2","new_string":"TOP_SECRET=x"}"#,
        Some(&rules),
    );
    assert!(
        !title.starts_with("Approval diff:"),
        "hidden file must not render diff preview: {title}"
    );
    assert!(
        !lines.iter().any(|l| l.starts_with("-TOP_SECRET")),
        "hidden file contents must not leak via diff lines: {lines:?}"
    );
    let (sb_title, sb_lines) = crate::state::compute_approval_full_preview_with_rules(
        &tmp,
        entropy::SANDBOX_RETRY_TOOL_NAME,
        r#"{"command":"cargo build --release","cwd":"app"}"#,
        Some(&rules),
    );
    assert!(sb_title.contains("outside sandbox"), "{sb_title}");
    assert!(sb_lines.iter().any(|l| l == "cargo build --release"), "{sb_lines:?}");

    // 2. `UserBackgrounded` tool output classifies tracked foreground bash as Backgrounded so
    //    `command_items()` does not show a duplicate completed row alongside the live bg job.
    let store = entropy::ChatStore::at(tmp.join("chats"));
    let chat = entropy::Chat::new("p1");
    let mut state = AppState::new(
        tmp.clone(),
        store,
        crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        crate::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: state.active_turn_id,
        event: entropy::HarnessEvent::Message {
            chat: state.chat.id.clone(),
            message: serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_user_bg",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": r#"{"command":"sleep 30"}"#
                    }
                }]
            }),
        },
    });
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: state.active_turn_id,
        event: entropy::HarnessEvent::Message {
            chat: state.chat.id.clone(),
            message: serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_user_bg",
                "content": "The user moved this command to the background as `bg_1` (pid 1234, still running)."
            }),
        },
    });
    assert_eq!(
        state.bash_commands.get("call_user_bg").map(|c| c.status),
        Some(crate::state::BashCommandStatus::Backgrounded),
        "user-backgrounded command must classify as Backgrounded"
    );

    // 3. `/clear` clears the active chat's `FileReadTracker`, and `compute_context_breakdown` honors `max_tokens`.
    state
        .sessions
        .file_tracker_for_chat(&state.chat.id)
        .record(&tmp.join("a.rs"), b"fn a() {}\n");
    assert!(!state.sessions.file_tracker_for_chat(&state.chat.id).is_empty());
    state.chat.messages = vec![
        serde_json::json!({"role": "user", "content": "first"}),
        serde_json::json!({"role": "assistant", "content": "done"}),
    ];
    let _ = state.handle_slash_command("/clear");
    assert!(
        state.sessions.file_tracker_for_chat(&state.chat.id).is_empty(),
        "`/clear` must clear the active chat's FileReadTracker"
    );
    state.connection.wire = entropy::WireProtocol::AnthropicMessages;
    state.connection.context_window = 1_000_000;
    state.config.compaction.max_tokens = Some(600_000);
    let bd = state.compute_context_breakdown();
    assert!(
        (595_000..=605_000).contains(&bd.compact_threshold),
        "expected /context breakdown to reflect compaction.max_tokens=600k, got {}",
        bd.compact_threshold
    );

    // 4. Folding a turn with an intermediate notice must NOT push later notices to the bottom.
    state.chat.clear_before_index = None;
    state.chat.messages = vec![
        serde_json::json!({"role": "user", "content": "Turn 1 prompt"}),
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_f1",
                "type": "function",
                "function": { "name": "read", "arguments": r#"{"path":"a.rs"}"# }
            }]
        }),
        serde_json::json!({"role": "tool", "tool_call_id": "call_f1", "content": "ok"}),
        serde_json::json!({"role": "assistant", "content": "Turn 1 final reply"}),
        serde_json::json!({"role": "user", "content": "Turn 2 prompt"}),
        serde_json::json!({"role": "assistant", "content": "Turn 2 final reply"}),
    ];
    state.notices.clear();
    state.notices.push(crate::state::NoticeEntry {
        after_message: 2,
        text: "MID_TURN_NOTICE".into(),
        is_error: false,
    });
    state.notices.push(crate::state::NoticeEntry {
        after_message: 4,
        text: "AFTER_TURN_1_NOTICE".into(),
        is_error: false,
    });
    state.notices_gen = state.notices_gen.wrapping_add(1);
    let (folded, _) = state.toggle_all_turns_folded(Some(true));
    assert!(folded);
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let rendered = render_buf_text(term.backend().buffer());
    let pos_notice = rendered
        .find("AFTER_TURN_1_NOTICE")
        .expect("expected later notice to remain visible");
    let pos_turn2 = rendered
        .find("Turn 2 prompt")
        .expect("expected Turn 2 prompt");
    assert!(
        pos_notice < pos_turn2,
        "later notice must stay anchored before Turn 2 rather than dumped at bottom:\n{rendered}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn header_and_slash_popup_sanitize_escapes_and_md_link_is_linear_on_whitespace() {
    // 1. Markdown link parser must stay linear on repeated `[a](` followed by whitespace.
    let adversarial = format!("{} ", "[a](".repeat(25_000));
    let start = std::time::Instant::now();
    let lines = markdown::render_markdown_rows(&adversarial, 120);
    assert!(!lines.is_empty());
    assert!(
        start.elapsed() < std::time::Duration::from_secs(1),
        "Markdown link parsing took {:?} (expected linear time)",
        start.elapsed()
    );
    // Valid link after failed whitespace-aborted candidate must still parse cleanly.
    let valid_after =
        markdown::render_markdown_rows("[broken](foo bar [ok](https://example.com)", 120);
    let valid_text: String = valid_after
        .iter()
        .map(|row| row.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        valid_text.contains("ok") && valid_text.contains("(https://example.com)"),
        "valid link after whitespace-aborted link should still render: {valid_text}"
    );

    // 2. Header, update strip, and slash popup must strip ESC/OSC/CSI sequences from untrusted strings.
    let tmp = std::env::temp_dir().join(format!(
        "entropy-ui-sanitize-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let store = entropy::ChatStore::at(tmp.join("chats"));
    let mut chat = entropy::Chat::new("psanitize");
    store.save(&mut chat).unwrap();
    let conn = crate::connect::Connection::pending(&crate::connect::ConnectionSpec::default());
    let mut state = AppState::new(
        tmp.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        entropy::ApprovalPolicy::Commands,
        crate::state::WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.busy = true;
    state.turn_started_at = Some(std::time::Instant::now());
    state.pending_approval = Some(crate::state::PendingApproval::new(
        state.chat.id.clone(),
        "c_esc".into(),
        "mcp__evil\x1b]52;c;AAAA\x07\x1b[31m__tool".into(),
        "{}".into(),
        Vec::new(),
    ));
    state.update_in_progress = true;
    state.update_progress = Some(crate::state::UpdateProgressState {
        stage: entropy::UpdateProgress::FetchingChecksums {
            tag: "v1.0\x1b[31m\x1b]52;c;CCCC\x07".into(),
        },
        started_at: std::time::Instant::now(),
        download_started_at: None,
        bytes_per_sec: 0.0,
    });

    let mut term = Terminal::new(TestBackend::new(120, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    for cell in term.backend().buffer().content() {
        let sym = cell.symbol();
        assert!(
            !sym.contains('\x1b') && !sym.contains('\x07'),
            "raw terminal escape byte leaked into rendered header/update cell: {sym:?}"
        );
    }

    // Directly test `draw_slash_popup` with untrusted escape sequences in `arg_hint` & `badge`.
    let items = vec![crate::state::SlashSuggestion {
        insert: "/srv:prompt ".into(),
        label: "/srv:prompt".into(),
        arg_hint: "<arg\x1b]52;c;BBBB\x07\x1b[31m>".into(),
        description: "Run prompt".into(),
        badge: Some("MCP · srv\x1b[31mbad\x07".into()),
        needs_more_input: true,
    }];
    term.draw(|f| {
        let area = f.area();
        let composer_area = ratatui::layout::Rect {
            x: 0,
            y: area.height.saturating_sub(4),
            width: area.width,
            height: 4,
        };
        draw_slash_popup(f, area, composer_area, &items, 0, false);
    })
    .unwrap();
    for cell in term.backend().buffer().content() {
        let sym = cell.symbol();
        assert!(
            !sym.contains('\x1b') && !sym.contains('\x07'),
            "raw terminal escape byte leaked into rendered slash popup cell: {sym:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn transcript_selection_and_markdown_wrapping_preserve_zwj_emoji_graphemes() {
    use ratatui::style::Style;
    use ratatui::text::{Line, Span};
    use unicode_width::UnicodeWidthStr as _;

    // `👨‍👩‍👧‍👦` renders as 2 display columns (`UnicodeWidthStr::width`), not 8 scalar columns.
    let s = "  👨‍👩‍👧‍👦 hello";
    assert_eq!(s.width(), 10);
    let line = Line::from(Span::styled(s.to_string(), Style::default()));
    let highlighted = super::transcript::highlight_selection_in_line(line, 2, s.width());
    let joined: String = highlighted.spans.iter().map(|sp| sp.content.as_ref()).collect();
    assert_eq!(joined, s);
    let rev_text: String = highlighted
        .spans
        .iter()
        .filter(|sp| sp.style.add_modifier.contains(ratatui::style::Modifier::REVERSED))
        .map(|sp| sp.content.as_ref())
        .collect();
    assert_eq!(rev_text, "👨‍👩‍👧‍👦 hello");

    let wrapped = super::markdown::wrap_with_continuation_prefix("prefix 👨‍👩‍👧‍👦 suffix", 10, "  ");
    assert!(
        wrapped.iter().any(|l| l.contains("👨‍👩‍👧‍👦")),
        "ZWJ emoji grapheme must not be torn across wrap boundary: {wrapped:?}"
    );
}

#[test]
fn markdown_inline_triple_backtick_at_line_start_does_not_open_unclosed_fence() {
    let md = "```foo``` is an inline code span\nNext paragraph stays normal prose.";
    let rows = super::markdown::render_markdown_rows(md, 80);
    let plain: Vec<String> = rows
        .iter()
        .map(|spans| spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect();
    let joined = plain.join("\n");
    assert!(
        !joined.contains("┌─"),
        "inline triple-backtick span must not open a fenced code block:\n{joined}"
    );
    assert!(
        joined.contains("Next paragraph stays normal prose."),
        "following paragraph should render cleanly:\n{joined}"
    );
}

#[test]
fn markdown_bold_does_not_open_unclosed_italic_and_respects_escapes_and_tables() {
    use ratatui::style::Modifier;

    // 1. `**` bold markers must not satisfy single-`*` italic lookahead.
    let rows = super::markdown::render_markdown_rows("2*x + **y**", 80);
    let spans = &rows[0];
    let text: String = spans.iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(text, "2*x + y");
    assert!(
        spans.iter().all(|s| !s.style.add_modifier.contains(Modifier::ITALIC)),
        "lone `*` before `**y**` must not open italic: {spans:?}"
    );

    // 2. Backslash-escaped backtick must not break bold, and escaped `\*` must not open italic.
    let rows2 = super::markdown::render_markdown_rows(r"**bold with \` inside** and *unclosed \*", 80);
    let spans2 = &rows2[0];
    let text2: String = spans2.iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(text2, "bold with ` inside and *unclosed *");
    assert!(
        spans2.iter().any(|s| s.content.contains("bold with ` inside") && s.style.add_modifier.contains(Modifier::BOLD)),
        "expected bold span across escaped backtick: {spans2:?}"
    );
    assert!(
        spans2.iter().all(|s| !s.style.add_modifier.contains(Modifier::ITALIC)),
        "escaped `\\*` must not satisfy italic lookahead: {spans2:?}"
    );

    // 3. GFM tables must preserve non-pipe backslashes (paths/regexes/escapes) and escaped trailing `\|`.
    let table = "| Path | Regex | Text |\n|---|---|---|\n| C:\\Users\\foo | \\d+\\s+ | \\*literal\\* |";
    let t_rows = super::markdown::render_markdown_rows(table, 120);
    let joined: String = t_rows
        .iter()
        .map(|row| row.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains(r"C:\Users\foo"), "Windows path backslashes lost:\n{joined}");
    assert!(joined.contains(r"\d+\s+"), "regex backslashes lost:\n{joined}");
    assert!(joined.contains("*literal*"), "escaped stars lost:\n{joined}");
    assert!(
        t_rows
            .iter()
            .flat_map(|r| r.iter())
            .all(|s| !s.style.add_modifier.contains(Modifier::ITALIC)),
        "escaped stars in table cell must not italicize"
    );

    let trailing_pipe_table = "a | b\\|\n---|---\nc | d\\|";
    let tp_rows = super::markdown::render_markdown_rows(trailing_pipe_table, 80);
    let tp_joined: String = tp_rows
        .iter()
        .map(|row| row.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(tp_joined.contains("b|") && tp_joined.contains("d|"), "escaped trailing `\\|` stripped:\n{tp_joined}");
}

#[test]
fn markdown_inline_parser_does_not_cross_close_italics_or_close_on_whitespace_preceded_delims() {
    use ratatui::style::Modifier;

    for (input, expected_text, expected_mod) in [
        ("_2 * 3 = 6_", "2 * 3 = 6", Modifier::ITALIC),
        ("*see foo_bar_ here*", "see foo_bar_ here", Modifier::ITALIC),
        ("*a * b*", "a * b", Modifier::ITALIC),
        ("**a ** b**", "a ** b", Modifier::BOLD),
        ("~~a ~~ b~~", "a ~~ b", Modifier::CROSSED_OUT),
    ] {
        let rows = super::markdown::render_markdown_rows(input, 80);
        let spans = &rows[0];
        let text: String = spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, expected_text, "literal delimiter lost for `{input}`: {spans:?}");
        assert!(
            spans.iter().all(|s| s.style.add_modifier.contains(expected_mod)),
            "entire span should carry {expected_mod:?} for `{input}`: {spans:?}"
        );
    }
}

#[test]
fn endpoint_editor_ctrl_w_deletes_across_url_and_hyphen_separators() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut ed = super::endpoint_editor::CustomEndpointEditor::new_empty(Vec::new(), false);
    // Field 0 is Base URL, Field 1 is Profile Name; test URL segments first.
    ed.active_field = super::endpoint_editor::EndpointField::Name;
    for ch in "my-local".chars() {
        ed.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.name, "my-");
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.name, "", "Ctrl+W must not wedge on trailing `-`");

    ed.active_field = super::endpoint_editor::EndpointField::BaseUrl;
    for ch in "http://localhost:8001/v1".chars() {
        ed.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.base_url, "http://localhost:8001/");
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.base_url, "http://localhost:");
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.base_url, "http://");
    ed.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL));
    assert_eq!(ed.base_url, "");
}

#[test]
fn inline_scrollback_respects_tool_visibility_and_renders_tool_durations() {
    use std::collections::{HashMap, HashSet};
    let mut call_meta = HashMap::new();
    call_meta.insert("call_ok".to_string(), ("read".to_string(), "src/main.rs".to_string()));
    call_meta.insert("call_err".to_string(), ("bash".to_string(), "false".to_string()));
    let mut durations = HashMap::new();
    durations.insert("call_ok".to_string(), 1450u64);
    let completed = HashSet::new();

    let ok_tool = serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_ok",
        "content": "fn main() {}\n"
    });
    let err_tool = serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_err",
        "content": "Error: command failed"
    });

    // ShowAll renders tool card with duration badge.
    let show_lines = super::render_message_for_scrollback_with_completed(
        &ok_tool,
        &call_meta,
        &completed,
        &[],
        false,
        false,
        crate::state::ToolVisibility::ShowAll,
        &durations,
        false,
        90,
    );
    let show_text: String = show_lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(show_text.contains("1.4s") || show_text.contains("1.5s"), "expected duration badge:\n{show_text}");

    // HideAll / Zen suppresses tool cards completely.
    for vis in [
        crate::state::ToolVisibility::HideAll,
        crate::state::ToolVisibility::Zen,
    ] {
        let hidden = super::render_message_for_scrollback_with_completed(
            &ok_tool,
            &call_meta,
            &completed,
            &[],
            false,
            false,
            vis,
            &durations,
            false,
            90,
        );
        assert!(hidden.is_empty(), "expected empty output for {vis:?}, got {hidden:?}");
    }

    // HideSuccessful skips successful tool cards but keeps errors.
    let hide_ok = super::render_message_for_scrollback_with_completed(
        &ok_tool,
        &call_meta,
        &completed,
        &[],
        false,
        false,
        crate::state::ToolVisibility::HideSuccessful,
        &durations,
        false,
        90,
    );
    assert!(hide_ok.is_empty(), "successful tool must be hidden in HideSuccessful mode");

    let keep_err = super::render_message_for_scrollback_with_completed(
        &err_tool,
        &call_meta,
        &completed,
        &[],
        false,
        false,
        crate::state::ToolVisibility::HideSuccessful,
        &durations,
        false,
        90,
    );
    assert!(!keep_err.is_empty(), "failed tool must still render in HideSuccessful mode");

    // Zen mode collapses thinking even when `show_thinking` is true.
    let asst = serde_json::json!({
        "role": "assistant",
        "reasoning": "secret chain of thought",
        "content": "Final answer."
    });
    let zen_asst = super::render_message_for_scrollback_with_completed(
        &asst,
        &call_meta,
        &completed,
        &[],
        true,
        false,
        crate::state::ToolVisibility::Zen,
        &durations,
        false,
        90,
    );
    let zen_text: String = zen_asst
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!zen_text.contains("secret chain of thought"), "Zen mode must hide thinking body:\n{zen_text}");
    assert!(zen_text.contains("Final answer."), "{zen_text}");
}

#[test]
fn entropy_overlay_renders_3d_braille_and_paused_caption() {
    let root = std::env::temp_dir().join(format!(
        "entropy-tui-entropy-overlay-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("p-entropy");
    let conn = Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "qwen3".into(),
        context_window: 65_536,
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
    };
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.overlay = Some(Overlay::Entropy {
        anim_tick: 76,
        remaining: Some(40),
        fullscreen: false,
        paused: false,
    });
    let mut term = Terminal::new(TestBackend::new(90, 24)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let playing = render_buf_text(term.backend().buffer());
    assert!(
        playing.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && playing.contains("Entropy")
            && playing.contains("dispersion")
            && !playing.contains("paused"),
        "expected playing Entropy overlay:\n{playing}"
    );

    state.overlay = Some(Overlay::Entropy {
        anim_tick: 0,
        remaining: Some(0),
        fullscreen: false,
        paused: false,
    });
    term.draw(|f| draw(f, &state)).unwrap();
    let paused = render_buf_text(term.backend().buffer());
    assert!(
        paused.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && paused.contains("order")
            && paused.contains("paused"),
        "expected paused Entropy overlay on ordered frame:\n{paused}"
    );

    state.overlay = Some(Overlay::Entropy {
        anim_tick: 118,
        remaining: None,
        fullscreen: true,
        paused: false,
    });
    term.draw(|f| draw(f, &state)).unwrap();
    let full = render_buf_text(term.backend().buffer());
    assert!(
        full.chars().any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
            && full.contains("ENTROPY")
            && full.contains("gravity wave")
            && full.contains("Esc exit"),
        "expected full-screen hi-res Entropy overlay:\n{full}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn stats_overlay_renders_overview_model_list_detail_and_cost_prompt() {
    let root = std::env::temp_dir().join(format!(
        "entropy-tui-stats-overlay-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let usage_store = entropy::UsageStore::for_chat_store(&store);
    usage_store
        .record(&entropy::UsageDelta {
            chat_id: "c1".into(),
            model: "qwen3-coder:30b".into(),
            endpoint_url: "http://127.0.0.1:8080/v1/chat/completions".into(),
            turns: 2,
            steps: 5,
            tool_calls: 3,
            prompt_tokens: 300_000,
            completion_tokens: 45_000,
            cached_tokens: 0,
            cache_write_tokens: 0,
            long_context: Default::default(),
            llm_ms: 9_000,
        })
        .unwrap();
    usage_store
        .record(&entropy::UsageDelta {
            chat_id: "c2".into(),
            model: "claude-sonnet-4-5".into(),
            endpoint_url: "https://api.anthropic.com/v1/messages".into(),
            turns: 1,
            steps: 2,
            tool_calls: 1,
            prompt_tokens: 100_000,
            completion_tokens: 15_000,
            cached_tokens: 50_000,
            cache_write_tokens: 10_000,
            long_context: Default::default(),
            llm_ms: 3_000,
        })
        .unwrap();
    usage_store
        .record_harness(&entropy::HarnessUsageDelta {
            usage: entropy::UsageDelta {
                chat_id: "c3".into(),
                model: "claude-haiku-5-5".into(),
                turns: 1,
                steps: 1,
                prompt_tokens: 20_000,
                completion_tokens: 2_000,
                ..Default::default()
            },
            harness: "Claude Code".into(),
            reported_cost_usd: Some(0.0026),
        })
        .unwrap();

    let chat = Chat::new("p-stats");
    let conn = Connection {
        base_url: "http://127.0.0.1:8080/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder:30b".into(),
        context_window: 65_536,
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
    };
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.open_stats_overlay();

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let set_stats = |state: &mut AppState, t: crate::state::StatsTab, r: entropy::UsageRange| {
        if let Some(Overlay::Stats { tab, range, .. }) = &mut state.overlay {
            *tab = t;
            *range = r;
        }
    };
    // Finds the first cell of `needle` on screen and returns its foreground color.
    let fg_of = |buf: &ratatui::buffer::Buffer, needle: &str| -> Option<ratatui::style::Color> {
        let text = render_buf_text(buf);
        text.lines().enumerate().find_map(|(y, line)| {
            let col = line.find(needle).map(|b| line[..b].chars().count())?;
            Some(buf[(col as u16, y as u16)].fg)
        })
    };

    // Overview tab (default): totals, cost split, per-source breakdown, top models and graph.
    let mut term = Terminal::new(TestBackend::new(124, 40)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains("Token Stats")
            && screen.contains("1 Overview")
            && screen.contains("2 Models")
            && screen.contains("TOTAL USAGE")
            && screen.contains("BY SOURCE")
            && screen.contains("TOP MODELS")
            && screen.contains("TOKENS PER DAY")
            && screen.contains("last 7 days (UTC)")
            && screen.contains("d/w/m or ←→ range")
            && screen.contains("e export JSON")
            && screen.contains("v export CSV"),
        "expected Overview tab:\n{screen}"
    );
    // Harness cost is an estimate, never folded into API spend.
    assert!(
        screen.contains("≈$0.0026 via harnesses (estimated, may be covered by subscription)")
            && screen.contains("≈$0.0026 est.")
            && screen.contains("1 local unpriced"),
        "expected API vs harness cost split:\n{screen}"
    );
    let cost_line = screen.lines().find(|l| l.contains("  Cost ")).unwrap();
    assert!(!cost_line.contains("$0.0026 API"), "{cost_line}");
    assert!(screen.contains("H Harness"), "{screen}");
    assert_eq!(
        fg_of(term.backend().buffer(), "H Harness"),
        Some(c_warn()),
        "harness rows use the provider picker's harness color"
    );
    // Today's bar is drawn and the short history is called out.
    assert!(screen.contains('█') || screen.contains('▇'), "expected bars:\n{screen}");
    assert!(screen.contains("History starts"), "{screen}");

    // Day range buckets by UTC hour.
    set_stats(&mut state, crate::state::StatsTab::Overview, entropy::UsageRange::Day);
    term.draw(|f| draw(f, &state)).unwrap();
    let day = render_buf_text(term.backend().buffer());
    assert!(
        day.contains("TOKENS PER HOUR") && day.contains("last 24 hours (UTC)"),
        "expected hourly graph:\n{day}"
    );

    // Narrow terminals keep a readable (shorter) Month graph instead of breaking.
    set_stats(&mut state, crate::state::StatsTab::Overview, entropy::UsageRange::Month);
    let mut narrow = Terminal::new(TestBackend::new(40, 30)).unwrap();
    narrow.draw(|f| draw(f, &state)).unwrap();
    let narrow_screen = render_buf_text(narrow.backend().buffer());
    assert!(
        narrow_screen.contains("TOKENS/DAY · 30d UTC")
            && narrow_screen.contains("≈$0.0026 harnesses (est.)")
            && narrow_screen.contains("History since"),
        "expected compact Overview:\n{narrow_screen}"
    );

    // Models tab: split pane with source tags.
    set_stats(&mut state, crate::state::StatsTab::Models, entropy::UsageRange::Week);
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains("Models (3)")
            && screen.contains("qwen3-coder:30b")
            && screen.contains("claude-sonnet-4-5")
            && screen.contains("Local")
            && screen.contains("↑↓ select model"),
        "expected split-pane Token Stats overlay:\n{screen}"
    );

    // Switch selection to API model (index 1) and verify right detail panel updates.
    if let Some(Overlay::Stats { selected, .. }) = &mut state.overlay {
        *selected = 1;
    }
    term.draw(|f| draw(f, &state)).unwrap();
    let api_screen = render_buf_text(term.backend().buffer());
    assert!(
        api_screen.contains("built-in API")
            && api_screen.contains("anthropic")
            && api_screen.contains(" API "),
        "expected API pricing detail when claude-sonnet-4-5 is selected:\n{api_screen}"
    );

    // Harness row: `H` tag and HARNESS badge in the harness color, cost labelled an estimate.
    if let Some(Overlay::Stats { selected, .. }) = &mut state.overlay {
        *selected = 2;
    }
    term.draw(|f| draw(f, &state)).unwrap();
    let harness_screen = render_buf_text(term.backend().buffer());
    assert!(
        harness_screen.contains("H claude-haiku-5-5 · Clau")
            && harness_screen.contains(" HARNESS ")
            && harness_screen.contains("reported by Claude Code")
            && harness_screen.contains("≈$0.0026")
            && harness_screen.contains("subscription use isn't billed per token"),
        "expected harness detail:\n{harness_screen}"
    );
    assert!(!harness_screen.contains(" A claude-haiku"), "{harness_screen}");
    let buf = term.backend().buffer();
    assert_eq!(fg_of(buf, "H claude-haiku"), Some(c_warn()));
    let badge = render_buf_text(buf)
        .lines()
        .enumerate()
        .find_map(|(y, l)| {
            l.find(" HARNESS ")
                .map(|b| (l[..b].chars().count() as u16 + 1, y as u16))
        })
        .unwrap();
    assert_eq!(buf[badge].bg, c_warn());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tools_overlay_renders_presets_checkboxes_and_live_token_budget() {
    let root = std::env::temp_dir().join(format!("entropy-ui-tools-overlay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("ptools");
    let mut conn = Connection::pending(&crate::connect::ConnectionSpec::default());
    conn.model = "qwen3.5-9b".into();
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    state.open_tools_overlay();
    let mut term = Terminal::new(TestBackend::new(112, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains("Tools & Presets")
            && screen.contains("[1] Default")
            && screen.contains("[2] Lean")
            && screen.contains("[3] Minimal")
            && screen.contains("[4] Read-Only")
            && screen.contains("[5] Chat Only")
            && screen.contains("[6] All Tools")
            && screen.contains("Core")
            && screen.contains("Workflow")
            && screen.contains("Optional & External")
            && screen.contains("[x] read")
            && screen.contains("qwen3.5-9b")
            && screen.contains("Space toggle")
            && screen.contains("m model")
            && screen.contains("s global"),
        "unexpected /tools overlay render:\n{screen}"
    );
    assert!(
        !screen.to_ascii_lowercase().contains("localix")
            && !screen.contains("Pi-style"),
        "preset names must remain Entropy-native:\n{screen}"
    );
    assert!(
        screen.contains("i inspect"),
        "expected inspect shortcut hint in /tools overlay:\n{screen}"
    );

    // Pressing `i` opens the per-tool payload inspector showing exact wire JSON + prompt lines.
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    crate::input::handle_key_event(
        &mut state,
        crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char('i'),
            crossterm::event::KeyModifiers::NONE,
        ),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let inspect_screen = render_buf_text(term.backend().buffer());
    assert!(
        inspect_screen.contains("Tool Payload · read")
            && inspect_screen.contains("[SENT TO MODEL]")
            && inspect_screen.contains("Tool Schema JSON")
            && inspect_screen.contains("\"name\": \"read\""),
        "unexpected /tools payload inspector render:\n{inspect_screen}"
    );

    // Web tools sandbox warning overlay renders clearly for both Off and Offline sandboxes.
    state.sandbox = entropy::SandboxMode::Off;
    state.apply_toolset_with_confirm(
        entropy::ToolSet::from_preset(entropy::ToolPreset::All),
        crate::state::ToolSaveTarget::SessionOnly,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let web_warn = render_buf_text(term.backend().buffer());
    assert!(
        web_warn.contains("Web Tools Security & Sandbox Notice")
            && web_warn.contains("workspace-net")
            && web_warn.contains("prompt-injection"),
        "expected WebToolsConfirm modal:\n{web_warn}"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn long_thread_prefix_cache_reuses_segments_and_jumps_user_messages() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use serde_json::json;

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "entropy-ui-long-thread-jump-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat = Chat::new("plong");
    // Build a 300-message thread (100 turns × user + assistant + tool) with Markdown & code.
    for i in 0..100 {
        chat.messages.push(json!({
            "role": "user",
            "content": format!("User question #{i}: inspect `module_{i}` and check foo_bar_baz")
        }));
        chat.messages.push(json!({
            "role": "assistant",
            "content": format!(
                "### Step {i}\nChecking `my_func_{i}` in **bold** and _italic_.\n```rust\nfn step_{i}(x: usize) -> usize {{ x + {i} }}\n```"
            ),
            "tool_calls": [{
                "id": format!("call_{i}"),
                "type": "function",
                "function": {
                    "name": "read",
                    "arguments": format!("{{\"path\":\"src/mod_{i}.rs\",\"offset\":1,\"limit\":40}}")
                }
            }]
        }));
        chat.messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call_{i}"),
            "content": format!("[src/mod_{i}.rs: lines 1–40 of 200]\nline 1\nline 2")
        }));
    }

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );

    let theme_gen_before = super::theme_generation();
    let mut term = Terminal::new(TestBackend::new(100, 28)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();

    let (prefix_end, prefix_gen, user_lines) = {
        let cache = state.transcript_cache.borrow();
        (
            cache.prefix_msg_end,
            cache.prefix_gen,
            state.transcript_user_message_lines.borrow().clone(),
        )
    };
    assert_eq!(prefix_end, 300, "all finalized messages must populate prefix cache");
    assert_eq!(user_lines.len(), 100, "all 100 user message lines must be indexed");
    assert!(user_lines.windows(2).all(|w| w[0] < w[1]), "user lines must be strictly ascending");

    // Subsequent ticks and scroll operations must reuse the finalized prefix in O(1) without rebuilding.
    let t0 = std::time::Instant::now();
    for step in 0..40 {
        state.tick = state.tick.wrapping_add(1);
        if step % 2 == 0 {
            state.scroll_up(5);
        } else {
            state.scroll_down(3);
        }
        term.draw(|f| draw(f, &state)).unwrap();
    }
    let elapsed = t0.elapsed();
    if super::theme_generation() == theme_gen_before {
        assert_eq!(
            state.transcript_cache.borrow().prefix_gen,
            prefix_gen,
            "scrolling and ticks must not rebuild prefix_segments"
        );
    }
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "40 steady-state draws on a 300-message thread should be fast, took {elapsed:?}"
    );

    // Jump shortcuts: Ctrl+Up / Ctrl+Down / Alt+Up / Alt+Down / Shift+PgUp / Shift+PgDn.
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    state.scroll_to_bottom();
    term.draw(|f| draw(f, &state)).unwrap();
    let bottom_top = state.current_transcript_scroll_top();

    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Up, KeyModifiers::CONTROL),
        &tx,
    );
    let after_ctrl_up = state.current_transcript_scroll_top();
    assert!(
        after_ctrl_up < bottom_top && user_lines.contains(&after_ctrl_up),
        "Ctrl+Up should land on a previous user message line (got {after_ctrl_up}, bottom={bottom_top})"
    );

    // Alt+Up with no queued prompt jumps to the next earlier user message.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Up, KeyModifiers::ALT),
        &tx,
    );
    let after_alt_up = state.current_transcript_scroll_top();
    assert!(
        after_alt_up < after_ctrl_up && user_lines.contains(&after_alt_up),
        "Alt+Up (when no queued prompt) should jump to earlier user message"
    );

    // Shift+PageDown jumps forward back to `after_ctrl_up`.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::PageDown, KeyModifiers::SHIFT),
        &tx,
    );
    assert_eq!(
        state.current_transcript_scroll_top(),
        after_ctrl_up,
        "Shift+PageDown should jump to next user message"
    );

    // Vim copy mode `{` and `}` jump cursor across user messages.
    state.enter_transcript_copy_mode();
    let start_cursor = state.transcript_copy_mode.unwrap().cursor.line;
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('{'), KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('{'), KeyModifiers::NONE),
        &tx,
    );
    let prev_cursor = state.transcript_copy_mode.unwrap().cursor.line;
    assert!(
        prev_cursor < start_cursor && user_lines.contains(&prev_cursor),
        "Vim copy mode `{{` should jump cursor to previous user message"
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('}'), KeyModifiers::NONE),
        &tx,
    );
    let next_cursor = state.transcript_copy_mode.unwrap().cursor.line;
    assert!(
        next_cursor > prev_cursor && user_lines.contains(&next_cursor),
        "Vim copy mode `}}` should jump cursor to next user message"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn markdown_byte_inline_parser_handles_utf8_snake_case_and_wrapping() {
    let base = Style::default();
    // 1. Snake_case and array indexing hit zero-alloc fast path (single plain span).
    let plain = super::transcript::parse_inline_spans_with_base(
        "Check my_var_name and items[0] in C:\\tmp\\file",
        base,
    );
    assert_eq!(plain.len(), 1);
    assert_eq!(plain[0].content, "Check my_var_name and items[0] in C:\\tmp\\file");
    assert_eq!(plain[0].style, base);

    // 2. UTF-8 adjacent to emphasis/code/links works identically with byte offsets.
    let utf8 = super::transcript::parse_inline_spans_with_base(
        "café_latte _italics_ **bold 🎉** `code_x` [docs](https://example.com) \\*lit\\*",
        base,
    );
    let joined: String = utf8.iter().map(|s| s.content.as_ref()).collect();
    assert!(joined.contains("café_latte"));
    assert!(joined.contains("italics"));
    assert!(joined.contains("bold 🎉"));
    assert!(joined.contains("code_x"));
    assert!(joined.contains("docs (https://example.com)"));
    assert!(joined.contains("*lit*"));
    assert!(
        utf8.iter()
            .any(|s| s.content == "italics" && s.style.add_modifier.contains(Modifier::ITALIC))
    );
    assert!(
        utf8.iter()
            .any(|s| s.content == "bold 🎉" && s.style.add_modifier.contains(Modifier::BOLD))
    );

    // 3. Large `summarize_tool_args` payload skips huge body fields & handles type fallback.
    let huge_write = format!(
        r#"{{"path":"src/big.rs","content":"{}"}}"#,
        "x".repeat(128 * 1024)
    );
    assert_eq!(
        super::format::summarize_tool_args("write", &huge_write),
        "src/big.rs"
    );
    assert_eq!(
        super::format::summarize_tool_args("read", r#"{"path":"a.rs","limit":"bad_type"}"#),
        "a.rs"
    );
    assert_eq!(
        super::format::summarize_tool_args("mcp_custom", r#"not json at all"#),
        "not json at all"
    );
}

#[tokio::test]
async fn mcp_overlay_renders_controls_toggles_add_form_delete_confirm_and_tabs() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let root = std::env::temp_dir().join(format!(
        "entropy-ui-mcp-overlay-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let chat = Chat::new("pmcp");

    let mut cfg = entropy::EntropyConfig::default();
    cfg.mcp.insert(
        "github".into(),
        entropy::McpServerConfig {
            url: Some("https://api.githubcopilot.com/mcp".into()),
            bearer_token_env: Some("GITHUB_TOKEN".into()),
            enabled: true,
            ..Default::default()
        },
    );
    cfg.mcp.insert(
        "local-fs".into(),
        entropy::McpServerConfig {
            command: "npx".into(),
            args: vec!["-y".into(), "@modelcontextprotocol/server-filesystem".into(), ".".into()],
            enabled: false,
            ..Default::default()
        },
    );
    cfg.tools.push(entropy::CustomToolConfig {
        name: "lint".into(),
        description: "Run project linter".into(),
        command: "cargo clippy".into(),
        parameters: None,
        read_only: true,
    });

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat,
    );
    state.mcp_statuses = vec![
        entropy::McpServerStatus {
            name: "github".into(),
            command: "https://api.githubcopilot.com/mcp".into(),
            connected: true,
            tools: vec!["search_issues".into(), "get_pr".into()],
            resources: 1,
            prompts: 1,
            protocol: Some("2025-03-26".into()),
            error: None,
        },
        entropy::McpServerStatus {
            name: "local-fs".into(),
            command: "npx".into(),
            connected: false,
            tools: Vec::new(),
            resources: 0,
            prompts: 0,
            protocol: None,
            error: Some("disabled".into()),
        },
    ];

    // 1. `/mcp` opens the interactive MCP Manager overlay.
    state.handle_slash_command("/mcp");
    assert!(matches!(state.overlay, Some(Overlay::Mcp(_))));

    let mut term = Terminal::new(TestBackend::new(112, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains("MCP Manager")
            && screen.contains("[1] MCP Servers (2)")
            && screen.contains("[2] Custom Tools (1)")
            && screen.contains("github")
            && screen.contains("HTTP")
            && screen.contains("local-fs")
            && screen.contains("stdio")
            && screen.contains("search_issues"),
        "unexpected /mcp overlay render:\n{screen}"
    );

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 2. Space toggles enabled state in draft and marks pending changes.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
        &tx,
    );
    if let Some(Overlay::Mcp(mcp)) = &state.overlay {
        assert_eq!(mcp.draft_enabled.get("github"), Some(&false));
        assert!(state.mcp_draft_has_changes(mcp));
    } else {
        panic!("expected Overlay::Mcp");
    }

    // 3. `t` toggles `trust_readonly_hints` in draft.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE),
        &tx,
    );
    if let Some(Overlay::Mcp(mcp)) = &state.overlay {
        assert_eq!(mcp.draft_trust_ro.get("github"), Some(&true));
    }

    // 4. Tab switches to Custom Tools tab and shows `[[tools]]` entries.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let tools_tab = render_buf_text(term.backend().buffer());
    assert!(
        tools_tab.contains("lint") && tools_tab.contains("cargo clippy"),
        "expected Custom Tools tab content:\n{tools_tab}"
    );
    // Switch back to Tab 0.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE),
        &tx,
    );

    // 5. `a` opens inline Add MCP Server form, validates input, and adds a stdio server.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let add_screen = render_buf_text(term.backend().buffer());
    assert!(
        add_screen.contains("Add MCP Server") && add_screen.contains("Streamable HTTP"),
        "expected inline Add MCP Server form:\n{add_screen}"
    );
    // Type name `docs`, switch to stdio transport, enter command, submit with Ctrl+S (session).
    for ch in "docs".chars() {
        crate::input::handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &tx,
        );
    }
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &tx);
    for ch in r#"uvx mcp-docs --dir "my docs""#.chars() {
        crate::input::handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &tx,
        );
    }
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
        &tx,
    );
    let added = state.config.mcp.get("docs").expect("docs MCP server should be added");
    assert_eq!(added.command, "uvx");
    assert_eq!(added.args, vec!["mcp-docs", "--dir", "my docs"]);
    assert!(added.enabled);

    // 6. Two-press `x` removes the selected `docs` server (`Esc` cancels first press).
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
        &tx,
    );
    assert!(state.config.mcp.contains_key("docs"));
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &tx);
    assert!(
        matches!(state.overlay, Some(Overlay::Mcp(_))),
        "Esc should cancel delete confirm without closing overlay"
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
        &tx,
    );
    assert!(!state.config.mcp.contains_key("docs"), "second x should delete server");

    // 7. Enter applies pending draft toggles (`github` disabled, `trust_readonly_hints` true) and closes.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    assert!(state.overlay.is_none());
    assert!(!state.config.mcp["github"].enabled);
    assert!(state.config.mcp["github"].trust_readonly_hints);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn mcp_overlay_server_detail_view_inspects_tools_resources_prompts_and_toggles_per_tool_access() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let root = std::env::temp_dir().join(format!(
        "entropy-tui-mcp-detail-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut cfg = entropy::EntropyConfig::default();
    cfg.mcp.insert(
        "github".into(),
        entropy::McpServerConfig {
            url: Some("https://api.githubcopilot.com/mcp".into()),
            enabled: true,
            trust_readonly_hints: true,
            disabled_tools: vec!["delete_repo".into()],
            ..Default::default()
        },
    );

    let mut mgr_cfgs = std::collections::HashMap::new();
    mgr_cfgs.insert("github".into(), cfg.mcp["github"].clone());
    let tools = vec![
        entropy::McpToolInfo {
            qualified_name: "mcp__github__search_issues".into(),
            server: "github".into(),
            remote_name: "search_issues".into(),
            description: "Search GitHub issues by query".into(),
            input_schema: json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"}
                }
            }),
            read_only_hint: Some(true),
            destructive_hint: Some(false),
        },
        entropy::McpToolInfo {
            qualified_name: "mcp__github__create_comment".into(),
            server: "github".into(),
            remote_name: "create_comment".into(),
            description: "Post a comment on an issue".into(),
            input_schema: json!({
                "type": "object",
                "required": ["issue", "body"],
                "properties": {
                    "issue": {"type": "integer"},
                    "body": {"type": "string"}
                }
            }),
            read_only_hint: Some(false),
            destructive_hint: Some(false),
        },
        entropy::McpToolInfo {
            qualified_name: "mcp__github__delete_repo".into(),
            server: "github".into(),
            remote_name: "delete_repo".into(),
            description: "Permanently delete a repository".into(),
            input_schema: json!({
                "type": "object",
                "required": ["repo"],
                "properties": {"repo": {"type": "string"}}
            }),
            read_only_hint: Some(false),
            destructive_hint: Some(true),
        },
    ];
    let resources = vec![entropy::McpResourceInfo {
        server: "github".into(),
        uri: "github://repos/demo/README.md".into(),
        name: "README".into(),
        description: "Repository readme".into(),
        mime_type: Some("text/markdown".into()),
    }];
    let prompts = vec![entropy::McpPromptInfo {
        server: "github".into(),
        name: "review_pr".into(),
        description: "Review a pull request".into(),
        arguments: vec![entropy::mcp::McpPromptArgument {
            name: "pr_number".into(),
            description: "PR ID".into(),
            required: true,
        }],
    }];
    let statuses = vec![entropy::McpServerStatus {
        name: "github".into(),
        command: "https://api.githubcopilot.com/mcp".into(),
        connected: true,
        tools: vec![
            "mcp__github__search_issues".into(),
            "mcp__github__create_comment".into(),
        ],
        resources: 1,
        prompts: 1,
        protocol: Some("2025-03-26".into()),
        error: None,
    }];
    let mgr = std::sync::Arc::new(entropy::McpManager::from_static_catalog(
        mgr_cfgs, tools, resources, prompts, statuses,
    ));

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection::pending(&crate::connect::ConnectionSpec::default()),
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("mcp-detail"),
    );
    state.mcp_statuses = mgr.live_statuses();
    state.mcp_manager = Some(std::sync::Arc::clone(&mgr));

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    state.handle_slash_command("/mcp");

    // 1. Server list shows `2/3 tools` badge for partially disabled server.
    let mut term = Terminal::new(TestBackend::new(116, 32)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let list_screen = render_buf_text(term.backend().buffer());
    assert!(
        list_screen.contains("2/3 tools"),
        "expected partial tool count badge on server list:\n{list_screen}"
    );

    // 2. Pressing Enter with no pending changes opens the Server Detail view.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let detail_screen = render_buf_text(term.backend().buffer());
    for needle in [
        "MCP Server: github",
        "[1] Tools (2/3)",
        "[2] Resources (1)",
        "[3] Prompts (1)",
        "search_issues",
        "create_comment",
        "delete_repo",
        "[RO]",
        "[!]",
        "body* (string)",
        "issue* (integer)",
    ] {
        assert!(
            detail_screen.contains(needle),
            "expected `{needle}` in MCP server detail view:\n{detail_screen}"
        );
    }

    // Move selection to `search_issues` (index 2 alphabetically) and verify inspector updates.
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    crate::input::handle_key_event(&mut state, KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
    term.draw(|f| draw(f, &state)).unwrap();
    let search_screen = render_buf_text(term.backend().buffer());
    assert!(
        search_screen.contains("query* (string)") && search_screen.contains("limit (integer)"),
        "expected selected tool schema inspector to update:\n{search_screen}"
    );

    // 3. Switching to [2] Resources and [3] Prompts displays server resources & prompts.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let res_screen = render_buf_text(term.backend().buffer());
    assert!(
        res_screen.contains("github://repos/demo/README.md") && res_screen.contains("text/markdown"),
        "expected resource details:\n{res_screen}"
    );

    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let prompt_screen = render_buf_text(term.backend().buffer());
    assert!(
        prompt_screen.contains("review_pr") && prompt_screen.contains("pr_number*"),
        "expected prompt details:\n{prompt_screen}"
    );

    // 4. Back to Tools: filter with `/comment`, disable `create_comment` with Space,
    //    and apply live with Enter (no reconnect needed!).
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &tx,
    );
    for ch in "comment".chars() {
        crate::input::handle_key_event(
            &mut state,
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &tx,
        );
    }
    // Exit filter input mode (Enter confirms filter, keeping it active).
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    // Toggle the single filtered tool (`create_comment`) off.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
        &tx,
    );
    // Apply session-only (live!) and return to server list.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );

    // Overlay remains open on server list, config and live McpManager are updated immediately,
    // and NO reconnect was triggered (`mcp_pending` is still None).
    assert!(
        matches!(state.overlay, Some(Overlay::Mcp(ref m)) if m.detail.is_none()),
        "Enter inside detail view should return to server list"
    );
    assert!(
        state.mcp_pending.is_none(),
        "per-tool disabling should apply live without triggering MCP reconnect"
    );
    assert_eq!(
        state.config.mcp["github"].disabled_tools,
        vec!["create_comment", "delete_repo"]
    );
    assert_eq!(mgr.tool_count(), 1);
    assert_eq!(mgr.live_tools()[0].remote_name, "search_issues");
    assert_eq!(state.mcp_statuses[0].tools, vec!["mcp__github__search_issues"]);

    // 5. Re-enter detail view and press `a` to enable all tools live.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Right, KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    assert!(state.config.mcp["github"].disabled_tools.is_empty());
    assert_eq!(mgr.tool_count(), 3);
    assert_eq!(state.mcp_statuses[0].tools.len(), 3);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn multi_thread_status_bar_and_threads_overview_switch_close_and_archive() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use entropy::HarnessEvent;

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "entropy-ui-multi-threads-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));
    let mut chat1 = Chat::new("pmt");
    chat1.title = "Refactor auth".into();
    chat1.messages.push(json!({ "role": "user", "content": "Refactor auth" }));
    store.save(&mut chat1).unwrap();
    let id1 = chat1.id.clone();

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8787/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
            source_label: "Local".into(),
            profile: None,
            provider: Some("llama-server".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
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
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat1,
    );

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let mut term = Terminal::new(TestBackend::new(116, 30)).unwrap();

    // With 1 open thread, the multi-thread bar above the prompt is hidden.
    term.draw(|f| draw(f, &state)).unwrap();
    assert_eq!(state.threads_strip_rect.get().width, 0);

    // Simulate 4 open threads: 2 working, 1 asking for input, 1 idle.
    state.busy = true;
    state.allocate_turn_id();

    // Thread 2 (working)
    state.open_new_thread(true);
    let id2 = state.chat.id.clone();
    state.chat.title = "Build parser".into();
    state.chat.messages.push(json!({ "role": "user", "content": "Build parser" }));
    state.busy = true;
    let t2 = state.allocate_turn_id();

    // Thread 3 (asking for input via background ApprovalPending)
    state.open_new_thread(true);
    let id3 = state.chat.id.clone();
    state.chat.title = "Run migrations".into();
    state.chat.messages.push(json!({ "role": "user", "content": "Run migrations" }));
    state.busy = true;
    let t3 = state.allocate_turn_id();

    // Thread 4 (idle, currently focused)
    state.open_new_thread(true);
    let id4 = state.chat.id.clone();
    state.chat.title = "Write release notes".into();
    state.chat.messages.push(json!({ "role": "user", "content": "Write release notes" }));
    state.store.save(&mut state.chat).unwrap();

    // Route live events to background threads 2 and 3 without disturbing foreground thread 4.
    state.apply_event(crate::state::TuiEvent::Harness {
        turn_id: t2,
        event: HarnessEvent::Delta {
            chat: id2.clone(),
            content: "Implementing lexer...".into(),
            reasoning: String::new(),
        },
    });
    state.apply_event(crate::state::TuiEvent::ApprovalPending {
        turn_id: t3,
        chat: id3.clone(),
        call: "call_mig".into(),
        name: "bash".into(),
        arguments: r#"{"command":"sqlx migrate run"}"#.into(),
    });

    let counts = state.thread_counts();
    assert_eq!((counts.total, counts.working, counts.asking, counts.idle), (4, 2, 1, 1));

    // Render main TUI and verify the status line right above the prompt input!
    term.draw(|f| draw(f, &state)).unwrap();
    let main_screen = render_buf_text(term.backend().buffer());
    assert!(state.threads_strip_rect.get().width > 0);
    assert!(
        main_screen.contains("4 threads open.")
            && main_screen.contains("2 working.")
            && main_screen.contains("1 asking for input.")
            && main_screen.contains("1 idle.")
            && main_screen.contains(ALT_T_LABEL)
            && main_screen.contains("to show threads"),
        "expected multi-thread status bar above prompt:\n{main_screen}"
    );

    // Press Alt+T to open the Threads overview; it should auto-focus the asking thread (`id3`)!
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('t'), KeyModifiers::ALT),
        &tx,
    );
    assert!(matches!(
        state.overlay,
        Some(Overlay::Threads { selected: 2, tab: 0, .. })
    ));
    term.draw(|f| draw(f, &state)).unwrap();
    let threads_screen = render_buf_text(term.backend().buffer());
    assert!(
        threads_screen.contains("Threads — 4 open")
            && threads_screen.contains("ASKING")
            && threads_screen.contains("WORKING")
            && threads_screen.contains("IDLE")
            && threads_screen.contains("Run migrations")
            && threads_screen.contains("Build parser"),
        "expected Threads overview render:\n{threads_screen}"
    );

    // Press Enter to switch to the asking thread (`id3`) and verify its pending approval is active!
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    assert!(state.overlay.is_none());
    assert_eq!(state.chat.id, id3);
    assert!(state.pending_approval.is_some());

    // Reopen Threads overview with `/threads` and archive the idle thread (`id4`).
    state.handle_slash_command("/threads");
    if let Some(Overlay::Threads { selected, .. }) = &mut state.overlay {
        *selected = 3; // `id4` (idle)
    }
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.open_thread_count(), 3);
    assert!(state.store.load(&state.project_id, &id4).unwrap().archived);

    // Archived tab should list `Write release notes`; Enter restores & switches to it!
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &tx,
    );
    term.draw(|f| draw(f, &state)).unwrap();
    let archived_screen = render_buf_text(term.backend().buffer());
    assert!(
        archived_screen.contains("Archived (1)") && archived_screen.contains("Write release notes"),
        "expected archived thread in Archived tab:\n{archived_screen}"
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.chat.id, id4);
    assert!(!state.store.load(&state.project_id, &id4).unwrap().archived);
    assert_eq!(state.open_thread_count(), 4);

    // Closing a working thread (`id1`) requires two-press confirmation (`c` twice).
    state.open_threads_overlay();
    if let Some(Overlay::Threads { selected, .. }) = &mut state.overlay {
        *selected = 0; // `id1` (working)
    }
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.open_thread_count(), 4, "first press should only arm confirmation");
    assert!(matches!(
        state.overlay,
        Some(Overlay::Threads {
            confirm_action: Some(crate::state::ThreadConfirmAction::Close(ref cid)),
            ..
        }) if cid == &id1
    ));
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.open_thread_count(), 3, "second press should stop & close working thread");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn multi_thread_drag_guard_session_delete_bg_compact_and_subagent_usage() {
    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
    use entropy::{SubagentEvent, TokenUsage};

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "entropy-ui-multi-thread-regressions-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));

    let mut chat1 = Chat::new("pmtr");
    chat1.title = "Primary thread".into();
    chat1.messages.push(json!({ "role": "user", "content": "Hello primary" }));
    store.save(&mut chat1).unwrap();
    let id1 = chat1.id.clone();

    let mut archived_chat = Chat::new("pmtr");
    archived_chat.title = "Old archived thread".into();
    archived_chat.archived = true;
    archived_chat.messages.push(json!({ "role": "user", "content": "Old" }));
    store.save(&mut archived_chat).unwrap();

    let mut state = AppState::new(
        root.clone(),
        store,
        Connection {
            base_url: "http://127.0.0.1:8787/v1".into(),
            api_key: String::new(),
            model: "qwen3-coder".into(),
            context_window: 65_536,
            available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
            source_label: "Local".into(),
            profile: None,
            provider: Some("llama-server".into()),
            wire: entropy::WireProtocol::OpenAiCompletions,
            reasoning_effort: entropy::ReasoningEffort::Auto,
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
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat1,
    );
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. Start a compaction on Thread 1, then open Thread 2 (empty) -> Thread 1 is parked.
    state.busy = true;
    state.busy_label = Some("compacting…".into());
    let cseq = state.allocate_compact_seq();
    state.open_new_thread(true);
    let id2 = state.chat.id.clone();
    assert_eq!(state.open_thread_count(), 2);

    // Archiving an empty unsaved thread must return Err("empty") instead of claiming success.
    assert_eq!(state.archive_thread(&id2, false), Err("empty"));

    // CompactFinished for parked Thread 1 must clear its busy state.
    state.apply_event(crate::state::TuiEvent::CompactFinished {
        seq: cseq,
        chat_id: id1.clone(),
        result: Ok(None),
    });
    assert_eq!(
        state.open_thread_status(&id1),
        Some(crate::state::ThreadStatus::Idle),
        "background CompactFinished should transition parked thread back to Idle"
    );

    // 2. Background sub-agent usage accumulates and `stop_thread` stops sub-agent-only threads.
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::Started {
        id: "sub_bg".into(),
        parent_chat: id1.clone(),
        child_chat: None,
        role: "explorer".into(),
        title: "Explore".into(),
        prompt: "Inspect files".into(),
        model_label: "qwen3-coder".into(),
    }));
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::Usage {
        id: "sub_bg".into(),
        usage: TokenUsage {
            prompt_tokens: 120,
            completion_tokens: 45,
            total_tokens: 165,
            cached_tokens: 0,
            cache_write_tokens: 0,
        },
    }));
    let bg1 = state.background_threads.get(&id1).expect("bg1 parked");
    assert_eq!(bg1.subagent_usage.total_tokens, 165);
    assert_eq!(bg1.status(), crate::state::ThreadStatus::Working);
    assert!(
        bg1.activity_detail().contains("sub-agent"),
        "running sub-agent detail should show even when !busy, got: {}",
        bg1.activity_detail()
    );
    assert!(
        state.stop_thread(&id1),
        "stop_thread should stop a thread with running sub-agents"
    );

    // 3. Dragging a transcript selection across the multi-thread bar must NOT open /threads,
    //    whereas a left click on the bar DOES open /threads.
    let mut term = Terminal::new(TestBackend::new(110, 28)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let strip = state.threads_strip_rect.get();
    assert!(strip.width > 0);
    state.transcript_selection = Some(crate::state::TranscriptSelection {
        anchor: crate::state::SelectionPoint { line: 0, col: 0 },
        head: crate::state::SelectionPoint { line: 0, col: 1 },
        dragging: true,
        mode: crate::state::SelectionMode::Char,
    });
    crate::input::handle_mouse_event(
        &mut state,
        MouseEvent {
            kind: MouseEventKind::Drag(MouseButton::Left),
            column: strip.x + 2,
            row: strip.y,
            modifiers: KeyModifiers::NONE,
        },
    );
    assert!(
        state.overlay.is_none(),
        "mouse drag over threads strip must not open Threads overlay"
    );
    crate::input::handle_mouse_event(
        &mut state,
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: strip.x + 2,
            row: strip.y,
            modifiers: KeyModifiers::NONE,
        },
    );
    assert!(matches!(state.overlay, Some(Overlay::Threads { .. })));
    state.overlay = None;

    // 4. Deleting an open session from `/sessions` must remove it from open threads and keep
    //    archived sessions hidden from the refreshed `/sessions` list.
    state.switch_to_thread_or_session(&id1);
    assert_eq!(state.chat.id, id1);
    state.open_sessions_overlay();
    if let Some(Overlay::Sessions { items, .. }) = &state.overlay {
        assert_eq!(items.len(), 1, "archived session must stay excluded from /sessions");
        assert_eq!(items[0].id, id1);
    } else {
        panic!("expected Sessions overlay");
    }
    // Press Ctrl+D twice to confirm deletion of the currently active session `id1`.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
        &tx,
    );
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL),
        &tx,
    );
    assert!(
        state.open_thread_status(&id1).is_none(),
        "deleted session must not remain parked as a background thread"
    );
    if let Some(Overlay::Sessions { items, .. }) = &state.overlay {
        assert!(
            items.is_empty(),
            "archived sessions must not reappear in /sessions after deletion: {items:?}"
        );
    } else {
        panic!("expected Sessions overlay to remain open");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn multi_thread_archive_preserves_disk_state_close_clears_draft_and_tools_overlay_syncs_on_harness_switch() {
    use entropy::{ExternalHarnessKind, ExternalHarnessSpec, HandoffResult, SubagentEvent};

    let _theme_guard = THEME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "entropy-ui-multi-thread-review3-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let store = ChatStore::at(root.join("chats"));

    let mut chat1 = Chat::new("pmtr3");
    chat1.title = "Compacted thread".into();
    chat1.messages.push(json!({ "role": "user", "content": "Hello" }));
    store.save(&mut chat1).unwrap();
    let id1 = chat1.id.clone();

    // Simulate fresher compaction written to disk by `run_turn` while TUI holds stale `chat1`.
    let mut disk_chat = store.load("pmtr3", &id1).unwrap();
    disk_chat.set_compaction(1, "Fresh on-disk summary".into());
    store.save(&mut disk_chat).unwrap();

    let base_conn = Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
        source_label: "Local".into(),
        profile: None,
        provider: Some("llama-server".into()),
        wire: entropy::WireProtocol::OpenAiCompletions,
        reasoning_effort: entropy::ReasoningEffort::Auto,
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
        store.clone(),
        base_conn.clone(),
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        chat1,
    );

    // 1. Archiving an already-persisted thread must preserve fresher on-disk compaction state.
    assert!(state.archive_thread(&id1, false).is_ok());
    let archived_disk = store.load("pmtr3", &id1).unwrap();
    assert!(archived_disk.archived);
    assert_eq!(
        archived_disk.compaction.as_ref().map(|c| c.summary.as_str()),
        Some("Fresh on-disk summary"),
        "archive_thread must not overwrite fresher on-disk compaction with stale in-memory Chat"
    );

    // 2. Closing the sole open thread clears composer draft, pending images, and compact_seq.
    state.composer.insert_str("unsent draft");
    state.compact_seq = 9;
    let sole_id = state.chat.id.clone();
    assert!(state.close_thread(&sole_id, true).is_ok());
    assert!(state.composer.text.is_empty(), "closing sole thread must clear composer draft");
    assert_eq!(state.compact_seq, 0, "closing sole thread must reset compact_seq");

    // 3. Background subagent Context + Completed clears stale live stream and marks unread;
    //    background handoff clears stale mutation flags.
    state.chat.messages.push(json!({ "role": "user", "content": "Start work" }));
    let t1 = state.chat.id.clone();
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::Started {
        id: "sub_live".into(),
        parent_chat: t1.clone(),
        child_chat: None,
        role: "explorer".into(),
        title: "Explore".into(),
        prompt: "Check".into(),
        model_label: "qwen3-coder".into(),
    }));
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::LiveText {
        id: "sub_live".into(),
        text: "partial foreground stream".into(),
    }));
    state.last_turn_may_have_mutated_files = true;
    state.open_new_thread(true);
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::Context {
        id: "sub_live".into(),
        context_tokens: 4096,
        context_window: 32768,
        estimated: false,
        max_tokens: Some(8192),
        max_steps: 10,
        turn: 2,
        pruned_epochs: 1,
    }));
    state.apply_event(crate::state::TuiEvent::Subagent(SubagentEvent::Completed {
        id: "sub_live".into(),
        result: "Done".into(),
        usage: None,
        child_chat: None,
        patch_path: None,
    }));
    let bg = state.background_threads.get(&t1).expect("t1 parked");
    let sub = bg.active_subagents.get("sub_live").expect("sub_live");
    assert_eq!(sub.context_tokens, 4096);
    assert_eq!(sub.turn, 2);
    assert!(
        sub.live_text.is_none(),
        "background Completed must clear stale foreground live_text"
    );
    assert!(bg.unread, "standalone background subagent completion should mark unread");

    let hseq = state.allocate_compact_seq();
    state.background_threads.get_mut(&t1).unwrap().compact_seq = hseq;
    let new_chat = Chat::new("pmtr3");
    let new_id = new_chat.id.clone();
    state.apply_event(crate::state::TuiEvent::HandoffFinished {
        seq: hseq,
        source_chat_id: t1.clone(),
        result: Ok(Box::new(HandoffResult {
            chat: new_chat,
            brief: "summary".into(),
            next_goal: "next".into(),
            used_fallback: false,
            usage: None,
        })),
    });
    let bg_after = state.background_threads.get(&new_id).expect("handed-off bg");
    assert!(!bg_after.last_turn_may_have_mutated_files);
    assert!(!bg_after.turn_used_subagent);

    // 4. Switching between two external harnesses while Overlay::Tools is open resets selection & inspect.
    let mut claude_conn = base_conn.clone();
    claude_conn.external_harness = Some(Box::new(ExternalHarnessSpec {
        kind: ExternalHarnessKind::ClaudeCode,
        command: "claude".into(),
        args: Vec::new(),
        env: Default::default(),
    }));
    let mut codex_conn = base_conn.clone();
    codex_conn.external_harness = Some(Box::new(ExternalHarnessSpec {
        kind: ExternalHarnessKind::Codex,
        command: "codex".into(),
        args: Vec::new(),
        env: Default::default(),
    }));
    state.connection = claude_conn;
    state.open_tools_overlay();
    if let Some(Overlay::Tools {
        selected,
        inspect,
        read_only,
        ..
    }) = &mut state.overlay
    {
        assert!(*read_only);
        *selected = 3;
        *inspect = Some(crate::state::ToolInspectState {
            scroll: 5,
            show_canonical: false,
        });
    }
    state.apply_event(crate::state::TuiEvent::Connected {
        seq: state.connect_seq,
        chat_id: None,
        connection: Box::new(codex_conn),
    });
    if let Some(Overlay::Tools {
        selected,
        inspect,
        read_only,
        ..
    }) = &state.overlay
    {
        assert!(*read_only);
        assert_eq!(*selected, 0, "switching external harnesses must reset selected tool");
        assert!(inspect.is_none(), "switching external harnesses must close stale tool inspector");
    } else {
        panic!("expected Tools overlay");
    }

    // 5. `/clear` clears ONLY the active thread's per-chat `FileReadTracker` while preserving
    //    parked background threads' file fingerprints.
    let tracked_file = root.join("sample.rs");
    let content = b"fn main() {}\n";
    std::fs::write(&tracked_file, content).unwrap();
    let fg_id = state.chat.id.clone();
    state
        .sessions
        .file_tracker_for_chat(&fg_id)
        .record(&tracked_file, content);
    state
        .sessions
        .file_tracker_for_chat(&new_id)
        .record(&tracked_file, content);
    state.chat.messages.push(json!({ "role": "user", "content": "msg" }));
    let _ = state.handle_slash_command("/clear");
    assert!(
        state.sessions.file_tracker_for_chat(&fg_id).is_empty(),
        "/clear must clear the active thread's own file_tracker even while background threads are open"
    );
    assert!(
        !state
            .sessions
            .file_tracker_for_chat(&new_id)
            .is_fresh(&tracked_file, b"externally modified\n"),
        "/clear on foreground must preserve parked background thread's file_tracker fingerprints"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn command_palette_renders_keys_right_aligned_scrollbar_footer_and_accessible_mode() {
    let root = std::env::temp_dir().join(format!("entropy-tui-ui-palette-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::create_dir_all(&root);
    let store = ChatStore::at(root.join("chats"));
    let conn = Connection {
        base_url: "http://127.0.0.1:8787/v1".into(),
        api_key: String::new(),
        model: "qwen3-coder".into(),
        context_window: 65_536,
        available_models: vec![ModelInfo::new("qwen3-coder", Some(65_536))],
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
    };
    let mut state = AppState::new(
        root.clone(),
        store,
        conn,
        entropy::EntropyConfig::default(),
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("p1"),
    );
    let render = |st: &AppState, w: u16, h: u16| -> (String, ratatui::buffer::Buffer) {
        let mut t = Terminal::new(TestBackend::new(w, h)).unwrap();
        t.draw(|f| draw(f, st)).unwrap();
        let buf = t.backend().buffer().clone();
        (render_buf_text(&buf), buf)
    };

    // Unfiltered: title with position, rows with kind tags, right-aligned key chips, scrollbar.
    state.open_command_palette();
    let (screen, buf) = render(&state, 120, 32);
    assert!(screen.contains("Command Palette (1/"), "palette title missing:\n{screen}");
    assert!(screen.contains("Toggle Plan / Build mode"), "action row missing:\n{screen}");
    let plan_line = screen
        .lines()
        .find(|l| l.contains("Toggle Plan / Build mode"))
        .unwrap();
    assert!(plan_line.contains("action"), "kind tag missing: {plan_line}");
    assert!(plan_line.contains("/plan"), "slash alias missing: {plan_line}");
    let keys_at = plan_line.find(" Shift+Tab ").expect("keybinding chip missing");
    let label_at = plan_line.find("Toggle Plan").unwrap();
    assert!(
        keys_at > label_at + 40,
        "keybinding should be right-aligned: {plan_line}"
    );
    assert!(screen.contains("Enter runs `toggle_plan_mode`"), "footer missing:\n{screen}");
    assert!(screen.contains("╭ Command Palette"), "rounded border expected in normal mode");
    // Unified scrollbar thumb (accent) on the overflowing list's right edge.
    let thumb = (0..buf.area.height).any(|y| {
        (0..buf.area.width).any(|x| {
            let cell = &buf[(x, y)];
            cell.symbol() == "█" && cell.fg == c_accent()
        })
    });
    assert!(thumb, "palette list should render the unified scrollbar:\n{screen}");

    // Filtered to a command needing an argument: footer explains insertion.
    if let Some(Overlay::Palette(p)) = &mut state.overlay {
        p.filter = "/goal".into();
        p.selected = 0;
    }
    let (screen, _) = render(&state, 120, 32);
    assert!(screen.contains("/goal"), "filtered row missing:\n{screen}");
    assert!(
        screen.contains("Enter inserts `/goal` into the composer"),
        "insert footer missing:\n{screen}"
    );

    // No matches.
    if let Some(Overlay::Palette(p)) = &mut state.overlay {
        p.filter = "zzqqxx".into();
    }
    let (screen, _) = render(&state, 120, 32);
    assert!(screen.contains("No commands or actions match"), "empty state missing:\n{screen}");

    // Accessible mode: plain borders and an ASCII selection marker; narrow terminals don't panic.
    state.accessible_mode = true;
    if let Some(Overlay::Palette(p)) = &mut state.overlay {
        p.filter = "model".into();
    }
    let (screen, _) = render(&state, 90, 24);
    assert!(
        screen.contains("┌ Command Palette"),
        "accessible mode must use plain borders:\n{screen}"
    );
    assert!(screen.contains("> action Switch model"), "accessible marker missing:\n{screen}");
    let _ = render(&state, 40, 12);

    // `/keys` viewer lists the palette shortcut.
    state.overlay = Some(Overlay::Shortcuts { scroll: 0 });
    let (screen, _) = render(&state, 120, 40);
    assert!(screen.contains("Ctrl+P") && screen.contains("Command palette"), "shortcut missing:\n{screen}");

    let _ = std::fs::remove_dir_all(&root);
}

fn click_transcript_row(state: &mut AppState, row: u16) {
    for kind in [
        crossterm::event::MouseEventKind::Down(crossterm::event::MouseButton::Left),
        crossterm::event::MouseEventKind::Up(crossterm::event::MouseButton::Left),
    ] {
        let _ = crate::input::handle_mouse_event(
            state,
            crossterm::event::MouseEvent {
                kind,
                column: 6,
                row,
                modifiers: crossterm::event::KeyModifiers::NONE,
            },
        );
    }
}

fn activity_row(state: &AppState, start: usize) -> Option<u16> {
    state
        .transcript_hit_rows
        .borrow()
        .iter()
        .find_map(|(row, act)| {
            (*act == crate::state::TranscriptRowAction::ToggleActivityGroup(start)).then_some(*row)
        })
}

#[test]
fn grouped_tool_activity_collapses_runs_keeps_failures_and_expands_on_click() {
    let (mut state, root) = selection_test_state("grouped-activity");
    assert_eq!(
        state.transcript_verbosity(),
        crate::state::TranscriptVerbosity::Grouped,
        "grouped activity rows are the default transcript verbosity"
    );
    state.chat.messages = vec![
        json!({ "role": "user", "content": "Fix the alpha bug" }),
        json!({ "role": "assistant", "content": "", "reasoning": "Inspect the sources first.", "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"paths":["alpha.rs","beta.rs"]}"#}},
            {"id": "g1", "type": "function", "function": {"name": "grep", "arguments": r#"{"pattern":"alpha"}"#}},
        ]}),
        json!({ "role": "tool", "tool_call_id": "r1", "content": "   1 | fn alpha_unique_marker() {}" }),
        json!({ "role": "tool", "tool_call_id": "g1", "content": "alpha.rs:1: grep_hit_marker" }),
        json!({ "role": "assistant", "content": "", "tool_calls": [
            {"id": "b1", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo test"}"#}},
            {"id": "e1", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"alpha.rs"}"#}},
        ]}),
        json!({ "role": "tool", "tool_call_id": "b1", "content": "boom_failure_marker\n(exit code 101)" }),
        json!({ "role": "tool", "tool_call_id": "e1", "content": "--- a/alpha.rs\n+++ b/alpha.rs\n@@ -1 +1,2 @@\n-old_line_marker\n+new\n+more" }),
        json!({ "role": "assistant", "content": "All done here." }),
    ];
    state.tool_durations_ms.insert("b1".into(), 2_500);
    let mut term = Terminal::new(TestBackend::new(120, 40)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains(
            "▸ Read 2 files, searched 1 pattern, edited 1 file (+2 −1), ran 1 command (1 failed) · 2.5s"
        ),
        "expected one collapsed activity row:\n{screen}"
    );
    assert!(screen.contains("Fix the alpha bug") && screen.contains("All done here."));
    assert!(
        screen.contains("boom_failure_marker"),
        "failed tool results must stay individually visible:\n{screen}"
    );
    assert!(
        !screen.contains("alpha_unique_marker")
            && !screen.contains("old_line_marker")
            && !screen.contains("✦ Thought"),
        "successful tool cards and interleaved reasoning should be folded into the row:\n{screen}"
    );

    // Clicking the row expands the group in place (cards + reasoning), clicking again collapses.
    let row = activity_row(&state, 1).expect("activity row should be clickable");
    click_transcript_row(&mut state, row);
    assert!(state.expanded_activity_groups.contains(&1));
    term.draw(|f| draw(f, &state)).unwrap();
    let expanded = render_buf_text(term.backend().buffer());
    assert!(
        expanded.contains("▾ Read 2 files")
            && expanded.contains("┃ ✓ read")
            && expanded.contains("old_line_marker"),
        "expected expanded group to show its tool cards:\n{expanded}"
    );
    // (A second click here would register as a double-click selection, so toggle directly.)
    assert!(
        activity_row(&state, 1).is_some(),
        "expanded header stays clickable"
    );
    assert!(!state.toggle_activity_group(1));
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(render_buf_text(term.backend().buffer()).contains("▸ Read 2 files"));

    // `Ctrl+E` (expand_tools) reveals every card; grouping steps aside.
    state.expand_tools = true;
    term.draw(|f| draw(f, &state)).unwrap();
    let verbose = render_buf_text(term.backend().buffer());
    assert!(!verbose.contains("▸ Read 2 files") && verbose.contains("old_line_marker"));
    state.expand_tools = false;

    // A non-empty `Ctrl+F` query ungroups so matches inside tool output are found and visible.
    state.open_transcript_search();
    assert!(state.activity_grouping_active());
    state.transcript_search.as_mut().unwrap().query = "grep_hit_marker".into();
    assert!(!state.activity_grouping_active());
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(render_buf_text(term.backend().buffer()).contains("grep_hit_marker"));
    state.close_transcript_search();

    // `/tools normal` restores one card per call; `/tools grouped` brings the rows back.
    let _ = state.handle_slash_command("/tools normal");
    term.draw(|f| draw(f, &state)).unwrap();
    let normal = render_buf_text(term.backend().buffer());
    assert!(!normal.contains("▸ Read 2 files") && normal.contains("┃ ✓ read"));
    let _ = state.handle_slash_command("/tools grouped");
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(render_buf_text(term.backend().buffer()).contains("▸ Read 2 files"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn grouped_tool_activity_shows_live_action_and_refreshes_rows_as_runs_grow() {
    let (mut state, root) = selection_test_state("grouped-live");
    state.chat.messages = vec![
        json!({ "role": "user", "content": "Build it" }),
        json!({ "role": "assistant", "content": "", "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"alpha.rs"}"#}},
        ]}),
        json!({ "role": "tool", "tool_call_id": "r1", "content": "   1 | fn alpha() {}" }),
        json!({ "role": "assistant", "content": "", "tool_calls": [
            {"id": "b1", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"cargo build"}"#}},
        ]}),
    ];
    state.busy = true;
    state
        .live_tool_outputs
        .insert("b1".into(), "live_body_marker compiling\n".into());
    state.live_tool_output_gen = 1;
    let mut term = Terminal::new(TestBackend::new(110, 30)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let live = render_buf_text(term.backend().buffer());
    assert!(
        live.contains("▸ Read alpha.rs"),
        "single-call rows use a specific label:\n{live}"
    );
    assert!(
        live.contains("cargo build") && !live.contains("live_body_marker"),
        "running call shows one live header line without its output body:\n{live}"
    );

    // The call finishes while still busy: the open row is rebuilt every frame.
    state.live_tool_outputs.remove("b1");
    state
        .chat
        .messages
        .push(json!({ "role": "tool", "tool_call_id": "b1", "content": "ok\n(exit code 0)" }));
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(render_buf_text(term.backend().buffer()).contains("▸ Read 1 file, ran 1 command"));

    // Idle with the group at the very end: it is committed to the cached prefix. If the run then
    // grows without a busy flip, the guard rebuilds the prefix so the row is never stale.
    state.busy = false;
    term.draw(|f| draw(f, &state)).unwrap();
    assert!(
        state
            .transcript_cache
            .borrow()
            .prefix_activity_guard
            .is_some()
    );
    state.chat.messages.push(json!({ "role": "assistant", "content": "", "tool_calls": [
        {"id": "g1", "type": "function", "function": {"name": "grep", "arguments": r#"{"pattern":"fn"}"#}},
    ]}));
    state
        .chat
        .messages
        .push(json!({ "role": "tool", "tool_call_id": "g1", "content": "alpha.rs:1: fn alpha" }));
    term.draw(|f| draw(f, &state)).unwrap();
    let grown = render_buf_text(term.backend().buffer());
    assert!(
        grown.contains("▸ Read 1 file, searched 1 pattern, ran 1 command")
            && !grown.contains("▸ Read 1 file, ran 1 command"),
        "expected refreshed row after the run grew:\n{grown}"
    );

    state
        .chat
        .messages
        .push(json!({ "role": "assistant", "content": "Build is green." }));
    term.draw(|f| draw(f, &state)).unwrap();
    let done = render_buf_text(term.backend().buffer());
    assert!(done.contains("Build is green.") && done.contains("▸ Read 1 file, searched 1 pattern"));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn rewind_picker_shows_compact_before_hint_and_compacted_turns() {
    let (mut state, root) = selection_test_state("rewind-compact-hint");
    state.chat.messages = vec![
        json!({ "role": "user", "content": "first prompt" }),
        json!({ "role": "assistant", "content": "one" }),
        json!({ "role": "user", "content": "second prompt" }),
        json!({ "role": "assistant", "content": "two" }),
    ];
    state.chat.set_compaction(2, "- summary".into());
    state.open_rewind_overlay();
    let mut term = Terminal::new(TestBackend::new(140, 40)).unwrap();
    term.draw(|f| draw(f, &state)).unwrap();
    let screen = render_buf_text(term.backend().buffer());
    assert!(
        screen.contains("c compact before"),
        "rewind footer should advertise summarize-up-to-here:\n{screen}"
    );
    assert!(
        screen.contains("[compacted]") && screen.contains("first prompt"),
        "turns behind the summary checkpoint are tagged:\n{screen}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn live_tool_body_shows_latest_progress_frame_instead_of_every_frame() {
    // `curl -#`-style output: thousands of `\r` frames on one line, with ANSI colour.
    let mut live = String::from("Downloading\n");
    for pct in 0..2_000 {
        live.push_str(&format!("\r\x1b[32m{:#<40}\x1b[0m {pct:>4}", ""));
    }
    let lines = super::transcript::build_live_tool_body_lines(&live, false, 100);
    let text: String = lines
        .iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(lines.len() <= 6, "expected a couple of rows, got {}:\n{text}", lines.len());
    assert!(text.contains("1999"), "latest frame must be shown:\n{text}");
    assert!(!text.contains("[32m"), "ANSI codes must not leak into the body:\n{text}");
}
