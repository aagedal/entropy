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
