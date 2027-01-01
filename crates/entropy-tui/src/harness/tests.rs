use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use entropy::{
    ApprovalPolicy, Chat, ChatStore, EntropyConfig, EventSink, ExternalHarnessKind,
    ExternalHarnessSpec, HarnessEvent, ReasoningEffort, ReasoningSummary, SandboxMode,
    SessionManager, find_harness_preset,
};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use serde_json::json;
use tokio::sync::{mpsc, watch};

use super::{
    ExternalHarnessRuntime, ExternalTurnRequest, codex, normalize_external_tool_call,
};
use crate::connect::{Connection, ConnectionSpec};
use crate::state::{AppState, ProviderTarget, WorkspaceCapabilities};

#[derive(Default)]
struct RecordingSink {
    events: Mutex<Vec<HarnessEvent>>,
}

impl RecordingSink {
    fn snapshot(&self) -> Vec<HarnessEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: HarnessEvent) {
        self.events.lock().unwrap().push(event);
    }
}

fn python_bin() -> String {
    #[cfg(windows)]
    {
        if entropy::find_binary_on_path("python").is_some() {
            return "python".into();
        }
    }
    if entropy::find_binary_on_path("python3").is_some() {
        "python3".into()
    } else {
        "python".into()
    }
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "entropy-ext-harness-test-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn external_harness_presets_and_profile_resolution_and_trust_gating() {
    assert!(find_harness_preset("claude-code").is_some());
    assert!(find_harness_preset("claude-cli").is_some());
    assert!(find_harness_preset("codex").is_some());
    assert!(find_harness_preset("antigravity").is_some());
    assert!(find_harness_preset("agy").is_some());
    assert!(find_harness_preset("opencode").is_some());
    assert!(find_harness_preset("gemini-cli").is_some());
    // Must not hijack the Anthropic or Gemini API presets.
    assert!(find_harness_preset("claude").is_none());
    assert!(find_harness_preset("gemini").is_none());

    let dir = temp_dir("cfg-trust");
    let cfg_path = dir.join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
profile = "my-acp"

[profiles.my-acp]
harness = "acp"
command = "goose"
args = ["acp", "--verbose"]
model = "claude-sonnet"
env = { GOOSE_MODE = "auto" }
"#,
    )
    .unwrap();
    let cfg = EntropyConfig::load_file(&cfg_path).unwrap();

    let resolved = cfg.resolve_endpoint(None, None);
    let ext = resolved
        .external_harness
        .expect("custom ACP profile should resolve to external_harness");
    assert_eq!(ext.kind, ExternalHarnessKind::Acp);
    assert_eq!(ext.command, "goose");
    assert_eq!(ext.args, vec!["acp", "--verbose"]);
    assert_eq!(ext.env.get("GOOSE_MODE").map(String::as_str), Some("auto"));
    assert_eq!(resolved.model.as_deref(), Some("claude-sonnet"));

    // Untrusted workspace config defining an external harness profile must require trust!
    let split = cfg.split_safe_and_sensitive();
    assert!(split.has_sensitive());
    let joined = split.sensitive_items.join("\n");
    assert!(
        joined.contains("harness=acp") && joined.contains("command=`goose`"),
        "expected trust prompt to list external harness command, got:\n{joined}"
    );
    assert!(split.safe.profiles.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn normalize_external_tool_calls_maps_common_cli_names() {
    let (name, args) = normalize_external_tool_call("Bash", &json!({ "command": "cargo test" }));
    assert_eq!(name, "bash");
    assert!(args.contains("cargo test"));

    let (name, args) = normalize_external_tool_call(
        "Edit",
        &json!({ "file_path": "src/main.rs", "old_string": "a", "new_string": "b" }),
    );
    assert_eq!(name, "edit");
    let parsed: serde_json::Value = serde_json::from_str(&args).unwrap();
    assert_eq!(parsed["path"], "src/main.rs");
    assert_eq!(parsed["old"], "a");
    assert_eq!(parsed["new"], "b");
}

#[tokio::test]
async fn acp_client_driver_streams_tools_tasks_usage_and_approvals() {
    let script = r#"
import json, sys

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": True}
            }
        }), flush=True)
    elif method == "session/new":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"sessionId": "acp-sess-42"}
        }), flush=True)
    elif method == "session/set_mode":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": "Checking workspace..."}
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "plan",
                "entries": [{"content": "Inspect files", "status": "completed"}]
            }}
        }), flush=True)
        # Reverse permission request
        print(json.dumps({
            "jsonrpc": "2.0", "id": 99, "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": {
                    "toolCallId": "tc-1",
                    "title": "bash",
                    "rawInput": {"command": "echo hi"}
                },
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once", "name": "Allow"},
                    {"optionId": "reject_once", "kind": "reject_once", "name": "Deny"}
                ]
            }
        }), flush=True)
        perm_resp = json.loads(sys.stdin.readline())
        assert perm_resp["id"] == 99
        assert perm_resp["result"]["outcome"]["optionId"] == "allow_once"

        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "title": "bash",
                "rawInput": {"command": "echo hi"},
                "status": "in_progress"
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "content": [{"type": "content", "content": {"type": "text", "text": "hi\n(exit code 0)"}}]
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "Done from ACP!"}
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "usage_update",
                "used": 1234, "size": 128000
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"stopReason": "end_turn"}
        }), flush=True)
"#;

    let dir = temp_dir("acp");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    let (_stop_tx, stop_rx) = watch::channel(false);
    let (_steer_tx, steer_rx) = mpsc::unbounded_channel();
    let (_fu_tx, fu_rx) = mpsc::unbounded_channel();

    // Auto-approve the incoming reverse permission request via SessionManager.
    let sess_approver = Arc::clone(&sessions);
    let cid = chat.id.clone();
    let approver = tokio::spawn(async move {
        for _ in 0..200 {
            let pending = sess_approver.pending_approvals(&cid);
            if let Some(call) = pending.first() {
                sess_approver.answer(&cid, &call.id, true);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    });

    let req = ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::Acp,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("mock-acp".into()),
        workspace_root: dir.clone(),
        prompt: "Say hi".into(),
        model: None,
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store,
    };

    runtime
        .run_turn(&sessions, sink.clone(), req, &mut chat, stop_rx, steer_rx, fu_rx)
        .await
        .expect("ACP turn should succeed");
    approver.await.unwrap();

    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("acp-sess-42")
    );
    assert_eq!(chat.tasks.len(), 1);
    assert!(chat.messages.iter().any(|m| m["role"] == "tool" && m["name"] == "bash"));
    assert!(
        chat.messages
            .iter()
            .any(|m| m["role"] == "assistant" && m["content"] == "Done from ACP!")
    );
    let events = sink.snapshot();
    assert!(events.iter().any(|e| matches!(e, HarnessEvent::Approval { .. })));
    assert!(events.iter().any(|e| matches!(e, HarnessEvent::Usage { used: 1234, .. })));

    runtime.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn claude_native_driver_streams_approves_and_resumes_session() {
    let script = r#"
import json, sys

args = sys.argv[1:]
assert "--input-format" in args and "stream-json" in args
assert "--output-format" in args
user_line = json.loads(sys.stdin.readline())
assert user_line["type"] == "user"
resumed = "--resume" in args

print(json.dumps({
    "type": "system", "subtype": "init",
    "session_id": "claude-sess-77",
    "model": "claude-sonnet-4-5"
}), flush=True)

if not resumed:
    print(json.dumps({
        "type": "control_request",
        "request_id": "req-1",
        "request": {
            "subtype": "can_use_tool",
            "tool_name": "Bash",
            "input": {"command": "ls"}
        }
    }), flush=True)
    resp = json.loads(sys.stdin.readline())
    assert resp["response"]["response"]["behavior"] == "allow"

    print(json.dumps({
        "type": "assistant", "session_id": "claude-sess-77",
        "message": {"content": [{"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "ls"}}]}
    }), flush=True)
    print(json.dumps({
        "type": "user", "session_id": "claude-sess-77",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "tu-1", "content": "README.md"}]}
    }), flush=True)

print(json.dumps({
    "type": "stream_event", "session_id": "claude-sess-77",
    "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Resumed!" if resumed else "Hello from Claude CLI!"}}
}), flush=True)
print(json.dumps({
    "type": "assistant", "session_id": "claude-sess-77",
    "message": {"content": [{"type": "text", "text": "Resumed!" if resumed else "Hello from Claude CLI!"}]}
}), flush=True)
print(json.dumps({
    "type": "result", "session_id": "claude-sess-77", "is_error": False,
    "total_cost_usd": 0.012,
    "usage": {"input_tokens": 500, "output_tokens": 40, "cache_read_input_tokens": 100}
}), flush=True)
"#;

    let dir = temp_dir("claude");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    // Turn 1 with interactive approval
    let sess_approver = Arc::clone(&sessions);
    let cid = chat.id.clone();
    let approver = tokio::spawn(async move {
        for _ in 0..200 {
            let pending = sess_approver.pending_approvals(&cid);
            if let Some(call) = pending.first() {
                sess_approver.answer(&cid, &call.id, true);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    });

    let make_req = |prompt: &str| ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::ClaudeCode,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("claude-code".into()),
        workspace_root: dir.clone(),
        prompt: prompt.into(),
        model: Some("sonnet".into()),
        reasoning_effort: ReasoningEffort::High,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store: store.clone(),
    };

    let (_s1, stop_rx1) = watch::channel(false);
    let (_st1, steer_rx1) = mpsc::unbounded_channel();
    let (_f1, fu_rx1) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("First"), &mut chat, stop_rx1, steer_rx1, fu_rx1)
        .await
        .expect("Claude turn 1 should succeed");
    approver.await.unwrap();

    assert_eq!(
        chat.external_session.as_ref().map(|s| (s.kind, s.session_id.as_str())),
        Some((ExternalHarnessKind::ClaudeCode, "claude-sess-77"))
    );
    assert!(chat.messages.iter().any(|m| m["content"] == "Hello from Claude CLI!"));

    // Turn 2 should automatically pass `--resume claude-sess-77`!
    let (_s2, stop_rx2) = watch::channel(false);
    let (_st2, steer_rx2) = mpsc::unbounded_channel();
    let (_f2, fu_rx2) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("Second"), &mut chat, stop_rx2, steer_rx2, fu_rx2)
        .await
        .expect("Claude turn 2 resume should succeed");
    assert!(chat.messages.iter().any(|m| m["content"] == "Resumed!"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn claude_native_driver_separates_context_occupancy_from_turn_totals() {
    let script = r#"
import json, sys
sys.stdin.readline()
def out(o):
    print(json.dumps(o), flush=True)
out({"type": "system", "subtype": "init", "session_id": "s1", "model": "claude-opus-4-6"})
def start(inp, cr, parent=None):
    out({"type": "stream_event", "session_id": "s1", "parent_tool_use_id": parent,
         "event": {"type": "message_start", "message": {"usage": {
             "input_tokens": inp, "cache_read_input_tokens": cr,
             "cache_creation_input_tokens": 0, "output_tokens": 1}}}})
def delta(o, parent=None):
    out({"type": "stream_event", "session_id": "s1", "parent_tool_use_id": parent,
         "event": {"type": "message_delta", "usage": {"output_tokens": o}}})
start(10, 1000); delta(50)
start(90000, 0, parent="tu-task"); delta(400, parent="tu-task")
start(20, 1050); delta(30)
out({"type": "result", "session_id": "s1", "is_error": False, "total_cost_usd": 0.5,
     "usage": {"input_tokens": 90030, "cache_read_input_tokens": 2050,
               "cache_creation_input_tokens": 0, "output_tokens": 480},
     "modelUsage": {
         "claude-opus-4-6": {"inputTokens": 30, "cacheReadInputTokens": 2050, "contextWindow": 1000000},
         "claude-haiku-4-5": {"inputTokens": 90000, "contextWindow": 200000}}})
"#;
    let dir = temp_dir("claude-usage");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();
    let req = ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::ClaudeCode,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("claude-code".into()),
        workspace_root: dir.clone(),
        prompt: "Go".into(),
        model: None,
        reasoning_effort: ReasoningEffort::High,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store,
    };
    let (_s, stop_rx) = watch::channel(false);
    let (_st, steer_rx) = mpsc::unbounded_channel();
    let (_f, fu_rx) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), req, &mut chat, stop_rx, steer_rx, fu_rx)
        .await
        .expect("Claude turn should succeed");

    let events = sink.snapshot();
    let usages: Vec<(u64, u64)> = events
        .iter()
        .filter_map(|e| match e {
            HarnessEvent::Usage { used, size, .. } => Some((*used, *size)),
            _ => None,
        })
        .collect();
    assert!(usages.iter().all(|(used, _)| *used < 90_000), "subagent usage leaked: {usages:?}");
    assert_eq!(usages.last(), Some(&(20 + 1050 + 30, 1_000_000)));
    let m = events
        .iter()
        .rev()
        .find_map(|e| match e {
            HarnessEvent::Metrics { metrics, .. } => Some(metrics.clone()),
            _ => None,
        })
        .expect("turn metrics");
    assert_eq!((m.prompt_tokens, m.completion_tokens, m.cached_tokens), (92_080, 480, 2050));
    assert_eq!(m.estimated_cost_usd, Some(0.5));

    // The turn lands in the `/stats` ledger under the init model, labelled as Claude Code, and
    // its reported cost wins over the pricing table.
    let ledger = entropy::UsageStore::for_chat_store(&ChatStore::at(dir.join("chats")))
        .load()
        .expect("usage ledger");
    let rec = ledger
        .models
        .values()
        .find(|r| r.harness == "Claude Code")
        .expect("Claude Code usage recorded");
    assert_eq!(rec.model, "claude-opus-4-6");
    assert_eq!(rec.provider, "Claude Code");
    assert!(!rec.is_local);
    assert_eq!((rec.turns, rec.prompt_tokens, rec.completion_tokens), (1, 92_080, 480));
    let summary = entropy::UsageStatsSummary::build(&ledger, &BTreeMap::new());
    assert_eq!(summary.models[0].pricing_source, entropy::PricingSource::Reported);
    assert_eq!(summary.models[0].estimated_cost_usd, Some(0.5));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn codex_native_driver_probes_models_streams_approves_and_compacts() {
    let script = r#"
import json, sys

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"userAgent": "codex-mock"}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "model/list":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"data": [
                {"id": "gpt-5.3-codex", "model": "gpt-5.3-codex", "displayName": "GPT-5.3 Codex", "isDefault": True, "hidden": False}
            ]}
        }), flush=True)
    elif method == "thread/start":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"thread": {"id": "codex-thr-9"}, "model": "gpt-5.3-codex-live"}
        }), flush=True)
    elif method == "thread/resume":
        tid = msg["params"]["threadId"]
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"thread": {"id": tid}}
        }), flush=True)
    elif method == "thread/compact/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif method == "turn/start":
        tid = msg["params"]["threadId"]
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"turn": {"id": "turn-1"}}}), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/reasoning/summaryTextDelta",
            "params": {"threadId": tid, "turnId": "turn-1", "itemId": "r1", "summaryIndex": 0, "delta": "Planning..."}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/started",
            "params": {"threadId": tid, "turnId": "turn-1", "startedAtMs": 1, "item": {
                "type": "commandExecution", "id": "cmd-1", "command": "echo ok", "cwd": "."
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "id": 500, "method": "item/commandExecution/requestApproval",
            "params": {"threadId": tid, "turnId": "turn-1", "itemId": "cmd-1", "startedAtMs": 1, "command": "echo ok"}
        }), flush=True)
        resp = json.loads(sys.stdin.readline())
        assert resp["id"] == 500 and resp["result"]["decision"] == "accept"

        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/commandExecution/outputDelta",
            "params": {"threadId": tid, "turnId": "turn-1", "itemId": "cmd-1", "delta": "ok\n"}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/completed",
            "params": {"threadId": tid, "turnId": "turn-1", "completedAtMs": 2, "item": {
                "type": "commandExecution", "id": "cmd-1", "command": "echo ok", "aggregatedOutput": "ok\n", "exitCode": 0, "status": "completed"
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/agentMessage/delta",
            "params": {"threadId": tid, "turnId": "turn-1", "itemId": "m1", "delta": "All done from Codex!"}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/completed",
            "params": {"threadId": tid, "turnId": "turn-1", "completedAtMs": 3, "item": {
                "type": "agentMessage", "id": "m1", "text": "All done from Codex!"
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "thread/tokenUsage/updated",
            "params": {"threadId": tid, "turnId": "turn-1", "tokenUsage": {
                "modelContextWindow": 400000,
                "last": {"inputTokens": 900, "outputTokens": 50, "cachedInputTokens": 200, "reasoningOutputTokens": 10, "totalTokens": 950},
                "total": {"inputTokens": 900, "outputTokens": 50, "cachedInputTokens": 200, "reasoningOutputTokens": 10, "totalTokens": 950}
            }}
        }), flush=True)
        # Second model call of the same turn, then a re-sent identical snapshot.
        for _ in range(2):
            print(json.dumps({
                "jsonrpc": "2.0", "method": "thread/tokenUsage/updated",
                "params": {"threadId": tid, "turnId": "turn-1", "tokenUsage": {
                    "modelContextWindow": 400000,
                    "last": {"inputTokens": 1000, "outputTokens": 30, "cachedInputTokens": 900, "reasoningOutputTokens": 0, "totalTokens": 1030},
                    "total": {"inputTokens": 1900, "outputTokens": 80, "cachedInputTokens": 1100, "reasoningOutputTokens": 10, "totalTokens": 1980}
                }}
            }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": tid, "turn": {"id": "turn-1", "status": "completed"}}
        }), flush=True)
"#;

    let dir = temp_dir("codex");
    let spec = ExternalHarnessSpec {
        kind: ExternalHarnessKind::Codex,
        command: python_bin(),
        args: vec!["-u".into(), "-c".into(), script.into()],
        env: BTreeMap::new(),
    };

    // 1. Model probe via `model/list`
    let (models, def) = codex::probe_codex_models(&spec, &dir)
        .await
        .expect("Codex model probe should succeed");
    assert_eq!(def.as_deref(), Some("gpt-5.3-codex"));
    assert_eq!(models.len(), 1);

    // 2. Full turn with interactive approval + usage + tool output
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    let sess_approver = Arc::clone(&sessions);
    let cid = chat.id.clone();
    let approver = tokio::spawn(async move {
        for _ in 0..200 {
            let pending = sess_approver.pending_approvals(&cid);
            if let Some(call) = pending.first() {
                sess_approver.answer(&cid, &call.id, true);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    });

    let req = ExternalTurnRequest {
        spec: spec.clone(),
        provider_id: Some("codex".into()),
        workspace_root: dir.clone(),
        prompt: "Run echo".into(),
        model: Some("gpt-5.3-codex".into()),
        reasoning_effort: ReasoningEffort::Medium,
        reasoning_summary: ReasoningSummary::Concise,
        approvals: ApprovalPolicy::Commands,
        sandbox: SandboxMode::Workspace,
        plan_mode: false,
        store,
    };

    let (_s, stop_rx) = watch::channel(false);
    let (_st, steer_rx) = mpsc::unbounded_channel();
    let (_f, fu_rx) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), req, &mut chat, stop_rx, steer_rx, fu_rx)
        .await
        .expect("Codex turn should succeed");
    approver.await.unwrap();

    assert_eq!(
        chat.external_session.as_ref().map(|s| (s.kind, s.session_id.as_str())),
        Some((ExternalHarnessKind::Codex, "codex-thr-9"))
    );
    assert!(chat.messages.iter().any(|m| m["role"] == "tool" && m["name"] == "bash"));
    assert!(chat.messages.iter().any(|m| m["content"] == "All done from Codex!"));
    let events = sink.snapshot();
    let last_usage = events.iter().rev().find_map(|e| match e {
        HarnessEvent::Usage { used, size, .. } => Some((*used, *size)),
        _ => None,
    });
    assert_eq!(last_usage, Some((1030, 400_000)), "context = last call, not cumulative");
    let metrics = events.iter().rev().find_map(|e| match e {
        HarnessEvent::Metrics { metrics, .. } => Some(metrics.clone()),
        _ => None,
    });
    let m = metrics.expect("turn metrics");
    assert_eq!(
        (m.prompt_tokens, m.completion_tokens, m.cached_tokens),
        (1900, 80, 1100),
        "turn totals sum every distinct model call"
    );
    // Recorded for `/stats` under the model the thread reported, not the requested alias.
    let ledger = entropy::UsageStore::for_chat_store(&ChatStore::at(dir.join("chats")))
        .load()
        .expect("usage ledger");
    let rec = ledger
        .models
        .values()
        .find(|r| r.harness == "Codex")
        .expect("Codex usage recorded");
    assert_eq!(rec.model, "gpt-5.3-codex-live");
    assert_eq!(rec.provider, "Codex");
    assert_eq!((rec.turns, rec.prompt_tokens, rec.cached_tokens), (1, 1900, 1100));
    assert_eq!(rec.reported_cost_usd, 0.0);

    // 3. Remote compaction (`thread/compact/start`)
    let msg = runtime
        .compact_session(&spec, &dir, &chat, None)
        .await
        .expect("Codex compact should succeed");
    assert!(msg.contains("thread/compact/start"));

    runtime.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tui_renders_external_harness_badge_banner_welcome_and_guards_native_commands() {
    let dir = temp_dir("tui-render");
    let store = ChatStore::at(dir.join("chats"));
    let cfg = EntropyConfig::default();
    let spec = ConnectionSpec::from_provider_target(&cfg, &ProviderTarget::Harness("claude-code"));
    let mut conn = Connection::pending(&spec);
    conn.connecting = false;
    conn.reachable = true;

    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities {
            edits: true,
            bash: true,
            subagents: true,
        },
        Chat::new("proj"),
    );

    // Provider picker must expose built-in External CLI Harnesses under "Harness".
    let opts = state.provider_options();
    assert!(
        opts.iter()
            .any(|o| o.category == "Harness" && matches!(o.kind, ProviderTarget::Harness("claude-code"))),
        "expected Claude Code CLI in /provider options"
    );
    assert!(
        opts.iter()
            .any(|o| o.category == "Harness" && matches!(o.kind, ProviderTarget::Harness("codex"))),
        "expected Codex CLI in /provider options"
    );
    assert!(
        opts.iter().any(
            |o| o.category == "Harness" && matches!(o.kind, ProviderTarget::Harness("antigravity"))
        ),
        "expected Antigravity (agy) in /provider options"
    );
    assert!(
        opts.iter()
            .any(|o| o.category == "Harness" && matches!(o.kind, ProviderTarget::Harness("opencode"))),
        "expected OpenCode (ACP) in /provider options"
    );

    // Render full TUI and verify external-harness indicators are clearly visible.
    let backend = TestBackend::new(120, 32);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &state)).unwrap();
    let buf = terminal.backend().buffer();
    let mut rendered = String::new();
    for y in 0..32 {
        for x in 0..120 {
            rendered.push_str(buf[(x, y)].symbol());
        }
        rendered.push('\n');
    }
    assert!(
        rendered.contains("EXT · CLAUDE CLI"),
        "expected header badge in rendered TUI:\n{rendered}"
    );
    assert!(
        rendered.contains("External harness:") && rendered.contains("some Entropy features unavailable"),
        "expected persistent external harness banner in rendered TUI:\n{rendered}"
    );
    assert!(
        rendered.contains("External CLI backend"),
        "expected welcome card notice in rendered TUI:\n{rendered}"
    );

    // Native-only commands must clearly notify the user instead of silently applying.
    state.handle_slash_command("/minimal on");
    assert!(!state.minimal_context);
    assert!(
        state
            .notices
            .last()
            .is_some_and(|n| n.text.contains("external CLI harness")),
        "expected /minimal guard notice"
    );

    // `/tools` opens in read-only inspection mode for external harnesses (while presets still notify).
    state.handle_slash_command("/tools");
    assert!(
        matches!(state.overlay, Some(crate::state::Overlay::Tools { read_only: true, .. })),
        "/tools should open in read-only mode for external harnesses, got: {:?}",
        state.overlay
    );
    state.overlay = None;
    state.handle_slash_command("/tools lean");
    assert!(
        state
            .notices
            .last()
            .is_some_and(|n| n.text.contains("Tool presets do not apply to external CLI harness")),
        "expected /tools preset guard notice"
    );

    // Visual display toggles under `/tools` must still work!
    state.handle_slash_command("/tools expand");
    assert!(state.expand_tools);

    state.handle_slash_command("/btw hello");
    assert!(
        state
            .notices
            .last()
            .is_some_and(|n| n.text.contains("unavailable with external CLI harness")),
        "expected /btw guard notice"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_tool_parsers_extract_live_tools_instructions_and_schemas() {
    use super::{ExternalToolSource, acp_client, claude, codex};

    // 1. Claude Code `system/init` event with built-in names, MCP names, rich object defs, and commands.
    let claude_init = json!({
        "type": "system",
        "subtype": "init",
        "tools": [
            "Bash",
            "mcp__github__list_issues",
            {
                "name": "CustomTool",
                "description": "Inspect custom project state.\nSupports dry-run checks.",
                "input_schema": {
                    "type": "object",
                    "required": ["target"],
                    "properties": {
                        "target": { "type": "string", "description": "Target path to inspect" }
                    }
                }
            }
        ],
        "slash_commands": ["compact", "/review"],
        "mcp_servers": [{ "name": "github", "status": "connected" }]
    });
    let claude_tools = claude::parse_claude_init_tools(&claude_init);
    assert!(claude_tools.iter().any(|t| t.name == "Bash" && t.source == ExternalToolSource::Live));
    assert!(
        claude_tools
            .iter()
            .any(|t| t.name == "mcp__github__list_issues" && t.category == "MCP (github)")
    );
    let custom = claude_tools
        .iter()
        .find(|t| t.name == "CustomTool")
        .expect("custom tool");
    assert!(custom.instructions_from_harness);
    assert!(custom.instructions.as_deref().unwrap().contains("dry-run checks"));
    assert!(custom.input_schema.is_some());
    assert!(claude_tools.iter().any(|t| t.name == "/compact" && t.category == "Slash Commands"));

    // 2. Codex `mcpServerStatus/list` response with verbatim MCP instructions & inputSchema.
    let codex_mcp = json!({
        "data": [{
            "name": "linear",
            "tools": {
                "create_issue": {
                    "name": "create_issue",
                    "description": "Create a Linear issue in the specified team.",
                    "inputSchema": {
                        "type": "object",
                        "required": ["title"],
                        "properties": {
                            "title": { "type": "string", "description": "Issue title" }
                        }
                    }
                }
            }
        }]
    });
    let codex_tools = codex::parse_codex_mcp_status_tools(&codex_mcp);
    assert_eq!(codex_tools.len(), 1);
    assert_eq!(codex_tools[0].name, "mcp__linear__create_issue");
    assert_eq!(codex_tools[0].category, "MCP (linear)");
    assert!(codex_tools[0].instructions_from_harness);
    assert!(
        codex_tools[0]
            .instructions
            .as_deref()
            .unwrap()
            .contains("Create a Linear issue")
    );
    assert!(codex_tools[0].input_schema.is_some());

    // 3. ACP `initialize` + `session/new` + `available_commands_update`.
    let acp_init = json!({
        "agentInfo": { "name": "agy", "title": "Antigravity", "version": "1.2.3" },
        "agentCapabilities": {
            "loadSession": true,
            "promptCapabilities": { "image": true }
        }
    });
    let acp_sess = json!({
        "modes": { "availableModes": [{ "id": "build", "name": "Build" }] },
        "_meta": {
            "tools": [{
                "name": "run_tests",
                "description": "Execute project test suite with JSON output.",
                "inputSchema": { "type": "object", "properties": { "filter": { "type": "string" } } }
            }]
        }
    });
    let acp_cmds = vec![json!({
        "name": "fix",
        "description": "Fix failing diagnostics automatically",
        "input": { "hint": "optional file path" }
    })];
    let acp_tools = acp_client::parse_acp_discovered_tools(&acp_init, &acp_sess, &acp_cmds);
    assert!(acp_tools.iter().any(|t| t.name == "run_tests" && t.instructions_from_harness));
    assert!(acp_tools.iter().any(|t| t.name == "/fix" && t.category == "Agent Commands"));
    assert!(acp_tools.iter().any(|t| t.name == "agentCapabilities" && t.category == "Capabilities"));
}

#[test]
fn external_harness_tools_overlay_renders_read_only_and_inspects_instructions() {
    use super::{ExternalToolInfo, ExternalToolSource};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let dir = std::env::temp_dir().join(format!(
        "entropy-ext-tools-overlay-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("pext-tools");
    chat.messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {
                "name": "mcp__linear__create_issue",
                "arguments": "{\"title\":\"Add multi-thread bar\"}"
            }
        }]
    }));
    let preset = find_harness_preset("codex").unwrap();
    let spec = preset.to_spec();
    let mut conn = Connection::pending(&ConnectionSpec::from_provider_target(
        &EntropyConfig::default(),
        &ProviderTarget::Harness(preset.id),
    ));
    conn.connecting = false;
    conn.reachable = true;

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
        chat,
    );
    state.external_harness.record_tools(
        &spec,
        vec![ExternalToolInfo {
            name: "mcp__linear__create_issue".into(),
            category: "MCP (linear)".into(),
            source: ExternalToolSource::Live,
            summary: "Create a Linear issue".into(),
            instructions: Some(
                "Creates a new Linear issue.\nRequires a concise title and optional team ID."
                    .into(),
            ),
            instructions_from_harness: true,
            input_schema: Some(json!({
                "type": "object",
                "required": ["title"],
                "properties": {
                    "title": { "type": "string", "description": "Short issue summary" }
                }
            })),
        }],
    );

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    state.open_tools_overlay();
    let initial_toolset = state.toolset;

    let render = |st: &AppState| -> String {
        let mut term = Terminal::new(TestBackend::new(112, 32)).unwrap();
        term.draw(|f| crate::ui::draw(f, st)).unwrap();
        let buf = term.backend().buffer();
        let mut out = String::new();
        for y in 0..32 {
            for x in 0..112 {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    };

    let list_screen = render(&state);
    assert!(
        list_screen.contains("Tools [READ-ONLY]")
            && list_screen.contains("READ-ONLY")
            && list_screen.contains("mcp__linear__create_issue")
            && list_screen.contains("(1x)")
            && list_screen.contains("[schema]"),
        "expected read-only external tools list:\n{list_screen}"
    );

    // Mutating keys must be read-only no-ops.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
        &tx,
    );
    assert_eq!(state.toolset, initial_toolset);
    assert!(
        state
            .active_toast()
            .is_some_and(|(m, _)| m.contains("Read-only mode")),
        "expected read-only toast on Space"
    );

    // Pressing Enter opens the read-only Tool Instructions Inspector showing verbatim instructions + schema + observed args.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &tx,
    );
    let inspect_screen = render(&state);
    assert!(
        inspect_screen.contains("Tool Instructions [READ-ONLY]")
            && inspect_screen.contains("Verbatim from External Harness")
            && inspect_screen.contains("Creates a new Linear issue.")
            && inspect_screen.contains("Short issue summary")
            && inspect_screen.contains("Input Schema / Protocol Metadata JSON"),
        "expected external tool instructions inspector:\n{inspect_screen}"
    );
    // Scrolling down (`G`) reveals the Latest Observed Arguments section.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Char('G'), KeyModifiers::NONE),
        &tx,
    );
    let scrolled_screen = render(&state);
    assert!(
        scrolled_screen.contains("Latest Observed Arguments")
            && scrolled_screen.contains("Add multi-thread bar"),
        "expected observed arguments after scrolling:\n{scrolled_screen}"
    );

    // Esc returns to list; second Esc closes overlay.
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
        &tx,
    );
    assert!(matches!(
        state.overlay,
        Some(crate::state::Overlay::Tools {
            inspect: None,
            read_only: true,
            ..
        })
    ));
    crate::input::handle_key_event(
        &mut state,
        KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE),
        &tx,
    );
    assert!(state.overlay.is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_tools_record_evicts_catalog_placeholders_and_claude_ignores_null_schema() {
    use super::{ExternalHarnessRuntime, ExternalToolInfo, ExternalToolSource, claude};

    let rt = ExternalHarnessRuntime::new();
    let acp_spec = ExternalHarnessSpec {
        kind: ExternalHarnessKind::Acp,
        command: "mock-acp".into(),
        args: Vec::new(),
        env: Default::default(),
    };
    // Seed static fallback catalog entry (simulating a timed-out or offline initial probe).
    rt.record_tools(&acp_spec, super::default_catalog_tools(&acp_spec));
    assert!(
        rt.tools_for(&acp_spec)
            .iter()
            .any(|t| t.name == "acp-agent-tools" && t.source == ExternalToolSource::Catalog)
    );
    // Once live tools arrive, the static catalog placeholder must be evicted.
    rt.record_tools(
        &acp_spec,
        vec![ExternalToolInfo {
            name: "agentCapabilities".into(),
            category: "Capabilities".into(),
            source: ExternalToolSource::Live,
            summary: "Advertised by Mock (ACP v1)".into(),
            instructions: Some("Live capabilities".into()),
            instructions_from_harness: true,
            input_schema: None,
        }],
    );
    let after = rt.tools_for(&acp_spec);
    assert!(
        !after.iter().any(|t| t.source == ExternalToolSource::Catalog),
        "live discovery must evict static catalog placeholders: {after:?}"
    );
    assert!(after.iter().any(|t| t.name == "agentCapabilities"));

    // Subsequent fallback/refresh catalog probes must NOT re-insert static placeholders
    // once live tools have already been discovered.
    rt.record_tools(&acp_spec, super::default_catalog_tools(&acp_spec));
    let after_refresh = rt.tools_for(&acp_spec);
    assert!(
        !after_refresh
            .iter()
            .any(|t| t.source == ExternalToolSource::Catalog),
        "catalog fallback must not re-insert placeholders after live discovery: {after_refresh:?}"
    );
    assert!(after_refresh.iter().any(|t| t.name == "agentCapabilities"));

    // Claude tool objects with `"input_schema": null` must not record `Some(Value::Null)`,
    // and must still fall back to non-null `inputSchema` / `parameters` aliases.
    let ev = json!({
        "type": "system",
        "subtype": "init",
        "tools": [
            {
                "name": "NullSchemaTool",
                "description": "Tool with explicit null schema",
                "input_schema": null
            },
            {
                "name": "FallbackSchemaTool",
                "description": "Tool with null input_schema and valid inputSchema",
                "input_schema": null,
                "inputSchema": { "type": "object", "properties": { "q": { "type": "string" } } }
            }
        ]
    });
    let parsed = claude::parse_claude_init_tools(&ev);
    let tool = parsed
        .iter()
        .find(|t| t.name == "NullSchemaTool")
        .expect("NullSchemaTool");
    assert!(
        tool.input_schema.is_none(),
        "JSON null input_schema should be treated as None"
    );
    let fallback = parsed
        .iter()
        .find(|t| t.name == "FallbackSchemaTool")
        .expect("FallbackSchemaTool");
    assert!(
        fallback.input_schema.is_some(),
        "explicit null input_schema should fall back to non-null inputSchema"
    );
}

#[tokio::test]
async fn bounded_line_reader_is_cancel_safe_across_partial_chunks() {
    use tokio::io::{AsyncWriteExt, BufReader};

    let (mut writer, reader) = tokio::io::duplex(256);
    let mut lr = super::BoundedLineReader::new(BufReader::new(reader), 1024 * 1024);

    // Write the first 12 KiB without a newline, then cancel `next_line` via a ready branch.
    let part1 = "a".repeat(12 * 1024);
    let part2 = "b".repeat(4 * 1024);
    let writer_task = tokio::spawn(async move {
        writer.write_all(part1.as_bytes()).await.unwrap();
        writer.flush().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        writer.write_all(part2.as_bytes()).await.unwrap();
        writer.write_all(b"\n").await.unwrap();
        writer.flush().await.unwrap();
    });

    // Trigger cancellation after some bytes from `part1` have already been consumed.
    let mut cancelled_once = false;
    let line = loop {
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_millis(20)), if !cancelled_once => {
                cancelled_once = true;
                continue;
            }
            res = lr.next_line() => break res.unwrap().unwrap(),
        }
    };
    writer_task.await.unwrap();
    assert!(cancelled_once);
    assert_eq!(line.len(), 16 * 1024);
    assert!(line.starts_with(&"a".repeat(12 * 1024)));
    assert!(line.ends_with(&"b".repeat(4 * 1024)));
}

#[tokio::test]
async fn acp_driver_handles_id_collision_null_error_and_steer_request_id() {
    // Mock ACP agent that:
    // 1. Includes `"error": null` on successful responses.
    // 2. Sends a reverse request `session/request_permission` whose `id` intentionally collides
    //    with the client's `session/prompt` request `id`.
    // 3. Verifies a mid-turn steer `session/prompt` arrives with a non-null JSON-RPC `id`.
    let script = r#"
import json, sys

steer_had_id = False
prompt_id = None
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid, "error": None,
            "result": {"protocolVersion": 1, "agentCapabilities": {}}
        }), flush=True)
    elif method == "session/new":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid, "error": None,
            "result": {"sessionId": "acp-collide-1"}
        }), flush=True)
    elif method == "session/set_mode":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {}}), flush=True)
    elif method == "session/prompt":
        meta = msg.get("params", {}).get("_meta", {})
        if meta.get("steer"):
            steer_had_id = mid is not None
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {}}), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {
                    "sessionId": "acp-collide-1",
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"steer_id={steer_had_id}"}
                    }
                }
            }), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": prompt_id, "error": None, "result": {"stopReason": "end_turn"}}), flush=True)
        else:
            prompt_id = mid
            # Send a reverse request with the EXACT SAME numeric ID as `prompt_id`!
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": prompt_id,
                "method": "session/request_permission",
                "params": {
                    "toolCall": {"toolCallId": "tc1", "title": "echo ok"},
                    "options": [{"optionId": "allow", "kind": "allow_once", "name": "Allow"}]
                }
            }), flush=True)
    elif method is None and mid == prompt_id:
        # Permission response received; emit a thought chunk then wait for steer.
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {
                "sessionId": "acp-collide-1",
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "thinking through collision"}
                }
            }
        }), flush=True)
"#;
    let dir = temp_dir("acp-collide");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p");
    chat.id = "acp-collide".into();
    let rt = ExternalHarnessRuntime::new();
    let sessions = SessionManager::new();
    let sink = Arc::new(RecordingSink::default());
    let sink_dyn: Arc<dyn EventSink> = sink.clone();
    let (_stop_tx, stop_rx) = watch::channel(false);
    let (steer_tx, steer_rx) = mpsc::unbounded_channel();
    let (_fu_tx, fu_rx) = mpsc::unbounded_channel();

    // Queue a steer shortly after the turn starts so the mock verifies its `"id"`.
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
        let _ = steer_tx.send(json!({ "role": "user", "content": "pivot now" }));
    });

    let req = ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::Acp,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("mock-acp".into()),
        workspace_root: dir.clone(),
        prompt: "run".into(),
        model: None,
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store,
    };

    rt.run_turn(&sessions, sink_dyn, req, &mut chat, stop_rx, steer_rx, fu_rx)
        .await
        .expect("ACP turn should survive reverse-request ID collision and null errors");

    let assistant_msg = chat
        .messages
        .iter()
        .find(|m| m["role"] == "assistant")
        .expect("assistant message persisted");
    assert!(
        assistant_msg["content"]
            .as_str()
            .unwrap_or("")
            .contains("steer_id=True"),
        "steer request must include a JSON-RPC id; got: {assistant_msg}"
    );
    assert_eq!(
        assistant_msg["reasoning_content"].as_str(),
        Some("thinking through collision")
    );
    rt.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn codex_warm_session_reapplies_sandbox_on_plan_mode_switch() {
    let script = r#"
import json, sys

last_sandbox = None
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params", {})
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {}}), flush=True)
    elif method == "thread/start":
        last_sandbox = params.get("sandbox")
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {"thread": {"id": "th-sb-1"}}}), flush=True)
    elif method == "thread/resume":
        last_sandbox = params.get("sandbox")
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {"thread": {"id": params.get("threadId")}}}), flush=True)
    elif method == "turn/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {"turn": {"id": "turn-1"}}}), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/agentMessage/delta",
            "params": {"delta": f"sandbox={last_sandbox}"}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "turn/completed",
            "params": {"turn": {"id": "turn-1", "status": "completed"}}
        }), flush=True)
    elif method == "mcpServerStatus/list":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": None, "result": {"data": []}}), flush=True)
"#;
    let dir = temp_dir("codex-sandbox-switch");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p");
    chat.id = "codex-sb".into();
    let rt = ExternalHarnessRuntime::new();
    let sessions = SessionManager::new();
    let spec = ExternalHarnessSpec {
        kind: ExternalHarnessKind::Codex,
        command: python_bin(),
        args: vec!["-u".into(), "-c".into(), script.into()],
        env: BTreeMap::new(),
    };

    // Turn 1: Build mode with Off sandbox -> "danger-full-access".
    let sink1: Arc<dyn EventSink> = Arc::new(RecordingSink::default());
    let (_s1_tx, s1_rx) = watch::channel(false);
    let (_st1_tx, st1_rx) = mpsc::unbounded_channel();
    let (_f1_tx, f1_rx) = mpsc::unbounded_channel();
    rt.run_turn(
        &sessions,
        sink1,
        ExternalTurnRequest {
            spec: spec.clone(),
            provider_id: Some("codex".into()),
            workspace_root: dir.clone(),
            prompt: "turn 1".into(),
            model: None,
            reasoning_effort: ReasoningEffort::Auto,
            reasoning_summary: ReasoningSummary::Auto,
            approvals: ApprovalPolicy::Never,
            sandbox: SandboxMode::Off,
            plan_mode: false,
            store: store.clone(),
        },
        &mut chat,
        s1_rx,
        st1_rx,
        f1_rx,
    )
    .await
    .unwrap();
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("sandbox=danger-full-access")
    );

    // Turn 2 on the SAME warm Codex session: switch to Plan mode -> must re-apply "read-only".
    let sink2: Arc<dyn EventSink> = Arc::new(RecordingSink::default());
    let (_s2_tx, s2_rx) = watch::channel(false);
    let (_st2_tx, st2_rx) = mpsc::unbounded_channel();
    let (_f2_tx, f2_rx) = mpsc::unbounded_channel();
    rt.run_turn(
        &sessions,
        sink2,
        ExternalTurnRequest {
            spec,
            provider_id: Some("codex".into()),
            workspace_root: dir.clone(),
            prompt: "turn 2".into(),
            model: None,
            reasoning_effort: ReasoningEffort::Auto,
            reasoning_summary: ReasoningSummary::Auto,
            approvals: ApprovalPolicy::Never,
            sandbox: SandboxMode::Off,
            plan_mode: true,
            store,
        },
        &mut chat,
        s2_rx,
        st2_rx,
        f2_rx,
    )
    .await
    .unwrap();
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("sandbox=read-only")
    );

    rt.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bounded_line_reader_drains_oversized_line_remainder_through_newline() {
    use tokio::io::{AsyncWriteExt, BufReader};

    let (mut writer, reader) = tokio::io::duplex(64);
    let mut lr = super::BoundedLineReader::new(BufReader::new(reader), 16);

    let writer_task = tokio::spawn(async move {
        // Oversized line (100 bytes > 16 max) spanning multiple buffer chunks, followed by a clean line.
        writer.write_all(&b"x".repeat(100)).await.unwrap();
        writer.write_all(b"\nnext_ok\n").await.unwrap();
        writer.flush().await.unwrap();
    });

    let err = lr
        .next_line()
        .await
        .expect_err("oversized line must fail");
    assert!(err.to_string().contains("exceeding 16 bytes"), "{err}");

    let next = lr.next_line().await.unwrap();
    assert_eq!(
        next.as_deref(),
        Some("next_ok"),
        "reader must be realigned at the next line after draining oversized line"
    );
    writer_task.await.unwrap();
}

#[tokio::test]
async fn request_external_approval_denies_when_already_cancelled_even_under_never() {
    let sessions = SessionManager::new();
    sessions.set_auto_allow_session_for_chat("chat-cancel", true);
    let sink: Arc<dyn EventSink> = Arc::new(RecordingSink::default());
    let (_tx, mut stopped) = watch::channel(true);

    let allowed = super::request_external_approval(
        &sessions,
        &sink,
        "chat-cancel",
        "call-1",
        "bash",
        r#"{"command":"echo hi"}"#,
        ApprovalPolicy::Never,
        &mut stopped,
    )
    .await;
    assert!(
        !allowed,
        "cancelled turn must never auto-approve reverse tool permissions"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn claude_driver_errors_on_nonzero_exit_without_result_frame_after_partial_text() {
    let script = r#"#!/usr/bin/env python3
import json, sys
print(json.dumps({
    "type": "stream_event",
    "session_id": "claude-crash",
    "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial..."}}
}), flush=True)
sys.stderr.write("fatal upstream error\n")
sys.stderr.flush()
sys.exit(2)
"#;
    let dir = temp_dir("claude-crash");
    let spec = ExternalHarnessSpec {
        kind: ExternalHarnessKind::ClaudeCode,
        command: "python3".into(),
        args: vec!["-u".into(), "-c".into(), script.to_string()],
        env: BTreeMap::new(),
    };
    let rt = ExternalHarnessRuntime::new();
    let sessions = SessionManager::new();
    let sink: Arc<dyn EventSink> = Arc::new(RecordingSink::default());
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("p1");
    let (_s_tx, s_rx) = watch::channel(false);
    let (_st_tx, st_rx) = mpsc::unbounded_channel();
    let (_f_tx, f_rx) = mpsc::unbounded_channel();

    let err = rt
        .run_turn(
            &sessions,
            sink,
            ExternalTurnRequest {
                spec,
                provider_id: Some("claude-code".into()),
                workspace_root: dir.clone(),
                prompt: "hello".into(),
                model: None,
                reasoning_effort: ReasoningEffort::Auto,
                reasoning_summary: ReasoningSummary::Auto,
                approvals: ApprovalPolicy::Never,
                sandbox: SandboxMode::Off,
                plan_mode: false,
                store,
            },
            &mut chat,
            s_rx,
            st_rx,
            f_rx,
        )
        .await
        .expect_err("non-zero claude exit without result frame must return an error");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("exited with") && msg.contains("fatal upstream error"),
        "expected exit code and stderr tail, got: {msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bounded_line_reader_cancel_safe_during_oversized_drain_and_exact_limit() {
    use tokio::io::{AsyncWriteExt, BufReader};

    let (mut writer, reader) = tokio::io::duplex(64);
    let mut lr = super::BoundedLineReader::new(BufReader::new(reader), 16);

    let writer_task = tokio::spawn(async move {
        // 1. Exact `max_bytes` line (16 bytes + `\n`) must succeed.
        writer.write_all(b"0123456789abcdef\n").await.unwrap();
        writer.flush().await.unwrap();
        // 2. Oversized line delivered in two chunks so the reader is cancelled mid-drain.
        writer.write_all(b"AAAAAAAAAAAAAAAAAAAA").await.unwrap();
        writer.flush().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        writer.write_all(b"TAIL_OF_OVERSIZED\nnext-valid\n").await.unwrap();
        writer.flush().await.unwrap();
    });

    let exact = lr.next_line().await.unwrap().unwrap();
    assert_eq!(exact, "0123456789abcdef");

    // Cancel `next_line` mid-drain of the oversized line, then call `next_line` again:
    // it must still return an overflow error (NOT `"TAIL_OF_OVERSIZED"`), and the
    // following call must read `"next-valid"` cleanly.
    let mut cancelled = false;
    let err = loop {
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_millis(20)), if !cancelled => {
                cancelled = true;
                continue;
            }
            res = lr.next_line() => break res.expect_err("oversized line must fail after cancel"),
        }
    };
    assert!(cancelled);
    assert!(err.to_string().contains("exceeding 16 bytes"), "{err}");

    let next = lr.next_line().await.unwrap().unwrap();
    assert_eq!(next, "next-valid");
    writer_task.await.unwrap();
}

#[tokio::test]
async fn warm_acp_process_creates_fresh_session_when_chat_external_session_is_cleared() {
    let script = r#"
import json, os, sys

pid = os.getpid()
session_counter = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}
        }), flush=True)
    elif method == "session/new":
        session_counter += 1
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"sessionId": f"acp-sess-{session_counter}"}
        }), flush=True)
    elif method in ("session/set_model", "session/set_mode"):
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        print(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"reply:{pid}:{sid}"}
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"stopReason": "end_turn"}
        }), flush=True)
"#;

    let dir = temp_dir("acp-clear-race");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    let make_req = |prompt: &str| ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::Acp,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("mock-acp".into()),
        workspace_root: dir.clone(),
        prompt: prompt.into(),
        model: Some("model-a".into()),
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store: store.clone(),
    };

    // Turn 1 starts session 1 on a warm ACP process.
    let (_s1, stop_rx1) = watch::channel(false);
    let (_st1, steer_rx1) = mpsc::unbounded_channel();
    let (_f1, fu_rx1) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("one"), &mut chat, stop_rx1, steer_rx1, fu_rx1)
        .await
        .expect("ACP turn 1 should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("acp-sess-1")
    );

    // Turn 2 with unchanged `chat.external_session` must reuse the warm session (`acp-sess-1`).
    let (_s2, stop_rx2) = watch::channel(false);
    let (_st2, steer_rx2) = mpsc::unbounded_channel();
    let (_f2, fu_rx2) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("two"), &mut chat, stop_rx2, steer_rx2, fu_rx2)
        .await
        .expect("ACP turn 2 should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("acp-sess-1")
    );

    // Simulate `/clear` or in-place rewind clearing `chat.external_session` WITHOUT awaiting
    // `runtime.invalidate_chat(...)`: turn 3 must call `session/new` instead of reusing `acp-sess-1`.
    chat.external_session = None;
    let (_s3, stop_rx3) = watch::channel(false);
    let (_st3, steer_rx3) = mpsc::unbounded_channel();
    let (_f3, fu_rx3) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("three"), &mut chat, stop_rx3, steer_rx3, fu_rx3)
        .await
        .expect("ACP turn 3 after clear should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("acp-sess-2")
    );
    let replies: Vec<&str> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "assistant")
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert_eq!(replies.len(), 3, "expected 3 assistant replies: {replies:?}");
    let pid1 = replies[0].split(':').nth(1).unwrap();
    assert_eq!(replies[0], format!("reply:{pid1}:acp-sess-1"));
    assert_eq!(replies[1], format!("reply:{pid1}:acp-sess-1"));
    assert_eq!(
        replies[2],
        format!("reply:{pid1}:acp-sess-2"),
        "expected turn 3 to stay on the same warm ACP process while creating fresh acp-sess-2"
    );

    runtime.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn warm_codex_process_creates_fresh_thread_when_chat_external_session_is_cleared() {
    let script = r#"
import json, os, sys

pid = os.getpid()
thread_counter = 0
turn_counter = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"userAgent": "codex-mock"}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "mcpServerStatus/list":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"data": []}}), flush=True)
    elif method == "thread/start":
        thread_counter += 1
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"thread": {"id": f"codex-thr-{thread_counter}"}}
        }), flush=True)
    elif method == "turn/start":
        turn_counter += 1
        tid = msg["params"]["threadId"]
        turn_id = f"turn-{turn_counter}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"turn": {"id": turn_id}}}), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "item/completed",
            "params": {"threadId": tid, "turnId": turn_id, "completedAtMs": 1, "item": {
                "type": "agentMessage", "id": f"m-{turn_counter}", "text": f"reply:{pid}:{tid}"
            }}
        }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0", "method": "turn/completed",
            "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed"}}
        }), flush=True)
"#;

    let dir = temp_dir("codex-clear-race");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    let make_req = |prompt: &str| ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::Codex,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("codex".into()),
        workspace_root: dir.clone(),
        prompt: prompt.into(),
        model: Some("gpt-5.3-codex".into()),
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Workspace,
        plan_mode: false,
        store: store.clone(),
    };

    // Turn 1 starts thread 1 on a warm Codex process.
    let (_s1, stop_rx1) = watch::channel(false);
    let (_st1, steer_rx1) = mpsc::unbounded_channel();
    let (_f1, fu_rx1) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("one"), &mut chat, stop_rx1, steer_rx1, fu_rx1)
        .await
        .expect("Codex turn 1 should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("codex-thr-1")
    );

    // Turn 2 with unchanged `chat.external_session` reuses warm `codex-thr-1`.
    let (_s2, stop_rx2) = watch::channel(false);
    let (_st2, steer_rx2) = mpsc::unbounded_channel();
    let (_f2, fu_rx2) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("two"), &mut chat, stop_rx2, steer_rx2, fu_rx2)
        .await
        .expect("Codex turn 2 should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("codex-thr-1")
    );

    // Clear `chat.external_session` without awaiting `invalidate_chat`: turn 3 must start a fresh thread.
    chat.external_session = None;
    let (_s3, stop_rx3) = watch::channel(false);
    let (_st3, steer_rx3) = mpsc::unbounded_channel();
    let (_f3, fu_rx3) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("three"), &mut chat, stop_rx3, steer_rx3, fu_rx3)
        .await
        .expect("Codex turn 3 after clear should succeed");
    assert_eq!(
        chat.external_session.as_ref().map(|s| s.session_id.as_str()),
        Some("codex-thr-2")
    );
    let replies: Vec<&str> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "assistant")
        .filter_map(|m| m["content"].as_str())
        .collect();
    assert_eq!(replies.len(), 3, "expected 3 assistant replies: {replies:?}");
    let pid1 = replies[0].split(':').nth(1).unwrap();
    assert_eq!(replies[0], format!("reply:{pid1}:codex-thr-1"));
    assert_eq!(replies[1], format!("reply:{pid1}:codex-thr-1"));
    assert_eq!(
        replies[2],
        format!("reply:{pid1}:codex-thr-2"),
        "expected turn 3 to stay on the same warm Codex process while creating fresh codex-thr-2"
    );

    runtime.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn claude_parallel_tool_uses_emit_single_assistant_message_without_dangling_calls() {
    let script = r#"
import json, sys

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    ev = json.loads(raw)
    if ev.get("type") == "user":
        print(json.dumps({
            "type": "assistant",
            "session_id": "claude-par-1",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking two files"},
                    {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "a.rs"}},
                    {"type": "tool_use", "id": "tu_2", "name": "Read", "input": {"file_path": "b.rs"}}
                ]
            }
        }), flush=True)
        print(json.dumps({
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "alpha"},
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": "beta"}
                ]
            }
        }), flush=True)
        print(json.dumps({
            "type": "result",
            "subtype": "success",
            "session_id": "claude-par-1",
            "result": "Done"
        }), flush=True)
        break
"#;

    let dir = temp_dir("claude-parallel-tools");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();
    let (_s, stop_rx) = watch::channel(false);
    let (_st, steer_rx) = mpsc::unbounded_channel();
    let (_f, fu_rx) = mpsc::unbounded_channel();

    let req = ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::ClaudeCode,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("claude-code".into()),
        workspace_root: dir.clone(),
        prompt: "inspect".into(),
        model: None,
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Off,
        plan_mode: false,
        store: store.clone(),
    };
    runtime
        .run_turn(&sessions, sink, req, &mut chat, stop_rx, steer_rx, fu_rx)
        .await
        .expect("Claude parallel tool_use turn should succeed");

    let assistant_with_tools: Vec<&serde_json::Value> = chat
        .messages
        .iter()
        .filter(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .collect();
    assert_eq!(
        assistant_with_tools.len(),
        1,
        "parallel tool_use blocks must be emitted in one assistant message: {:?}",
        chat.messages
    );
    assert_eq!(
        assistant_with_tools[0]["tool_calls"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(
        chat.dangling_tool_calls().is_empty(),
        "paired parallel tool calls must not leave dangling calls: {:?}",
        chat.messages
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn codex_retryable_error_recovers_and_mid_turn_eof_settles_inflight_tools() {
    let script = r#"
import json, sys

turn_counter = 0
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"userAgent": "codex-mock"}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "mcpServerStatus/list":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"data": []}}), flush=True)
    elif method == "thread/start":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"thread": {"id": "thr-1"}}}), flush=True)
    elif method == "turn/start":
        turn_counter += 1
        tid = msg["params"]["threadId"]
        turn_id = f"turn-{turn_counter}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"turn": {"id": turn_id}}}), flush=True)
        if turn_counter == 1:
            print(json.dumps({
                "jsonrpc": "2.0", "method": "error",
                "params": {"willRetry": True, "error": {"message": "429 rate limited"}}
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "method": "item/completed",
                "params": {"threadId": tid, "turnId": turn_id, "completedAtMs": 1, "item": {
                    "type": "agentMessage", "id": "m-1", "text": "recovered ok"
                }}
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "method": "turn/completed",
                "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed"}}
            }), flush=True)
        else:
            # Start a tool call and crash before completion.
            print(json.dumps({
                "jsonrpc": "2.0", "method": "item/started",
                "params": {"threadId": tid, "turnId": turn_id, "item": {
                    "type": "commandExecution", "id": "cmd-crash", "command": "sleep 10"
                }}
            }), flush=True)
            sys.exit(1)
"#;

    let dir = temp_dir("codex-retry-and-crash");
    let store = ChatStore::at(dir.join("chats"));
    let mut chat = Chat::new("proj");
    let sessions = Arc::new(SessionManager::new());
    let sink = Arc::new(RecordingSink::default());
    let runtime = ExternalHarnessRuntime::new();

    let make_req = |prompt: &str| ExternalTurnRequest {
        spec: ExternalHarnessSpec {
            kind: ExternalHarnessKind::Codex,
            command: python_bin(),
            args: vec!["-u".into(), "-c".into(), script.into()],
            env: BTreeMap::new(),
        },
        provider_id: Some("codex".into()),
        workspace_root: dir.clone(),
        prompt: prompt.into(),
        model: Some("gpt-5.3-codex".into()),
        reasoning_effort: ReasoningEffort::Auto,
        reasoning_summary: ReasoningSummary::Auto,
        approvals: ApprovalPolicy::Never,
        sandbox: SandboxMode::Workspace,
        plan_mode: false,
        store: store.clone(),
    };

    // Turn 1: retryable error (`willRetry: true`) followed by completion must succeed.
    let (_s1, stop_rx1) = watch::channel(false);
    let (_st1, steer_rx1) = mpsc::unbounded_channel();
    let (_f1, fu_rx1) = mpsc::unbounded_channel();
    runtime
        .run_turn(&sessions, sink.clone(), make_req("one"), &mut chat, stop_rx1, steer_rx1, fu_rx1)
        .await
        .expect("retryable Codex error followed by turn/completed must succeed");
    assert!(
        chat.messages
            .iter()
            .any(|m| m["role"] == "assistant" && m["content"] == "recovered ok")
    );

    // Turn 2: mid-turn unexpected EOF must settle the in-flight tool call as "(error)" and
    // leave zero dangling tool_calls before returning Err.
    let (_s2, stop_rx2) = watch::channel(false);
    let (_st2, steer_rx2) = mpsc::unbounded_channel();
    let (_f2, fu_rx2) = mpsc::unbounded_channel();
    let err = runtime
        .run_turn(&sessions, sink, make_req("two"), &mut chat, stop_rx2, steer_rx2, fu_rx2)
        .await
        .expect_err("mid-turn crash must still return Err");
    assert!(err.to_string().contains("exited unexpectedly"), "{err:#}");
    assert!(
        chat.dangling_tool_calls().is_empty(),
        "mid-turn EOF must settle in-flight tool calls: {:?}",
        chat.messages
    );
    assert!(
        chat.messages
            .iter()
            .any(|m| m["role"] == "tool" && m["tool_call_id"] == "cmd-crash" && m["content"] == "(error)"),
        "expected settled (error) tool result: {:?}",
        chat.messages
    );

    runtime.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_harness_context_breakdown_uses_reported_usage_not_entropy_prompt() {
    let dir = temp_dir("ext-breakdown");
    let store = ChatStore::at(dir.join("chats"));
    let cfg = EntropyConfig::default();
    let spec = ConnectionSpec::from_provider_target(&cfg, &ProviderTarget::Harness("claude-code"));
    let mut conn = Connection::pending(&spec);
    conn.connecting = false;
    conn.reachable = true;
    let mut chat = Chat::new("proj");
    chat.messages.push(serde_json::json!({"role": "user", "content": "hello"}));
    chat.messages.push(serde_json::json!({"role": "assistant", "content": "hi there"}));
    let mut state = AppState::new(
        dir.clone(),
        store,
        conn,
        cfg,
        ApprovalPolicy::Commands,
        WorkspaceCapabilities { edits: true, bash: true, subagents: true },
        chat,
    );
    assert!(state.connection.external_harness.is_some());

    // Before any report: transcript-only estimate, no Entropy system prompt / tool schemas.
    let bd = state.compute_context_breakdown();
    assert!(bd.external && !bd.used_is_reported);
    assert_eq!((bd.tool_definitions_tokens, bd.skills_tokens, bd.system_prompt_tokens), (0, 0, 0));
    assert_eq!(bd.used_tokens, bd.conversation_tokens);

    // After the harness reports occupancy and its own window.
    state.usage_used = 30_000;
    state.usage_size = 1_000_000;
    let bd = state.cached_context_breakdown();
    assert_eq!((bd.used_tokens, bd.context_window), (30_000, 1_000_000));
    assert_eq!(bd.system_prompt_tokens + bd.conversation_tokens + bd.tool_outputs_tokens, 30_000);
    assert_eq!(bd.free_space_tokens, 970_000);
    assert_eq!(bd.compaction_buffer_tokens, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compaction_threshold_is_passed_to_codex_and_claude_only_when_configured() {
    use super::{
        CLAUDE_AUTO_COMPACT_ENV, CODEX_AUTO_COMPACT_KEY, codex_args_have_subcommand,
        harness_compaction_threshold, spec_with_compaction_threshold,
    };
    let codex = find_harness_preset("codex").unwrap().to_spec();
    let claude = find_harness_preset("claude-code").unwrap().to_spec();

    // No threshold: specs are untouched and harnesses keep their own defaults.
    assert_eq!(spec_with_compaction_threshold(codex.clone(), None), codex);

    // Codex gets a `-c` override ahead of the subcommand and still runs `app-server --stdio`.
    let c = spec_with_compaction_threshold(codex.clone(), Some(250_000));
    assert_eq!(c.args[..2], ["-c".to_string(), format!("{CODEX_AUTO_COMPACT_KEY}=250000")]);
    assert_eq!(codex_args_have_subcommand(&c.args), codex_args_have_subcommand(&codex.args));
    assert!(codex_args_have_subcommand(&["app-server".into()]));
    assert!(!codex_args_have_subcommand(&["-c".into(), "a=1".into(), "--config=b=2".into()]));

    // Claude Code gets the env var, raised to its 100k minimum.
    let cl = spec_with_compaction_threshold(claude.clone(), Some(60_000));
    assert_eq!(cl.env.get(CLAUDE_AUTO_COMPACT_ENV).map(String::as_str), Some("100000"));

    // The profile's own settings win.
    let mut user_codex = codex.clone();
    user_codex.args = vec!["-c".into(), format!("{CODEX_AUTO_COMPACT_KEY}=1"), "app-server".into()];
    assert_eq!(spec_with_compaction_threshold(user_codex.clone(), Some(9)), user_codex);
    let mut user_claude = claude.clone();
    user_claude.args.push("--autocompact=300k".into());
    assert_eq!(spec_with_compaction_threshold(user_claude.clone(), Some(200_000)), user_claude);

    // The threshold comes from [model_compaction] for the harness model, or its price tier.
    let mut cfg = EntropyConfig::default();
    cfg.model_compaction.insert(
        "gpt-5.6-*".into(),
        entropy::CompactionConfig {
            auto_compact_at: Some("200k".into()),
            ..Default::default()
        },
    );
    let mut conn = Connection::pending(&ConnectionSpec::from_provider_target(
        &cfg,
        &ProviderTarget::Harness("codex"),
    ));
    conn.context_window = 400_000;
    conn.model = "gpt-5.6-terra".into();
    let t = harness_compaction_threshold(&cfg, &conn).unwrap();
    assert!((200_000..=204_800).contains(&t), "{t}");
    conn.model = "gpt-5.4".into();
    let tiered = harness_compaction_threshold(&cfg, &conn).unwrap();
    assert_eq!(tiered, entropy::price_tier_compaction_cap(272_000));
    conn.model = "some-unpriced-model".into();
    assert_eq!(harness_compaction_threshold(&cfg, &conn), None);
}


#[test]
fn acp_plan_mode_refuses_mutating_permission_requests_regardless_of_policy() {
    use super::acp_client::acp_permission_blocked_by_plan_mode;

    for kind in ["edit", "delete", "move", "execute"] {
        assert!(
            acp_permission_blocked_by_plan_mode(true, &json!({ "kind": kind })),
            "{kind} must be refused in Plan mode"
        );
        assert!(!acp_permission_blocked_by_plan_mode(false, &json!({ "kind": kind })));
    }
    for kind in ["read", "search", "fetch", "think", "switch_mode"] {
        assert!(!acp_permission_blocked_by_plan_mode(true, &json!({ "kind": kind })));
    }
    assert!(!acp_permission_blocked_by_plan_mode(true, &json!({})));
}
