//! Public embedder API integration test for `crates/entropy`.
//!
//! Verifies that an external host application (e.g., Agent Superviser, IDE plugin, or daemon)
//! can construct a full turn using strictly top-level `entropy::*` public exports — including
//! `TurnConfig::new(...).with_*`, `ModelEndpoint::new(...).with_reasoning_effort(...)`, a custom
//! `CommandRunner`, `EventLog`, `ChatStore`, and `SessionManager` — without touching any private
//! internals.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use entropy::{
    ApprovalPolicy, Chat, ChatStore, CommandOutput, CommandRunner, DEFAULT_EVENT_LOG_CAPACITY,
    EventLog, EventSink, HarnessEvent, ModelEndpoint, OutputCallback, PromptConfig,
    ReasoningEffort, SessionManager, TurnConfig, Workspace, WorkspaceFolder, build_user_message,
    project_id_for_path, run_turn,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;

struct MockEmbedderRunner;

impl CommandRunner for MockEmbedderRunner {
    fn run(
        &self,
        command: &str,
        _timeout: Duration,
        _cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        let out = format!("embedder-ran:{command}\n");
        Box::pin(async move {
            Ok(CommandOutput {
                output: out,
                exit_summary: "exit 0".into(),
            })
        })
    }

    fn run_streaming(
        &self,
        command: &str,
        _timeout: Duration,
        _cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        let out = format!("embedder-ran:{command}\n");
        Box::pin(async move {
            if let Some(cb) = on_output {
                cb(&out);
            }
            Ok(CommandOutput {
                output: out,
                exit_summary: "exit 0".into(),
            })
        })
    }
}

async fn spawn_mock_openai_server(responses: Vec<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let queue = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from(
        responses,
    )));
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let queue = queue.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                let _ = stream.read(&mut buf).await;
                let body = queue.lock().unwrap().pop_front().unwrap_or_default();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    format!("http://{addr}/v1/chat/completions")
}

#[tokio::test]
async fn external_embedder_runs_turn_via_public_builders_and_custom_runner() {
    let dir = std::env::temp_dir().join(format!("entropy-embedder-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hello.txt"), "world\n").unwrap();

    let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo hi\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n".to_string();
    let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"All done.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
    let url = spawn_mock_openai_server(vec![step1, step2]).await;

    let store = ChatStore::at(dir.join("chats"));
    let project_id = project_id_for_path(&dir);
    let mut chat = Chat::new(&project_id);
    chat.messages
        .push(build_user_message("Run a check", &[], None));
    store.save(&mut chat).unwrap();

    let folders = [WorkspaceFolder {
        path: dir.clone(),
        writable: true,
    }];
    let workspace = Workspace::new(&folders, Some(Arc::new(MockEmbedderRunner)), true).unwrap();
    let prompt_cfg = PromptConfig::local("EmbedderDemo", dir.clone(), "mock-shell");
    let system_prompt = entropy::prompt::build(&prompt_cfg);
    let endpoint = ModelEndpoint::new(url, "", "mock-local", 32_768)
        .with_reasoning_effort(ReasoningEffort::Off);

    let turn_cfg = TurnConfig::new(store.clone(), endpoint, system_prompt, workspace)
        .with_approvals(ApprovalPolicy::Never)
        .with_non_interactive(true)
        .with_max_steps(4);

    let sessions = SessionManager::new();
    let event_log = Arc::new(EventLog::new(DEFAULT_EVENT_LOG_CAPACITY));
    let sink: Arc<dyn EventSink> = event_log.clone();
    let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, &project_id).unwrap();

    run_turn(
        &sessions,
        sink,
        turn_cfg,
        &mut chat,
        stopped,
        steer_rx,
        follow_up_rx,
    )
    .await
    .unwrap();
    sessions.end_turn(&chat.id);

    // Verify tool output came from our custom `CommandRunner` and final reply persisted.
    let tool_msg = chat
        .messages
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("expected tool result message");
    assert!(
        tool_msg["content"]
            .as_str()
            .unwrap()
            .contains("embedder-ran:echo hi")
    );
    assert_eq!(
        chat.messages.last().unwrap()["content"].as_str(),
        Some("All done.")
    );
    assert!(
        event_log
            .since(0)
            .iter()
            .any(|ev| matches!(ev.event, HarnessEvent::Metrics { .. }))
    );

    let _ = std::fs::remove_dir_all(&dir);
}
