//! Built-in read-only sub-agent runner shared by the Entropy TUI and host apps (such as Agent Superviser).
//!
//! Sub-agents run in an isolated context window with read-only tools (`read`, `glob`, `grep`),
//! streaming progress and token usage through [`SubagentObserver`], persisting linked child
//! transcripts to [`ChatStore`], and performing a final no-tools synthesis pass if they reach
//! [`MAX_SUBAGENT_STEPS`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::chat::{Chat, ChatStore};
use crate::engine::{
    ModelEndpoint, SessionManager, StreamReply, SubagentHandler, TokenUsage, ToolCall,
    consume_sse_event, find_sse_event_end,
};
use crate::tools::{Workspace, WorkspaceFolder, inline_output_cap, offload_if_large};

/// Maximum steps an isolated read-only sub-agent may take before summarizing.
pub const MAX_SUBAGENT_STEPS: usize = 12;

const NOT_RUN: &str = "Not run: the user stopped the agent.";

/// Parsed fields from a `subagent` tool call.
#[derive(Debug, Clone)]
pub struct SubagentRequest {
    pub id: String,
    pub role: String,
    pub title: String,
    pub prompt: String,
}

impl SubagentRequest {
    pub fn from_call(call: &ToolCall) -> Result<Self, String> {
        let args: Value = serde_json::from_str(if call.arguments.trim().is_empty() {
            "{}"
        } else {
            &call.arguments
        })
        .unwrap_or_else(|_| json!({}));
        let role = title_case_role(args["role"].as_str().unwrap_or("Explore"));
        let title = args["description"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Investigate codebase")
            .trim()
            .to_string();
        let prompt = args["prompt"]
            .as_str()
            .or_else(|| args["task"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if prompt.is_empty() {
            return Err("Error: subagent requires a non-empty `prompt`.".into());
        }
        Ok(Self {
            id: call.id.clone(),
            role,
            title,
            prompt,
        })
    }
}

/// Optional persistence target for saving a sub-agent's full transcript as a linked child chat.
#[derive(Debug, Clone)]
pub struct SubagentPersistence {
    pub store: ChatStore,
    pub project_id: String,
}

/// Lifecycle and progress events emitted during a sub-agent run.
#[derive(Debug, Clone)]
pub enum SubagentEvent {
    Started {
        id: String,
        parent_chat: String,
        child_chat: Option<String>,
        role: String,
        title: String,
        prompt: String,
        model_label: String,
    },
    StepStarted {
        id: String,
        step_id: String,
        verb: String,
        subject: String,
    },
    StepFinished {
        id: String,
        step_id: String,
        failed: bool,
        preview: String,
        full_output: String,
    },
    Usage {
        id: String,
        usage: TokenUsage,
    },
    LiveText {
        id: String,
        text: String,
    },
    Completed {
        id: String,
        result: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
    Cancelled {
        id: String,
        reason: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
    Failed {
        id: String,
        error: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
}

/// Observer receiving live progress updates from [`run_subagent_loop`].
pub trait SubagentObserver: Send + Sync {
    fn on_event(&self, event: SubagentEvent);
}

/// Outcome of a read-only sub-agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentOutcome {
    Completed(String),
    Cancelled(String),
}

/// Runs a focused read-only sub-agent turn loop against `endpoint` over `folders`.
///
/// Supports both `parent_cancel` (the parent turn stopping) and an optional dedicated
/// `subagent_cancel` (e.g. pressing `x` in `/agents` to cancel one sub-agent).
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    parent_cancel: watch::Receiver<bool>,
    subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
) -> String {
    run_subagent_loop_with_options(
        project_name,
        parent_chat_id,
        folders,
        endpoint,
        model_label,
        req,
        parent_cancel,
        subagent_cancel,
        observer,
        None,
        MAX_SUBAGENT_STEPS,
    )
    .await
}

/// Full-featured variant of [`run_subagent_loop`] supporting persisted child transcripts via
/// [`SubagentPersistence`] and a configurable step cap.
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop_with_options(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    mut parent_cancel: watch::Receiver<bool>,
    mut subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
    persistence: Option<&SubagentPersistence>,
    max_steps: usize,
) -> String {
    let started_at = Instant::now();
    let mut child_chat = persistence.map(|p| {
        let mut chat = Chat::new_subagent(
            &p.project_id,
            parent_chat_id,
            &req.id,
            &req.role,
            &req.title,
            model_label,
        );
        chat.messages.push(json!({ "role": "user", "content": req.prompt }));
        let _ = p.store.save(&mut chat);
        chat
    });
    let child_chat_id = child_chat.as_ref().map(|c| c.id.clone());

    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Started {
            id: req.id.clone(),
            parent_chat: parent_chat_id.to_string(),
            child_chat: child_chat_id.clone(),
            role: req.role.clone(),
            title: req.title.clone(),
            prompt: req.prompt.clone(),
            model_label: model_label.to_string(),
        });
    }

    let mut cumulative_usage = TokenUsage::default();
    let mut has_usage = false;
    let inline_cap = inline_output_cap(endpoint.context_window);

    let outcome: anyhow::Result<SubagentOutcome> = async {
        let workspace = Workspace::new(folders, None, false)?;
        let tools = workspace.definitions();
        let client = reqwest::Client::new();
        let system = json!({
            "role": "system",
            "content": format!(
                "You are a focused read-only sub-agent ({}) helping a parent coding agent on project \"{}\". \
                 Use `read`, `glob`, and `grep` to gather exact facts, file paths, and line numbers, then return a concise, structured summary directly answering the task.",
                req.role,
                project_name
            )
        });
        let mut messages = vec![system, json!({ "role": "user", "content": req.prompt })];

        for _ in 0..max_steps {
            if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
            }
            let body = json!({
                "model": endpoint.model,
                "messages": messages,
                "tools": tools,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            let reply = tokio::select! {
                r = stream_subagent_reply(&req.id, &client, endpoint, &body, observer) => r?,
                _ = parent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                _ = subagent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
            };
            record_usage(
                &req.id,
                reply.usage,
                &mut cumulative_usage,
                &mut has_usage,
                observer,
            );

            let msg = build_assistant_message(&reply);
            messages.push(msg.clone());
            save_child_message(
                persistence,
                &mut child_chat,
                msg,
                "running",
                has_usage.then_some(cumulative_usage),
                started_at,
            );

            if reply.calls.is_empty() {
                return Ok(SubagentOutcome::Completed(reply.content.trim().to_string()));
            }

            for sub_call in &reply.calls {
                if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                    return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
                }
                let (verb, subject) = summarize_read_call(sub_call);
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::StepStarted {
                        id: req.id.clone(),
                        step_id: sub_call.id.clone(),
                        verb,
                        subject,
                    });
                }
                let tool_out = workspace
                    .run_streaming_for_call(
                        &sub_call.id,
                        &sub_call.name,
                        &sub_call.arguments,
                        Some(inline_cap),
                        subagent_cancel.clone(),
                        None,
                    )
                    .await;
                let failed = tool_out.starts_with("Error:");
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::StepFinished {
                        id: req.id.clone(),
                        step_id: sub_call.id.clone(),
                        failed,
                        preview: tool_out.chars().take(600).collect(),
                        full_output: tool_out.clone(),
                    });
                }
                let tool_msg = json!({
                    "role": "tool",
                    "tool_call_id": sub_call.id,
                    "content": tool_out
                });
                messages.push(tool_msg.clone());
                save_child_message(
                    persistence,
                    &mut child_chat,
                    tool_msg,
                    "running",
                    has_usage.then_some(cumulative_usage),
                    started_at,
                );
            }
        }

        // Graceful step-limit synthesis: make 1 final no-tools request summarizing gathered findings.
        if *parent_cancel.borrow() || *subagent_cancel.borrow() {
            return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
        }
        let synthesis_prompt = json!({
            "role": "user",
            "content": "You reached your research step limit. Do not call any more tools. Synthesize all findings gathered so far (exact file paths, symbols, line numbers, and direct answers) into a concise final summary."
        });
        messages.push(synthesis_prompt.clone());
        save_child_message(
            persistence,
            &mut child_chat,
            synthesis_prompt,
            "synthesizing",
            has_usage.then_some(cumulative_usage),
            started_at,
        );

        let synthesis_body = json!({
            "model": endpoint.model,
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let synth_reply = tokio::select! {
            r = stream_subagent_reply(&req.id, &client, endpoint, &synthesis_body, observer) => r?,
            _ = parent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
            _ = subagent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
        };
        record_usage(
            &req.id,
            synth_reply.usage,
            &mut cumulative_usage,
            &mut has_usage,
            observer,
        );
        let synth_msg = build_assistant_message(&synth_reply);
        save_child_message(
            persistence,
            &mut child_chat,
            synth_msg,
            "done",
            has_usage.then_some(cumulative_usage),
            started_at,
        );

        let summary = synth_reply.content.trim().to_string();
        if summary.is_empty() {
            Ok(SubagentOutcome::Completed(
                "Sub-agent reached its step limit without a final summary.".to_string(),
            ))
        } else {
            Ok(SubagentOutcome::Completed(summary))
        }
    }
    .await;

    let final_usage = has_usage.then_some(cumulative_usage);

    match outcome {
        Ok(SubagentOutcome::Completed(text)) => {
            finalize_child_meta(persistence, &mut child_chat, "done", final_usage, started_at);
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Completed {
                    id: req.id.clone(),
                    result: text.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            offload_if_large(&text, &req.id, inline_cap)
        }
        Ok(SubagentOutcome::Cancelled(msg)) => {
            finalize_child_meta(
                persistence,
                &mut child_chat,
                "cancelled",
                final_usage,
                started_at,
            );
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Cancelled {
                    id: req.id.clone(),
                    reason: msg.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            msg
        }
        Err(e) => {
            let err = format!("Sub-agent error: {e:#}");
            finalize_child_meta(
                persistence,
                &mut child_chat,
                &format!("failed: {e:#}"),
                final_usage,
                started_at,
            );
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Failed {
                    id: req.id.clone(),
                    error: err.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            err
        }
    }
}

fn build_assistant_message(reply: &StreamReply) -> Value {
    let mut msg = json!({ "role": "assistant", "content": reply.content });
    if !reply.reasoning.is_empty() {
        msg["reasoning"] = json!(reply.reasoning);
    }
    if !reply.calls.is_empty() {
        msg["tool_calls"] = json!(
            reply
                .calls
                .iter()
                .map(|c| json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                }))
                .collect::<Vec<_>>()
        );
    }
    msg
}

fn record_usage(
    sub_id: &str,
    step_usage: Option<TokenUsage>,
    cumulative: &mut TokenUsage,
    has_usage: &mut bool,
    observer: Option<&dyn SubagentObserver>,
) {
    let Some(u) = step_usage else { return };
    *has_usage = true;
    cumulative.prompt_tokens = cumulative.prompt_tokens.saturating_add(u.prompt_tokens);
    cumulative.completion_tokens = cumulative
        .completion_tokens
        .saturating_add(u.completion_tokens);
    cumulative.total_tokens = cumulative.total_tokens.saturating_add(u.total_tokens);
    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Usage {
            id: sub_id.to_string(),
            usage: *cumulative,
        });
    }
}

fn save_child_message(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    message: Value,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: Instant,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    chat.messages.push(message);
    if let Some(meta) = chat.subagent.as_mut() {
        meta.status = Some(status.to_string());
        meta.elapsed_ms = Some(started_at.elapsed().as_millis() as u64);
        if let Some(u) = usage {
            meta.prompt_tokens = Some(u.prompt_tokens);
            meta.completion_tokens = Some(u.completion_tokens);
            meta.total_tokens = Some(u.total_tokens);
        }
    }
    let _ = p.store.save(chat);
}

fn finalize_child_meta(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: Instant,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    if let Some(meta) = chat.subagent.as_mut() {
        meta.status = Some(status.to_string());
        meta.elapsed_ms = Some(started_at.elapsed().as_millis() as u64);
        if let Some(u) = usage {
            meta.prompt_tokens = Some(u.prompt_tokens);
            meta.completion_tokens = Some(u.completion_tokens);
            meta.total_tokens = Some(u.total_tokens);
        }
    }
    let _ = p.store.save(chat);
}

/// Ready-to-use [`SubagentHandler`] backed by [`run_subagent_loop_with_options`] using a fixed [`ModelEndpoint`].
pub struct DefaultSubagentHandler {
    pub project_name: String,
    pub folders: Vec<WorkspaceFolder>,
    pub endpoint: ModelEndpoint,
    pub observer: Option<Arc<dyn SubagentObserver>>,
    /// Optional chat store + project id for persisting linked sub-agent child transcripts.
    pub persistence: Option<SubagentPersistence>,
    /// Optional session manager enabling per-subagent cancellation (`cancel_subagent`).
    pub sessions: Option<Arc<SessionManager>>,
}

impl SubagentHandler for DefaultSubagentHandler {
    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        Box::pin(async move {
            let req = match SubagentRequest::from_call(&call) {
                Ok(req) => req,
                Err(msg) => return msg,
            };
            let (_fallback_tx, sub_cancel) = if let Some(sessions) = &self.sessions {
                (None, sessions.register_subagent_cancel(&req.id))
            } else {
                let (tx, rx) = watch::channel(false);
                (Some(tx), rx)
            };
            let result = run_subagent_loop_with_options(
                &self.project_name,
                &chat_id,
                &self.folders,
                &self.endpoint,
                &self.endpoint.model,
                &req,
                cancel,
                sub_cancel,
                self.observer.as_deref(),
                self.persistence.as_ref(),
                MAX_SUBAGENT_STEPS,
            )
            .await;
            if let Some(sessions) = &self.sessions {
                sessions.unregister_subagent_cancel(&req.id);
            }
            result
        })
    }
}

/// Formats a role string in clean title-case (`"explore"` → `"Explore"`).
pub fn title_case_role(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "Explore".into();
    }
    trimmed
        .split(['_', '-', ' '])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn summarize_read_call(call: &ToolCall) -> (String, String) {
    let args: Value = serde_json::from_str(&call.arguments).unwrap_or_default();
    let verb = match call.name.as_str() {
        "read" => "Read",
        "glob" | "grep" => "Search",
        other => other,
    }
    .to_string();
    let subject = args["path"]
        .as_str()
        .or_else(|| args["pattern"].as_str())
        .unwrap_or("")
        .to_string();
    (verb, subject)
}

async fn stream_subagent_reply(
    sub_id: &str,
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    body: &Value,
    observer: Option<&dyn SubagentObserver>,
) -> anyhow::Result<StreamReply> {
    let mut req = client.post(&endpoint.completions_url).json(body);
    if !endpoint.api_key.trim().is_empty() {
        req = req.bearer_auth(&endpoint.api_key);
    }
    let response = req.send().await.context("couldn't reach the model server")?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        bail!("the model server said {status}: {text}");
    }
    let mut reply = StreamReply::default();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut buffer: Vec<u8> = Vec::new();
    let mut last = Instant::now();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        buffer.extend_from_slice(&chunk.context("the sub-agent reply was cut off")?);
        while let Some((start, end)) = find_sse_event_end(&buffer) {
            let event: Vec<u8> = buffer.drain(..end).collect();
            consume_sse_event(&event[..start], &mut reply, &mut calls)?;
        }
        if last.elapsed() >= Duration::from_millis(120) && !reply.content.is_empty() {
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::LiveText {
                    id: sub_id.to_string(),
                    text: reply.content.clone(),
                });
            }
            last = Instant::now();
        }
    }
    if !buffer.is_empty() {
        consume_sse_event(&buffer, &mut reply, &mut calls)?;
    }
    for (i, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() {
            call.id = format!("subcall_{i}");
        }
    }
    reply.calls = calls.into_iter().filter(|c| !c.name.is_empty()).collect();
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct RecordingObserver(Mutex<Vec<SubagentEvent>>);
    impl SubagentObserver for RecordingObserver {
        fn on_event(&self, event: SubagentEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    async fn spawn_mock_sse_server(responses: Vec<String>) -> (String, Arc<Mutex<Vec<Value>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_clone = captured.clone();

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
                if let Some(end) = header_end
                    && let Ok(val) = serde_json::from_slice::<Value>(&raw[end..])
                {
                    captured_clone.lock().unwrap().push(val);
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

        (format!("http://{addr}/v1/chat/completions"), captured)
    }

    #[test]
    fn parses_subagent_request_and_defaults() {
        let call = ToolCall {
            id: "c1".into(),
            name: "subagent".into(),
            arguments: r#"{"role":"code_review","description":"Check auth","prompt":"Inspect src/auth.rs"}"#.into(),
        };
        let req = SubagentRequest::from_call(&call).unwrap();
        assert_eq!(req.role, "Code Review");
        assert_eq!(req.title, "Check auth");
        assert_eq!(req.prompt, "Inspect src/auth.rs");

        let empty = ToolCall {
            id: "c2".into(),
            name: "subagent".into(),
            arguments: r#"{"description":"Empty"}"#.into(),
        };
        assert!(SubagentRequest::from_call(&empty).is_err());
    }

    #[tokio::test]
    async fn synthesizes_findings_at_step_limit_tracks_usage_and_persists_child_chat() {
        let dir = std::env::temp_dir().join(format!("entropy-subagent-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() { println!(\"ok\"); }\n").unwrap();

        let step1_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"sc1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"src/main.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"total_tokens\":125}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let synth_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Summary: src/main.rs defines fn main().\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":180,\"completion_tokens\":20,\"total_tokens\":200}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();

        let (url, captured) = spawn_mock_sse_server(vec![step1_sse, synth_sse]).await;
        let endpoint = ModelEndpoint {
            completions_url: url,
            api_key: String::new(),
            model: "local-qwen".into(),
            context_window: 32_768,
        };
        let store = ChatStore::at(dir.join("chats"));
        let persistence = SubagentPersistence {
            store: store.clone(),
            project_id: "proj1".into(),
        };
        let observer = RecordingObserver(Mutex::new(Vec::new()));
        let req = SubagentRequest {
            id: "call_sub_1".into(),
            role: "Explore".into(),
            title: "Check main".into(),
            prompt: "Inspect src/main.rs".into(),
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);

        // Max steps = 1: step 1 issues a tool call, then graceful step-limit synthesis fires!
        let result = run_subagent_loop_with_options(
            "demo",
            "parent1",
            &[WorkspaceFolder { path: dir.clone(), writable: false }],
            &endpoint,
            "local-qwen",
            &req,
            prx,
            srx,
            Some(&observer),
            Some(&persistence),
            1,
        )
        .await;

        assert!(result.contains("Summary: src/main.rs defines fn main()."), "{result}");

        // Verify requests: both included stream_options.include_usage, and request #2 omitted tools!
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["stream_options"]["include_usage"], json!(true));
        assert!(reqs[0].get("tools").is_some());
        assert_eq!(reqs[1]["stream_options"]["include_usage"], json!(true));
        assert!(reqs[1].get("tools").is_none(), "synthesis request must omit tools");

        // Verify SubagentEvent::Usage emitted with cumulative tokens (125 + 200 = 325).
        let events = observer.0.lock().unwrap();
        assert!(events.iter().any(|e| matches!(e, SubagentEvent::Usage { usage, .. } if usage.total_tokens == 325)));
        assert!(events.iter().any(|e| matches!(e, SubagentEvent::Completed { usage: Some(u), .. } if u.total_tokens == 325)));

        // Verify persisted child transcript.
        let children = store.list_children("proj1", "parent1");
        assert_eq!(children.len(), 1);
        let child = &children[0];
        let meta = child.subagent.as_ref().unwrap();
        assert_eq!(meta.parent_chat, "parent1");
        assert_eq!(meta.call_id, "call_sub_1");
        assert_eq!(meta.role, "Explore");
        assert_eq!(meta.model, "local-qwen");
        assert_eq!(meta.status.as_deref(), Some("done"));
        assert_eq!(meta.total_tokens, Some(325));
        assert!(child.messages.len() >= 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
