//! Built-in read-only sub-agent runner shared by the Entropy TUI and host apps (such as Agent Superviser).
//!
//! Sub-agents run in an isolated context window with read-only tools (`read`, `glob`, `grep`),
//! streaming progress updates through [`SubagentObserver`] while allowing the host to supply custom
//! model routing (e.g. routing to a secondary lighter model) and per-subagent cancellation.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::engine::{ModelEndpoint, StreamReply, SubagentHandler, ToolCall, consume_sse_event, find_sse_event_end};
use crate::tools::{Workspace, WorkspaceFolder};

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

/// Lifecycle and progress events emitted during a sub-agent run.
#[derive(Debug, Clone)]
pub enum SubagentEvent {
    Started {
        id: String,
        parent_chat: String,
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
    },
    LiveText {
        id: String,
        text: String,
    },
    Completed {
        id: String,
        result: String,
    },
    Cancelled {
        id: String,
        reason: String,
    },
    Failed {
        id: String,
        error: String,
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
/// `subagent_cancel` (e.g. a UI cancel button for one sub-agent).
pub async fn run_subagent_loop(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    mut parent_cancel: watch::Receiver<bool>,
    mut subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
) -> String {
    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Started {
            id: req.id.clone(),
            parent_chat: parent_chat_id.to_string(),
            role: req.role.clone(),
            title: req.title.clone(),
            prompt: req.prompt.clone(),
            model_label: model_label.to_string(),
        });
    }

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

        for _ in 0..MAX_SUBAGENT_STEPS {
            if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
            }
            let body = json!({
                "model": endpoint.model,
                "messages": messages,
                "tools": tools,
                "stream": true
            });
            let reply = tokio::select! {
                r = stream_subagent_reply(&req.id, &client, endpoint, &body, observer) => r?,
                _ = parent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                _ = subagent_cancel.wait_for(|s| *s) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
            };
            let mut msg = json!({ "role": "assistant", "content": reply.content });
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
            messages.push(msg);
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
                    .run(&sub_call.name, &sub_call.arguments, subagent_cancel.clone())
                    .await;
                let failed = tool_out.starts_with("Error:");
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::StepFinished {
                        id: req.id.clone(),
                        step_id: sub_call.id.clone(),
                        failed,
                        preview: tool_out.chars().take(600).collect(),
                    });
                }
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": sub_call.id,
                    "content": tool_out
                }));
            }
        }
        Ok(SubagentOutcome::Completed(
            "Sub-agent reached its step limit without a final summary.".to_string(),
        ))
    }
    .await;

    match outcome {
        Ok(SubagentOutcome::Completed(text)) => {
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Completed {
                    id: req.id.clone(),
                    result: text.clone(),
                });
            }
            text
        }
        Ok(SubagentOutcome::Cancelled(msg)) => {
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Cancelled {
                    id: req.id.clone(),
                    reason: msg.clone(),
                });
            }
            msg
        }
        Err(e) => {
            let err = format!("Sub-agent error: {e:#}");
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Failed {
                    id: req.id.clone(),
                    error: err.clone(),
                });
            }
            err
        }
    }
}

/// Ready-to-use [`SubagentHandler`] backed by [`run_subagent_loop`] using a fixed [`ModelEndpoint`].
pub struct DefaultSubagentHandler {
    pub project_name: String,
    pub folders: Vec<WorkspaceFolder>,
    pub endpoint: ModelEndpoint,
    pub observer: Option<Arc<dyn SubagentObserver>>,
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
            let (_tx, sub_cancel) = watch::channel(false);
            run_subagent_loop(
                &self.project_name,
                &chat_id,
                &self.folders,
                &self.endpoint,
                &self.endpoint.model,
                &req,
                cancel,
                sub_cancel,
                self.observer.as_deref(),
            )
            .await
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
}
