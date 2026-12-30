//! Native Claude Code CLI driver (`claude -p --input-format stream-json --output-format stream-json`).
//!
//! Invokes the user's installed `claude` CLI directly (preserving their Claude Pro/Max or Team
//! subscription login via `claude login`), supports multi-turn `--resume <session_id>`, streams
//! text & thinking deltas, normalizes Claude tool_use/tool_result blocks into Entropy tool cards,
//! and bridges interactive permission `control_request` prompts into Entropy's approval modal.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use entropy::{
    ApprovalPolicy, Chat, EventSink, ExternalHarnessKind, HarnessEvent, ModelInfo, ReasoningEffort,
    SessionManager,
};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, watch};

use super::{
    BoundedLineReader, DEFAULT_EXTERNAL_CONTEXT_WINDOW, ExternalHarnessRuntime, ExternalToolInfo,
    ExternalToolSource, ExternalTurnRequest, MAX_HARNESS_LINE_BYTES, build_harness_command,
    HarnessTurnUsage, emit_assistant_text, emit_assistant_tool_calls, emit_tool_result,
    emit_turn_metrics, format_stderr_tail, harness_usage_model, normalize_external_tool_call, persist_external_chat,
    request_external_approval, spawn_stderr_collector,
};

fn claude_builtin_summary(name: &str) -> (&'static str, &'static str) {
    match name {
        "Bash" => (
            "Execute shell commands in the workspace",
            "Runs shell commands in the Claude Code CLI's shell environment (governed by Claude's permission mode and host approval bridge).",
        ),
        "Read" => (
            "Read file contents from disk",
            "Reads workspace files (with optional line offset/limit) so Claude Code can inspect source code and configs.",
        ),
        "Edit" => (
            "Exact string replacement edits in files",
            "Performs targeted text replacements in existing files without rewriting the entire file.",
        ),
        "MultiEdit" => (
            "Batch multiple edits to a single file",
            "Applies multiple non-overlapping string replacements to a single file atomically.",
        ),
        "Write" => (
            "Create or overwrite files",
            "Writes full file contents to create new files or replace existing ones.",
        ),
        "Glob" => (
            "Fast glob-pattern file discovery",
            "Finds files matching glob patterns across the repository.",
        ),
        "Grep" => (
            "Regex content search (ripgrep)",
            "Searches file contents using regular expressions and file-type filters.",
        ),
        "WebFetch" => (
            "Fetch and summarize web URLs",
            "Retrieves content from a URL and processes it for the model.",
        ),
        "WebSearch" => (
            "Search the web for up-to-date information",
            "Executes web search queries and returns snippets/links.",
        ),
        "Agent" | "Task" => (
            "Spawn autonomous Claude Code sub-agents",
            "Launches specialized Claude Code sub-agents with isolated context for exploration, planning, or parallel subtasks.",
        ),
        "NotebookEdit" => (
            "Edit Jupyter notebook cells",
            "Replaces, inserts, or deletes cells inside `.ipynb` notebooks.",
        ),
        "TodoWrite" => (
            "Manage session task checklist",
            "Updates Claude Code's structured task list for tracking multi-step work.",
        ),
        "AskUserQuestion" => (
            "Ask structured clarifying questions",
            "Prompts the user with structured options when requirements are ambiguous.",
        ),
        "Skill" => (
            "Invoke Claude Code skills",
            "Loads and executes configured Claude Code skills.",
        ),
        _ => (
            "Claude Code CLI tool",
            "Tool advertised by the Claude Code CLI.",
        ),
    }
}

/// Baseline reference catalog of standard Claude Code CLI built-in tools before `system/init` arrives.
pub(crate) fn catalog_claude_tools() -> Vec<ExternalToolInfo> {
    const STANDARD: &[&str] = &[
        "Bash",
        "Read",
        "Edit",
        "Write",
        "Glob",
        "Grep",
        "WebFetch",
        "WebSearch",
        "Agent",
        "NotebookEdit",
        "TodoWrite",
        "AskUserQuestion",
    ];
    STANDARD
        .iter()
        .map(|&name| {
            let (summary, desc) = claude_builtin_summary(name);
            ExternalToolInfo {
                name: name.to_string(),
                category: "Built-in".to_string(),
                source: ExternalToolSource::Catalog,
                summary: summary.to_string(),
                instructions: Some(format!(
                    "{desc}\n\nNote: Claude Code CLI publishes its exact active tool & MCP list on the first turn (`system/init`), but does not transmit verbatim internal model tool prompts over `stream-json`."
                )),
                instructions_from_harness: false,
                input_schema: None,
            }
        })
        .collect()
}

/// Parses live tools, MCP servers, and slash commands from Claude Code CLI's `system` (`subtype: "init"`) event.
pub(crate) fn parse_claude_init_tools(ev: &Value) -> Vec<ExternalToolInfo> {
    let mut out = Vec::new();
    if let Some(arr) = ev["tools"].as_array() {
        for item in arr {
            if let Some(raw_name) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let (category, summary, instructions) =
                    if let Some(rest) = raw_name.strip_prefix("mcp__") {
                        let server = rest.split("__").next().unwrap_or("mcp");
                        let tool = rest.split_once("__").map_or(rest, |(_, t)| t);
                        (
                            format!("MCP ({server})"),
                            format!("MCP tool `{tool}` from server `{server}`"),
                            format!(
                                "External MCP tool `{tool}` provided by server `{server}` via Claude Code CLI.\n\nNote: Claude Code CLI's `system/init` event reports active tool names, but does not include verbatim MCP tool schemas over `stream-json`."
                            ),
                        )
                    } else {
                        let (sum, desc) = claude_builtin_summary(raw_name);
                        (
                            "Built-in".to_string(),
                            sum.to_string(),
                            format!(
                                "{desc}\n\nConfirmed active in Claude Code CLI (`system/init`). Claude Code CLI does not expose raw internal system tool-prompt text over `stream-json`."
                            ),
                        )
                    };
                out.push(ExternalToolInfo {
                    name: raw_name.to_string(),
                    category,
                    source: ExternalToolSource::Live,
                    summary,
                    instructions: Some(instructions),
                    instructions_from_harness: false,
                    input_schema: None,
                });
            } else if let Some(obj) = item.as_object()
                && let Some(raw_name) = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                let desc = obj
                    .get("description")
                    .or_else(|| obj.get("instructions"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let schema = ["input_schema", "inputSchema", "parameters"]
                    .iter()
                    .find_map(|key| obj.get(*key).filter(|v| !v.is_null()))
                    .cloned();
                let category = if let Some(rest) = raw_name.strip_prefix("mcp__") {
                    format!("MCP ({})", rest.split("__").next().unwrap_or("mcp"))
                } else {
                    "Built-in".to_string()
                };
                let summary = desc
                    .and_then(|d| d.lines().next())
                    .map(str::to_string)
                    .unwrap_or_else(|| claude_builtin_summary(raw_name).0.to_string());
                out.push(ExternalToolInfo {
                    name: raw_name.to_string(),
                    category,
                    source: ExternalToolSource::Live,
                    summary,
                    instructions: desc.map(str::to_string),
                    instructions_from_harness: desc.is_some(),
                    input_schema: schema,
                });
            }
        }
    }
    if let Some(cmds) = ev["slash_commands"].as_array() {
        for c in cmds {
            if let Some(name) = c.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let display = if name.starts_with('/') {
                    name.to_string()
                } else {
                    format!("/{name}")
                };
                out.push(ExternalToolInfo {
                    name: display,
                    category: "Slash Commands".to_string(),
                    source: ExternalToolSource::Live,
                    summary: "Claude Code CLI slash command".to_string(),
                    instructions: Some(
                        "Slash command advertised by Claude Code CLI in `system/init`.".to_string(),
                    ),
                    instructions_from_harness: false,
                    input_schema: None,
                });
            }
        }
    }
    if let Some(servers) = ev["mcp_servers"].as_array() {
        for s in servers {
            if let Some(name) = s["name"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let status = s["status"].as_str().unwrap_or("configured");
                out.push(ExternalToolInfo {
                    name: format!("mcp:{name}"),
                    category: "MCP Servers".to_string(),
                    source: ExternalToolSource::Live,
                    summary: format!("MCP server ({status})"),
                    instructions: Some(format!(
                        "MCP server `{name}` reported by Claude Code CLI (`system/init`) with status `{status}`."
                    )),
                    instructions_from_harness: true,
                    input_schema: None,
                });
            }
        }
    }
    out
}

/// Built-in model aliases selectable in Entropy's `/model` picker for Claude Code CLI.
pub(crate) fn builtin_claude_models() -> Vec<ModelInfo> {
    vec![
        ModelInfo {
            id: "default".into(),
            context_window: Some(200_000),
            max_context_window: None,
            label: Some("Claude CLI default".into()),
            load_status: None,
            rank: None,
        },
        ModelInfo {
            id: "sonnet".into(),
            context_window: Some(200_000),
            max_context_window: None,
            label: Some("Claude Sonnet (latest)".into()),
            load_status: None,
            rank: None,
        },
        ModelInfo {
            id: "opus".into(),
            context_window: Some(200_000),
            max_context_window: None,
            label: Some("Claude Opus (latest)".into()),
            load_status: None,
            rank: None,
        },
        ModelInfo {
            id: "haiku".into(),
            context_window: Some(200_000),
            max_context_window: None,
            label: Some("Claude Haiku (latest)".into()),
            load_status: None,
            rank: None,
        },
    ]
}

fn claude_permission_mode(plan_mode: bool, approvals: ApprovalPolicy) -> &'static str {
    if plan_mode {
        "plan"
    } else {
        match approvals {
            ApprovalPolicy::Never => "bypassPermissions",
            ApprovalPolicy::Commands => "acceptEdits",
            ApprovalPolicy::Everything => "default",
        }
    }
}

fn claude_effort_arg(effort: ReasoningEffort) -> Option<&'static str> {
    match effort {
        ReasoningEffort::Auto | ReasoningEffort::Off => None,
        ReasoningEffort::Low => Some("low"),
        ReasoningEffort::Medium => Some("medium"),
        ReasoningEffort::High => Some("high"),
        ReasoningEffort::XHigh => Some("max"),
    }
}

/// Picks the main model's `contextWindow` from a `result` event's `modelUsage` map: the entry
/// matching the `system/init` model, else the one with the most input (subagents and helper
/// models like Haiku appear as extra entries).
fn result_context_window(ev: &Value, init_model: Option<&str>) -> Option<u64> {
    let mu = ev["modelUsage"].as_object()?;
    let win = |v: &Value| v["contextWindow"].as_u64().filter(|&w| w > 0);
    if let Some(m) = init_model
        && let Some(w) = mu.get(m).and_then(win)
    {
        return Some(w);
    }
    mu.values()
        .filter_map(|v| {
            let input = ["inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"]
                .iter()
                .map(|k| v[*k].as_u64().unwrap_or(0))
                .sum::<u64>();
            win(v).map(|w| (input, w))
        })
        .max_by_key(|&(input, _)| input)
        .map(|(_, w)| w)
}

/// Runs a single user turn through the native Claude Code CLI in bidirectional `stream-json` mode.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_claude_turn(
    runtime: &ExternalHarnessRuntime,
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    req: ExternalTurnRequest,
    chat: &mut Chat,
    mut stopped: watch::Receiver<bool>,
    mut steer_rx: mpsc::UnboundedReceiver<Value>,
    _follow_up_rx: mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<()> {
    let started = Instant::now();

    let mut extra_args = vec![
        "-p".to_string(),
        "--input-format".to_string(),
        "stream-json".to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
        "--verbose".to_string(),
        "--include-partial-messages".to_string(),
        "--permission-mode".to_string(),
        claude_permission_mode(req.plan_mode, req.approvals).to_string(),
    ];
    if req.approvals != ApprovalPolicy::Never {
        extra_args.push("--permission-prompts".to_string());
        extra_args.push("host".to_string());
    }
    if let Some(model) = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
    {
        extra_args.push("--model".to_string());
        extra_args.push(model.to_string());
    }
    if let Some(effort) = claude_effort_arg(req.reasoning_effort) {
        extra_args.push("--effort".to_string());
        extra_args.push(effort.to_string());
    }
    if let Some(saved) = chat
        .external_session
        .as_ref()
        .filter(|s| s.kind == ExternalHarnessKind::ClaudeCode && !s.session_id.trim().is_empty())
    {
        extra_args.push("--resume".to_string());
        extra_args.push(saved.session_id.clone());
    }

    let mut cmd = build_harness_command(&req.spec, &extra_args, &req.workspace_root);
    let mut child = cmd.spawn().with_context(|| {
        format!(
            "failed to spawn Claude Code CLI `{}` (is `claude` installed and logged in?)",
            req.spec.command
        )
    })?;
    let mut stdin = child
        .stdin
        .take()
        .context("Claude Code CLI missing stdin pipe")?;
    let stdout = child
        .stdout
        .take()
        .context("Claude Code CLI missing stdout pipe")?;
    let stderr = child
        .stderr
        .take()
        .context("Claude Code CLI missing stderr pipe")?;
    let stderr_tail = spawn_stderr_collector(stderr);
    let mut reader = BoundedLineReader::new(BufReader::new(stdout), MAX_HARNESS_LINE_BYTES);
    struct ChildGroupGuard(Option<u32>);
    impl Drop for ChildGroupGuard {
        fn drop(&mut self) {
            entropy::tools::kill_process_group(self.0);
        }
    }
    let mut _group_guard = ChildGroupGuard(child.id());

    // Send the user prompt as a stream-json user message envelope.
    let user_envelope = json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": req.prompt,
        }
    });
    let mut payload = serde_json::to_string(&user_envelope)?;
    payload.push('\n');
    stdin
        .write_all(payload.as_bytes())
        .await
        .context("writing user prompt to Claude Code CLI")?;
    stdin.flush().await.ok();

    let mut remote_session_id = chat
        .external_session
        .as_ref()
        .filter(|s| s.kind == ExternalHarnessKind::ClaudeCode)
        .map(|s| s.session_id.clone());
    let mut streaming_text = String::new();
    let mut streaming_thinking = String::new();
    let mut emitted_tools: HashMap<String, String> = HashMap::new();
    let mut completed_tools: HashMap<String, bool> = HashMap::new();
    let mut tool_calls_count: usize = 0;
    let mut last_final_text: Option<String> = None;
    // Per-turn billing totals (summed across every API call in the turn; overridden by the
    // authoritative cumulative `result.usage` when it arrives).
    let mut prompt_tokens: u64 = 0;
    let mut completion_tokens: u64 = 0;
    let mut cached_tokens: u64 = 0;
    let mut cache_write_tokens: u64 = 0;
    // Context occupancy of the most recent main-agent API call (input incl. cache + output so
    // far). This — not the cumulative turn total — is what fills the context window.
    let mut ctx_input: u64 = 0;
    let mut ctx_output: u64 = 0;
    let mut ctx_cached: u64 = 0;
    let mut ctx_cache_write: u64 = 0;
    let mut init_model: Option<String> = None;
    let mut total_cost_usd: Option<f64> = None;
    let mut context_window: u64 = DEFAULT_EXTERNAL_CONTEXT_WINDOW;
    let mut cancel_sent = false;
    let mut result_error: Option<String> = None;
    let mut io_error: Option<anyhow::Error> = None;
    let mut saw_result = false;
    let mut last_main_usage: Option<Value> = None;

    loop {
        let next_line = tokio::select! {
            biased;
            _ = super::wait_cancelled(&mut stopped), if !cancel_sent => {
                cancel_sent = true;
                let interrupt = json!({
                    "type": "control_request",
                    "request_id": "entropy-interrupt",
                    "request": { "subtype": "interrupt" }
                });
                if let Ok(mut s) = serde_json::to_string(&interrupt) {
                    s.push('\n');
                    let _ = stdin.write_all(s.as_bytes()).await;
                    let _ = stdin.flush().await;
                }
                entropy::tools::kill_process_group(child.id());
                let _ = child.start_kill();
                break;
            }
            Some(steer_msg) = steer_rx.recv() => {
                let steer_text = super::extract_prompt_text_from_message(&steer_msg);
                if !steer_text.trim().is_empty() {
                    chat.messages.push(steer_msg.clone());
                    sink.emit(HarnessEvent::Message {
                        chat: chat.id.clone(),
                        message: steer_msg,
                    });
                    let steer_env = json!({
                        "type": "user",
                        "message": { "role": "user", "content": steer_text }
                    });
                    if let Ok(mut s) = serde_json::to_string(&steer_env) {
                        s.push('\n');
                        let _ = stdin.write_all(s.as_bytes()).await;
                        let _ = stdin.flush().await;
                    }
                }
                continue;
            }
            line_res = reader.next_line() => match line_res {
                Ok(line) => line,
                Err(e) => {
                    io_error = Some(e);
                    break;
                }
            },
        };

        let Some(line) = next_line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        if let Some(sid) = ev["session_id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
        {
            remote_session_id = Some(sid.to_string());
        }

        match ev["type"].as_str().unwrap_or("") {
            "system" => {
                if ev["subtype"].as_str() == Some("init") {
                    if let Some(model) = ev["model"].as_str() {
                        init_model = Some(model.to_string());
                        if let Some(ctx) = entropy::infer_context_window(model) {
                            context_window = ctx;
                        }
                    }
                    let discovered = parse_claude_init_tools(&ev);
                    if !discovered.is_empty() {
                        runtime.record_tools(&req.spec, discovered);
                    }
                }
            }
            "stream_event" => {
                let inner = &ev["event"];
                match inner["type"].as_str().unwrap_or("") {
                    "content_block_delta" => {
                        let delta = &inner["delta"];
                        match delta["type"].as_str().unwrap_or("") {
                            "text_delta" => {
                                if let Some(t) = delta["text"].as_str() {
                                    streaming_text.push_str(t);
                                    sink.emit(HarnessEvent::Delta {
                                        chat: chat.id.clone(),
                                        content: streaming_text.clone(),
                                        reasoning: streaming_thinking.clone(),
                                    });
                                }
                            }
                            "thinking_delta" => {
                                if let Some(t) = delta["thinking"].as_str() {
                                    streaming_thinking.push_str(t);
                                    sink.emit(HarnessEvent::Delta {
                                        chat: chat.id.clone(),
                                        content: streaming_text.clone(),
                                        reasoning: streaming_thinking.clone(),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                    // Subagent (Task) API calls carry a `parent_tool_use_id`; their usage is
                    // billed (and lands in `result.usage`) but does not occupy the main context.
                    "message_start" if ev["parent_tool_use_id"].is_null() => {
                        let u = &inner["message"]["usage"];
                        if let Some(inp) = u["input_tokens"].as_u64() {
                            let cache_read = u["cache_read_input_tokens"].as_u64().unwrap_or(0);
                            let cache_create =
                                u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
                            let total_in = inp.saturating_add(cache_read).saturating_add(cache_create);
                            if total_in > 0 {
                                ctx_input = total_in;
                                ctx_output = u["output_tokens"].as_u64().unwrap_or(0);
                                ctx_cached = cache_read;
                                ctx_cache_write = cache_create;
                                prompt_tokens = prompt_tokens.saturating_add(total_in);
                                cached_tokens = cached_tokens.saturating_add(cache_read);
                                cache_write_tokens = cache_write_tokens.saturating_add(cache_create);
                                completion_tokens = completion_tokens.saturating_add(ctx_output);
                                sink.emit(HarnessEvent::Usage {
                                    chat: chat.id.clone(),
                                    used: ctx_input.saturating_add(ctx_output),
                                    size: context_window,
                                    prompt: ctx_input,
                                    completion: ctx_output,
                                    cached: ctx_cached,
                                    cache_write: ctx_cache_write,
                                    estimated: false,
                                });
                            }
                        }
                    }
                    // `message_delta.usage.output_tokens` is cumulative for the current message.
                    "message_delta" if ev["parent_tool_use_id"].is_null() => {
                        if let Some(out) = inner["usage"]["output_tokens"].as_u64()
                            && out > ctx_output
                        {
                            completion_tokens = completion_tokens.saturating_add(out - ctx_output);
                            ctx_output = out;
                        }
                    }
                    _ => {}
                }
            }
            "assistant" => {
                if ev["parent_tool_use_id"].is_null()
                    && ev["message"]["usage"].is_object()
                {
                    last_main_usage = Some(ev["message"]["usage"].clone());
                }
                let blocks = ev["message"]["content"].as_array();
                let mut text_parts = Vec::new();
                let mut think_parts = Vec::new();
                let mut new_tool_uses: Vec<(String, String, Value)> = Vec::new();

                if let Some(arr) = blocks {
                    for b in arr {
                        match b["type"].as_str().unwrap_or("") {
                            "text" => {
                                if let Some(t) = b["text"].as_str()
                                    && !t.is_empty()
                                {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "thinking" => {
                                if let Some(t) = b["thinking"].as_str()
                                    && !t.is_empty()
                                {
                                    think_parts.push(t.to_string());
                                }
                            }
                            "tool_use" => {
                                let id = b["id"]
                                    .as_str()
                                    .unwrap_or("claude-tool")
                                    .to_string();
                                let name = b["name"].as_str().unwrap_or("tool").to_string();
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                if !emitted_tools.contains_key(&id) {
                                    new_tool_uses.push((id, name, input));
                                }
                            }
                            _ => {}
                        }
                    }
                }

                let combined_text = if !text_parts.is_empty() {
                    text_parts.join("")
                } else {
                    streaming_text.clone()
                };
                let combined_think = if !think_parts.is_empty() {
                    think_parts.join("\n")
                } else {
                    streaming_thinking.clone()
                };

                if !new_tool_uses.is_empty() {
                    let mut normalized_calls = Vec::with_capacity(new_tool_uses.len());
                    for (id, raw_name, input) in new_tool_uses {
                        let (norm_name, args_str) = normalize_external_tool_call(&raw_name, &input);
                        emitted_tools.insert(id.clone(), norm_name.clone());
                        normalized_calls.push((id, norm_name, args_str));
                        tool_calls_count += 1;
                    }
                    let lead_t = (!combined_text.is_empty()).then_some(combined_text.as_str());
                    let lead_r = (!combined_think.is_empty()).then_some(combined_think.as_str());
                    emit_assistant_tool_calls(
                        sink,
                        chat,
                        &normalized_calls,
                        lead_t,
                        lead_r,
                    );
                    streaming_text.clear();
                    streaming_thinking.clear();
                    last_final_text = None;
                } else if !combined_text.is_empty() || !combined_think.is_empty() {
                    emit_assistant_text(
                        sink,
                        chat,
                        &combined_text,
                        (!combined_think.is_empty()).then_some(combined_think.as_str()),
                    );
                    last_final_text = Some(combined_text);
                    streaming_text.clear();
                    streaming_thinking.clear();
                }
            }
            "user" => {
                if let Some(arr) = ev["message"]["content"].as_array() {
                    for b in arr {
                        if b["type"].as_str() == Some("tool_result") {
                            let call_id = b["tool_use_id"]
                                .as_str()
                                .unwrap_or("claude-tool")
                                .to_string();
                            if completed_tools.contains_key(&call_id) {
                                continue;
                            }
                            let tool_name = emitted_tools
                                .get(&call_id)
                                .cloned()
                                .unwrap_or_else(|| "tool".into());
                            let content = extract_claude_tool_result(&b["content"]);
                            let is_err = b["is_error"].as_bool().unwrap_or(false);
                            let body = if is_err && !content.starts_with("Error:") {
                                format!("Error: {content}")
                            } else {
                                content
                            };
                            emit_tool_result(sink, chat, &call_id, &tool_name, body);
                            completed_tools.insert(call_id, true);
                        }
                    }
                }
            }
            "control_request" => {
                let request_id = ev["request_id"].as_str().unwrap_or("").to_string();
                let req_body = &ev["request"];
                if req_body["subtype"].as_str() == Some("can_use_tool") {
                    let raw_name = req_body["tool_name"].as_str().unwrap_or("tool");
                    let input = req_body.get("input").cloned().unwrap_or_else(|| json!({}));
                    let (norm_name, args_str) = normalize_external_tool_call(raw_name, &input);
                    let call_id = format!("claude-perm-{request_id}");
                    let allowed = request_external_approval(
                        sessions,
                        sink,
                        &chat.id,
                        &call_id,
                        &norm_name,
                        &args_str,
                        req.approvals,
                        &mut stopped,
                    )
                    .await;
                    let response = if allowed {
                        json!({
                            "type": "control_response",
                            "response": {
                                "subtype": "success",
                                "request_id": request_id,
                                "response": {
                                    "behavior": "allow",
                                    "updatedInput": input,
                                }
                            }
                        })
                    } else {
                        json!({
                            "type": "control_response",
                            "response": {
                                "subtype": "success",
                                "request_id": request_id,
                                "response": {
                                    "behavior": "deny",
                                    "message": "The user declined this tool call in Entropy TUI."
                                }
                            }
                        })
                    };
                    if let Ok(mut s) = serde_json::to_string(&response) {
                        s.push('\n');
                        let _ = stdin.write_all(s.as_bytes()).await;
                        let _ = stdin.flush().await;
                    }
                }
            }
            "result" => {
                saw_result = true;
                // `result.usage` is the cumulative total over every API call of the turn (incl.
                // subagents): authoritative for billing, but not the context occupancy.
                if let Some(u) = ev.get("usage").and_then(Value::as_object) {
                    let get = |k: &str| u.get(k).and_then(Value::as_u64).unwrap_or(0);
                    let cr = get("cache_read_input_tokens");
                    let cw = get("cache_creation_input_tokens");
                    let tot_in = get("input_tokens").saturating_add(cr).saturating_add(cw);
                    let out = get("output_tokens");
                    if tot_in > 0 || out > 0 {
                        prompt_tokens = tot_in;
                        completion_tokens = out;
                        cached_tokens = cr;
                        cache_write_tokens = cw;
                    }
                }
                if let Some(win) = result_context_window(&ev, init_model.as_deref()) {
                    context_window = win;
                }
                // Without partial-message stream events, fall back to the final assistant
                // message's per-call usage for the context gauge.
                if ctx_input == 0
                    && let Some(u) = last_main_usage.as_ref()
                {
                    let get = |k: &str| u[k].as_u64().unwrap_or(0);
                    ctx_cached = get("cache_read_input_tokens");
                    ctx_cache_write = get("cache_creation_input_tokens");
                    ctx_input = get("input_tokens")
                        .saturating_add(ctx_cached)
                        .saturating_add(ctx_cache_write);
                    ctx_output = get("output_tokens");
                }
                if let Some(cost) = ev["total_cost_usd"].as_f64() {
                    total_cost_usd = Some(cost);
                }
                if ev["is_error"].as_bool().unwrap_or(false) {
                    let err_text = ev["result"]
                        .as_str()
                        .or_else(|| ev["errors"].as_array().and_then(|a| a.first()).and_then(Value::as_str))
                        .unwrap_or("Claude Code CLI returned an error");
                    result_error = Some(err_text.to_string());
                } else if last_final_text.is_none()
                    && streaming_text.is_empty()
                    && let Some(res_text) = ev["result"].as_str().filter(|s| !s.trim().is_empty())
                {
                    emit_assistant_text(sink, chat, res_text, None);
                }
                break;
            }
            _ => {}
        }
    }

    // Close stdin cleanly so `claude -p` exits promptly after emitting its `result` event.
    drop(stdin);
    let exit_status = tokio::time::timeout(std::time::Duration::from_secs(3), child.wait())
        .await
        .ok()
        .and_then(Result::ok);
    if exit_status.is_some() {
        _group_guard.0 = None;
    } else {
        entropy::tools::kill_process_group(_group_guard.0.take());
        let _ = child.start_kill();
    }

    // Settle any emitted tool_use without a tool_result (e.g. if cancelled or errored mid-tool).
    let turn_failed = io_error.is_some()
        || result_error.is_some()
        || (!cancel_sent && !saw_result);
    for (call_id, name) in emitted_tools {
        if !completed_tools.contains_key(&call_id) {
            emit_tool_result(
                sink,
                chat,
                &call_id,
                &name,
                if cancel_sent {
                    "(cancelled)".into()
                } else if turn_failed {
                    "(error)".into()
                } else {
                    "(completed)".into()
                },
            );
        }
    }
    if !streaming_text.is_empty() || !streaming_thinking.is_empty() {
        emit_assistant_text(
            sink,
            chat,
            &streaming_text,
            (!streaming_thinking.is_empty()).then_some(streaming_thinking.as_str()),
        );
    }

    if ctx_input > 0 {
        sink.emit(HarnessEvent::Usage {
            chat: chat.id.clone(),
            used: ctx_input.saturating_add(ctx_output),
            size: context_window,
            prompt: ctx_input,
            completion: ctx_output,
            cached: ctx_cached,
            cache_write: ctx_cache_write,
            estimated: false,
        });
    }
    let chat_id = chat.id.clone();
    emit_turn_metrics(
        sink,
        &req.store,
        &chat_id,
        HarnessTurnUsage {
            harness: entropy::harness_label(ExternalHarnessKind::ClaudeCode, None),
            model: harness_usage_model(init_model.as_deref(), req.model.as_deref(), "claude-code"),
            elapsed_ms: started.elapsed().as_millis() as u64,
            tool_calls: tool_calls_count,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            cache_write_tokens,
            reported_cost_usd: total_cost_usd,
        },
    )
    .await;
    persist_external_chat(
        &req.store,
        chat,
        ExternalHarnessKind::ClaudeCode,
        req.provider_id.as_deref(),
        remote_session_id.as_deref(),
    )
    .await;

    if let Some(err) = io_error
        && !cancel_sent
    {
        return Err(err);
    }
    if let Some(err) = result_error {
        bail!("Claude Code CLI error: {err}");
    }
    if !cancel_sent && !saw_result {
        if let Some(status) = exit_status {
            if !status.success() {
                let tail = format_stderr_tail(&stderr_tail).await;
                bail!("Claude Code CLI exited with {status}{tail}");
            }
        } else {
            let tail = format_stderr_tail(&stderr_tail).await;
            bail!("Claude Code CLI terminated unexpectedly without a result event{tail}");
        }
    }
    Ok(())
}

fn extract_claude_tool_result(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                if item["type"].as_str() == Some("text") {
                    item["text"].as_str().map(str::to_string)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
