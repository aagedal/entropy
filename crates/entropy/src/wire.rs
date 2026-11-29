//! Native multi-protocol LLM wire adapters:
//!
//! - [`WireProtocol::OpenAiCompletions`]: standard `/v1/chat/completions` (default for local servers
//!   and OpenAI-compatible gateways like OpenRouter, Groq, DeepSeek, Gemini, Ollama, llama-server).
//! - [`WireProtocol::AnthropicMessages`]: native `/v1/messages` with automatic ephemeral prompt
//!   caching (`cache_control`) on system prompt, tool catalog, and latest user turn, plus native
//!   `tool_use`/`tool_result`, `thinking` deltas, and base64 image blocks.
//! - [`WireProtocol::OpenAiResponses`]: native `/v1/responses` with `instructions`, flat function
//!   tools, `function_call`/`function_call_output` items, reasoning summary deltas, and usage.
//! - [`WireProtocol::GoogleGenAi`]: native `/v1beta/models/{model}:streamGenerateContent?alt=sse`
//!   with `systemInstruction`, signed `thought`/`thoughtSignature` round-tripping,
//!   `functionCall`/`functionResponse`, inline base64 images, and `cachedContentTokenCount` telemetry.
//!
//! Internal transcripts remain in canonical OpenAI message JSON (`Chat.messages`), so switching
//! models/providers mid-session across local and cloud APIs works seamlessly.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::engine::{
    ModelEndpoint, StopReason, StreamReply, TokenUsage, ToolCall, consume_sse_event,
    find_sse_event_end,
};
use crate::models::{ReasoningEffort, WireProtocol};

const ANTHROPIC_VERSION: &str = "2023-06-01";
const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 8_192;
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_TCP_KEEPALIVE: Duration = Duration::from_secs(30);
/// Default maximum time to wait for the next SSE chunk before treating a stream as stalled.
/// Generous enough for slow local prompt prefill (32k+ tokens on CPU/GPU) while preventing infinite hangs.
pub const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(15);

/// Streaming callback receiving `(content_so_far, reasoning_so_far)` periodically during generation.
pub type DeltaCallback<'a> = &'a mut (dyn FnMut(&str, &str) + Send);

/// Optional callback invoked before sleeping on a transient retry: `(attempt, max_retries, delay, reason)`.
pub type RetryCallback<'a> = &'a mut (dyn FnMut(usize, usize, Duration, &str) + Send);

/// Resilience settings for HTTP streaming requests (retries, backoff, and per-chunk idle timeout).
#[derive(Debug, Clone, Copy)]
pub struct StreamOptions {
    pub max_retries: usize,
    pub base_backoff: Duration,
    pub idle_timeout: Duration,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_backoff: Duration::from_millis(500),
            idle_timeout: DEFAULT_STREAM_IDLE_TIMEOUT,
        }
    }
}

/// Builds a shared `reqwest::Client` configured with connect timeout and TCP keepalive.
pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .tcp_keepalive(HTTP_TCP_KEEPALIVE)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Streams a chat turn over whichever [`WireProtocol`] matches `endpoint.wire_protocol()`.
pub async fn stream_chat(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    on_delta: Option<DeltaCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    stream_chat_with_options(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        delta_every,
        StreamOptions::default(),
        on_delta,
        None,
    )
    .await
}

/// Streams a chat turn with configurable retry/backoff, per-chunk idle timeout, local tool-call
/// repair, and optional retry notifications.
#[allow(clippy::too_many_arguments)]
pub async fn stream_chat_with_options(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    options: StreamOptions,
    mut on_delta: Option<DeltaCallback<'_>>,
    on_retry: Option<RetryCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    let wire = endpoint.wire_protocol();
    let body = build_stream_request_with_effort(
        wire,
        &endpoint.model,
        system_prompt,
        messages,
        tools,
        endpoint.reasoning_effort,
    );
    let response =
        send_request_with_retry(client, endpoint, wire, &body, true, options, on_retry).await?;

    let mut reply = StreamReply::default();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut anthropic_state = AnthropicStreamState::default();
    let mut responses_state = ResponsesStreamState::default();
    let mut buffer: Vec<u8> = Vec::new();
    let mut last = Instant::now();
    let mut stream = response.bytes_stream();

    loop {
        let next = tokio::time::timeout(options.idle_timeout, stream.next())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "model stream timed out after {}s with no data",
                    options.idle_timeout.as_secs()
                )
            })?;
        let Some(chunk) = next else {
            break;
        };
        buffer.extend_from_slice(&chunk.context("the reply was cut off")?);
        while let Some((start, end)) = find_sse_event_end(&buffer) {
            let event: Vec<u8> = buffer.drain(..end).collect();
            match wire {
                WireProtocol::OpenAiCompletions => {
                    consume_sse_event(&event[..start], &mut reply, &mut calls)?;
                }
                WireProtocol::AnthropicMessages => {
                    consume_anthropic_sse(
                        &event[..start],
                        &mut reply,
                        &mut calls,
                        &mut anthropic_state,
                    )?;
                }
                WireProtocol::OpenAiResponses => {
                    consume_responses_sse(
                        &event[..start],
                        &mut reply,
                        &mut calls,
                        &mut responses_state,
                    )?;
                }
                WireProtocol::GoogleGenAi => {
                    consume_gemini_sse(&event[..start], &mut reply, &mut calls)?;
                }
            }
        }
        if last.elapsed() >= delta_every
            && let Some(cb) = on_delta.as_deref_mut()
        {
            cb(&reply.content, &reply.reasoning);
            last = Instant::now();
        }
    }
    if !buffer.is_empty() {
        match wire {
            WireProtocol::OpenAiCompletions => {
                consume_sse_event(&buffer, &mut reply, &mut calls)?;
            }
            WireProtocol::AnthropicMessages => {
                consume_anthropic_sse(&buffer, &mut reply, &mut calls, &mut anthropic_state)?;
            }
            WireProtocol::OpenAiResponses => {
                consume_responses_sse(&buffer, &mut reply, &mut calls, &mut responses_state)?;
            }
            WireProtocol::GoogleGenAi => {
                consume_gemini_sse(&buffer, &mut reply, &mut calls)?;
            }
        }
    }
    let truncated = reply.is_truncated();
    let last_call_idx = calls.len().saturating_sub(1);
    for (i, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() {
            call.id = format!("call_{i}");
        }
        if call.arguments.trim().is_empty() {
            // If the stream hit the output/context limit right after starting the final tool call
            // before any arguments arrived, keep it empty so `run_turn` emits a truncation error
            // instead of running the tool with `{}`.
            if !(truncated && i == last_call_idx) {
                call.arguments = "{}".to_string();
            }
        } else {
            call.arguments = repair_tool_arguments(&call.arguments);
        }
    }
    reply.calls = calls.into_iter().filter(|c| !c.name.is_empty()).collect();

    // Fallback for local models that occasionally emit `<tool_call>{...}</tool_call>` in text
    // when server-side tool-call parsing slips.
    if reply.calls.is_empty() && !tools.is_empty() && reply.content.contains("<tool_call>") {
        let (cleaned, extracted) = extract_text_tool_calls(&reply.content, tools);
        if !extracted.is_empty() {
            reply.content = cleaned;
            reply.calls = extracted;
        }
    }
    Ok(reply)
}

/// Runs a non-streaming, tool-free text completion (used by compaction, commit/PR drafting, skills).
pub async fn complete_text(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: Option<f32>,
) -> anyhow::Result<String> {
    let wire = endpoint.wire_protocol();
    let body = build_text_request(wire, &endpoint.model, system_prompt, user_prompt, max_tokens, temperature);
    let response =
        send_request_with_retry(client, endpoint, wire, &body, false, StreamOptions::default(), None)
            .await?;
    let payload: Value = response.json().await.context("invalid JSON response from model")?;
    Ok(extract_text_response(wire, &payload))
}

fn is_transient_status(status: reqwest::StatusCode) -> bool {
    matches!(
        status.as_u16(),
        408 | 429 | 500 | 502 | 503 | 504 | 529
    )
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?.trim();
    let secs = raw.parse::<u64>().ok()?;
    Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER))
}

fn retry_backoff(base: Duration, attempt: usize) -> Duration {
    let mult = 1u32.checked_shl((attempt.saturating_sub(1)).min(4) as u32).unwrap_or(16);
    base.saturating_mul(mult).min(MAX_RETRY_AFTER)
}

/// Returns true when an error indicates the model server rejected the request because the prompt
/// exceeded its context window (across llama.cpp, Ollama, vLLM, OpenAI, Anthropic, and gateways).
pub fn is_context_overflow_error(err: &anyhow::Error) -> bool {
    is_context_overflow_message(&format!("{err:#}"))
}

/// String-level matcher for context-window overflow errors.
pub fn is_context_overflow_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "context_length_exceeded",
        "maximum context length",
        "exceeds the available context",
        "exceed context limit",
        "prompt is too long",
        "input is too long",
        "too many tokens",
        "context window",
        "n_ctx",
        "context size",
        "reduce the length of the messages",
        "token limit exceeded",
        "prompt too long",
        "exceeds the maximum number of tokens",
        "input token count",
        "token count exceeds",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Resolves the concrete POST URL for `endpoint` and `wire`.
///
/// For [`WireProtocol::GoogleGenAi`], appends `/models/{model}:streamGenerateContent?alt=sse`
/// (or `:generateContent` for non-streaming text calls) unless `endpoint.completions_url`
/// already specifies a concrete Gemini action URL.
pub fn resolve_request_url(endpoint: &ModelEndpoint, wire: WireProtocol, streaming: bool) -> String {
    if wire != WireProtocol::GoogleGenAi {
        return endpoint.completions_url.clone();
    }
    let raw = endpoint.completions_url.trim().trim_end_matches('/');
    let path_part = raw.split('?').next().unwrap_or(raw);
    let lower_path = path_part.to_ascii_lowercase();
    if lower_path.ends_with(":streamgeneratecontent") || lower_path.ends_with(":generatecontent") {
        if streaming {
            if lower_path.ends_with(":streamgeneratecontent") {
                if raw.contains("alt=sse") {
                    raw.to_string()
                } else if raw.contains('?') {
                    format!("{raw}&alt=sse")
                } else {
                    format!("{raw}?alt=sse")
                }
            } else {
                let prefix = &path_part[..path_part.len() - ":generateContent".len()];
                format!("{prefix}:streamGenerateContent?alt=sse")
            }
        } else if lower_path.ends_with(":generatecontent") {
            path_part.to_string()
        } else {
            let prefix = &path_part[..path_part.len() - ":streamGenerateContent".len()];
            format!("{prefix}:generateContent")
        }
    } else {
        let model = endpoint
            .model
            .trim()
            .strip_prefix("models/")
            .unwrap_or(endpoint.model.trim());
        if streaming {
            format!("{path_part}/models/{model}:streamGenerateContent?alt=sse")
        } else {
            format!("{path_part}/models/{model}:generateContent")
        }
    }
}

async fn send_request_with_retry(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &Value,
    streaming: bool,
    options: StreamOptions,
    mut on_retry: Option<RetryCallback<'_>>,
) -> anyhow::Result<reqwest::Response> {
    let url = resolve_request_url(endpoint, wire, streaming);
    let mut attempt = 0usize;
    loop {
        let mut req = client.post(&url).json(body);
        let key = endpoint.api_key.trim();
        match wire {
            WireProtocol::AnthropicMessages => {
                req = req.header("anthropic-version", ANTHROPIC_VERSION);
                if !key.is_empty() {
                    req = req.header("x-api-key", key);
                }
            }
            WireProtocol::GoogleGenAi => {
                if !key.is_empty() {
                    req = req.header("x-goog-api-key", key);
                }
            }
            WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses => {
                if !key.is_empty() {
                    req = req.bearer_auth(key);
                }
            }
        }
        match req.send().await {
            Ok(response) if response.status().is_success() => return Ok(response),
            Ok(response) => {
                let status = response.status();
                let retry_after = parse_retry_after(response.headers());
                let text = response.text().await.unwrap_or_default();
                let message = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| {
                        v["error"]["message"]
                            .as_str()
                            .or_else(|| v["message"].as_str())
                            .map(str::to_string)
                    })
                    .unwrap_or(text);
                if is_transient_status(status) && attempt < options.max_retries {
                    attempt += 1;
                    let delay = retry_after.unwrap_or_else(|| retry_backoff(options.base_backoff, attempt));
                    let reason = format!("HTTP {status}");
                    if let Some(cb) = on_retry.as_deref_mut() {
                        cb(attempt, options.max_retries, delay, &reason);
                    }
                    tokio::time::sleep(delay).await;
                    continue;
                }
                bail!("the model server said {status}: {message}");
            }
            Err(err) => {
                let retryable = err.is_connect() || err.is_timeout() || err.is_request();
                if retryable && attempt < options.max_retries {
                    attempt += 1;
                    let delay = retry_backoff(options.base_backoff, attempt);
                    let reason = if err.is_timeout() {
                        "connection timed out"
                    } else {
                        "connection error"
                    };
                    if let Some(cb) = on_retry.as_deref_mut() {
                        cb(attempt, options.max_retries, delay, reason);
                    }
                    tokio::time::sleep(delay).await;
                    continue;
                }
                return Err(err).context("couldn't reach the model server");
            }
        }
    }
}

/// Builds a streaming request payload for the selected [`WireProtocol`] with default reasoning effort.
pub fn build_stream_request(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
) -> Value {
    build_stream_request_with_effort(
        wire,
        model,
        system_prompt,
        messages,
        tools,
        ReasoningEffort::Auto,
    )
}

/// Builds a streaming request payload for the selected [`WireProtocol`] and [`ReasoningEffort`].
pub fn build_stream_request_with_effort(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: ReasoningEffort,
) -> Value {
    match wire {
        WireProtocol::OpenAiCompletions => {
            let mut full = Vec::with_capacity(1 + messages.len());
            if !system_prompt.is_empty() {
                full.push(json!({ "role": "system", "content": system_prompt }));
            }
            full.extend(messages.iter().cloned());
            let mut body = json!({
                "model": model,
                "messages": full,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            if !tools.is_empty() {
                body["tools"] = json!(tools);
            }
            match reasoning_effort {
                ReasoningEffort::Auto => {}
                ReasoningEffort::Off => {
                    body["reasoning_effort"] = json!("none");
                    body["chat_template_kwargs"] = json!({ "enable_thinking": false });
                }
                ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => {
                    body["reasoning_effort"] = json!(reasoning_effort.config_value());
                    body["chat_template_kwargs"] = json!({ "enable_thinking": true });
                }
            }
            body
        }
        WireProtocol::AnthropicMessages => build_anthropic_request_with_effort(
            model,
            system_prompt,
            messages,
            tools,
            true,
            ANTHROPIC_DEFAULT_MAX_TOKENS,
            reasoning_effort,
        ),
        WireProtocol::OpenAiResponses => build_responses_request_with_effort(
            model,
            system_prompt,
            messages,
            tools,
            true,
            None,
            reasoning_effort,
        ),
        WireProtocol::GoogleGenAi => build_gemini_request_with_effort(
            system_prompt,
            messages,
            tools,
            None,
            None,
            reasoning_effort,
        ),
    }
}

/// Builds a non-streaming single-turn text completion payload for the selected [`WireProtocol`].
pub fn build_text_request(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
    temperature: Option<f32>,
) -> Value {
    match wire {
        WireProtocol::OpenAiCompletions => {
            let mut body = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ],
                "stream": false,
                "max_tokens": max_tokens
            });
            if let Some(t) = temperature {
                body["temperature"] = json!(t);
                // Keep local thinking models snappy for short commit/PR/skill side requests.
                body["reasoning_effort"] = json!("none");
                body["chat_template_kwargs"] = json!({ "enable_thinking": false });
            }
            body
        }
        WireProtocol::AnthropicMessages => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            let mut body = build_anthropic_request(model, system_prompt, &msgs, &[], false, max_tokens);
            if let Some(t) = temperature {
                body["temperature"] = json!(t);
            }
            body
        }
        WireProtocol::OpenAiResponses => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            let mut body = build_responses_request(model, system_prompt, &msgs, &[], false, Some(max_tokens));
            if let Some(t) = temperature {
                body["temperature"] = json!(t);
            }
            body
        }
        WireProtocol::GoogleGenAi => {
            let msgs = vec![json!({ "role": "user", "content": user_prompt })];
            build_gemini_request_with_effort(
                system_prompt,
                &msgs,
                &[],
                Some(max_tokens),
                temperature,
                ReasoningEffort::Off,
            )
        }
    }
}

/// Extracts plain text from a non-streaming response payload for any [`WireProtocol`].
pub fn extract_text_response(wire: WireProtocol, payload: &Value) -> String {
    match wire {
        WireProtocol::OpenAiCompletions => payload["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string(),
        WireProtocol::AnthropicMessages => payload["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|b| b["type"].as_str() == Some("text"))
                    .filter_map(|b| b["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string(),
        WireProtocol::OpenAiResponses => {
            if let Some(direct) = payload["output_text"].as_str()
                && !direct.trim().is_empty()
            {
                return direct.trim().to_string();
            }
            payload["output"]
                .as_array()
                .map(|items| {
                    let mut out = String::new();
                    for item in items {
                        if let Some(parts) = item["content"].as_array() {
                            for p in parts {
                                if let Some(t) = p["text"].as_str() {
                                    out.push_str(t);
                                }
                            }
                        }
                    }
                    out
                })
                .unwrap_or_default()
                .trim()
                .to_string()
        }
        WireProtocol::GoogleGenAi => payload["candidates"][0]["content"]["parts"]
            .as_array()
            .map(|parts| {
                parts
                    .iter()
                    .filter(|p| p["thought"].as_bool() != Some(true))
                    .filter_map(|p| p["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string(),
    }
}

// ---------------------------------------------------------------------------
// Anthropic Messages API (`/v1/messages`) translation & SSE parsing
// ---------------------------------------------------------------------------

pub fn build_anthropic_request(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_tokens: u32,
) -> Value {
    build_anthropic_request_with_effort(
        model,
        system_prompt,
        messages,
        tools,
        stream,
        max_tokens,
        ReasoningEffort::Auto,
    )
}

pub fn build_anthropic_request_with_effort(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_tokens: u32,
    reasoning_effort: ReasoningEffort,
) -> Value {
    let mut anthropic_messages = translate_messages_to_anthropic(messages);

    // Attach an ephemeral prompt-cache breakpoint on the last user message block so multi-step
    // agent turns enjoy ~90% cache hits on Anthropic.
    if let Some(last_user) = anthropic_messages
        .iter_mut()
        .rev()
        .find(|m| m["role"].as_str() == Some("user"))
        && let Some(blocks) = last_user["content"].as_array_mut()
        && let Some(last_block) = blocks.last_mut()
        && let Some(obj) = last_block.as_object_mut()
    {
        obj.insert("cache_control".into(), json!({ "type": "ephemeral" }));
    }

    let thinking_budget: Option<u32> = match reasoning_effort {
        ReasoningEffort::Auto | ReasoningEffort::Off => None,
        ReasoningEffort::Low => Some(2_048),
        ReasoningEffort::Medium => Some(8_192),
        ReasoningEffort::High => Some(16_384),
    };
    let effective_max_tokens = match thinking_budget {
        Some(budget) => max_tokens.max(budget + 4_096),
        None => max_tokens,
    };

    let mut body = json!({
        "model": model,
        "max_tokens": effective_max_tokens,
        "messages": anthropic_messages,
        "stream": stream,
    });

    if let Some(budget) = thinking_budget {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget,
        });
    }

    if !system_prompt.trim().is_empty() {
        body["system"] = json!([{
            "type": "text",
            "text": system_prompt,
            "cache_control": { "type": "ephemeral" }
        }]);
    }

    let mut anthropic_tools: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            let func = t.get("function")?;
            let name = func.get("name")?.as_str()?;
            let description = func.get("description").and_then(Value::as_str).unwrap_or("");
            let input_schema = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "name": name,
                "description": description,
                "input_schema": input_schema,
            }))
        })
        .collect();
    if let Some(last_tool) = anthropic_tools.last_mut()
        && let Some(obj) = last_tool.as_object_mut()
    {
        obj.insert("cache_control".into(), json!({ "type": "ephemeral" }));
    }
    if !anthropic_tools.is_empty() {
        body["tools"] = Value::Array(anthropic_tools);
    }

    body
}

fn translate_messages_to_anthropic(messages: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();

    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("");
        match role {
            "user" => {
                let blocks = content_to_anthropic_user_blocks(&msg["content"]);
                if blocks.is_empty() {
                    continue;
                }
                push_merged_anthropic_message(&mut out, "user", blocks);
            }
            "assistant" => {
                let mut blocks: Vec<Value> = Vec::new();
                if let Some(thinking) = msg["reasoning"].as_str()
                    && !thinking.is_empty()
                    && let Some(sig) = msg["reasoning_signature"].as_str()
                    && !sig.is_empty()
                {
                    blocks.push(json!({
                        "type": "thinking",
                        "thinking": thinking,
                        "signature": sig,
                    }));
                }
                if let Some(text) = msg["content"].as_str()
                    && !text.is_empty()
                {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for call in calls {
                        let id = call["id"].as_str().unwrap_or("call_0");
                        let name = call["function"]["name"].as_str().unwrap_or("tool");
                        let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                        let input: Value = serde_json::from_str(raw_args)
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({}));
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": input,
                        }));
                    }
                }
                if !blocks.is_empty() {
                    push_merged_anthropic_message(&mut out, "assistant", blocks);
                }
            }
            "tool" => {
                let tool_use_id = msg["tool_call_id"].as_str().unwrap_or("call_0");
                let content = msg["content"].as_str().unwrap_or("");
                let is_error = content.trim_start().starts_with("Error:");
                let mut block = json!({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                });
                if is_error {
                    block["is_error"] = json!(true);
                }
                // Consecutive `tool` replies merge into one `user` message as required by Anthropic.
                push_merged_anthropic_message(&mut out, "user", vec![block]);
            }
            _ => {}
        }
    }

    if out.is_empty() {
        out.push(json!({ "role": "user", "content": [{ "type": "text", "text": "Continue." }] }));
    }
    out
}

fn push_merged_anthropic_message(out: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = out.last_mut()
        && last["role"].as_str() == Some(role)
        && let Some(existing) = last["content"].as_array_mut()
    {
        existing.extend(blocks);
        return;
    }
    out.push(json!({ "role": role, "content": blocks }));
}

fn content_to_anthropic_user_blocks(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) if !s.is_empty() => vec![json!({ "type": "text", "text": s })],
        Value::Array(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                match part["type"].as_str().unwrap_or("") {
                    "text" => {
                        if let Some(t) = part["text"].as_str()
                            && !t.is_empty()
                        {
                            blocks.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    "image_url" => {
                        if let Some(url) = part["image_url"]["url"].as_str()
                            && let Some((media_type, data)) = parse_data_image_url(url)
                        {
                            blocks.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                }
                            }));
                        }
                    }
                    _ => {}
                }
            }
            blocks
        }
        _ => Vec::new(),
    }
}

fn parse_data_image_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (header, data) = rest.split_once(',')?;
    let media_type = header.strip_suffix(";base64")?;
    if media_type.is_empty() || data.is_empty() {
        return None;
    }
    Some((media_type, data))
}

#[derive(Default)]
pub struct AnthropicStreamState {
    /// Maps Anthropic `content_block` index -> index inside `calls` for `tool_use` blocks.
    block_to_call: HashMap<usize, usize>,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
}

pub fn consume_anthropic_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut AnthropicStreamState,
) -> anyhow::Result<()> {
    let event = String::from_utf8_lossy(raw);
    for data in event.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim) {
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else { continue };
        match value["type"].as_str().unwrap_or("") {
            "error" => {
                let msg = value["error"]["message"]
                    .as_str()
                    .unwrap_or("Anthropic stream error");
                bail!("the model server said: {msg}");
            }
            "message_start" => {
                if let Some(usage) = value["message"]["usage"].as_object() {
                    let base = usage.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let cache_read = usage
                        .get("cache_read_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let cache_create = usage
                        .get("cache_creation_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    state.input_tokens = base + cache_read + cache_create;
                    state.cached_tokens = cache_read;
                    state.cache_write_tokens = cache_create;
                    update_usage_with_cache(
                        reply,
                        state.input_tokens,
                        state.output_tokens,
                        state.cached_tokens,
                        state.cache_write_tokens,
                    );
                }
            }
            "content_block_start" => {
                let idx = value["index"].as_u64().unwrap_or(0) as usize;
                let block = &value["content_block"];
                match block["type"].as_str().unwrap_or("") {
                    "tool_use" => {
                        let call_idx = calls.len();
                        calls.push(ToolCall {
                            id: block["id"].as_str().unwrap_or("").to_string(),
                            name: block["name"].as_str().unwrap_or("").to_string(),
                            arguments: String::new(),
                        });
                        state.block_to_call.insert(idx, call_idx);
                    }
                    "text" => {
                        if let Some(t) = block["text"].as_str() {
                            reply.content.push_str(t);
                        }
                    }
                    "thinking" => {
                        if let Some(t) = block["thinking"].as_str() {
                            reply.reasoning.push_str(t);
                        }
                        if let Some(sig) = block["signature"].as_str()
                            && !sig.is_empty()
                        {
                            reply.reasoning_signature = Some(sig.to_string());
                        }
                    }
                    _ => {}
                }
            }
            "content_block_delta" => {
                let idx = value["index"].as_u64().unwrap_or(0) as usize;
                let delta = &value["delta"];
                match delta["type"].as_str().unwrap_or("") {
                    "text_delta" => {
                        if let Some(t) = delta["text"].as_str() {
                            reply.content.push_str(t);
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t) = delta["thinking"].as_str() {
                            reply.reasoning.push_str(t);
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta["signature"].as_str() {
                            reply
                                .reasoning_signature
                                .get_or_insert_with(String::new)
                                .push_str(sig);
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta["partial_json"].as_str()
                            && let Some(&call_idx) = state.block_to_call.get(&idx)
                            && let Some(call) = calls.get_mut(call_idx)
                        {
                            call.arguments.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(reason) = value["delta"]["stop_reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                {
                    reply.stop_reason = Some(StopReason::from_anthropic_stop_reason(reason));
                }
                if let Some(out) = value["usage"]["output_tokens"].as_u64() {
                    state.output_tokens = out;
                    update_usage_with_cache(
                        reply,
                        state.input_tokens,
                        state.output_tokens,
                        state.cached_tokens,
                        state.cache_write_tokens,
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// OpenAI Responses API (`/v1/responses`) translation & SSE parsing
// ---------------------------------------------------------------------------

pub fn build_responses_request(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_output_tokens: Option<u32>,
) -> Value {
    build_responses_request_with_effort(
        model,
        system_prompt,
        messages,
        tools,
        stream,
        max_output_tokens,
        ReasoningEffort::Auto,
    )
}

pub fn build_responses_request_with_effort(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_output_tokens: Option<u32>,
    reasoning_effort: ReasoningEffort,
) -> Value {
    let input = translate_messages_to_responses_input(messages);
    let mut body = json!({
        "model": model,
        "input": input,
        "stream": stream,
        "store": false,
    });
    if !system_prompt.trim().is_empty() {
        body["instructions"] = json!(system_prompt);
    }
    if let Some(max) = max_output_tokens {
        body["max_output_tokens"] = json!(max);
    }
    match reasoning_effort {
        ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => {
            body["reasoning"] = json!({
                "effort": reasoning_effort.config_value(),
                "summary": "auto",
            });
        }
        ReasoningEffort::Auto | ReasoningEffort::Off => {}
    }
    let resp_tools: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            let func = t.get("function")?;
            let name = func.get("name")?.as_str()?;
            let description = func.get("description").and_then(Value::as_str).unwrap_or("");
            let parameters = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "type": "function",
                "name": name,
                "description": description,
                "parameters": parameters,
            }))
        })
        .collect();
    if !resp_tools.is_empty() {
        body["tools"] = Value::Array(resp_tools);
    }
    body
}

fn translate_messages_to_responses_input(messages: &[Value]) -> Vec<Value> {
    let mut input: Vec<Value> = Vec::new();
    for msg in messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                let parts = match &msg["content"] {
                    Value::String(s) => vec![json!({ "type": "input_text", "text": s })],
                    Value::Array(arr) => arr
                        .iter()
                        .filter_map(|p| match p["type"].as_str().unwrap_or("") {
                            "text" => p["text"]
                                .as_str()
                                .map(|t| json!({ "type": "input_text", "text": t })),
                            "image_url" => p["image_url"]["url"]
                                .as_str()
                                .map(|u| json!({ "type": "input_image", "image_url": u })),
                            _ => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                if !parts.is_empty() {
                    input.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": parts,
                    }));
                }
            }
            "assistant" => {
                if let Some(text) = msg["content"].as_str()
                    && !text.is_empty()
                {
                    input.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }],
                    }));
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for call in calls {
                        let call_id = call["id"].as_str().unwrap_or("call_0");
                        let name = call["function"]["name"].as_str().unwrap_or("tool");
                        let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");
                        input.push(json!({
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments,
                        }));
                    }
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("call_0");
                let output = msg["content"].as_str().unwrap_or("");
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }));
            }
            _ => {}
        }
    }
    input
}

#[derive(Default)]
pub struct ResponsesStreamState {
    /// Maps Responses `output_index` -> index inside `calls` for `function_call` items.
    output_to_call: HashMap<usize, usize>,
}

pub fn consume_responses_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut ResponsesStreamState,
) -> anyhow::Result<()> {
    let event = String::from_utf8_lossy(raw);
    for data in event.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim) {
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else { continue };
        match value["type"].as_str().unwrap_or("") {
            "error" => {
                let msg = value["error"]["message"]
                    .as_str()
                    .or_else(|| value["message"].as_str())
                    .unwrap_or("Responses stream error");
                bail!("the model server said: {msg}");
            }
            "response.failed" => {
                let msg = value["response"]["error"]["message"]
                    .as_str()
                    .unwrap_or("Response failed");
                bail!("the model server said: {msg}");
            }
            "response.output_text.delta" => {
                if let Some(d) = value["delta"].as_str() {
                    reply.content.push_str(d);
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(d) = value["delta"].as_str() {
                    reply.reasoning.push_str(d);
                }
            }
            "response.output_item.added" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0) as usize;
                let item = &value["item"];
                if item["type"].as_str() == Some("function_call") {
                    let call_idx = calls.len();
                    let id = item["call_id"]
                        .as_str()
                        .or_else(|| item["id"].as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = item["name"].as_str().unwrap_or("").to_string();
                    let arguments = item["arguments"].as_str().unwrap_or("").to_string();
                    calls.push(ToolCall { id, name, arguments });
                    state.output_to_call.insert(out_idx, call_idx);
                }
            }
            "response.function_call_arguments.delta" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0) as usize;
                if let Some(d) = value["delta"].as_str()
                    && let Some(&call_idx) = state.output_to_call.get(&out_idx)
                    && let Some(call) = calls.get_mut(call_idx)
                {
                    call.arguments.push_str(d);
                }
            }
            "response.function_call_arguments.done" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0) as usize;
                if let Some(args) = value["arguments"].as_str()
                    && let Some(&call_idx) = state.output_to_call.get(&out_idx)
                    && let Some(call) = calls.get_mut(call_idx)
                    && call.arguments.is_empty()
                {
                    call.arguments = args.to_string();
                }
            }
            ev_type @ ("response.completed" | "response.incomplete") => {
                let resp = &value["response"];
                let status = resp["status"].as_str().or(Some(if ev_type == "response.incomplete" {
                    "incomplete"
                } else {
                    "completed"
                }));
                let incomplete_reason = resp["incomplete_details"]["reason"]
                    .as_str()
                    .filter(|s| !s.is_empty());
                if let Some(reason) =
                    StopReason::from_responses_status(status, incomplete_reason, !calls.is_empty())
                {
                    reply.stop_reason = Some(reason);
                }
                if let Some(usage) = resp["usage"].as_object() {
                    let input = usage.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let output = usage.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let cached = usage
                        .get("input_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let total = usage
                        .get("total_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(input + output);
                    if total > 0 {
                        reply.usage = Some(TokenUsage {
                            prompt_tokens: input,
                            completion_tokens: output,
                            total_tokens: total,
                            cached_tokens: cached,
                            cache_write_tokens: 0,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn update_usage_with_cache(
    reply: &mut StreamReply,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
) {
    let total_tokens = prompt_tokens + completion_tokens;
    if total_tokens > 0 {
        reply.usage = Some(TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
            cache_write_tokens,
        });
    }
}

// ---------------------------------------------------------------------------
// Google Gemini Native API (`/v1beta/models/{model}:streamGenerateContent`)
// ---------------------------------------------------------------------------

pub fn build_gemini_request(
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
) -> Value {
    build_gemini_request_with_effort(
        system_prompt,
        messages,
        tools,
        max_output_tokens,
        temperature,
        ReasoningEffort::Auto,
    )
}

pub fn build_gemini_request_with_effort(
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning_effort: ReasoningEffort,
) -> Value {
    // Map `tool_call_id -> tool_name` so `role: "tool"` messages always emit the required
    // `functionResponse.name` field.
    let mut call_names: HashMap<String, String> = HashMap::new();
    for msg in messages {
        if msg["role"].as_str() == Some("assistant")
            && let Some(calls) = msg["tool_calls"].as_array()
        {
            for call in calls {
                if let (Some(id), Some(name)) =
                    (call["id"].as_str(), call["function"]["name"].as_str())
                {
                    call_names.insert(id.to_string(), name.to_string());
                }
            }
        }
    }

    let mut contents: Vec<Value> = Vec::new();
    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("");
        match role {
            "user" => {
                let parts = translate_gemini_user_parts(&msg["content"]);
                if !parts.is_empty() {
                    push_or_merge_gemini_turn(&mut contents, "user", parts);
                }
            }
            "assistant" => {
                let mut parts: Vec<Value> = Vec::new();
                let sig = msg["reasoning_signature"]
                    .as_str()
                    .filter(|s| !s.is_empty());
                if let Some(thinking) = msg["reasoning"].as_str()
                    && !thinking.is_empty()
                    && let Some(sig) = sig
                {
                    parts.push(json!({
                        "thought": true,
                        "text": thinking,
                        "thoughtSignature": sig,
                    }));
                }
                if let Some(text) = msg["content"].as_str()
                    && !text.is_empty()
                {
                    parts.push(json!({ "text": text }));
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for (idx, call) in calls.iter().enumerate() {
                        let name = call["function"]["name"].as_str().unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                        let args: Value = serde_json::from_str::<Value>(raw_args)
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({}));
                        let mut fc = json!({
                            "name": name,
                            "args": args,
                        });
                        if let Some(id) = call["id"].as_str().filter(|s| !s.is_empty()) {
                            fc["id"] = json!(id);
                        }
                        let mut part = json!({ "functionCall": fc });
                        // Gemini 2.5/3 requires the turn's `thoughtSignature` echoed on the
                        // first functionCall part when continuing multi-turn thinking + tools.
                        if idx == 0
                            && let Some(sig) = sig
                        {
                            part["thoughtSignature"] = json!(sig);
                        }
                        parts.push(part);
                    }
                }
                if !parts.is_empty() {
                    push_or_merge_gemini_turn(&mut contents, "model", parts);
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let name = call_names
                    .get(call_id)
                    .map(String::as_str)
                    .unwrap_or("tool");
                let content = msg["content"].as_str().unwrap_or("");
                let mut fr = json!({
                    "name": name,
                    "response": { "output": content },
                });
                if !call_id.is_empty() {
                    fr["id"] = json!(call_id);
                }
                push_or_merge_gemini_turn(
                    &mut contents,
                    "user",
                    vec![json!({ "functionResponse": fr })],
                );
            }
            _ => {}
        }
    }

    let mut body = json!({ "contents": contents });

    if !system_prompt.trim().is_empty() {
        body["systemInstruction"] = json!({
            "parts": [{ "text": system_prompt }]
        });
    }

    if !tools.is_empty() {
        let decls: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let func = t.get("function").unwrap_or(t);
                let name = func["name"].as_str()?;
                let desc = func["description"].as_str().unwrap_or("");
                let params = func
                    .get("parameters")
                    .map(sanitize_gemini_schema)
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                Some(json!({
                    "name": name,
                    "description": desc,
                    "parameters": params,
                }))
            })
            .collect();
        if !decls.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": decls }]);
        }
    }

    let mut gen_cfg = serde_json::Map::new();
    if let Some(max) = max_output_tokens {
        gen_cfg.insert("maxOutputTokens".into(), json!(max));
    }
    if let Some(temp) = temperature {
        gen_cfg.insert("temperature".into(), json!(temp));
    }
    match reasoning_effort {
        ReasoningEffort::Auto => {}
        ReasoningEffort::Off => {
            gen_cfg.insert("thinkingConfig".into(), json!({ "thinkingBudget": 0 }));
        }
        ReasoningEffort::Low => {
            gen_cfg.insert(
                "thinkingConfig".into(),
                json!({ "thinkingBudget": 2_048, "includeThoughts": true }),
            );
        }
        ReasoningEffort::Medium => {
            gen_cfg.insert(
                "thinkingConfig".into(),
                json!({ "thinkingBudget": 8_192, "includeThoughts": true }),
            );
        }
        ReasoningEffort::High => {
            gen_cfg.insert(
                "thinkingConfig".into(),
                json!({ "thinkingBudget": 24_576, "includeThoughts": true }),
            );
        }
    }
    if !gen_cfg.is_empty() {
        body["generationConfig"] = Value::Object(gen_cfg);
    }

    body
}

fn translate_gemini_user_parts(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![json!({ "text": s })]
            }
        }
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                match item["type"].as_str().unwrap_or("") {
                    "text" | "input_text" => {
                        if let Some(t) = item["text"].as_str()
                            && !t.is_empty()
                        {
                            parts.push(json!({ "text": t }));
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = item["image_url"]["url"]
                            .as_str()
                            .or_else(|| item["image_url"].as_str())
                            .unwrap_or("");
                        if let Some((mime_type, data)) = parse_data_image_url(url) {
                            parts.push(json!({
                                "inlineData": {
                                    "mimeType": mime_type,
                                    "data": data,
                                }
                            }));
                        }
                    }
                    _ => {}
                }
            }
            parts
        }
        _ => Vec::new(),
    }
}

fn push_or_merge_gemini_turn(contents: &mut Vec<Value>, role: &str, mut parts: Vec<Value>) {
    if let Some(last) = contents.last_mut()
        && last["role"].as_str() == Some(role)
        && let Some(arr) = last["parts"].as_array_mut()
    {
        arr.append(&mut parts);
        return;
    }
    contents.push(json!({
        "role": role,
        "parts": parts,
    }));
}

/// Strips JSON Schema keywords that Google's Gemini `functionDeclarations.parameters` validator
/// rejects (`$schema`, `additionalProperties`, `default`, `$id`, `$defs`, `title`, `const`).
fn sanitize_gemini_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut clean = serde_json::Map::new();
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "$schema"
                        | "$id"
                        | "$defs"
                        | "definitions"
                        | "additionalProperties"
                        | "default"
                        | "title"
                        | "const"
                ) {
                    continue;
                }
                clean.insert(k.clone(), sanitize_gemini_schema(v));
            }
            Value::Object(clean)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_gemini_schema).collect()),
        other => other.clone(),
    }
}

/// Consumes one SSE event block emitted by Google Gemini `:streamGenerateContent?alt=sse`.
pub fn consume_gemini_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
) -> anyhow::Result<()> {
    let event = String::from_utf8_lossy(raw);
    for data in event
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
    {
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let chunk: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(err) = chunk.get("error") {
            let msg = err["message"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| err.to_string());
            bail!("Gemini stream error: {msg}");
        }

        if let Some(candidate) = chunk["candidates"].as_array().and_then(|c| c.first()) {
            if let Some(parts) = candidate["content"]["parts"].as_array() {
                for part in parts {
                    if let Some(sig) = part["thoughtSignature"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                    {
                        reply.reasoning_signature = Some(sig.to_string());
                    }
                    if part["thought"].as_bool() == Some(true) {
                        if let Some(t) = part["text"].as_str() {
                            reply.reasoning.push_str(t);
                        }
                    } else if let Some(t) = part["text"].as_str() {
                        reply.content.push_str(t);
                    }
                    if let Some(fc) = part.get("functionCall").filter(|v| v.is_object()) {
                        let name = fc["name"].as_str().unwrap_or("").to_string();
                        if !name.is_empty() {
                            let id = fc["id"]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| format!("gemini_call_{}", calls.len()));
                            let arguments = fc
                                .get("args")
                                .filter(|v| !v.is_null())
                                .map(|v| v.to_string())
                                .unwrap_or_else(|| "{}".to_string());
                            calls.push(ToolCall {
                                id,
                                name,
                                arguments,
                            });
                        }
                    }
                }
            }
            if let Some(reason) = candidate["finishReason"]
                .as_str()
                .filter(|r| !r.is_empty())
            {
                reply.stop_reason = Some(match reason {
                    "STOP" => {
                        if !calls.is_empty() {
                            StopReason::ToolCalls
                        } else {
                            StopReason::Stop
                        }
                    }
                    "MAX_TOKENS" => StopReason::Length,
                    other => StopReason::Other(other.to_ascii_lowercase()),
                });
            }
        }

        if let Some(usage) = chunk.get("usageMetadata").filter(|v| v.is_object()) {
            let prompt = usage["promptTokenCount"].as_u64().unwrap_or(0);
            let candidates = usage["candidatesTokenCount"].as_u64().unwrap_or(0);
            let thoughts = usage["thoughtsTokenCount"].as_u64().unwrap_or(0);
            let total = usage["totalTokenCount"].as_u64().unwrap_or(0);
            let completion = if candidates + thoughts > 0 {
                candidates + thoughts
            } else {
                total.saturating_sub(prompt)
            };
            let cached = usage["cachedContentTokenCount"].as_u64().unwrap_or(0);
            update_usage_with_cache(reply, prompt, completion, cached, 0);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Local-model tool-call repair & `<tool_call>` text fallback extraction
// ---------------------------------------------------------------------------

/// Best-effort deterministic repair for slightly malformed JSON tool arguments emitted by local models
/// (markdown code fences, double-encoded JSON strings, raw control newlines/tabs inside string
/// literals, trailing commas, or a single missing closing brace).
///
/// Returns valid JSON untouched and only returns a repaired string when it parses as a JSON object.
pub fn repair_tool_arguments(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if serde_json::from_str::<Value>(trimmed).is_ok_and(|v| v.is_object()) {
        return trimmed.to_string();
    }

    let mut candidate = strip_code_fences(trimmed);
    if serde_json::from_str::<Value>(&candidate).is_ok_and(|v| v.is_object()) {
        return candidate;
    }

    // Unwrap double-encoded JSON strings, e.g. `"{\"path\":\"src/lib.rs\"}"`.
    if let Ok(Value::String(inner)) = serde_json::from_str::<Value>(&candidate) {
        let inner_trimmed = inner.trim();
        if serde_json::from_str::<Value>(inner_trimmed).is_ok_and(|v| v.is_object()) {
            return inner_trimmed.to_string();
        }
        candidate = inner_trimmed.to_string();
    }

    // Escape raw newlines/CR/tabs inside JSON string literals and remove trailing commas.
    let escaped = escape_control_chars_in_json_strings(&candidate);
    if serde_json::from_str::<Value>(&escaped).is_ok_and(|v| v.is_object()) {
        return escaped;
    }
    let no_trailing = strip_trailing_commas(&escaped);
    if serde_json::from_str::<Value>(&no_trailing).is_ok_and(|v| v.is_object()) {
        return no_trailing;
    }

    // Balance a single missing closing brace at the end of a truncated tool-call object.
    if no_trailing.starts_with('{') && !no_trailing.ends_with('}') {
        let closed = format!("{no_trailing}}}");
        if serde_json::from_str::<Value>(&closed).is_ok_and(|v| v.is_object()) {
            return closed;
        }
    }

    raw.to_string()
}

fn strip_code_fences(s: &str) -> String {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let body = rest
            .split_once('\n')
            .map_or(rest, |(_, after)| after);
        let body = body.trim_end();
        let body = body.strip_suffix("```").unwrap_or(body);
        return body.trim().to_string();
    }
    t.to_string()
}

fn escape_control_chars_in_json_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in s.chars() {
        if in_string {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                out.push(ch);
                escaped = true;
            } else if ch == '"' {
                out.push(ch);
                in_string = false;
            } else if ch == '\n' {
                out.push_str("\\n");
            } else if ch == '\r' {
                out.push_str("\\r");
            } else if ch == '\t' {
                out.push_str("\\t");
            } else {
                out.push(ch);
            }
        } else {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
        }
    }
    out
}

fn strip_trailing_commas(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], '}' | ']') {
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Extracts Hermes/Qwen/Llama-style `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
/// blocks from assistant text when a local server fails to parse tool calls natively.
///
/// Only accepts calls whose `name` matches one of the offered `allowed_tools` so prose discussing
/// `<tool_call>` syntax never misfires.
pub fn extract_text_tool_calls(content: &str, allowed_tools: &[Value]) -> (String, Vec<ToolCall>) {
    let allowed_names: std::collections::HashSet<&str> = allowed_tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| t.get("name").and_then(Value::as_str))
        })
        .collect();
    if allowed_names.is_empty() {
        return (content.to_string(), Vec::new());
    }

    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(content.len());
    let mut cursor = 0usize;

    while let Some(rel_start) = content[cursor..].find(OPEN) {
        let start = cursor + rel_start;
        let body_start = start + OPEN.len();
        let Some(rel_end) = content[body_start..].find(CLOSE) else {
            break;
        };
        let body_end = body_start + rel_end;
        let raw_inner = content[body_start..body_end].trim();
        let repaired_inner = repair_tool_arguments(raw_inner);

        let parsed_call = serde_json::from_str::<Value>(&repaired_inner)
            .ok()
            .and_then(|v| {
                let name = v.get("name")?.as_str()?.trim();
                if !allowed_names.contains(name) {
                    return None;
                }
                let args = match v.get("arguments").or_else(|| v.get("parameters")) {
                    Some(Value::Object(_)) => v
                        .get("arguments")
                        .or_else(|| v.get("parameters"))
                        .unwrap()
                        .to_string(),
                    Some(Value::String(s)) => repair_tool_arguments(s),
                    _ => "{}".to_string(),
                };
                Some((name.to_string(), args))
            });

        if let Some((name, arguments)) = parsed_call {
            cleaned.push_str(&content[cursor..start]);
            let id = format!("call_text_{}", calls.len());
            calls.push(ToolCall {
                id,
                name,
                arguments,
            });
            cursor = body_end + CLOSE.len();
        } else {
            // Leave unrecognized tag untouched.
            cleaned.push_str(&content[cursor..body_end + CLOSE.len()]);
            cursor = body_end + CLOSE.len();
        }
    }

    if calls.is_empty() {
        return (content.to_string(), Vec::new());
    }
    cleaned.push_str(&content[cursor..]);
    (cleaned.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_anthropic_messages_with_prompt_caching_and_merged_tool_results() {
        let messages = vec![
            json!({ "role": "user", "content": "Inspect lib.rs" }),
            json!({
                "role": "assistant",
                "content": "Reading files.",
                "tool_calls": [
                    { "id": "tu_1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.rs\"}" } },
                    { "id": "tu_2", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"b.rs\"}" } }
                ]
            }),
            json!({ "role": "tool", "tool_call_id": "tu_1", "content": "fn a() {}" }),
            json!({ "role": "tool", "tool_call_id": "tu_2", "content": "Error: missing" }),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
            }
        })];

        let req = build_anthropic_request("claude-sonnet-4-5", "Be concise.", &messages, &tools, true, 4096);
        assert_eq!(req["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(req["tools"][0]["name"], "read");
        assert_eq!(req["tools"][0]["cache_control"]["type"], "ephemeral");

        // Consecutive tool results must merge into ONE `user` message with ephemeral cache marker on last block.
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2]["role"], "user");
        let results = msgs[2]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["type"], "tool_result");
        assert_eq!(results[1]["is_error"], true);
        assert_eq!(results[1]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn parses_anthropic_sse_text_thinking_tool_use_and_cached_usage() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = AnthropicStreamState::default();

        let events = [
            r#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"cache_creation_input_tokens":0}}}"#,
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Check Cargo.toml first."}}"#,
            r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Checking now."}}"#,
            r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}"#,
            r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
            r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"Cargo.toml\"}"}}"#,
            r#"data: {"type":"message_delta","usage":{"output_tokens":45}}"#,
        ];

        for ev in events {
            consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
        }
        assert_eq!(reply.reasoning, "Check Cargo.toml first.");
        assert_eq!(reply.content, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
        let usage = reply.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 1_000);
        assert_eq!(usage.completion_tokens, 45);
        assert_eq!(usage.total_tokens, 1_045);
    }

    #[test]
    fn translates_and_parses_openai_responses_api() {
        let messages = vec![
            json!({ "role": "user", "content": "Check tests" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{ "id": "fc_1", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"cargo test\"}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "fc_1", "content": "ok" }),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell",
                "parameters": { "type": "object", "properties": {} }
            }
        })];
        let req = build_responses_request("gpt-5", "Be brief.", &messages, &tools, true, None);
        assert_eq!(req["instructions"], "Be brief.");
        assert_eq!(req["tools"][0]["type"], "function");
        assert_eq!(req["tools"][0]["name"], "bash");
        assert_eq!(req["input"][1]["type"], "function_call");
        assert_eq!(req["input"][2]["type"], "function_call_output");
        assert_eq!(req["input"][2]["call_id"], "fc_1");

        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = ResponsesStreamState::default();
        let events = [
            r#"data: {"type":"response.reasoning_summary_text.delta","delta":"Thinking."}"#,
            r#"data: {"type":"response.output_text.delta","delta":"All green."}"#,
            r#"data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"call_9","name":"glob","arguments":""}}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"pattern\":\"*.rs\"}"}"#,
            r#"data: {"type":"response.completed","response":{"usage":{"input_tokens":500,"output_tokens":50,"total_tokens":550}}}"#,
        ];
        for ev in events {
            consume_responses_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
        }
        assert_eq!(reply.reasoning, "Thinking.");
        assert_eq!(reply.content, "All green.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_9");
        assert_eq!(calls[0].name, "glob");
        assert_eq!(calls[0].arguments, r#"{"pattern":"*.rs"}"#);
        assert_eq!(reply.usage.unwrap().total_tokens, 550);
    }

    #[test]
    fn repairs_malformed_local_tool_arguments() {
        // Markdown code fence + trailing comma.
        let fenced = "```json\n{\"path\": \"src/lib.rs\",}\n```";
        let repaired = repair_tool_arguments(fenced);
        let parsed: Value = serde_json::from_str(&repaired).unwrap();
        assert_eq!(parsed["path"], "src/lib.rs");

        // Double-encoded JSON string.
        let double = r#""{\"path\":\"Cargo.toml\"}""#;
        let repaired = repair_tool_arguments(double);
        let parsed: Value = serde_json::from_str(&repaired).unwrap();
        assert_eq!(parsed["path"], "Cargo.toml");

        // Raw unescaped newline inside JSON string literal.
        let raw_nl = "{\"path\": \"a.rs\", \"new_string\": \"fn a() {\n    1\n}\"}";
        let repaired = repair_tool_arguments(raw_nl);
        let parsed: Value = serde_json::from_str(&repaired).unwrap();
        assert_eq!(parsed["new_string"], "fn a() {\n    1\n}");

        // Single missing closing brace.
        let missing_brace = "{\"path\": \"a.rs\"";
        let repaired = repair_tool_arguments(missing_brace);
        let parsed: Value = serde_json::from_str(&repaired).unwrap();
        assert_eq!(parsed["path"], "a.rs");

        // Non-object JSON is left untouched.
        assert_eq!(repair_tool_arguments("[1, 2, 3]"), "[1, 2, 3]");
    }

    #[test]
    fn extracts_text_embedded_tool_calls_only_for_allowed_tools() {
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "read", "description": "Read", "parameters": {} }
        })];
        let text = "Checking file now.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"Cargo.toml\",}}\n</tool_call>";
        let (cleaned, calls) = extract_text_tool_calls(text, &tools);
        assert_eq!(cleaned, "Checking file now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["path"], "Cargo.toml");

        // Unknown tool names inside prose `<tool_call>` tags must NOT be extracted.
        let prose = "Example: <tool_call>{\"name\":\"unknown_tool\",\"arguments\":{}}</tool_call>";
        let (untouched, none) = extract_text_tool_calls(prose, &tools);
        assert!(none.is_empty());
        assert_eq!(untouched, prose);
    }

    #[test]
    fn classifies_context_overflow_errors_across_providers() {
        assert!(is_context_overflow_message(
            "the model server said 400 Bad Request: request (19000 tokens) exceeds the available context size (16384 tokens)"
        ));
        assert!(is_context_overflow_message(
            "the model server said 400 Bad Request: prompt is too long: 210000 tokens > 200000 maximum"
        ));
        assert!(is_context_overflow_message(
            "context_length_exceeded: This model's maximum context length is 128000 tokens"
        ));
        assert!(!is_context_overflow_message(
            "the model server said 401 Unauthorized: invalid api key"
        ));
    }

    #[test]
    fn applies_reasoning_effort_and_preserves_signed_anthropic_thinking_and_cache_stats() {
        // OpenAI Completions: Off disables thinking; High enables thinking.
        let off = build_stream_request_with_effort(
            WireProtocol::OpenAiCompletions,
            "qwen3-coder",
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
            ReasoningEffort::Off,
        );
        assert_eq!(off["reasoning_effort"], "none");
        assert_eq!(off["chat_template_kwargs"]["enable_thinking"], false);

        let high = build_stream_request_with_effort(
            WireProtocol::OpenAiCompletions,
            "qwen3-coder",
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
            ReasoningEffort::High,
        );
        assert_eq!(high["reasoning_effort"], "high");
        assert_eq!(high["chat_template_kwargs"]["enable_thinking"], true);

        // Anthropic: High enables thinking budget + expands max_tokens + round-trips signed thinking block.
        let anth = build_anthropic_request_with_effort(
            "claude-sonnet-4-5",
            "sys",
            &[
                json!({"role": "user", "content": "check"}),
                json!({
                    "role": "assistant",
                    "content": "Checking.",
                    "reasoning": "Let me inspect.",
                    "reasoning_signature": "sig_abc123",
                    "tool_calls": [{ "id": "tu_1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"a.rs\"}" } }]
                }),
                json!({"role": "tool", "tool_call_id": "tu_1", "content": "ok"}),
            ],
            &[],
            true,
            8_192,
            ReasoningEffort::High,
        );
        assert_eq!(anth["thinking"]["type"], "enabled");
        assert_eq!(anth["thinking"]["budget_tokens"], 16_384);
        assert!(anth["max_tokens"].as_u64().unwrap() >= 20_480);
        let assistant_blocks = anth["messages"][1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks[0]["type"], "thinking");
        assert_eq!(assistant_blocks[0]["signature"], "sig_abc123");

        // Anthropic SSE captures signature_delta and separate cached/cache_write tokens.
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let mut state = AnthropicStreamState::default();
        for ev in [
            r#"data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":800,"cache_creation_input_tokens":200}}}"#,
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Plan."}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_part1"}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"_part2"}}"#,
            r#"data: {"type":"message_delta","usage":{"output_tokens":30}}"#,
        ] {
            consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
        }
        assert_eq!(reply.reasoning_signature.as_deref(), Some("sig_part1_part2"));
        let u = reply.usage.unwrap();
        assert_eq!(u.prompt_tokens, 1_100);
        assert_eq!(u.cached_tokens, 800);
        assert_eq!(u.cache_write_tokens, 200);

        // OpenAI Responses: Medium sets reasoning effort + summary, and parses cached_tokens.
        let resp_req = build_responses_request_with_effort(
            "gpt-5",
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
            true,
            None,
            ReasoningEffort::Medium,
        );
        assert_eq!(resp_req["reasoning"]["effort"], "medium");
        assert_eq!(resp_req["reasoning"]["summary"], "auto");

        let mut resp_reply = StreamReply::default();
        let mut resp_calls = Vec::new();
        let mut resp_state = ResponsesStreamState::default();
        consume_responses_sse(
            br#"data: {"type":"response.completed","response":{"usage":{"input_tokens":1000,"output_tokens":50,"total_tokens":1050,"input_tokens_details":{"cached_tokens":750}}}}"#,
            &mut resp_reply,
            &mut resp_calls,
            &mut resp_state,
        )
        .unwrap();
        assert_eq!(resp_reply.usage.unwrap().cached_tokens, 750);
    }

    #[tokio::test]
    async fn retries_transient_503_and_enforces_stream_idle_timeout() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Server #1: fails first with 503 + Retry-After: 0, succeeds on retry #2.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for attempt in 0..2 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = if attempt == 0 {
                    let body = "{\"message\":\"Loading model\"}";
                    format!(
                        "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered!\"}}]}\n\ndata: [DONE]\n\n";
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let client = http_client();
        let endpoint = ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "local-model",
            32_768,
        );
        let opts = StreamOptions {
            max_retries: 2,
            base_backoff: Duration::from_millis(10),
            idle_timeout: Duration::from_secs(5),
        };
        let mut retries = Vec::new();
        let mut on_retry = |attempt: usize, _max: usize, _delay: Duration, reason: &str| {
            retries.push((attempt, reason.to_string()));
        };
        let reply = stream_chat_with_options(
            &client,
            &endpoint,
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
            Duration::from_millis(50),
            opts,
            None,
            Some(&mut on_retry),
        )
        .await
        .unwrap();
        assert_eq!(reply.content, "Recovered!");
        assert_eq!(retries.len(), 1);
        assert!(retries[0].1.contains("503"));

        // Server #2: sends 200 SSE headers then stalls forever -> must fail with idle timeout.
        let stall_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stall_addr = stall_listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = stall_listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                    .await;
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        });
        let stall_endpoint = ModelEndpoint::new(
            format!("http://{stall_addr}/v1/chat/completions"),
            "",
            "local-model",
            32_768,
        );
        let err = stream_chat_with_options(
            &client,
            &stall_endpoint,
            "sys",
            &[json!({"role": "user", "content": "hi"})],
            &[],
            Duration::from_millis(50),
            StreamOptions {
                max_retries: 0,
                base_backoff: Duration::from_millis(10),
                idle_timeout: Duration::from_millis(80),
            },
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");
    }

    #[test]
    fn captures_stop_reason_across_anthropic_and_openai_responses() {
        // Anthropic: end_turn, tool_use, max_tokens, and other.
        for (raw, expected) in [
            ("end_turn", StopReason::Stop),
            ("tool_use", StopReason::ToolCalls),
            ("max_tokens", StopReason::Length),
            ("refusal", StopReason::Other("refusal".into())),
        ] {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = AnthropicStreamState::default();
            let ev = format!(
                r#"data: {{"type":"message_delta","delta":{{"stop_reason":"{raw}"}},"usage":{{"output_tokens":42}}}}"#
            );
            consume_anthropic_sse(ev.as_bytes(), &mut reply, &mut calls, &mut state).unwrap();
            assert_eq!(reply.stop_reason, Some(expected));
        }

        // OpenAI Responses: completed (stop vs tool_calls) and incomplete (max_output_tokens vs content_filter).
        {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = ResponsesStreamState::default();
            consume_responses_sse(
                br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120}}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(StopReason::Stop));
        }
        {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = ResponsesStreamState::default();
            consume_responses_sse(
                br#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"fc_1","name":"read","arguments":"{\"path\":\"a.rs\"}"}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            consume_responses_sse(
                br#"data: {"type":"response.completed","response":{"status":"completed"}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(StopReason::ToolCalls));
        }
        {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = ResponsesStreamState::default();
            consume_responses_sse(
                br#"data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":300,"output_tokens":8192,"total_tokens":8492}}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(StopReason::Length));
            assert!(reply.is_truncated());
            assert_eq!(reply.usage.unwrap().total_tokens, 8492);
        }
        {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = ResponsesStreamState::default();
            consume_responses_sse(
                br#"data: {"type":"response.completed","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(StopReason::Length));
        }
        {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let mut state = ResponsesStreamState::default();
            consume_responses_sse(
                br#"data: {"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}"#,
                &mut reply,
                &mut calls,
                &mut state,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(StopReason::Other("content_filter".into())));
            assert!(!reply.is_truncated());
        }
    }

    #[test]
    fn translates_and_parses_google_gemini_native_api() {
        let messages = vec![
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "Inspect this screenshot and read Cargo.toml" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw==" } }
                ]
            }),
            json!({
                "role": "assistant",
                "content": "Let me inspect Cargo.toml.",
                "reasoning": "Need workspace metadata first.",
                "reasoning_signature": "sig_gem_123",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "read", "arguments": r#"{"path":"Cargo.toml"}"# }
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "[workspace]\nmembers = []"
            }),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "path": { "type": "string", "default": "Cargo.toml" }
                    },
                    "required": ["path"]
                }
            }
        })];

        let req = build_gemini_request_with_effort(
            "You are Entropy.",
            &messages,
            &tools,
            None,
            None,
            ReasoningEffort::Medium,
        );
        assert_eq!(req["systemInstruction"]["parts"][0]["text"], "You are Entropy.");
        assert_eq!(req["contents"][0]["role"], "user");
        assert_eq!(req["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(req["contents"][1]["role"], "model");
        assert_eq!(req["contents"][1]["parts"][0]["thought"], true);
        assert_eq!(req["contents"][1]["parts"][0]["thoughtSignature"], "sig_gem_123");
        assert_eq!(req["contents"][1]["parts"][2]["functionCall"]["name"], "read");
        assert_eq!(req["contents"][1]["parts"][2]["thoughtSignature"], "sig_gem_123");
        assert_eq!(req["contents"][2]["role"], "user");
        assert_eq!(req["contents"][2]["parts"][0]["functionResponse"]["name"], "read");
        assert_eq!(req["contents"][2]["parts"][0]["functionResponse"]["id"], "call_1");
        // Unsupported JSON Schema keywords stripped for Gemini compatibility.
        let params = &req["tools"][0]["functionDeclarations"][0]["parameters"];
        assert!(params.get("$schema").is_none());
        assert!(params.get("additionalProperties").is_none());
        assert!(params["properties"]["path"].get("default").is_none());
        assert_eq!(req["generationConfig"]["thinkingConfig"]["thinkingBudget"], 8_192);
        assert_eq!(req["generationConfig"]["thinkingConfig"]["includeThoughts"], true);

        // Streamed SSE with thought + thoughtSignature + functionCall + cachedContentTokenCount.
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        for ev in [
            r#"data: {"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"Check lib.rs.","thoughtSignature":"sig_out_9"}]}}]}"#,
            r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Reading lib.rs."},{"functionCall":{"id":"fc_g1","name":"read","args":{"path":"src/lib.rs"}},"thoughtSignature":"sig_out_9"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1200,"candidatesTokenCount":40,"thoughtsTokenCount":60,"totalTokenCount":1300,"cachedContentTokenCount":900}}"#,
        ] {
            consume_gemini_sse(ev.as_bytes(), &mut reply, &mut calls).unwrap();
        }
        assert_eq!(reply.reasoning, "Check lib.rs.");
        assert_eq!(reply.reasoning_signature.as_deref(), Some("sig_out_9"));
        assert_eq!(reply.content, "Reading lib.rs.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "fc_g1");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, r#"{"path":"src/lib.rs"}"#);
        assert_eq!(reply.stop_reason, Some(StopReason::ToolCalls));
        let usage = reply.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 1200);
        assert_eq!(usage.completion_tokens, 100);
        assert_eq!(usage.cached_tokens, 900);

        // MAX_TOKENS truncation maps to StopReason::Length and non-streaming text extracts cleanly.
        let mut trunc = StreamReply::default();
        let mut trunc_calls = Vec::new();
        consume_gemini_sse(
            br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]},"finishReason":"MAX_TOKENS"}]}"#,
            &mut trunc,
            &mut trunc_calls,
        )
        .unwrap();
        assert_eq!(trunc.stop_reason, Some(StopReason::Length));
        assert!(trunc.is_truncated());

        let non_stream = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "thought": true, "text": "hidden thought" },
                        { "text": "Concise commit title" }
                    ]
                }
            }]
        });
        assert_eq!(
            extract_text_response(WireProtocol::GoogleGenAi, &non_stream),
            "Concise commit title"
        );
    }

    #[test]
    fn resolves_google_gemini_stream_and_non_stream_urls() {
        let ep = ModelEndpoint::new(
            "https://generativelanguage.googleapis.com/v1beta",
            "key",
            "models/gemini-2.5-pro",
            1_048_576,
        );
        assert_eq!(ep.wire_protocol(), WireProtocol::GoogleGenAi);
        assert_eq!(
            resolve_request_url(&ep, WireProtocol::GoogleGenAi, true),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            resolve_request_url(&ep, WireProtocol::GoogleGenAi, false),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
        );
    }
}
