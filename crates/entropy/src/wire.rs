//! Native multi-protocol LLM wire adapters:
//!
//! - [`WireProtocol::OpenAiCompletions`]: standard `/v1/chat/completions` (default for local servers
//!   and OpenAI-compatible gateways like OpenRouter, Groq, DeepSeek, Gemini, Ollama, llama-server).
//! - [`WireProtocol::AnthropicMessages`]: native `/v1/messages` with automatic ephemeral prompt
//!   caching (`cache_control`) on system prompt, tool catalog, and latest user turn, plus native
//!   `tool_use`/`tool_result`, `thinking` deltas, and base64 image blocks.
//! - [`WireProtocol::OpenAiResponses`]: native `/v1/responses` with `instructions`, flat function
//!   tools, `function_call`/`function_call_output` items, reasoning summary deltas, and usage.
//!
//! Internal transcripts remain in canonical OpenAI message JSON (`Chat.messages`), so switching
//! models/providers mid-session across local and cloud APIs works seamlessly.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::engine::{
    ModelEndpoint, StreamReply, TokenUsage, ToolCall, consume_sse_event, find_sse_event_end,
};
use crate::models::WireProtocol;

const ANTHROPIC_VERSION: &str = "2023-06-01";
const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 8_192;

/// Streaming callback receiving `(content_so_far, reasoning_so_far)` periodically during generation.
pub type DeltaCallback<'a> = &'a mut (dyn FnMut(&str, &str) + Send);

/// Streams a chat turn over whichever [`WireProtocol`] matches `endpoint.wire_protocol()`.
pub async fn stream_chat(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    delta_every: Duration,
    mut on_delta: Option<DeltaCallback<'_>>,
) -> anyhow::Result<StreamReply> {
    let wire = endpoint.wire_protocol();
    let body = build_stream_request(wire, &endpoint.model, system_prompt, messages, tools);
    let response = send_request(client, endpoint, wire, &body).await?;

    let mut reply = StreamReply::default();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut anthropic_state = AnthropicStreamState::default();
    let mut responses_state = ResponsesStreamState::default();
    let mut buffer: Vec<u8> = Vec::new();
    let mut last = Instant::now();
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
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
        }
    }
    for (i, call) in calls.iter_mut().enumerate() {
        if call.id.is_empty() {
            call.id = format!("call_{i}");
        }
        if call.arguments.trim().is_empty() {
            call.arguments = "{}".to_string();
        }
    }
    reply.calls = calls.into_iter().filter(|c| !c.name.is_empty()).collect();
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
    let response = send_request(client, endpoint, wire, &body).await?;
    let payload: Value = response.json().await.context("invalid JSON response from model")?;
    Ok(extract_text_response(wire, &payload))
}

async fn send_request(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    wire: WireProtocol,
    body: &Value,
) -> anyhow::Result<reqwest::Response> {
    let mut req = client.post(&endpoint.completions_url).json(body);
    let key = endpoint.api_key.trim();
    match wire {
        WireProtocol::AnthropicMessages => {
            req = req.header("anthropic-version", ANTHROPIC_VERSION);
            if !key.is_empty() {
                req = req.header("x-api-key", key);
            }
        }
        WireProtocol::OpenAiCompletions | WireProtocol::OpenAiResponses => {
            if !key.is_empty() {
                req = req.bearer_auth(key);
            }
        }
    }
    let response = req
        .send()
        .await
        .context("couldn't reach the model server")?;
    if !response.status().is_success() {
        let status = response.status();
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
        bail!("the model server said {status}: {message}");
    }
    Ok(response)
}

/// Builds a streaming request payload for the selected [`WireProtocol`].
pub fn build_stream_request(
    wire: WireProtocol,
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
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
            body
        }
        WireProtocol::AnthropicMessages => {
            build_anthropic_request(model, system_prompt, messages, tools, true, ANTHROPIC_DEFAULT_MAX_TOKENS)
        }
        WireProtocol::OpenAiResponses => {
            build_responses_request(model, system_prompt, messages, tools, true, None)
        }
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

    let mut body = json!({
        "model": model,
        "max_tokens": max_tokens,
        "messages": anthropic_messages,
        "stream": stream,
    });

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
                    update_usage(reply, state.input_tokens, state.output_tokens);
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
                if let Some(out) = value["usage"]["output_tokens"].as_u64() {
                    state.output_tokens = out;
                    update_usage(reply, state.input_tokens, state.output_tokens);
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
            "response.completed" => {
                if let Some(usage) = value["response"]["usage"].as_object() {
                    let input = usage.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let output = usage.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                    let total = usage
                        .get("total_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(input + output);
                    if total > 0 {
                        reply.usage = Some(TokenUsage {
                            prompt_tokens: input,
                            completion_tokens: output,
                            total_tokens: total,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn update_usage(reply: &mut StreamReply, prompt_tokens: u64, completion_tokens: u64) {
    let total_tokens = prompt_tokens + completion_tokens;
    if total_tokens > 0 {
        reply.usage = Some(TokenUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
        });
    }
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
}
