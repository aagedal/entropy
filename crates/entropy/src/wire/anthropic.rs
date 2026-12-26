//! Anthropic Messages API (`/v1/messages`) request translation and SSE stream parsing.

use std::collections::HashMap;

use anyhow::bail;
use serde_json::{Value, json};

use crate::engine::{StopReason, StreamReply, ToolCall};
use crate::models::ReasoningEffort;
use super::{parse_data_image_url, update_usage_with_cache};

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
    build_anthropic_request_for_window(
        model,
        system_prompt,
        messages,
        tools,
        stream,
        max_tokens,
        reasoning_effort,
        None,
    )
}

/// Window-aware variant of [`build_anthropic_request_with_effort`] that dynamically clamps
/// `max_tokens` and `thinking.budget_tokens` against `remaining_window` while always reserving
/// at least `max(25% of max_tokens, 1,024)` tokens of headroom for the final answer / tool call.
#[allow(clippy::too_many_arguments)]
pub fn build_anthropic_request_for_window(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_tokens: u32,
    reasoning_effort: ReasoningEffort,
    remaining_window: Option<u64>,
) -> Value {
    let mut anthropic_messages = translate_messages_to_anthropic(messages);

    // Attach ephemeral prompt-cache breakpoints on the last two user message blocks (using
    // breakpoints 3 & 4 alongside `system` and `tools`) so multi-step agent turns enjoy ~90%+
    // cache hits even across long (>20-block) tool turns or retried trailing steps.
    let mut marked_users = 0usize;
    for msg in anthropic_messages.iter_mut().rev() {
        if msg["role"].as_str() != Some("user") {
            continue;
        }
        if let Some(blocks) = msg["content"].as_array_mut()
            && let Some(last_block) = blocks.last_mut()
            && let Some(obj) = last_block.as_object_mut()
        {
            obj.insert("cache_control".into(), json!({ "type": "ephemeral" }));
            marked_users += 1;
            if marked_users >= 2 {
                break;
            }
        }
    }

    let desired_budget: Option<u32> = match reasoning_effort {
        ReasoningEffort::Auto | ReasoningEffort::Off => None,
        ReasoningEffort::Low => Some(2_048),
        ReasoningEffort::Medium => Some(8_192),
        ReasoningEffort::High | ReasoningEffort::XHigh => Some(16_384),
    };
    let (effective_max_tokens, thinking_budget) = match desired_budget {
        Some(desired) => {
            // Expand `max_tokens` so both the thinking budget and >=25% (min 4,096) answer
            // headroom fit when the remaining context window allows it.
            let min_for_25pct = desired.saturating_mul(4).div_ceil(3);
            let expanded = max_tokens
                .max(desired.saturating_add(4_096))
                .max(min_for_25pct);
            if let Some(rem) = remaining_window {
                let capped_max = expanded.min(rem.min(u32::MAX as u64) as u32).max(1_024);
                let budget = super::compute_thinking_budget(
                    reasoning_effort,
                    capped_max,
                    Some(rem),
                    1_024,
                    16_384,
                );
                (capped_max, budget)
            } else {
                (expanded, Some(desired))
            }
        }
        None => {
            let capped_max = remaining_window.map_or(max_tokens, |rem| {
                max_tokens
                    .min(rem.min(u32::MAX as u64) as u32)
                    .max(max_tokens.min(1_024))
            });
            (capped_max, None)
        }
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

    let mut anthropic_tools: Vec<Value> = tools.iter().filter_map(format_anthropic_tool).collect();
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

/// Formats a single canonical OpenAI-style tool definition into the exact JSON object sent in
/// Anthropic Messages (`/v1/messages`) `tools` payloads.
pub(crate) fn format_anthropic_tool(tool: &Value) -> Option<Value> {
    let func = tool.get("function")?;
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
}

fn translate_messages_to_anthropic(messages: &[Value]) -> Vec<Value> {
    use std::collections::{HashMap, HashSet, VecDeque};

    let mut out: Vec<Value> = Vec::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut active_id_queues: HashMap<String, VecDeque<Option<String>>> = HashMap::new();
    let mut next_suffix = 0usize;
    let mut alloc_unique_id = |raw: &str| -> String {
        let valid = !raw.is_empty()
            && raw.len() <= 64
            && raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if valid && used_ids.insert(raw.to_string()) {
            return raw.to_string();
        }
        let mut base: String = raw
            .bytes()
            .map(|b| {
                if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                    b as char
                } else {
                    '_'
                }
            })
            .take(48)
            .collect();
        if base.is_empty() {
            base.push_str("tool");
        }
        loop {
            let candidate = format!("{base}_{next_suffix}");
            next_suffix += 1;
            if used_ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    };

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
                let sig_wire_matches = msg["reasoning_signature_wire"]
                    .as_str()
                    .is_none_or(|w| w == "anthropic-messages");
                if sig_wire_matches
                    && let Some(saved_blocks) = msg["reasoning_blocks"].as_array()
                    && !saved_blocks.is_empty()
                {
                    for b in saved_blocks {
                        match b["type"].as_str().unwrap_or("") {
                            "thinking" => {
                                if let Some(thinking) = b["thinking"].as_str()
                                    && let Some(sig) = b["signature"].as_str()
                                    && !sig.is_empty()
                                {
                                    blocks.push(json!({
                                        "type": "thinking",
                                        "thinking": thinking,
                                        "signature": sig,
                                    }));
                                }
                            }
                            "redacted_thinking" => {
                                if let Some(data) = b["data"].as_str()
                                    && !data.is_empty()
                                {
                                    blocks.push(json!({
                                        "type": "redacted_thinking",
                                        "data": data,
                                    }));
                                }
                            }
                            _ => {}
                        }
                    }
                } else if sig_wire_matches
                    && let Some(thinking) = msg["reasoning"].as_str()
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
                        let raw_id = call["id"].as_str().unwrap_or("call_0");
                        let name = call["function"]["name"].as_str().unwrap_or("").trim();
                        if name.is_empty() {
                            active_id_queues
                                .entry(raw_id.to_string())
                                .or_default()
                                .push_back(None);
                            continue;
                        }
                        let id = alloc_unique_id(raw_id);
                        active_id_queues
                            .entry(raw_id.to_string())
                            .or_default()
                            .push_back(Some(id.clone()));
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
                let raw_id = msg["tool_call_id"].as_str().unwrap_or("call_0");
                let resolved = active_id_queues
                    .get_mut(raw_id)
                    .and_then(VecDeque::pop_front);
                let tool_use_id = match resolved {
                    Some(Some(id)) => id,
                    // Drop duplicate, orphaned, or skipped `role: "tool"` messages rather than
                    // emitting duplicate/unmatched `tool_use_id`s that Anthropic Messages rejects.
                    Some(None) | None => continue,
                };
                let (content_val, is_error) = if msg["content"].is_array() {
                    let blocks = content_to_anthropic_user_blocks(&msg["content"]);
                    let has_err = blocks.iter().any(|b| {
                        b["type"].as_str() == Some("text")
                            && b["text"]
                                .as_str()
                                .is_some_and(|t| t.trim_start().starts_with("Error:"))
                    });
                    (Value::Array(blocks), has_err)
                } else {
                    let text = msg["content"].as_str().unwrap_or("");
                    (Value::String(text.to_string()), text.trim_start().starts_with("Error:"))
                };
                let mut block = json!({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content_val,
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

    if out.first().and_then(|m| m["role"].as_str()) != Some("user") {
        out.insert(
            0,
            json!({ "role": "user", "content": [{ "type": "text", "text": "Continue." }] }),
        );
    }
    out
}

fn push_merged_anthropic_message(out: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = out.last_mut()
        && last["role"].as_str() == Some(role)
        && let Some(existing) = last["content"].as_array_mut()
    {
        if role == "assistant" {
            // Anthropic requires `thinking` / `redacted_thinking` blocks to precede `text` / `tool_use`
            // blocks within a single assistant message; keep thinking blocks grouped at the front.
            let is_thinking = |b: &Value| {
                matches!(
                    b["type"].as_str(),
                    Some("thinking" | "redacted_thinking")
                )
            };
            let has_new_thinking = blocks.iter().any(is_thinking);
            existing.extend(blocks);
            if has_new_thinking {
                let (mut thinking_blocks, other_blocks): (Vec<Value>, Vec<Value>) =
                    existing.drain(..).partition(is_thinking);
                thinking_blocks.extend(other_blocks);
                *existing = thinking_blocks;
            }
        } else {
            existing.extend(blocks);
        }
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
                    "text" | "input_text" => {
                        if let Some(t) = part["text"].as_str()
                            && !t.is_empty()
                        {
                            blocks.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    "image_url" | "input_image" => {
                        if let Some(url) = part["image_url"]["url"]
                            .as_str()
                            .or_else(|| part["image_url"].as_str())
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


#[derive(Default)]
pub struct AnthropicStreamState {
    /// Maps Anthropic `content_block` index -> index inside `calls` for `tool_use` blocks.
    block_to_call: HashMap<usize, usize>,
    /// Maps Anthropic `content_block` index -> index inside `reply.reasoning_blocks` for `thinking` blocks.
    block_to_thinking: HashMap<usize, usize>,
    /// Uncached `input_tokens` reported in `message_start` / `message_delta`.
    base_input_tokens: u64,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
    pub(super) saw_terminal: bool,
}

#[derive(serde::Deserialize)]
struct AnthropicSseFastEvent<'a> {
    #[serde(default, borrow, rename = "type")]
    ev_type: std::borrow::Cow<'a, str>,
    #[serde(default)]
    index: Option<u64>,
    #[serde(default, borrow)]
    delta: Option<AnthropicSseFastDelta<'a>>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(serde::Deserialize)]
struct AnthropicSseFastDelta<'a> {
    #[serde(default, borrow, rename = "type")]
    delta_type: std::borrow::Cow<'a, str>,
    #[serde(default, borrow)]
    text: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    thinking: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    signature: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    partial_json: Option<std::borrow::Cow<'a, str>>,
}

pub fn consume_anthropic_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut AnthropicStreamState,
) -> anyhow::Result<()> {
    super::for_each_sse_json_payload(raw, |payload| {
        // Fast zero-DOM path for the 99% hot event: `content_block_delta` (and `ping` / `message_stop`).
        if payload.contains("\"content_block_delta\"")
            && let Ok(fast) = serde_json::from_str::<AnthropicSseFastEvent<'_>>(payload)
            && fast.ev_type == "content_block_delta"
            && fast.error.as_ref().is_none_or(Value::is_null)
        {
            let idx = fast.index.unwrap_or(0) as usize;
            if let Some(delta) = fast.delta {
                match delta.delta_type.as_ref() {
                    "text_delta" => {
                        if let Some(t) = delta.text.as_deref() {
                            reply.content.push_str(t);
                        }
                    }
                    "thinking_delta" => {
                        if let Some(t) = delta.thinking.as_deref() {
                            reply.reasoning.push_str(t);
                            if let Some(&b_idx) = state.block_to_thinking.get(&idx)
                                && let Some(Value::String(s)) = reply
                                    .reasoning_blocks
                                    .get_mut(b_idx)
                                    .and_then(|v| v.get_mut("thinking"))
                            {
                                s.push_str(t);
                            }
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta.signature.as_deref() {
                            if let Some(&b_idx) = state.block_to_thinking.get(&idx) {
                                if let Some(Value::String(s)) = reply
                                    .reasoning_blocks
                                    .get_mut(b_idx)
                                    .and_then(|v| v.get_mut("signature"))
                                {
                                    s.push_str(sig);
                                }
                                if b_idx == 0 {
                                    reply
                                        .reasoning_signature
                                        .get_or_insert_with(String::new)
                                        .push_str(sig);
                                }
                            } else {
                                reply
                                    .reasoning_signature
                                    .get_or_insert_with(String::new)
                                    .push_str(sig);
                            }
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.partial_json.as_deref()
                            && let Some(&call_idx) = state.block_to_call.get(&idx)
                            && let Some(call) = calls.get_mut(call_idx)
                        {
                            call.arguments.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }
            return Ok(true);
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Ok(false);
        };
        if value["type"].as_str() != Some("error")
            && let Some(err) = value.get("error").filter(|v| !v.is_null())
        {
            let err_type = err["type"].as_str().unwrap_or("");
            let msg = err["message"]
                .as_str()
                .or_else(|| err.as_str())
                .unwrap_or("Anthropic stream error");
            if err_type.is_empty() {
                bail!("the model server said: {msg}");
            } else {
                bail!("the model server said ({err_type}): {msg}");
            }
        }
        match value["type"].as_str().unwrap_or("") {
            "error" => {
                let err_type = value["error"]["type"].as_str().unwrap_or("");
                let msg = value["error"]["message"]
                    .as_str()
                    .or_else(|| value["error"].as_str())
                    .unwrap_or("Anthropic stream error");
                if err_type.is_empty() {
                    bail!("the model server said: {msg}");
                } else {
                    bail!("the model server said ({err_type}): {msg}");
                }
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
                    state.base_input_tokens = base;
                    state.input_tokens = base.saturating_add(cache_read).saturating_add(cache_create);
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
                        if calls.len() < super::MAX_STREAM_TOOL_CALLS {
                            let call_idx = calls.len();
                            let initial_args = block
                                .get("input")
                                .and_then(Value::as_object)
                                .filter(|m| !m.is_empty())
                                .map(|_| block["input"].to_string())
                                .unwrap_or_default();
                            calls.push(ToolCall {
                                id: block["id"].as_str().unwrap_or("").to_string(),
                                name: block["name"].as_str().unwrap_or("").to_string(),
                                arguments: initial_args,
                            });
                            state.block_to_call.insert(idx, call_idx);
                        }
                    }
                    "text" => {
                        if let Some(t) = block["text"].as_str() {
                            reply.content.push_str(t);
                        }
                    }
                    "thinking" => {
                        let initial_thinking = block["thinking"].as_str().unwrap_or("");
                        let initial_sig = block["signature"].as_str().unwrap_or("");
                        if !initial_thinking.is_empty() {
                            reply.reasoning.push_str(initial_thinking);
                        }
                        let block_idx = reply.reasoning_blocks.len();
                        reply.reasoning_blocks.push(json!({
                            "type": "thinking",
                            "thinking": initial_thinking,
                            "signature": initial_sig,
                        }));
                        state.block_to_thinking.insert(idx, block_idx);
                        if block_idx == 0 && !initial_sig.is_empty() {
                            reply.reasoning_signature = Some(initial_sig.to_string());
                        }
                    }
                    "redacted_thinking" => {
                        if let Some(data) = block["data"].as_str()
                            && !data.is_empty()
                        {
                            reply.reasoning_blocks.push(json!({
                                "type": "redacted_thinking",
                                "data": data,
                            }));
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
                            if let Some(&b_idx) = state.block_to_thinking.get(&idx)
                                && let Some(Value::String(s)) = reply
                                    .reasoning_blocks
                                    .get_mut(b_idx)
                                    .and_then(|v| v.get_mut("thinking"))
                            {
                                s.push_str(t);
                            }
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta["signature"].as_str() {
                            if let Some(&b_idx) = state.block_to_thinking.get(&idx) {
                                if let Some(Value::String(s)) = reply
                                    .reasoning_blocks
                                    .get_mut(b_idx)
                                    .and_then(|v| v.get_mut("signature"))
                                {
                                    s.push_str(sig);
                                }
                                if b_idx == 0 {
                                    reply
                                        .reasoning_signature
                                        .get_or_insert_with(String::new)
                                        .push_str(sig);
                                }
                            } else {
                                // Fallback for streams sending `signature_delta` without `content_block_start`.
                                reply
                                    .reasoning_signature
                                    .get_or_insert_with(String::new)
                                    .push_str(sig);
                            }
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
                if let Some(usage) = value["usage"].as_object() {
                    let mut updated = false;
                    if let Some(out) = usage.get("output_tokens").and_then(Value::as_u64) {
                        state.output_tokens = out;
                        updated = true;
                    }
                    let base_opt = usage
                        .get("input_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0);
                    let cache_read_opt = usage
                        .get("cache_read_input_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0);
                    let cache_create_opt = usage
                        .get("cache_creation_input_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0);
                    if base_opt.is_some() || cache_read_opt.is_some() || cache_create_opt.is_some() {
                        let base = base_opt.map_or(state.base_input_tokens, |n| {
                            n.max(state.base_input_tokens)
                        });
                        let cache_read = cache_read_opt
                            .map_or(state.cached_tokens, |n| n.max(state.cached_tokens));
                        let cache_create = cache_create_opt.map_or(state.cache_write_tokens, |n| {
                            n.max(state.cache_write_tokens)
                        });
                        let sum = base.saturating_add(cache_read).saturating_add(cache_create);
                        if sum > 0 {
                            state.base_input_tokens = base;
                            state.input_tokens = sum;
                            state.cached_tokens = cache_read;
                            state.cache_write_tokens = cache_create;
                            updated = true;
                        }
                    }
                    if updated {
                        update_usage_with_cache(
                            reply,
                            state.input_tokens,
                            state.output_tokens,
                            state.cached_tokens,
                            state.cache_write_tokens,
                        );
                    }
                }
            }
            "message_stop" => {
                state.saw_terminal = true;
            }
            _ => {}
        }
        Ok(true)
    })
}

