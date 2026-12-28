//! OpenAI Responses API (`/v1/responses`) request translation and SSE stream parsing.

use std::collections::{HashMap, HashSet};

use anyhow::bail;
use serde_json::{Value, json};

use crate::engine::{StopReason, StreamReply, TokenUsage, ToolCall};
use crate::models::{ReasoningEffort, ReasoningSummary};

pub fn build_responses_request(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_output_tokens: Option<u32>,
) -> Value {
    build_responses_request_with_options(
        model,
        system_prompt,
        messages,
        tools,
        stream,
        max_output_tokens,
        ReasoningEffort::Auto,
        ReasoningSummary::Auto,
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
    build_responses_request_with_options(
        model,
        system_prompt,
        messages,
        tools,
        stream,
        max_output_tokens,
        reasoning_effort,
        ReasoningSummary::Auto,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_responses_request_with_options(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    stream: bool,
    max_output_tokens: Option<u32>,
    reasoning_effort: ReasoningEffort,
    reasoning_summary: ReasoningSummary,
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
    let is_responses_reasoning_model = super::is_openai_reasoning_model(model);
    if is_responses_reasoning_model {
        match reasoning_effort {
            ReasoningEffort::Low
            | ReasoningEffort::Medium
            | ReasoningEffort::High
            | ReasoningEffort::XHigh => {
                let mut reasoning_obj = serde_json::Map::new();
                let effort_val = if reasoning_effort == ReasoningEffort::XHigh
                    && !super::supports_openai_xhigh_effort(model)
                {
                    "high"
                } else {
                    reasoning_effort.config_value()
                };
                reasoning_obj.insert("effort".into(), json!(effort_val));
                if reasoning_summary != ReasoningSummary::None {
                    reasoning_obj
                        .insert("summary".into(), json!(reasoning_summary.config_value()));
                }
                body["reasoning"] = Value::Object(reasoning_obj);
            }
            ReasoningEffort::Auto => {
                if matches!(
                    reasoning_summary,
                    ReasoningSummary::Concise | ReasoningSummary::Detailed
                ) {
                    body["reasoning"] = json!({
                        "summary": reasoning_summary.config_value(),
                    });
                }
            }
            ReasoningEffort::Off => {
                // GPT-5 and earlier GPT-6 models accept `reasoning.effort = "none"` to disable
                // thinking; `o1`/`o3`/`o4` and `gpt-6.3-astra` enforce active reasoning and reject it.
                if super::supports_openai_none_effort(model) {
                    body["reasoning"] = json!({ "effort": "none" });
                }
            }
        }
        if body.pointer("/reasoning/effort").and_then(Value::as_str) != Some("none") {
            body["include"] = json!(["reasoning.encrypted_content"]);
        }
    }
    let resp_tools: Vec<Value> = tools.iter().filter_map(format_responses_tool).collect();
    if !resp_tools.is_empty() {
        body["tools"] = Value::Array(resp_tools);
    }
    body
}

/// Formats a single canonical OpenAI-style tool definition into the exact JSON object sent in
/// OpenAI Responses (`/v1/responses`) `tools` payloads.
pub(crate) fn format_responses_tool(tool: &Value) -> Option<Value> {
    let func = tool.get("function")?;
    let name = func.get("name")?.as_str()?;
    let description = func.get("description").and_then(Value::as_str).unwrap_or("");
    let parameters = match func.get("parameters") {
        Some(raw_parameters) => sanitize_responses_schema(raw_parameters),
        None => json!({ "type": "object", "properties": {} }),
    };
    Some(json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters,
    }))
}

/// Normalizes JSON Schema tool parameter objects for OpenAI Responses (`/v1/responses`),
/// ensuring root objects always carry `type: "object"` and `properties: {}`, arrays have
/// `items`, and nested property maps (including parameters literally named `"properties"`,
/// `"$schema"`, or `"required"`) are preserved verbatim without being mangled as schema keywords.
pub(crate) fn sanitize_responses_schema(schema: &Value) -> Value {
    let mut normalized = sanitize_responses_schema_node(schema, 0);
    let Some(obj) = normalized.as_object_mut() else {
        return json!({ "type": "object", "properties": {} });
    };
    obj.entry("type").or_insert_with(|| json!("object"));
    if !obj.get("properties").is_some_and(Value::is_object) {
        obj.insert("properties".into(), json!({}));
    }
    normalized
}

fn sanitize_responses_schema_node(schema: &Value, depth: usize) -> Value {
    if depth > 24 {
        return json!({});
    }
    match schema {
        Value::Object(map) => {
            let mut clean = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                match k.as_str() {
                    // Top-level JSON Schema meta keywords rejected by strict OpenAI validators.
                    "$schema" | "$id" => continue,
                    // Property maps contain user parameter names (which may literally be named
                    // `"properties"`, `"$schema"`, `"required"`, etc.). Never strip or rewrite
                    // keys inside the property map; recurse only on each property's schema value.
                    "properties" | "patternProperties" | "$defs" | "definitions" => {
                        if let Some(entries) = v.as_object() {
                            let mut clean_entries = serde_json::Map::with_capacity(entries.len());
                            for (prop_name, prop_schema) in entries {
                                clean_entries.insert(
                                    prop_name.clone(),
                                    sanitize_responses_schema_node(prop_schema, depth + 1),
                                );
                            }
                            clean.insert(k.clone(), Value::Object(clean_entries));
                        } else if k == "properties" {
                            clean.insert(k.clone(), json!({}));
                        }
                    }
                    "required" => {
                        if let Some(arr) = v.as_array() {
                            let strings: Vec<Value> = arr
                                .iter()
                                .filter_map(|item| item.as_str().map(|s| json!(s)))
                                .collect();
                            clean.insert(k.clone(), Value::Array(strings));
                        }
                    }
                    "items" => {
                        clean.insert(k.clone(), sanitize_responses_schema_node(v, depth + 1));
                    }
                    "anyOf" | "oneOf" | "allOf" => {
                        if let Some(arr) = v.as_array() {
                            let branches: Vec<Value> = arr
                                .iter()
                                .map(|b| sanitize_responses_schema_node(b, depth + 1))
                                .collect();
                            clean.insert(k.clone(), Value::Array(branches));
                        }
                    }
                    "additionalProperties" => {
                        if v.is_boolean() {
                            clean.insert(k.clone(), v.clone());
                        } else if v.is_object() {
                            clean.insert(k.clone(), sanitize_responses_schema_node(v, depth + 1));
                        }
                    }
                    _ => {
                        clean.insert(k.clone(), v.clone());
                    }
                }
            }
            let is_object_type = clean.get("type").and_then(Value::as_str) == Some("object")
                || clean
                    .get("type")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| arr.iter().any(|t| t.as_str() == Some("object")));
            if is_object_type && !clean.get("properties").is_some_and(Value::is_object) {
                clean.insert("properties".into(), json!({}));
            }
            let is_array_type = clean.get("type").and_then(Value::as_str) == Some("array")
                || clean
                    .get("type")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| arr.iter().any(|t| t.as_str() == Some("array")));
            if is_array_type && !clean.contains_key("items") {
                clean.insert("items".into(), json!({}));
            }
            Value::Object(clean)
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| sanitize_responses_schema_node(v, depth + 1))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn translate_messages_to_responses_input(messages: &[Value]) -> Vec<Value> {
    use std::collections::{HashSet, VecDeque};

    let mut input: Vec<Value> = Vec::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut active_id_queues: HashMap<String, VecDeque<Option<String>>> = HashMap::new();
    let mut next_suffix = 0usize;
    let mut alloc_unique_id = |raw: &str| -> String {
        let base = if raw.is_empty() { "call_0" } else { raw };
        if base.len() <= 64 && used_ids.insert(base.to_string()) {
            return base.to_string();
        }
        // OpenAI `/v1/responses` caps `call_id` at 64 characters; truncate on a UTF-8 char
        // boundary to at most 48 bytes so `_{next_suffix}` always fits within 64 bytes.
        let mut trunc_end = base.len().min(48);
        while trunc_end > 0 && !base.is_char_boundary(trunc_end) {
            trunc_end -= 1;
        }
        let prefix = if trunc_end == 0 {
            "call"
        } else {
            &base[..trunc_end]
        };
        loop {
            let candidate = format!("{prefix}_{next_suffix}");
            next_suffix += 1;
            if used_ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    };

    for msg in messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                let parts = match &msg["content"] {
                    Value::String(s) => vec![json!({ "type": "input_text", "text": s })],
                    Value::Array(arr) => arr
                        .iter()
                        .filter_map(|p| match p["type"].as_str().unwrap_or("") {
                            "text" | "input_text" => p["text"]
                                .as_str()
                                .map(|t| json!({ "type": "input_text", "text": t })),
                            "image_url" | "input_image" => p["image_url"]["url"]
                                .as_str()
                                .or_else(|| p["image_url"].as_str())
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
                let sig_wire_matches = msg["reasoning_signature_wire"]
                    .as_str()
                    .is_none_or(|w| w == "openai-responses");
                if sig_wire_matches
                    && let Some(saved_blocks) = msg["reasoning_blocks"].as_array()
                {
                    for block in saved_blocks {
                        if block["type"].as_str() == Some("reasoning")
                            && let Some(enc) = block["encrypted_content"].as_str()
                            && !enc.is_empty()
                        {
                            let mut item = serde_json::Map::new();
                            item.insert("type".into(), json!("reasoning"));
                            if let Some(id) = block["id"].as_str().filter(|s| !s.is_empty()) {
                                item.insert("id".into(), json!(id));
                            }
                            let summary = block
                                .get("summary")
                                .filter(|v| v.is_array())
                                .cloned()
                                .unwrap_or_else(|| json!([]));
                            item.insert("summary".into(), summary);
                            item.insert("encrypted_content".into(), json!(enc));
                            input.push(Value::Object(item));
                        }
                    }
                }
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
                        let raw_id = call["id"].as_str().unwrap_or("call_0");
                        let name = call["function"]["name"].as_str().unwrap_or("").trim();
                        if name.is_empty() {
                            active_id_queues
                                .entry(raw_id.to_string())
                                .or_default()
                                .push_back(None);
                            continue;
                        }
                        let call_id = alloc_unique_id(raw_id);
                        active_id_queues
                            .entry(raw_id.to_string())
                            .or_default()
                            .push_back(Some(call_id.clone()));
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
                let raw_id = msg["tool_call_id"].as_str().unwrap_or("call_0");
                let resolved = active_id_queues
                    .get_mut(raw_id)
                    .and_then(VecDeque::pop_front);
                let call_id = match resolved {
                    Some(Some(id)) => id,
                    // Drop duplicate, orphaned, or skipped `role: "tool"` messages rather than
                    // emitting duplicate/unmatched `call_id`s that OpenAI Responses rejects.
                    Some(None) | None => continue,
                };
                let output = if let Some(arr) = msg["content"].as_array() {
                    let mut items = Vec::new();
                    for part in arr {
                        match part["type"].as_str().unwrap_or("") {
                            "text" | "input_text" => {
                                if let Some(t) = part["text"].as_str()
                                    && !t.is_empty()
                                {
                                    items.push(json!({ "type": "input_text", "text": t }));
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = part["image_url"]["url"]
                                    .as_str()
                                    .or_else(|| part["image_url"].as_str())
                                    .unwrap_or("");
                                if !url.is_empty() {
                                    items.push(json!({ "type": "input_image", "image_url": url }));
                                }
                            }
                            _ => {}
                        }
                    }
                    Value::Array(items)
                } else {
                    Value::String(msg["content"].as_str().unwrap_or("").to_string())
                };
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }));
            }
            _ => {}
        }
    }
    if input.is_empty() {
        input.push(json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": "Continue." }],
        }));
    }
    input
}

#[derive(Default)]
pub struct ResponsesStreamState {
    /// Maps Responses `output_index` -> index inside `calls` for `function_call` items.
    output_to_call: HashMap<usize, usize>,
    /// Tracks `(output_index, content_index)` parts that already received text via
    /// `response.output_text.delta` or `response.output_text.done`.
    received_text_parts: HashSet<(u64, u64)>,
    /// Tracks `(output_index, content_index)` parts that already received refusal text via
    /// `response.refusal.delta` or `response.refusal.done`.
    received_refusal_parts: HashSet<(u64, u64)>,
    pub(super) saw_terminal: bool,
}

#[derive(serde::Deserialize)]
struct ResponsesSseFastDelta<'a> {
    #[serde(default, borrow, rename = "type")]
    ev_type: std::borrow::Cow<'a, str>,
    #[serde(default)]
    output_index: Option<u64>,
    #[serde(default)]
    content_index: Option<u64>,
    #[serde(default, borrow)]
    delta: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    error: Option<Value>,
}

pub fn consume_responses_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
    state: &mut ResponsesStreamState,
) -> anyhow::Result<()> {
    super::for_each_sse_json_payload(raw, |payload| {
        // Fast zero-DOM path for the hot streaming `.delta` events.
        if payload.contains(".delta\"")
            && let Ok(fast) = serde_json::from_str::<ResponsesSseFastDelta<'_>>(payload)
            && fast.error.as_ref().is_none_or(Value::is_null)
        {
            match fast.ev_type.as_ref() {
                "response.output_text.delta" => {
                    let out_idx = fast.output_index.unwrap_or(0);
                    let content_idx = fast.content_index.unwrap_or(0);
                    if let Some(d) = fast.delta.as_deref()
                        && !d.is_empty()
                    {
                        reply.content.push_str(d);
                        state.received_text_parts.insert((out_idx, content_idx));
                    }
                    return Ok(true);
                }
                "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                    if let Some(d) = fast.delta.as_deref() {
                        reply.reasoning.push_str(d);
                    }
                    return Ok(true);
                }
                "response.function_call_arguments.delta" => {
                    let out_idx = fast.output_index.unwrap_or(0) as usize;
                    if let Some(d) = fast.delta.as_deref()
                        && let Some(&call_idx) = state.output_to_call.get(&out_idx)
                        && let Some(call) = calls.get_mut(call_idx)
                    {
                        call.arguments.push_str(d);
                    }
                    return Ok(true);
                }
                "response.refusal.delta" => {
                    let out_idx = fast.output_index.unwrap_or(0);
                    let content_idx = fast.content_index.unwrap_or(0);
                    if let Some(d) = fast.delta.as_deref()
                        && !d.is_empty()
                    {
                        reply.refusal.push_str(d);
                        state.received_refusal_parts.insert((out_idx, content_idx));
                        if !d.trim().is_empty() {
                            reply.stop_reason = Some(StopReason::Other("refusal".into()));
                        }
                    }
                    return Ok(true);
                }
                _ => {}
            }
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Ok(false);
        };
        let ev_type = value["type"].as_str().unwrap_or("");
        if !matches!(ev_type, "error" | "response.failed")
            && let Some(err) = value.get("error").filter(|v| !v.is_null())
        {
            let code = err["code"]
                .as_str()
                .or_else(|| err["type"].as_str())
                .unwrap_or("");
            let msg = err["message"]
                .as_str()
                .or_else(|| err.as_str())
                .unwrap_or("Responses stream error");
            if code.is_empty() {
                bail!("the model server said: {msg}");
            } else {
                bail!("the model server said ({code}): {msg}");
            }
        }
        match ev_type {
            "error" => {
                let code = value["error"]["code"]
                    .as_str()
                    .or_else(|| value["error"]["type"].as_str())
                    .or_else(|| value["code"].as_str())
                    .unwrap_or("");
                let msg = value["error"]["message"]
                    .as_str()
                    .or_else(|| value["message"].as_str())
                    .unwrap_or("Responses stream error");
                if code.is_empty() {
                    bail!("the model server said: {msg}");
                } else {
                    bail!("the model server said ({code}): {msg}");
                }
            }
            "response.failed" => {
                let code = value["response"]["error"]["code"]
                    .as_str()
                    .or_else(|| value["response"]["error"]["type"].as_str())
                    .unwrap_or("");
                let msg = value["response"]["error"]["message"]
                    .as_str()
                    .unwrap_or("Response failed");
                if code.is_empty() {
                    bail!("the model server said: {msg}");
                } else {
                    bail!("the model server said ({code}): {msg}");
                }
            }
            "response.output_text.delta" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0);
                let content_idx = value["content_index"].as_u64().unwrap_or(0);
                if let Some(d) = value["delta"].as_str()
                    && !d.is_empty()
                {
                    reply.content.push_str(d);
                    state.received_text_parts.insert((out_idx, content_idx));
                }
            }
            "response.output_text.done" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0);
                let content_idx = value["content_index"].as_u64().unwrap_or(0);
                if !state.received_text_parts.contains(&(out_idx, content_idx))
                    && let Some(t) = value["text"].as_str()
                    && !t.is_empty()
                {
                    reply.content.push_str(t);
                    state.received_text_parts.insert((out_idx, content_idx));
                }
            }
            "response.refusal.delta" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0);
                let content_idx = value["content_index"].as_u64().unwrap_or(0);
                if let Some(d) = value["delta"].as_str()
                    && !d.is_empty()
                {
                    reply.refusal.push_str(d);
                    state.received_refusal_parts.insert((out_idx, content_idx));
                    if !d.trim().is_empty() {
                        reply.stop_reason = Some(StopReason::Other("refusal".into()));
                    }
                }
            }
            "response.refusal.done" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0);
                let content_idx = value["content_index"].as_u64().unwrap_or(0);
                if !state.received_refusal_parts.contains(&(out_idx, content_idx))
                    && let Some(r) = value["refusal"].as_str()
                    && !r.trim().is_empty()
                {
                    if !reply.refusal.is_empty() {
                        reply.refusal.push('\n');
                    }
                    reply.refusal.push_str(r);
                    state.received_refusal_parts.insert((out_idx, content_idx));
                    reply.stop_reason = Some(StopReason::Other("refusal".into()));
                }
            }
            "response.reasoning_summary_part.added" => {
                if !reply.reasoning.is_empty() && !reply.reasoning.ends_with('\n') {
                    reply.reasoning.push_str("\n\n");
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
                if item["type"].as_str() == Some("function_call")
                    && calls.len() < super::MAX_STREAM_TOOL_CALLS
                {
                    let call_idx = calls.len();
                    let id = item["call_id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| item["id"].as_str().filter(|s| !s.is_empty()))
                        .unwrap_or("")
                        .to_string();
                    let name = item["name"].as_str().unwrap_or("").to_string();
                    // Ignore empty or placeholder `"{}"` initial arguments emitted by some
                    // Responses-compatible gateways before streaming `function_call_arguments.delta`.
                    let raw_args = item["arguments"].as_str().unwrap_or("");
                    let arguments = if raw_args.trim().is_empty() || raw_args.trim() == "{}" {
                        String::new()
                    } else {
                        raw_args.to_string()
                    };
                    calls.push(ToolCall { id, name, arguments });
                    state.output_to_call.insert(out_idx, call_idx);
                }
            }
            "response.output_item.done" => {
                let out_idx = value["output_index"].as_u64().unwrap_or(0) as usize;
                let item = &value["item"];
                if item["type"].as_str() == Some("function_call") {
                    if let Some(&call_idx) = state.output_to_call.get(&out_idx)
                        && let Some(call) = calls.get_mut(call_idx)
                    {
                        if let Some(cid) = item["call_id"].as_str().filter(|s| !s.is_empty()) {
                            call.id = cid.to_string();
                        }
                        if call.name.is_empty()
                            && let Some(name) = item["name"].as_str().filter(|s| !s.is_empty())
                        {
                            call.name = name.to_string();
                        }
                        if let Some(args) = item["arguments"].as_str().filter(|s| !s.is_empty())
                            && (call.arguments.is_empty()
                                || (!is_valid_json_object_str(&call.arguments)
                                    && is_valid_json_object_str(args)))
                        {
                            call.arguments = args.to_string();
                        }
                    } else if calls.len() < super::MAX_STREAM_TOOL_CALLS {
                        let call_idx = calls.len();
                        let id = item["call_id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .or_else(|| item["id"].as_str().filter(|s| !s.is_empty()))
                            .unwrap_or("")
                            .to_string();
                        let name = item["name"].as_str().unwrap_or("").to_string();
                        let arguments = item["arguments"].as_str().unwrap_or("").to_string();
                        calls.push(ToolCall { id, name, arguments });
                        state.output_to_call.insert(out_idx, call_idx);
                    }
                } else if item["type"].as_str() == Some("reasoning")
                    && let Some(enc) = item["encrypted_content"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                {
                    let mut block = serde_json::Map::new();
                    block.insert("type".into(), json!("reasoning"));
                    if let Some(id) = item["id"].as_str().filter(|s| !s.is_empty()) {
                        block.insert("id".into(), json!(id));
                    }
                    let summary = item
                        .get("summary")
                        .filter(|v| v.is_array())
                        .cloned()
                        .unwrap_or_else(|| json!([]));
                    block.insert("summary".into(), summary);
                    block.insert("encrypted_content".into(), json!(enc));
                    reply.reasoning_blocks.push(Value::Object(block));
                } else if item["type"].as_str() == Some("message")
                    && let Some(parts) = item["content"].as_array()
                {
                    let out_idx_u64 = value["output_index"].as_u64().unwrap_or(0);
                    for (content_idx, part) in parts.iter().enumerate() {
                        let part_key = (out_idx_u64, content_idx as u64);
                        if part["type"].as_str() == Some("output_text")
                            && !state.received_text_parts.contains(&part_key)
                            && let Some(t) = part["text"].as_str()
                            && !t.is_empty()
                        {
                            reply.content.push_str(t);
                            state.received_text_parts.insert(part_key);
                        } else if part["type"].as_str() == Some("refusal")
                            && !state.received_refusal_parts.contains(&part_key)
                            && let Some(r) = part["refusal"].as_str()
                            && !r.trim().is_empty()
                        {
                            if !reply.refusal.is_empty() {
                                reply.refusal.push('\n');
                            }
                            reply.refusal.push_str(r);
                            state.received_refusal_parts.insert(part_key);
                            reply.stop_reason = Some(StopReason::Other("refusal".into()));
                        }
                    }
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
                if let Some(args) = value["arguments"].as_str().filter(|s| !s.is_empty())
                    && let Some(&call_idx) = state.output_to_call.get(&out_idx)
                    && let Some(call) = calls.get_mut(call_idx)
                    && (call.arguments.is_empty()
                        || (!is_valid_json_object_str(&call.arguments)
                            && is_valid_json_object_str(args)))
                {
                    call.arguments = args.to_string();
                }
            }
            ev_type @ ("response.completed" | "response.incomplete") => {
                state.saw_terminal = true;
                let resp = &value["response"];
                let status = resp["status"].as_str().or(Some(if ev_type == "response.incomplete" {
                    "incomplete"
                } else {
                    "completed"
                }));
                let incomplete_reason = resp["incomplete_details"]["reason"]
                    .as_str()
                    .filter(|s| !s.is_empty());
                if !reply.refusal.trim().is_empty() {
                    reply.stop_reason = Some(StopReason::Other("refusal".into()));
                } else if let Some(reason) =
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
                    let reasoning_tok = usage
                        .get("output_tokens_details")
                        .and_then(|d| d.get("reasoning_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if reasoning_tok > 0 {
                        reply.reasoning_tokens = reasoning_tok;
                    }
                    let computed_total = input.saturating_add(output);
                    let total = usage
                        .get("total_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                        .map(|n| n.max(computed_total))
                        .unwrap_or(computed_total);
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
        Ok(true)
    })
}

fn is_valid_json_object_str(raw: &str) -> bool {
    super::is_valid_json_object(raw)
}

