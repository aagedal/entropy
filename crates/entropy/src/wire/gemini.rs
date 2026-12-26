//! Google Gemini Native API (`/v1beta/models/{model}:streamGenerateContent`) translation and SSE parsing.

use std::collections::{HashMap, VecDeque};

use anyhow::bail;
use serde_json::{Value, json};

use crate::engine::{StopReason, StreamReply, ToolCall};
use crate::models::ReasoningEffort;
use super::{parse_data_image_url, update_usage_with_cache};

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
    build_gemini_request_for_window(
        system_prompt,
        messages,
        tools,
        max_output_tokens,
        temperature,
        reasoning_effort,
        None,
    )
}

/// Returns true for Gemini models that strictly require thinking mode and reject
/// `thinkingConfig.thinkingBudget = 0` with HTTP 400 (`gemini-2.5-pro`, `gemini-3-pro`, etc.).
pub(crate) fn is_always_thinking_gemini_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let base = lower.rsplit('/').next().unwrap_or(lower.as_str());
    base.starts_with("gemini-2.5-pro")
        || (base.starts_with("gemini-3") && base.contains("pro"))
        || (base.starts_with("gemini-4") && base.contains("pro"))
}

/// Window-aware variant of [`build_gemini_request_with_effort`] that dynamically clamps
/// `thinkingBudget` against `max_output_tokens` and `remaining_window` so at least
/// `max(25%, 1,024)` tokens remain reserved for the final answer / tool call.
#[allow(clippy::too_many_arguments)]
pub fn build_gemini_request_for_window(
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning_effort: ReasoningEffort,
    remaining_window: Option<u64>,
) -> Value {
    build_gemini_request_for_model_and_window(
        "",
        system_prompt,
        messages,
        tools,
        max_output_tokens,
        temperature,
        reasoning_effort,
        remaining_window,
    )
}

/// Model- and window-aware Gemini request builder. Avoids emitting `thinkingBudget: 0` on
/// always-thinking Gemini Pro models (`gemini-2.5-pro`, `gemini-3-pro`) that reject budget `0`.
#[allow(clippy::too_many_arguments)]
pub fn build_gemini_request_for_model_and_window(
    model: &str,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning_effort: ReasoningEffort,
    remaining_window: Option<u64>,
) -> Value {
    // Track unanswered `tool_call_id -> FIFO queue of tool names` (or `None` for skipped empty-name
    // calls) as we walk turns so reused call IDs match their own preceding assistant call 1:1 while
    // orphaned or duplicate `role: "tool"` messages are dropped cleanly.
    let mut call_name_queues: HashMap<String, VecDeque<Option<String>>> = HashMap::new();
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
                let sig_wire_matches = msg["reasoning_signature_wire"]
                    .as_str()
                    .is_none_or(|w| w == "google-genai");
                let sig = sig_wire_matches
                    .then(|| msg["reasoning_signature"].as_str())
                    .flatten()
                    .filter(|s| !s.is_empty());
                let has_calls = msg["tool_calls"]
                    .as_array()
                    .is_some_and(|c| {
                        c.iter()
                            .any(|call| !call["function"]["name"].as_str().unwrap_or("").trim().is_empty())
                    });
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
                    let mut text_part = json!({ "text": text });
                    if !has_calls
                        && msg["reasoning"].as_str().unwrap_or("").is_empty()
                        && let Some(sig) = sig
                    {
                        text_part["thoughtSignature"] = json!(sig);
                    }
                    parts.push(text_part);
                }
                if let Some(calls) = msg["tool_calls"].as_array() {
                    let mut sig_attached = false;
                    for call in calls {
                        let raw_id = call["id"].as_str().unwrap_or("");
                        let name = call["function"]["name"].as_str().unwrap_or("").trim();
                        if name.is_empty() {
                            call_name_queues
                                .entry(raw_id.to_string())
                                .or_default()
                                .push_back(None);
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
                        call_name_queues
                            .entry(raw_id.to_string())
                            .or_default()
                            .push_back(Some(name.to_string()));
                        if !raw_id.is_empty() {
                            fc["id"] = json!(raw_id);
                        }
                        let mut part = json!({ "functionCall": fc });
                        // Gemini 2.5/3 requires the turn's `thoughtSignature` echoed on the
                        // first functionCall part when continuing multi-turn thinking + tools.
                        if !sig_attached
                            && let Some(sig) = sig
                        {
                            part["thoughtSignature"] = json!(sig);
                            sig_attached = true;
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
                let name = match call_name_queues
                    .get_mut(call_id)
                    .and_then(VecDeque::pop_front)
                {
                    Some(Some(name)) => name,
                    // Drop duplicate, orphaned, or skipped `role: "tool"` messages rather than
                    // emitting a fallback `"name": "tool"` or duplicate `functionResponse` parts.
                    Some(None) | None => continue,
                };
                let (output_text, extra_inline_parts) = if let Some(arr) = msg["content"].as_array() {
                    let mut texts = Vec::new();
                    let mut extras = Vec::new();
                    for item in arr {
                        match item["type"].as_str().unwrap_or("") {
                            "text" | "input_text" => {
                                if let Some(t) = item["text"].as_str()
                                    && !t.is_empty()
                                {
                                    texts.push(t);
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = item["image_url"]["url"]
                                    .as_str()
                                    .or_else(|| item["image_url"].as_str())
                                    .unwrap_or("");
                                if let Some((mime_type, data)) = parse_data_image_url(url) {
                                    extras.push(json!({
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
                    (texts.join("\n"), extras)
                } else {
                    (msg["content"].as_str().unwrap_or("").to_string(), Vec::new())
                };
                let mut fr = json!({
                    "name": name,
                    "response": { "output": output_text },
                });
                if !call_id.is_empty() {
                    fr["id"] = json!(call_id);
                }
                let mut turn_parts = vec![json!({ "functionResponse": fr })];
                turn_parts.extend(extra_inline_parts);
                push_or_merge_gemini_turn(&mut contents, "user", turn_parts);
            }
            _ => {}
        }
    }

    if contents.first().and_then(|m| m["role"].as_str()) != Some("user") {
        contents.insert(
            0,
            json!({ "role": "user", "parts": [{ "text": "Continue." }] }),
        );
    }

    let mut body = json!({ "contents": contents });

    if !system_prompt.trim().is_empty() {
        body["systemInstruction"] = json!({
            "parts": [{ "text": system_prompt }]
        });
    }

    if !tools.is_empty() {
        let decls: Vec<Value> = tools.iter().filter_map(format_gemini_tool).collect();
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
            if !is_always_thinking_gemini_model(model) {
                gen_cfg.insert("thinkingConfig".into(), json!({ "thinkingBudget": 0 }));
            }
        }
        ReasoningEffort::Low
        | ReasoningEffort::Medium
        | ReasoningEffort::High
        | ReasoningEffort::XHigh => {
            let budget = if max_output_tokens.is_some() || remaining_window.is_some() {
                let output_cap = max_output_tokens.unwrap_or(32_768);
                super::compute_thinking_budget(
                    reasoning_effort,
                    output_cap,
                    remaining_window,
                    512,
                    24_576,
                )
            } else {
                Some(match reasoning_effort {
                    ReasoningEffort::Low => 2_048,
                    ReasoningEffort::Medium => 8_192,
                    ReasoningEffort::High | ReasoningEffort::XHigh => 24_576,
                    _ => unreachable!(),
                })
            };
            if let Some(thinking_budget) = budget {
                gen_cfg.insert(
                    "thinkingConfig".into(),
                    json!({ "thinkingBudget": thinking_budget, "includeThoughts": true }),
                );
            }
        }
    }
    if !gen_cfg.is_empty() {
        body["generationConfig"] = Value::Object(gen_cfg);
    }

    body
}

/// Formats a single canonical OpenAI-style tool definition into the exact `functionDeclarations`
/// entry sent to Google Gemini (`v1beta`).
pub(crate) fn format_gemini_tool(tool: &Value) -> Option<Value> {
    let func = tool.get("function").unwrap_or(tool);
    let name = func["name"].as_str()?;
    let desc = func["description"].as_str().unwrap_or("");
    let mut decl = json!({
        "name": name,
        "description": desc,
    });
    if let Some(raw_params) = func.get("parameters") {
        let sanitized = sanitize_gemini_schema(raw_params);
        // Gemini `v1beta` `parameters` (OpenAPI 3.0 Schema) rejects any `OBJECT`
        // schema with missing or empty `properties`, strips `oneOf`/`allOf`/`not`,
        // and restricts `enum` to `repeated string`. Omit `parameters` only for
        // truly parameterless tools, and fall back to `parametersJsonSchema`
        // whenever raw or sanitized schemas need full JSON Schema semantics.
        if !is_parameterless_object_schema(raw_params) {
            if has_empty_object_schema(&sanitized)
                || needs_gemini_json_schema_fallback(raw_params)
                || needs_gemini_json_schema_fallback(&sanitized)
                || sanitized_gemini_schema_needs_fallback(&sanitized)
            {
                decl["parametersJsonSchema"] = raw_params.clone();
            } else {
                decl["parameters"] = sanitized;
            }
        }
    }
    Some(decl)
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

fn is_parameterless_object_schema(schema: &Value) -> bool {
    if !is_empty_object_schema(schema) {
        return false;
    }
    let Some(map) = schema.as_object() else {
        return false;
    };
    if map.contains_key("$ref") {
        return false;
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if map
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
        {
            return false;
        }
    }
    if map
        .get("patternProperties")
        .and_then(Value::as_object)
        .is_some_and(|obj| !obj.is_empty())
    {
        return false;
    }
    match map.get("additionalProperties") {
        None | Some(Value::Bool(false)) => true,
        Some(_) => false,
    }
}

fn is_empty_object_schema(schema: &Value) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    let is_object = map
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("object"));
    if !is_object {
        return false;
    }
    match map.get("properties") {
        None => true,
        Some(Value::Object(props)) => props.is_empty(),
        _ => false,
    }
}

const MAX_SCHEMA_DEPTH: usize = 24;

fn needs_gemini_json_schema_fallback(schema: &Value) -> bool {
    needs_gemini_json_schema_fallback_inner(schema, 0)
}

fn needs_gemini_json_schema_fallback_inner(schema: &Value, depth: usize) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    match schema {
        Value::Object(map) => {
            // Only fall back on `oneOf`/`allOf`/`not` when the node lacks an OpenAPI `type` or
            // `anyOf`, since stripping combinators on a typeless node leaves an invalid `{}`
            // schema while constraint-only `oneOf` alongside `"type": "object"` strips cleanly.
            if (map.contains_key("oneOf") || map.contains_key("allOf") || map.contains_key("not"))
                && !map.contains_key("type")
                && !map.contains_key("anyOf")
            {
                return true;
            }
            if let Some(Value::Array(arr)) = map.get("type")
                && arr
                    .iter()
                    .filter(|v| v.as_str().is_some_and(|t| t != "null"))
                    .count()
                    > 1
            {
                return true;
            }
            if let Some(c) = map.get("const")
                && !c.is_string()
            {
                return true;
            }
            if let Some(Value::Array(arr)) = map.get("enum")
                && arr.iter().any(|v| !v.is_string())
            {
                return true;
            }
            if let Some(Value::Object(props)) = map.get("properties")
                && props
                    .values()
                    .any(|v| needs_gemini_json_schema_fallback_inner(v, depth + 1))
            {
                return true;
            }
            if let Some(items) = map.get("items")
                && needs_gemini_json_schema_fallback_inner(items, depth + 1)
            {
                return true;
            }
            if let Some(Value::Array(arr)) = map.get("anyOf")
                && arr
                    .iter()
                    .any(|v| needs_gemini_json_schema_fallback_inner(v, depth + 1))
            {
                return true;
            }
            for defs_key in ["$defs", "definitions"] {
                if let Some(Value::Object(defs)) = map.get(defs_key)
                    && defs
                        .values()
                        .any(|v| needs_gemini_json_schema_fallback_inner(v, depth + 1))
                {
                    return true;
                }
            }
            false
        }
        Value::Array(arr) => arr
            .iter()
            .any(|v| needs_gemini_json_schema_fallback_inner(v, depth + 1)),
        _ => false,
    }
}

fn sanitized_gemini_schema_needs_fallback(schema: &Value) -> bool {
    sanitized_gemini_schema_needs_fallback_inner(schema, 0)
}

fn sanitized_gemini_schema_needs_fallback_inner(schema: &Value, depth: usize) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    let Some(map) = schema.as_object() else {
        return true;
    };
    let schema_type = map.get("type").and_then(Value::as_str);
    let has_any_of = map
        .get("anyOf")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    // Gemini `v1beta` `Schema` rejects nodes with neither `type` nor `anyOf` (e.g. untyped
    // `{}` / `{"description": "..."}`, `{"nullable": true}` from `type: ["null"]`, or unresolved
    // `$ref` stripped down to `{}`).
    if schema_type.is_none() && !has_any_of {
        return true;
    }
    // Gemini `v1beta` `ARRAY` schemas require an object `items` schema.
    if schema_type.is_some_and(|t| t.eq_ignore_ascii_case("array"))
        && !map.get("items").is_some_and(Value::is_object)
    {
        return true;
    }
    for (k, v) in map {
        if !matches!(
            k.as_str(),
            "type"
                | "format"
                | "title"
                | "description"
                | "nullable"
                | "enum"
                | "maxItems"
                | "minItems"
                | "properties"
                | "required"
                | "minLength"
                | "maxLength"
                | "pattern"
                | "minimum"
                | "maximum"
                | "items"
                | "anyOf"
                | "propertyOrdering"
                | "example"
        ) {
            return true;
        }
        if k == "properties" {
            let Some(props) = v.as_object() else {
                return true;
            };
            if props
                .values()
                .any(|prop| sanitized_gemini_schema_needs_fallback_inner(prop, depth + 1))
            {
                return true;
            }
        } else if k == "items" {
            if sanitized_gemini_schema_needs_fallback_inner(v, depth + 1) {
                return true;
            }
        } else if k == "anyOf" {
            let Some(branches) = v.as_array() else {
                return true;
            };
            if branches
                .iter()
                .any(|branch| sanitized_gemini_schema_needs_fallback_inner(branch, depth + 1))
            {
                return true;
            }
        }
    }
    false
}

fn has_empty_object_schema(schema: &Value) -> bool {
    has_empty_object_schema_inner(schema, 0)
}

fn has_empty_object_schema_inner(schema: &Value, depth: usize) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    if is_empty_object_schema(schema) {
        return true;
    }
    match schema {
        Value::Object(map) => {
            if let Some(Value::Object(props)) = map.get("properties")
                && props
                    .values()
                    .any(|v| has_empty_object_schema_inner(v, depth + 1))
            {
                return true;
            }
            if let Some(items) = map.get("items")
                && has_empty_object_schema_inner(items, depth + 1)
            {
                return true;
            }
            for key in ["anyOf", "oneOf", "allOf"] {
                if let Some(Value::Array(arr)) = map.get(key)
                    && arr
                        .iter()
                        .any(|v| has_empty_object_schema_inner(v, depth + 1))
                {
                    return true;
                }
            }
            false
        }
        Value::Array(arr) => arr
            .iter()
            .any(|v| has_empty_object_schema_inner(v, depth + 1)),
        _ => false,
    }
}

/// Strips JSON Schema keywords that Google's Gemini `functionDeclarations.parameters` validator
/// rejects (`$schema`, `additionalProperties`, `default`, `$id`, `$defs`, `title`, `const`),
/// resolves local `#/$defs/...` and `#/definitions/...` `$ref` pointers, and converts
/// `type: ["<T>", "null"]` unions into OpenAPI 3.0 `type: "<T>", nullable: true`.
fn sanitize_gemini_schema(schema: &Value) -> Value {
    let mut defs = serde_json::Map::new();
    if let Some(obj) = schema.as_object() {
        for key in ["$defs", "definitions"] {
            if let Some(map) = obj.get(key).and_then(Value::as_object) {
                for (k, v) in map {
                    defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    let mut active_refs = Vec::new();
    sanitize_gemini_schema_inner(schema, &defs, 0, &mut active_refs)
}

fn sanitize_gemini_schema_inner<'a>(
    schema: &'a Value,
    defs: &'a serde_json::Map<String, Value>,
    depth: usize,
    active_refs: &mut Vec<&'a str>,
) -> Value {
    match schema {
        Value::Object(_) if depth >= MAX_SCHEMA_DEPTH => json!({}),
        Value::Array(_) if depth >= MAX_SCHEMA_DEPTH => json!([]),
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str)
                && let Some(def_name) = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"))
                && let Some(target) = defs.get(def_name)
            {
                if active_refs.contains(&def_name) {
                    let mut fallback = serde_json::Map::new();
                    fallback.insert("type".into(), json!("object"));
                    if let Some(desc) = map.get("description") {
                        fallback.insert("description".into(), desc.clone());
                    }
                    return Value::Object(fallback);
                }
                active_refs.push(def_name);
                let mut resolved =
                    sanitize_gemini_schema_inner(target, defs, depth + 1, active_refs);
                active_refs.pop();
                // Preserve sibling annotations like `description` alongside `$ref`.
                if let Value::Object(ref mut res_map) = resolved
                    && let Some(desc) = map.get("description")
                    && !res_map.contains_key("description")
                {
                    res_map.insert("description".into(), desc.clone());
                }
                return resolved;
            }
            let mut clean = serde_json::Map::new();
            for (k, v) in map {
                if k == "properties"
                    && let Value::Object(props) = v
                {
                    // Inside `properties`, keys are user-defined tool parameter names (e.g.
                    // `title`, `default`, `const`) and must never be stripped as schema keywords.
                    let mut clean_props = serde_json::Map::new();
                    for (prop_name, prop_schema) in props {
                        clean_props.insert(
                            prop_name.clone(),
                            sanitize_gemini_schema_inner(prop_schema, defs, depth + 1, active_refs),
                        );
                    }
                    clean.insert(k.clone(), Value::Object(clean_props));
                    continue;
                }
                if k == "type"
                    && let Value::Array(arr) = v
                {
                    let types: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
                    let has_null = types.contains(&"null");
                    if let Some(&primary) = types.iter().find(|&&t| t != "null") {
                        clean.insert("type".into(), Value::String(primary.to_string()));
                    }
                    if has_null {
                        clean.insert("nullable".into(), Value::Bool(true));
                    }
                    continue;
                }
                if k == "const" {
                    // Convert JSON Schema `const` to single-value `enum` supported by Gemini v1beta.
                    if !clean.contains_key("enum") {
                        clean.insert("enum".into(), Value::Array(vec![v.clone()]));
                    }
                    continue;
                }
                if matches!(
                    k.as_str(),
                    "$schema"
                        | "$id"
                        | "$defs"
                        | "$ref"
                        | "definitions"
                        | "additionalProperties"
                        | "default"
                        | "title"
                        | "oneOf"
                        | "allOf"
                        | "not"
                        | "exclusiveMinimum"
                        | "exclusiveMaximum"
                        | "multipleOf"
                        | "examples"
                        | "patternProperties"
                        | "minProperties"
                        | "maxProperties"
                        | "uniqueItems"
                ) {
                    continue;
                }
                clean.insert(
                    k.clone(),
                    sanitize_gemini_schema_inner(v, defs, depth + 1, active_refs),
                );
            }
            // Gemini `v1beta` OpenAPI Schema requires `type: "string"` whenever `enum` is present
            // (e.g. typeless JSON Schema `{"const": "fast"}` or `{"enum": ["a", "b"]}`).
            if !clean.contains_key("type")
                && clean
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty() && arr.iter().all(Value::is_string))
            {
                clean.insert("type".into(), json!("string"));
            }
            Value::Object(clean)
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|item| sanitize_gemini_schema_inner(item, defs, depth + 1, active_refs))
                .collect(),
        ),
        other => other.clone(),
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiSseChunk<'a> {
    #[serde(default)]
    error: Option<Value>,
    #[serde(default, borrow)]
    prompt_feedback: Option<GeminiPromptFeedback<'a>>,
    #[serde(default, borrow)]
    candidates: Option<Vec<GeminiCandidate<'a>>>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPromptFeedback<'a> {
    #[serde(default, borrow)]
    block_reason: Option<std::borrow::Cow<'a, str>>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiCandidate<'a> {
    #[serde(default, borrow)]
    content: Option<GeminiContent<'a>>,
    #[serde(default, borrow)]
    finish_reason: Option<std::borrow::Cow<'a, str>>,
}

#[derive(serde::Deserialize)]
struct GeminiContent<'a> {
    #[serde(default, borrow)]
    parts: Option<Vec<GeminiPart<'a>>>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPart<'a> {
    #[serde(default, borrow)]
    text: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default, borrow)]
    thought_signature: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    function_call: Option<GeminiFunctionCall<'a>>,
}

#[derive(serde::Deserialize)]
struct GeminiFunctionCall<'a> {
    #[serde(default, borrow)]
    id: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    name: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsageMetadata {
    #[serde(default)]
    prompt_token_count: Option<u64>,
    #[serde(default)]
    candidates_token_count: Option<u64>,
    #[serde(default)]
    thoughts_token_count: Option<u64>,
    #[serde(default)]
    total_token_count: Option<u64>,
    #[serde(default)]
    cached_content_token_count: Option<u64>,
}

fn consume_gemini_sse_value(
    v: &Value,
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
) -> anyhow::Result<bool> {
    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let code = err["code"].as_u64();
        let status = err["status"].as_str().unwrap_or("");
        let msg = err["message"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        match (code, status.is_empty()) {
            (Some(c), false) => bail!("Gemini stream error (status {c} {status}): {msg}"),
            (Some(c), true) => bail!("Gemini stream error (status {c}): {msg}"),
            (None, false) => bail!("Gemini stream error ({status}): {msg}"),
            (None, true) => bail!("Gemini stream error: {msg}"),
        }
    }

    let candidates = v.get("candidates").and_then(Value::as_array);
    if candidates.is_none_or(Vec::is_empty)
        && let Some(block_reason) = v
            .pointer("/promptFeedback/blockReason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        bail!("Gemini blocked prompt: {block_reason}");
    }

    if let Some(candidate) = candidates.and_then(|c| c.first()) {
        if let Some(parts) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                let fc = part.get("functionCall").filter(|f| f.is_object());
                if let Some(sig) = part
                    .get("thoughtSignature")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    && (calls.is_empty() || (fc.is_some() && reply.reasoning_signature.is_none()))
                {
                    reply.reasoning_signature = Some(sig.to_string());
                }
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        reply.reasoning.push_str(t);
                    }
                } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                    reply.content.push_str(t);
                }
                if let Some(fc) = fc
                    && calls.len() < super::MAX_STREAM_TOOL_CALLS
                {
                    let name = fc
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !name.is_empty() {
                        let id = fc
                            .get("id")
                            .and_then(|id_v| {
                                id_v.as_str()
                                    .map(str::to_string)
                                    .or_else(|| id_v.as_i64().map(|n| n.to_string()))
                                    .or_else(|| id_v.as_u64().map(|n| n.to_string()))
                            })
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| super::next_synthetic_call_id("gemini_call"));
                        let arguments = fc
                            .get("args")
                            .filter(|a| !a.is_null())
                            .map(Value::to_string)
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
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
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

    if let Some(usage) = v.get("usageMetadata").filter(|u| u.is_object()) {
        let u64_field = |k: &str| {
            usage.get(k).and_then(|val| {
                val.as_u64()
                    .or_else(|| val.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64))
            })
        };
        let prompt = u64_field("promptTokenCount").unwrap_or(0);
        let candidates_tok = u64_field("candidatesTokenCount").unwrap_or(0);
        let thoughts = u64_field("thoughtsTokenCount").unwrap_or(0);
        let total = u64_field("totalTokenCount").unwrap_or(0);
        let completion_sum = candidates_tok.saturating_add(thoughts);
        let completion = if completion_sum > 0 {
            completion_sum
        } else {
            total.saturating_sub(prompt)
        };
        let cached = u64_field("cachedContentTokenCount").unwrap_or(0);
        if thoughts > 0 {
            reply.reasoning_tokens = thoughts;
        }
        update_usage_with_cache(reply, prompt, completion, cached, 0);
    }
    Ok(true)
}

/// Consumes one SSE event block emitted by Google Gemini `:streamGenerateContent?alt=sse`.
pub fn consume_gemini_sse(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
) -> anyhow::Result<()> {
    super::for_each_sse_json_payload(raw, |payload| {
        let Ok(chunk) = serde_json::from_str::<GeminiSseChunk<'_>>(payload) else {
            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                return Ok(false);
            };
            return consume_gemini_sse_value(&v, reply, calls);
        };
        if let Some(err) = chunk.error.as_ref().filter(|v| !v.is_null()) {
            let code = err["code"].as_u64();
            let status = err["status"].as_str().unwrap_or("");
            let msg = err["message"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| err.to_string());
            match (code, status.is_empty()) {
                (Some(c), false) => bail!("Gemini stream error (status {c} {status}): {msg}"),
                (Some(c), true) => bail!("Gemini stream error (status {c}): {msg}"),
                (None, false) => bail!("Gemini stream error ({status}): {msg}"),
                (None, true) => bail!("Gemini stream error: {msg}"),
            }
        }

        let candidates_empty = chunk.candidates.as_ref().is_none_or(Vec::is_empty);
        if candidates_empty
            && let Some(block_reason) = chunk
                .prompt_feedback
                .as_ref()
                .and_then(|pf| pf.block_reason.as_deref())
                .filter(|s| !s.is_empty())
        {
            bail!("Gemini blocked prompt: {block_reason}");
        }

        if let Some(candidate) = chunk.candidates.as_ref().and_then(|c| c.first()) {
            if let Some(parts) = candidate.content.as_ref().and_then(|c| c.parts.as_ref()) {
                for part in parts {
                    let has_fc = part.function_call.is_some();
                    if let Some(sig) = part
                        .thought_signature
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        && (calls.is_empty() || (has_fc && reply.reasoning_signature.is_none()))
                    {
                        // Preserve the first `functionCall`'s `thoughtSignature` so neither
                        // subsequent `functionCall` parts nor trailing non-FC parts overwrite it.
                        reply.reasoning_signature = Some(sig.to_string());
                    }
                    if part.thought == Some(true) {
                        if let Some(t) = part.text.as_deref() {
                            reply.reasoning.push_str(t);
                        }
                    } else if let Some(t) = part.text.as_deref() {
                        reply.content.push_str(t);
                    }
                    if let Some(fc) = part.function_call.as_ref()
                        && calls.len() < super::MAX_STREAM_TOOL_CALLS
                    {
                        let name = fc.name.as_deref().unwrap_or("").to_string();
                        if !name.is_empty() {
                            let id = fc
                                .id
                                .as_deref()
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| super::next_synthetic_call_id("gemini_call"));
                            let arguments = fc
                                .args
                                .as_ref()
                                .filter(|v| !v.is_null())
                                .map(Value::to_string)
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
            if let Some(reason) = candidate
                .finish_reason
                .as_deref()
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

        if let Some(usage) = chunk.usage_metadata.as_ref() {
            let prompt = usage.prompt_token_count.unwrap_or(0);
            let candidates = usage.candidates_token_count.unwrap_or(0);
            let thoughts = usage.thoughts_token_count.unwrap_or(0);
            let total = usage.total_token_count.unwrap_or(0);
            let completion_sum = candidates.saturating_add(thoughts);
            let completion = if completion_sum > 0 {
                completion_sum
            } else {
                total.saturating_sub(prompt)
            };
            let cached = usage.cached_content_token_count.unwrap_or(0);
            if thoughts > 0 {
                reply.reasoning_tokens = thoughts;
            }
            update_usage_with_cache(reply, prompt, completion, cached, 0);
        }
        Ok(true)
    })
}

