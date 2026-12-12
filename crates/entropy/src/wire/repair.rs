//! Local-model deterministic JSON tool-argument repair (structural + schema-aware)
//! and `<tool_call>` text fallback extraction.

use serde_json::{Map, Value};

use crate::engine::ToolCall;

/// Maximum nested unclosed `{`/`[` delimiters repaired automatically when unambiguous.
const MAX_UNCLOSED_DELIMITERS: usize = 4;

/// Finds the JSON Schema object describing `tool_name`'s parameters inside an OpenAI/Anthropic/flat
/// tool definition list.
pub fn find_tool_parameters_schema<'a>(tools: &'a [Value], tool_name: &str) -> Option<&'a Value> {
    for tool in tools {
        let (name, schema) = if let Some(func) = tool.get("function").and_then(Value::as_object) {
            (
                func.get("name").and_then(Value::as_str),
                func.get("parameters"),
            )
        } else {
            (
                tool.get("name").and_then(Value::as_str),
                tool.get("parameters").or_else(|| tool.get("input_schema")),
            )
        };
        if name == Some(tool_name) {
            return schema.filter(|v| v.is_object());
        }
    }
    None
}

/// Best-effort deterministic repair for slightly malformed JSON tool arguments emitted by local models
/// (markdown code fences, double-encoded JSON strings, raw control newlines/tabs inside string
/// literals, trailing commas, or unambiguous unclosed trailing braces/brackets).
///
/// Returns valid JSON untouched and only returns a repaired string when it parses as a JSON object.
pub fn repair_tool_arguments(raw: &str) -> String {
    repair_tool_arguments_with_schema(raw, None)
}

/// Schema-aware variant of [`repair_tool_arguments`].
///
/// In addition to structural JSON repair, when `schema` is provided:
/// - Coerces obvious stringified primitives (`"true"`/`"false"` → `bool`, `"42"`/`"42.0"` →
///   integer/number), lossless whole-number floats (`1.0` → `1` for `integer` fields), and
///   stringified JSON arrays/objects (`"[...]"` / `"{...}"`) strictly when the parameter's JSON
///   Schema expects that type (and does not accept `string`).
/// - For tools with a single required `string` parameter, coerces a bare JSON string argument
///   (e.g. `"src/lib.rs"`) into `{"<param>": "..."}` when unambiguous and safe.
///
/// Never invents missing required fields, never strips unknown fields, and leaves unrepairable
/// payloads untouched so downstream validation errors stay accurate.
pub fn repair_tool_arguments_with_schema(raw: &str, schema: Option<&Value>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }

    let (mut val, structurally_changed) = match serde_json::from_str::<Value>(trimmed) {
        Ok(v) if v.is_object() => (v, false),
        _ => match repair_json_object_value(trimmed, schema) {
            Some(v) => (v, true),
            None => return raw.to_string(),
        },
    };

    let coerced = schema.is_some_and(|s| coerce_value_to_schema(&mut val, s));
    if structurally_changed || coerced {
        val.to_string()
    } else {
        trimmed.to_string()
    }
}

fn repair_json_object_value(trimmed: &str, schema: Option<&Value>) -> Option<Value> {
    let mut candidate = strip_code_fences(trimmed);
    if let Ok(v) = serde_json::from_str::<Value>(&candidate)
        && v.is_object()
    {
        return Some(v);
    }

    // Unwrap double-encoded JSON strings (up to 2 layers), e.g. `"{\"path\":\"src/lib.rs\"}"`.
    let mut unwrapped_bare_string: Option<String> = None;
    for _ in 0..2 {
        let Ok(Value::String(inner)) = serde_json::from_str::<Value>(&candidate) else {
            break;
        };
        let inner_trimmed = inner.trim().to_string();
        if let Ok(v) = serde_json::from_str::<Value>(&inner_trimmed)
            && v.is_object()
        {
            return Some(v);
        }
        // Keep the first unwrapped string in case it's a bare string argument for a
        // single-required-string-parameter tool (and not a malformed JSON object/array).
        if unwrapped_bare_string.is_none() {
            unwrapped_bare_string = Some(inner);
        }
        candidate = inner_trimmed;
    }

    // Escape raw newlines/CR/tabs inside JSON string literals and remove trailing commas.
    let escaped = escape_control_chars_in_json_strings(&candidate);
    if let Ok(v) = serde_json::from_str::<Value>(&escaped)
        && v.is_object()
    {
        return Some(v);
    }
    let no_trailing = strip_trailing_commas(&escaped);
    if let Ok(v) = serde_json::from_str::<Value>(&no_trailing)
        && v.is_object()
    {
        return Some(v);
    }

    // Repair minor unambiguous unclosed trailing braces/brackets (e.g. missing `}` or `]}`).
    if let Some(closed) = repair_unclosed_delimiters(&no_trailing)
        && let Ok(v) = serde_json::from_str::<Value>(&closed)
        && v.is_object()
    {
        return Some(v);
    }

    // Bare JSON string coercion for single-required-string-parameter tools:
    // e.g. `"src/lib.rs"` -> `{"path": "src/lib.rs"}` for `read`.
    if let (Some(bare), Some(schema)) = (unwrapped_bare_string, schema)
        && let Some(obj) = coerce_bare_string_to_object(bare, schema)
    {
        return Some(obj);
    }

    None
}

fn coerce_bare_string_to_object(bare: String, schema: &Value) -> Option<Value> {
    let trimmed = bare.trim();
    // Never treat an empty string or broken JSON object/array fragment as a literal parameter value.
    if trimmed.is_empty() || trimmed.starts_with('{') || trimmed.starts_with('[') {
        return None;
    }
    let required = schema.get("required")?.as_array()?;
    if required.len() != 1 {
        return None;
    }
    let param_name = required[0].as_str()?;
    let prop_schema = schema.get("properties")?.get(param_name)?;
    if !schema_accepts_type(prop_schema, "string") || schema_accepts_non_string(prop_schema) {
        return None;
    }
    if let Some(allowed) = prop_schema.get("enum").and_then(Value::as_array)
        && !allowed.iter().any(|v| v.as_str() == Some(bare.as_str()))
    {
        return None;
    }
    let mut map = Map::new();
    map.insert(param_name.to_string(), Value::String(bare));
    Some(Value::Object(map))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedPrimitive {
    Bool,
    Integer,
    Number,
}

fn coerce_value_to_schema(value: &mut Value, schema: &Value) -> bool {
    match value {
        Value::Object(map) => {
            let Some(props) = schema.get("properties").and_then(Value::as_object) else {
                return false;
            };
            let mut changed = false;
            for (key, val) in map.iter_mut() {
                if let Some(prop_schema) = props.get(key)
                    && coerce_value_to_schema(val, prop_schema)
                {
                    changed = true;
                }
            }
            changed
        }
        Value::Array(items) => {
            let Some(item_schema) = schema.get("items") else {
                return false;
            };
            let mut changed = false;
            for item in items.iter_mut() {
                if coerce_value_to_schema(item, item_schema) {
                    changed = true;
                }
            }
            changed
        }
        Value::Number(n) => {
            // Coerce lossless whole-number floats (e.g. `1.0`, `50.0`) emitted by local models when
            // the schema strictly expects an `integer` (not `number`).
            if expected_primitive_type(schema) == Some(ExpectedPrimitive::Integer)
                && n.is_f64()
                && let Some(i) = n.as_f64().and_then(exact_f64_to_i64)
            {
                *value = Value::Number(i.into());
                true
            } else {
                false
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return false;
            }
            // Coerce stringified JSON arrays/objects (e.g. `"edits": "[{...}]"`) strictly when the
            // schema expects `array`/`object` and does not accept `string`.
            if !schema_accepts_type(schema, "string") {
                let expects_array = schema_accepts_type(schema, "array");
                let expects_object = schema_accepts_type(schema, "object");
                if expects_array && !expects_object && trimmed.starts_with('[') {
                    let parsed = serde_json::from_str::<Value>(trimmed).ok().or_else(|| {
                        let cleaned = strip_trailing_commas(&escape_control_chars_in_json_strings(trimmed));
                        serde_json::from_str::<Value>(&cleaned).ok()
                    });
                    if let Some(mut arr @ Value::Array(_)) = parsed {
                        coerce_value_to_schema(&mut arr, schema);
                        *value = arr;
                        return true;
                    }
                } else if expects_object
                    && !expects_array
                    && trimmed.starts_with('{')
                    && let Some(mut obj @ Value::Object(_)) =
                        repair_json_object_value(trimmed, Some(schema))
                {
                    coerce_value_to_schema(&mut obj, schema);
                    *value = obj;
                    return true;
                }
            }
            let Some(expected) = expected_primitive_type(schema) else {
                return false;
            };
            match expected {
                ExpectedPrimitive::Bool => {
                    if trimmed.eq_ignore_ascii_case("true") {
                        *value = Value::Bool(true);
                        true
                    } else if trimmed.eq_ignore_ascii_case("false") {
                        *value = Value::Bool(false);
                        true
                    } else {
                        false
                    }
                }
                ExpectedPrimitive::Integer => {
                    if let Ok(n) = trimmed.parse::<i64>() {
                        *value = Value::Number(n.into());
                        true
                    } else if let Ok(n) = trimmed.parse::<u64>() {
                        *value = Value::Number(n.into());
                        true
                    } else if let Ok(f) = trimmed.parse::<f64>()
                        && let Some(i) = exact_f64_to_i64(f)
                    {
                        *value = Value::Number(i.into());
                        true
                    } else {
                        false
                    }
                }
                ExpectedPrimitive::Number => {
                    if let Ok(n) = trimmed.parse::<i64>() {
                        *value = Value::Number(n.into());
                        true
                    } else if let Ok(n) = trimmed.parse::<u64>() {
                        *value = Value::Number(n.into());
                        true
                    } else if let Ok(f) = trimmed.parse::<f64>()
                        && f.is_finite()
                        && let Some(num) = serde_json::Number::from_f64(f)
                    {
                        *value = Value::Number(num);
                        true
                    } else {
                        false
                    }
                }
            }
        }
        _ => false,
    }
}

/// Converts a finite whole-number `f64` within the exact IEEE-754 integer range (`±2^53`) to `i64`.
fn exact_f64_to_i64(f: f64) -> Option<i64> {
    const MAX_SAFE_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    if f.is_finite() && f.fract() == 0.0 && (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&f) {
        Some(f as i64)
    } else {
        None
    }
}

fn expected_primitive_type(schema: &Value) -> Option<ExpectedPrimitive> {
    if schema_accepts_type(schema, "string") {
        return None;
    }
    let expects_bool = schema_accepts_type(schema, "boolean");
    let expects_int = schema_accepts_type(schema, "integer");
    let expects_num = schema_accepts_type(schema, "number");
    // Ambiguous union of bool + numeric: do not guess.
    if expects_bool && (expects_int || expects_num) {
        return None;
    }
    if expects_bool {
        Some(ExpectedPrimitive::Bool)
    } else if expects_num {
        Some(ExpectedPrimitive::Number)
    } else if expects_int {
        Some(ExpectedPrimitive::Integer)
    } else {
        None
    }
}

fn schema_accepts_type(schema: &Value, target: &str) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) if t == target => return true,
        Some(Value::Array(arr)) if arr.iter().any(|v| v.as_str() == Some(target)) => return true,
        _ => {}
    }
    for combiner in ["anyOf", "oneOf"] {
        if let Some(variants) = schema.get(combiner).and_then(Value::as_array)
            && variants.iter().any(|v| schema_accepts_type(v, target))
        {
            return true;
        }
    }
    false
}

fn schema_accepts_non_string(schema: &Value) -> bool {
    ["boolean", "integer", "number", "object", "array"]
        .iter()
        .any(|t| schema_accepts_type(schema, t))
}

fn strip_code_fences(s: &str) -> String {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("```") {
        let body = rest.split_once('\n').map_or(rest, |(_, after)| after);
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
            } else if (ch as u32) < 0x20 {
                out.push_str(&format!("\\u{:04x}", ch as u32));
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

/// Appends missing closing `}` / `]` delimiters when an object payload is cleanly terminated
/// outside a string literal and only lacks up to [`MAX_UNCLOSED_DELIMITERS`] trailing closers.
fn repair_unclosed_delimiters(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' if stack.pop() != Some(ch) => return None,
            _ => {}
        }
    }
    if in_string || stack.is_empty() || stack.len() > MAX_UNCLOSED_DELIMITERS {
        return None;
    }
    let trimmed_no_ws = trimmed.trim_end();
    // Do NOT synthesize closers after a dangling comma inside an open array (e.g. a truncated
    // multi-hunk `edit(edits=[{...},`), which would silently apply an incomplete edit list.
    if trimmed_no_ws.ends_with(',') && stack.contains(&']') {
        return None;
    }
    // Strip a dangling trailing comma before appending closing delimiters (e.g. `{"path":"a.rs",`).
    let mut out = trimmed_no_ws.trim_end_matches(',').to_string();
    while let Some(closer) = stack.pop() {
        out.push(closer);
    }
    Some(out)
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

    let fenced_ranges = find_markdown_fence_ranges(content);
    let inline_code_ranges = find_inline_code_span_ranges(content, &fenced_ranges);
    let in_code = |byte_pos: usize| -> bool {
        fenced_ranges
            .iter()
            .chain(inline_code_ranges.iter())
            .any(|&(s, e)| byte_pos >= s && byte_pos < e)
    };

    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(content.len());
    let mut cursor = 0usize;

    while let Some(rel_start) = content[cursor..].find(OPEN) {
        let start = cursor + rel_start;
        if in_code(start) {
            let body_start = start + OPEN.len();
            cleaned.push_str(&content[cursor..body_start]);
            cursor = body_start;
            continue;
        }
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
                let schema = find_tool_parameters_schema(allowed_tools, name);
                let args = match v.get("arguments").or_else(|| v.get("parameters")) {
                    Some(Value::Object(_)) => {
                        let raw_obj = v
                            .get("arguments")
                            .or_else(|| v.get("parameters"))
                            .unwrap()
                            .to_string();
                        repair_tool_arguments_with_schema(&raw_obj, schema)
                    }
                    Some(Value::String(s)) => {
                        // Try structural repair first; if `s` is a bare string argument (not JSON),
                        // serialize as JSON string so schema-aware bare-string coercion can apply.
                        let repaired = repair_tool_arguments_with_schema(s, schema);
                        if serde_json::from_str::<Value>(&repaired).is_ok_and(|v| v.is_object()) {
                            repaired
                        } else {
                            let quoted = Value::String(s.clone()).to_string();
                            let coerced = repair_tool_arguments_with_schema(&quoted, schema);
                            if serde_json::from_str::<Value>(&coerced).is_ok_and(|v| v.is_object()) {
                                coerced
                            } else {
                                repaired
                            }
                        }
                    }
                    _ => "{}".to_string(),
                };
                Some((name.to_string(), args))
            });

        if let Some((name, arguments)) = parsed_call {
            cleaned.push_str(&content[cursor..start]);
            let id = super::next_synthetic_call_id("call_text");
            calls.push(ToolCall {
                id,
                name,
                arguments,
            });
            cursor = body_end + CLOSE.len();
        } else if content[body_start..body_end].contains(OPEN) {
            // An unclosed prose `<tool_call>` preceded a real `<tool_call>...</tool_call>` block:
            // preserve the prose mention and resume scanning from the nested opening tag.
            cleaned.push_str(&content[cursor..body_start]);
            cursor = body_start;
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

/// Finds byte ranges `[start, end)` of CommonMark inline backtick code spans (single and
/// multi-backtick) outside of `fenced_ranges` so inline examples like
/// `` `<tool_call>{...}</tool_call>` `` are never parsed as live tool invocations.
fn find_inline_code_span_ranges(content: &str, fenced_ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let bytes = content.as_bytes();
    let len = bytes.len();
    let mut ranges = Vec::new();
    let mut i = 0usize;

    let fence_end_at = |pos: usize| -> Option<usize> {
        fenced_ranges
            .iter()
            .find(|&&(s, e)| pos >= s && pos < e)
            .map(|&(_, e)| e)
    };

    while i < len {
        if let Some(end) = fence_end_at(i) {
            i = end;
            continue;
        }
        if bytes[i] != b'`' {
            i += 1;
            continue;
        }
        let open_start = i;
        while i < len && bytes[i] == b'`' {
            i += 1;
        }
        let tick_count = i - open_start;
        let mut scan = i;
        let mut closed = None;
        while scan < len {
            if fence_end_at(scan).is_some() {
                break;
            }
            if bytes[scan] == b'`' {
                let close_start = scan;
                while scan < len && bytes[scan] == b'`' {
                    scan += 1;
                }
                if scan - close_start == tick_count {
                    closed = Some(scan);
                    break;
                }
            } else {
                scan += 1;
            }
        }
        if let Some(close_end) = closed {
            ranges.push((open_start, close_end));
            i = close_end;
        }
    }
    ranges
}

/// Returns `(start_byte, end_byte)` spans of fenced markdown code blocks (` ``` ` / `~~~`)
/// so quoted tool-call examples in documentation or reviews are never executed as live tool calls.
fn find_markdown_fence_ranges(content: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut fence_start: Option<(usize, char, usize)> = None;
    let mut offset = 0usize;
    for raw_line in content.split_inclusive('\n') {
        let line_len = raw_line.len();
        let trimmed = raw_line.trim_start();
        let first_char = trimmed.chars().next();
        if matches!(first_char, Some('`' | '~')) {
            let ch = first_char.unwrap();
            let count = trimmed.chars().take_while(|&c| c == ch).count();
            if count >= 3 {
                match fence_start {
                    None => {
                        fence_start = Some((offset, ch, count));
                    }
                    Some((start, open_ch, open_count))
                        if open_ch == ch
                            && count >= open_count
                            && trimmed[count..].trim().is_empty() =>
                    {
                        ranges.push((start, offset + line_len));
                        fence_start = None;
                    }
                    _ => {}
                }
            }
        }
        offset += line_len;
    }
    if let Some((start, _, _)) = fence_start {
        ranges.push((start, content.len()));
    }
    ranges
}
