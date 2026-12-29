//! Local-model deterministic JSON tool-argument repair (structural + schema-aware)
//! and `<tool_call>` text fallback extraction.

use serde_json::{Map, Value};

use crate::engine::ToolCall;

/// Maximum nested unclosed `{`/`[` delimiters repaired automatically when unambiguous.
const MAX_UNCLOSED_DELIMITERS: usize = 4;
/// Maximum JSON Schema traversal depth for coercion and type inspection.
const MAX_SCHEMA_DEPTH: usize = 24;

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

/// Parses raw tool-call JSON arguments into a JSON object, applying [`repair_tool_arguments`]
/// whenever the raw input is malformed or a non-object JSON value (such as a double-encoded JSON
/// string like `"{\"op\":\"rename\"}"`).
pub fn parse_tool_args_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(trimmed)
        .ok()
        .filter(Value::is_object)
        .or_else(|| repair_json_object_value(trimmed, None))
}

/// Coerces an already-parsed JSON object in place according to a tool's JSON Schema,
/// avoiding a redundant JSON serialize/deserialize round-trip when callers already hold a `Value`.
pub fn coerce_value_with_schema(val: &mut Value, schema: &Value) -> bool {
    coerce_value_to_schema(val, schema)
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
/// Validates that `raw` is a well-formed JSON object without building a `serde_json::Value` DOM.
pub(crate) fn is_valid_json_object(raw: &str) -> bool {
    struct JsonObjectValidator;
    impl<'de> serde::de::Visitor<'de> for JsonObjectValidator {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            while map
                .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                .is_some()
            {}
            Ok(())
        }
    }
    struct OnlyObject;
    impl<'de> serde::Deserialize<'de> for OnlyObject {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserializer.deserialize_map(JsonObjectValidator)?;
            Ok(OnlyObject)
        }
    }
    let trimmed = raw.trim();
    trimmed.starts_with('{') && serde_json::from_str::<OnlyObject>(trimmed).is_ok()
}

pub fn repair_tool_arguments_with_schema(raw: &str, schema: Option<&Value>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }

    // Zero-DOM fast path: when no schema coercion is requested and `trimmed` is already a valid
    // JSON object, validate via streaming `IgnoredAny` without allocating a `Value` tree.
    if schema.is_none() && is_valid_json_object(trimmed) {
        return trimmed.to_string();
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
    let required = schema.get("required").and_then(Value::as_array);
    let props = schema.get("properties")?.as_object()?;
    let param_name = match required.map(Vec::as_slice) {
        Some([only]) => only.as_str()?,
        Some([]) | None if props.contains_key("path") && props.contains_key("paths") => "path",
        _ => return None,
    };
    let prop_schema = props.get(param_name)?;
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
    coerce_value_to_schema_inner(value, schema, 0)
}

fn coerce_value_to_schema_inner(value: &mut Value, schema: &Value, depth: usize) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    match value {
        Value::Object(map) => {
            let Some(props) = schema.get("properties").and_then(Value::as_object) else {
                return false;
            };
            let mut changed = false;
            for (key, val) in map.iter_mut() {
                if let Some(prop_schema) = props.get(key)
                    && coerce_value_to_schema_inner(val, prop_schema, depth + 1)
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
                if coerce_value_to_schema_inner(item, item_schema, depth + 1) {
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
                        coerce_value_to_schema_inner(&mut arr, schema, depth + 1);
                        *value = arr;
                        return true;
                    }
                } else if expects_object
                    && !expects_array
                    && trimmed.starts_with('{')
                    && let Some(mut obj @ Value::Object(_)) =
                        repair_json_object_value(trimmed, Some(schema))
                {
                    coerce_value_to_schema_inner(&mut obj, schema, depth + 1);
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
    schema_accepts_type_inner(schema, target, 0)
}

fn schema_accepts_type_inner(schema: &Value, target: &str, depth: usize) -> bool {
    if depth >= MAX_SCHEMA_DEPTH {
        return false;
    }
    match schema.get("type") {
        Some(Value::String(t)) if t == target => return true,
        Some(Value::Array(arr)) if arr.iter().any(|v| v.as_str() == Some(target)) => return true,
        _ => {}
    }
    for combiner in ["anyOf", "oneOf"] {
        if let Some(variants) = schema.get(combiner).and_then(Value::as_array)
            && variants
                .iter()
                .any(|v| schema_accepts_type_inner(v, target, depth + 1))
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
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut last_copy = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                // `bytes[i] == b','` is a single-byte ASCII char, so `i` and `i + 1` are valid UTF-8 boundaries.
                out.push_str(&s[last_copy..i]);
                last_copy = i + 1;
            }
        }
        i += 1;
    }
    out.push_str(&s[last_copy..]);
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
/// Parses all Qwen3/Hermes XML function calls (`<function=name><parameter=k>v</parameter></function>`)
/// inside `raw` into `(name, repaired_json_args)` for each `name` in `allowed_names`.
fn parse_xml_function_calls(
    raw: &str,
    allowed_names: &std::collections::HashSet<&str>,
    allowed_tools: &[Value],
) -> Vec<(String, String)> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let mut parsed = Vec::new();
    let mut scan = 0usize;
    while let Some(rel_start) = raw[scan..].find(FN_OPEN) {
        let start = scan + rel_start;
        let after_eq = start + FN_OPEN.len();
        let Some(name_rel_end) = raw[after_eq..].find('>') else {
            break;
        };
        let name_end = after_eq + name_rel_end;
        let name = raw[after_eq..name_end]
            .trim()
            .trim_matches('"')
            .trim_matches('\'');
        let body_start = name_end + 1;
        let (body_end, next_scan) = match raw[body_start..].find(FN_CLOSE) {
            Some(rel) => (body_start + rel, body_start + rel + FN_CLOSE.len()),
            None => (raw.len(), raw.len()),
        };
        scan = next_scan;
        if !allowed_names.contains(name) {
            continue;
        }
        let body = &raw[body_start..body_end];

        let mut map = serde_json::Map::new();
        let mut cursor = 0usize;
        let mut param_malformed = false;
        while let Some(p_rel) = body[cursor..].find(PARAM_OPEN) {
            let p_start = cursor + p_rel + PARAM_OPEN.len();
            let Some(k_rel) = body[p_start..].find('>') else {
                param_malformed = true;
                break;
            };
            let key = body[p_start..p_start + k_rel]
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            let v_start = p_start + k_rel + 1;
            let Some(v_end_rel) = body[v_start..].find(PARAM_CLOSE) else {
                param_malformed = true;
                break;
            };
            let mut val_str = &body[v_start..v_start + v_end_rel];
            // Strip single surrounding newline commonly emitted by Qwen3 XML templates while
            // preserving internal indentation/newlines of code parameters.
            if let Some(s) = val_str
                .strip_prefix("\r\n")
                .or_else(|| val_str.strip_prefix('\n'))
            {
                val_str = s;
            }
            if let Some(s) = val_str
                .strip_suffix("\r\n")
                .or_else(|| val_str.strip_suffix('\n'))
            {
                val_str = s;
            }
            if !key.is_empty() {
                map.insert(key.to_string(), Value::String(val_str.to_string()));
            }
            cursor = v_start + v_end_rel + PARAM_CLOSE.len();
        }
        if param_malformed {
            continue;
        }

        let schema = find_tool_parameters_schema(allowed_tools, name);
        let mut obj = Value::Object(map);
        if let Some(s) = schema {
            coerce_value_to_schema(&mut obj, s);
        }
        parsed.push((name.to_string(), obj.to_string()));
    }
    parsed
}

fn parse_json_tool_call_value(
    v: &Value,
    allowed_names: &std::collections::HashSet<&str>,
    allowed_tools: &[Value],
) -> Option<(String, String)> {
    let name = v.get("name")?.as_str()?.trim();
    if !allowed_names.contains(name) {
        return None;
    }
    let schema = find_tool_parameters_schema(allowed_tools, name);
    let args = match v.get("arguments").or_else(|| v.get("parameters")) {
        Some(obj @ Value::Object(_)) => {
            if let Some(s) = schema {
                let mut cloned = obj.clone();
                coerce_value_to_schema(&mut cloned, s);
                cloned.to_string()
            } else {
                obj.to_string()
            }
        }
        Some(Value::String(s)) => {
            let repaired = repair_tool_arguments_with_schema(s, schema);
            if is_valid_json_object(&repaired) {
                repaired
            } else {
                let quoted = Value::String(s.clone()).to_string();
                let coerced = repair_tool_arguments_with_schema(&quoted, schema);
                if is_valid_json_object(&coerced) {
                    coerced
                } else {
                    repaired
                }
            }
        }
        _ => "{}".to_string(),
    };
    Some((name.to_string(), args))
}

/// Returns the visible prefix of a streaming assistant `content` buffer, holding back any
/// inline text-embedded tool-call opener (`<tool_call`, `<function=`,
/// `<|content_invoke_tool_json`, `[TOOL_CALLS]`) or trailing partial opener outside Markdown
/// code spans so raw tool markup never flashes into the transcript while streaming.
///
/// If the completed message turns out not to contain a valid tool call, the finalized
/// `HarnessEvent::Message` delivers the full text.
pub fn visible_stream_prefix(content: &str) -> &str {
    const OPENERS: &[&str] = &[
        "<tool_call",
        "<function=",
        "<|content_invoke_tool_json",
        "[TOOL_CALLS]",
    ];
    if content.is_empty() || (!content.contains('<') && !content.contains('[')) {
        return content;
    }
    // Zero-allocation fast path: skip full-buffer Markdown fence/code-span scanning unless `content`
    // actually contains one of the opener substrings or ends with a partial opener prefix.
    let max_opener_len = OPENERS.iter().map(|o| o.len()).max().unwrap_or(0);
    let has_full_opener = OPENERS.iter().any(|o| content.contains(o));
    let has_partial_tail = if has_full_opener {
        false
    } else {
        let mut tail_scan = content.len().saturating_sub(max_opener_len);
        while tail_scan > 0 && !content.is_char_boundary(tail_scan) {
            tail_scan -= 1;
        }
        content[tail_scan..].char_indices().any(|(rel, ch)| {
            if ch != '<' && ch != '[' {
                return false;
            }
            let tail = &content[tail_scan + rel..];
            OPENERS.iter().any(|o| o.starts_with(tail) && tail.len() < o.len())
        })
    };
    if !has_full_opener && !has_partial_tail {
        return content;
    }
    let fenced_ranges = find_markdown_fence_ranges(content);
    let inline_code_ranges = find_inline_code_span_ranges(content, &fenced_ranges);
    let in_code = |pos: usize| {
        fenced_ranges
            .iter()
            .chain(inline_code_ranges.iter())
            .any(|&(s, e)| pos >= s && pos < e)
    };

    let mut cut = content.len();
    for opener in OPENERS {
        let mut search_from = 0usize;
        while let Some(rel) = content[search_from..].find(opener) {
            let abs = search_from + rel;
            if !in_code(abs) {
                cut = cut.min(abs);
                break;
            }
            search_from = abs + opener.len();
        }
    }

    // Also hold back a trailing partial opener at the very end of the visible slice
    // (e.g. `<tool_c`, `<|content_inv`, `[TOOL_CA`) so it doesn't flicker before completing.
    let prefix = &content[..cut];
    let max_opener_len = OPENERS.iter().map(|o| o.len()).max().unwrap_or(0);
    let mut scan_start = prefix.len().saturating_sub(max_opener_len);
    while scan_start > 0 && !prefix.is_char_boundary(scan_start) {
        scan_start -= 1;
    }
    let mut partial_cut = cut;
    for (rel_idx, ch) in prefix[scan_start..].char_indices() {
        if ch != '<' && ch != '[' {
            continue;
        }
        let abs = scan_start + rel_idx;
        if in_code(abs) {
            continue;
        }
        let tail = &prefix[abs..];
        if OPENERS.iter().any(|o| o.starts_with(tail) && tail.len() < o.len()) {
            partial_cut = partial_cut.min(abs);
            break;
        }
    }

    &content[..partial_cut]
}

/// Extracts fallback text-embedded tool calls (`<tool_call>{...}</tool_call>`, Qwen3 XML
/// `<function=name><parameter=k>v</parameter></function>`, and Mistral `[TOOL_CALLS][...]`)
/// from assistant text when a local server fails to parse tool calls natively.
///
/// Only accepts calls whose `name` matches one of the offered `allowed_tools` and ignores
/// matches inside fenced or inline Markdown code spans so prose discussing syntax never misfires.
pub fn extract_text_tool_calls(content: &str, allowed_tools: &[Value]) -> (String, Vec<ToolCall>) {
    extract_text_tool_calls_with_truncation(content, allowed_tools, true)
}

pub(crate) fn extract_text_tool_calls_with_truncation(
    content: &str,
    allowed_tools: &[Value],
    allow_unclosed_repair: bool,
) -> (String, Vec<ToolCall>) {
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

    // 1. `<tool_call>...</tool_call>` (JSON payload OR nested Qwen3 `<function=...>...</function>`).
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

        let parse_json = || {
            let repaired_inner = repair_tool_arguments(raw_inner);
            serde_json::from_str::<Value>(&repaired_inner)
                .ok()
                .and_then(|v| parse_json_tool_call_value(&v, &allowed_names, allowed_tools))
        };
        let parsed_calls: Vec<(String, String)> = if raw_inner.starts_with('{') {
            parse_json()
                .map(|c| vec![c])
                .unwrap_or_else(|| {
                    if raw_inner.contains("<function=") {
                        parse_xml_function_calls(raw_inner, &allowed_names, allowed_tools)
                    } else {
                        Vec::new()
                    }
                })
        } else if raw_inner.contains("<function=") {
            parse_xml_function_calls(raw_inner, &allowed_names, allowed_tools)
        } else {
            parse_json().into_iter().collect()
        };

        if !parsed_calls.is_empty() {
            cleaned.push_str(&content[cursor..start]);
            for (name, arguments) in parsed_calls {
                let id = super::next_synthetic_call_id("call_text");
                calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
            cursor = body_end + CLOSE.len();
        } else if content[body_start..body_end].contains(OPEN) {
            cleaned.push_str(&content[cursor..body_start]);
            cursor = body_start;
        } else {
            cleaned.push_str(&content[cursor..body_end + CLOSE.len()]);
            cursor = body_end + CLOSE.len();
        }
    }

    if !calls.is_empty() {
        cleaned.push_str(&content[cursor..]);
        return (cleaned.trim().to_string(), calls);
    }

    // 2. Standalone Qwen3 XML `<function=name><parameter=k>v</parameter></function>` blocks.
    if content.contains("<function=") {
        const FN_OPEN: &str = "<function=";
        const FN_CLOSE: &str = "</function>";
        cleaned.clear();
        cursor = 0;
        while let Some(rel_start) = content[cursor..].find(FN_OPEN) {
            let start = cursor + rel_start;
            if in_code(start) {
                let after = start + FN_OPEN.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
                continue;
            }
            let Some(rel_end) = content[start..].find(FN_CLOSE) else {
                break;
            };
            let end = start + rel_end + FN_CLOSE.len();
            if let Some((name, arguments)) =
                parse_xml_function_calls(&content[start..end], &allowed_names, allowed_tools)
                    .into_iter()
                    .next()
            {
                cleaned.push_str(&content[cursor..start]);
                calls.push(ToolCall {
                    id: super::next_synthetic_call_id("call_text"),
                    name,
                    arguments,
                });
                cursor = end;
            } else if content[start + FN_OPEN.len()..end].contains(FN_OPEN) {
                let after = start + FN_OPEN.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
            } else {
                cleaned.push_str(&content[cursor..end]);
                cursor = end;
            }
        }
        if !calls.is_empty() {
            cleaned.push_str(&content[cursor..]);
            return (cleaned.trim().to_string(), calls);
        }
    }

    // 3. Mistral / Devstral `[TOOL_CALLS][{"name": "...", "arguments": {...}}]` blocks.
    if content.contains("[TOOL_CALLS]") {
        const MARKER: &str = "[TOOL_CALLS]";
        cleaned.clear();
        cursor = 0;
        while let Some(rel_start) = content[cursor..].find(MARKER) {
            let start = cursor + rel_start;
            if in_code(start) {
                let after = start + MARKER.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
                continue;
            }
            let json_start = start + MARKER.len();
            let rest = &content[json_start..];
            let trimmed_offset = rest.len() - rest.trim_start().len();
            let abs_json_start = json_start + trimmed_offset;
            let mut deserializer =
                serde_json::Deserializer::from_str(&content[abs_json_start..]).into_iter::<Value>();
            let parsed_ok = match deserializer.next() {
                Some(Ok(Value::Array(items))) => {
                    let mut extracted_here = Vec::new();
                    for item in &items {
                        if let Some(c) =
                            parse_json_tool_call_value(item, &allowed_names, allowed_tools)
                        {
                            extracted_here.push(c);
                        }
                    }
                    if extracted_here.is_empty() {
                        None
                    } else {
                        Some((extracted_here, abs_json_start + deserializer.byte_offset()))
                    }
                }
                Some(Ok(val @ Value::Object(_))) => {
                    parse_json_tool_call_value(&val, &allowed_names, allowed_tools).map(|c| {
                        (vec![c], abs_json_start + deserializer.byte_offset())
                    })
                }
                _ => None,
            };
            if let Some((batch, end)) = parsed_ok {
                cleaned.push_str(&content[cursor..start]);
                for (name, arguments) in batch {
                    calls.push(ToolCall {
                        id: super::next_synthetic_call_id("call_text"),
                        name,
                        arguments,
                    });
                }
                cursor = end;
            } else {
                let after = start + MARKER.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
            }
        }
        if !calls.is_empty() {
            cleaned.push_str(&content[cursor..]);
            return (cleaned.trim().to_string(), calls);
        }
    }

    // 4. Inkling 2 `<|content_invoke_tool_json|>{...}<|content_invoke_tool_json_end|>` blocks.
    if content.contains("<|content_invoke_tool_json|>") {
        const OPEN_INK: &str = "<|content_invoke_tool_json|>";
        const CLOSE_INK: &str = "<|content_invoke_tool_json_end|>";
        cleaned.clear();
        cursor = 0;
        while let Some(rel_start) = content[cursor..].find(OPEN_INK) {
            let start = cursor + rel_start;
            if in_code(start) {
                let after = start + OPEN_INK.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
                continue;
            }
            let body_start = start + OPEN_INK.len();
            let next_open_rel = content[body_start..].find(OPEN_INK);
            let paired_end = content[body_start..]
                .find(CLOSE_INK)
                .filter(|&end| next_open_rel.is_none_or(|open| end < open));
            let (raw_inner, end_pos) = if let Some(rel_end) = paired_end {
                (
                    content[body_start..body_start + rel_end].trim(),
                    body_start + rel_end + CLOSE_INK.len(),
                )
            } else {
                // Fallback when closing sentinel was omitted: parse a single JSON object (falling
                // back to `repair_tool_arguments` on malformed trailing commas / unescaped newlines).
                let rest = &content[body_start..];
                let ws_skip = rest.len() - rest.trim_start().len();
                let abs_json_start = body_start + ws_skip;
                let mut de = serde_json::Deserializer::from_str(&content[abs_json_start..])
                    .into_iter::<Value>();
                match de.next() {
                    Some(Ok(val @ Value::Object(_))) => {
                        let end = abs_json_start + de.byte_offset();
                        if let Some((name, arguments)) =
                            parse_json_tool_call_value(&val, &allowed_names, allowed_tools)
                        {
                            cleaned.push_str(&content[cursor..start]);
                            calls.push(ToolCall {
                                id: super::next_synthetic_call_id("call_text"),
                                name,
                                arguments,
                            });
                            cursor = end;
                            continue;
                        }
                        let after = start + OPEN_INK.len();
                        cleaned.push_str(&content[cursor..after]);
                        cursor = after;
                        continue;
                    }
                    _ => {
                        // Do not synthesize closing braces onto a truncated/prematurely-closed
                        // stream (`allow_unclosed_repair == false`), so a cut-off Inkling tool call
                        // cannot execute with missing required fields.
                        if allow_unclosed_repair {
                            // Try repairing up to the next opener or end of content.
                            let next_open = content[abs_json_start..]
                                .find(OPEN_INK)
                                .map(|r| abs_json_start + r)
                                .unwrap_or(content.len());
                            let candidate = content[abs_json_start..next_open].trim();
                            let repaired = repair_tool_arguments(candidate);
                            if let Ok(val @ Value::Object(_)) =
                                serde_json::from_str::<Value>(&repaired)
                                && let Some((name, arguments)) =
                                    parse_json_tool_call_value(&val, &allowed_names, allowed_tools)
                            {
                                cleaned.push_str(&content[cursor..start]);
                                calls.push(ToolCall {
                                    id: super::next_synthetic_call_id("call_text"),
                                    name,
                                    arguments,
                                });
                                cursor = next_open;
                                continue;
                            }
                        }
                        let after = start + OPEN_INK.len();
                        cleaned.push_str(&content[cursor..after]);
                        cursor = after;
                        continue;
                    }
                }
            };
            let repaired_inner = repair_tool_arguments(raw_inner);
            let parsed_call = serde_json::from_str::<Value>(&repaired_inner)
                .ok()
                .and_then(|v| parse_json_tool_call_value(&v, &allowed_names, allowed_tools));
            if let Some((name, arguments)) = parsed_call {
                cleaned.push_str(&content[cursor..start]);
                calls.push(ToolCall {
                    id: super::next_synthetic_call_id("call_text"),
                    name,
                    arguments,
                });
                cursor = end_pos;
            } else {
                // Step past only the opener so a stray opener in prose never swallows a later valid block.
                let after = start + OPEN_INK.len();
                cleaned.push_str(&content[cursor..after]);
                cursor = after;
            }
        }
        if !calls.is_empty() {
            cleaned.push_str(&content[cursor..]);
            return (cleaned.trim().to_string(), calls);
        }
    }

    (content.to_string(), Vec::new())
}

/// Finds byte ranges `[start, end)` of CommonMark inline backtick code spans (single and
/// multi-backtick) outside of `fenced_ranges` in guaranteed O(L) time so inline examples like
/// `` `<tool_call>{...}</tool_call>` `` are never parsed as live tool invocations.
pub(crate) fn find_inline_code_span_ranges(
    content: &str,
    fenced_ranges: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let bytes = content.as_bytes();
    let len = bytes.len();
    let mut ranges = Vec::new();
    let mut i = 0usize;
    let mut fence_idx = 0usize;
    // Track backtick run lengths that already failed to find a closing run before the next fence
    // (or EOF), cleared whenever we cross a fenced block so scanning stays strictly O(L).
    let mut failed_lengths = std::collections::HashSet::new();

    while i < len {
        while fence_idx < fenced_ranges.len() && fenced_ranges[fence_idx].1 <= i {
            fence_idx += 1;
            failed_lengths.clear();
        }
        if fence_idx < fenced_ranges.len() && i >= fenced_ranges[fence_idx].0 {
            i = fenced_ranges[fence_idx].1;
            fence_idx += 1;
            failed_lengths.clear();
            continue;
        }
        let seg_end = if fence_idx < fenced_ranges.len() {
            fenced_ranges[fence_idx].0
        } else {
            len
        };
        if bytes[i] == b'\n' {
            failed_lengths.clear();
            i += 1;
            continue;
        }
        if bytes[i] != b'`' {
            i += 1;
            continue;
        }
        let open_start = i;
        while i < seg_end && bytes[i] == b'`' {
            i += 1;
        }
        let tick_count = i - open_start;
        if failed_lengths.contains(&tick_count) {
            continue;
        }
        // Bound inline code spans to the current line so a stray unmatched backtick in prose
        // never crosses `\n` into a subsequent `<tool_call>` block containing backticks.
        let mut scan = i;
        let mut closed = None;
        while scan < seg_end && bytes[scan] != b'\n' {
            if bytes[scan] == b'`' {
                let close_start = scan;
                while scan < seg_end && bytes[scan] == b'`' {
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
        } else {
            failed_lengths.insert(tick_count);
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
        let leading_spaces = raw_line.bytes().take_while(|&b| b == b' ').count();
        let trimmed = if leading_spaces <= 3 {
            &raw_line[leading_spaces..]
        } else {
            ""
        };
        let first_char = trimmed.chars().next();
        if matches!(first_char, Some('`' | '~')) {
            let ch = first_char.unwrap();
            let count = trimmed.chars().take_while(|&c| c == ch).count();
            if count >= 3 {
                match fence_start {
                    None if ch == '~' || !trimmed[count..].contains('`') => {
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

#[cfg(test)]
mod stream_holdback_tests {
    use super::*;

    #[test]
    fn visible_stream_prefix_holds_back_tool_openers_outside_code_spans() {
        assert_eq!(visible_stream_prefix("Checking files now."), "Checking files now.");
        assert_eq!(
            visible_stream_prefix("Checking files <tool_call>{\"name\":\"read\"}"),
            "Checking files "
        );
        assert_eq!(
            visible_stream_prefix("Checking <tool_ca"),
            "Checking "
        );
        assert_eq!(
            visible_stream_prefix("Checking <|content_invoke_tool_json|>{\"name\":\"read\"}"),
            "Checking "
        );
        // Inside inline code spans, tool opener examples remain visible.
        let code = "Example: `<tool_call>` syntax";
        assert_eq!(visible_stream_prefix(code), code);
    }

    #[test]
    fn visible_stream_prefix_handles_multibyte_utf8_near_tail_without_panicking() {
        // Construct strings whose byte length minus max_opener_len (26) lands strictly inside
        // multi-byte UTF-8 characters (`—`, `🚀`, CJK) while containing `<` or `[`.
        for pad in 0..8 {
            let prefix = format!("{}[note] {}—🚀日本語", "a".repeat(pad), "—".repeat(4));
            let s1 = format!("{prefix} tail text");
            assert_eq!(visible_stream_prefix(&s1), s1);
            let s2 = format!("{prefix} <tool_ca");
            assert_eq!(visible_stream_prefix(&s2), format!("{prefix} "));
        }
    }

    #[test]
    fn xml_function_call_rejects_unclosed_parameter_instead_of_partial_args() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "limit": { "type": "integer" }
                    }
                }
            }
        })];
        let truncated = "<tool_call><function=read><parameter=path>foo.rs</parameter><parameter=limit>50</function></tool_call>";
        let (_cleaned, calls) = extract_text_tool_calls(truncated, &tools);
        assert!(
            calls.is_empty(),
            "unclosed <parameter> must not execute with partial arguments: {calls:?}"
        );

        let crlf_valid = "<tool_call><function=read><parameter=path>\r\nfoo.rs\r\n</parameter><parameter=limit>\r\n50\r\n</parameter></function></tool_call>";
        let (_cleaned, calls) = extract_text_tool_calls(crlf_valid, &tools);
        assert_eq!(calls.len(), 1);
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["path"], "foo.rs");
        assert_eq!(parsed["limit"], 50);
    }
}
