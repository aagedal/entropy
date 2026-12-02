//! Local-model deterministic JSON tool-argument repair and `<tool_call>` text fallback extraction.

use serde_json::Value;

use crate::engine::ToolCall;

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

