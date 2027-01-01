//! Schema-derived, value-free diagnostics for tool-call arguments.
//!
//! Runs after [`super::repair_tool_arguments_with_schema`] (which never invents required
//! fields) and turns JSON Schema mismatches into one short, actionable line such as
//! ``edit: missing required `path`; `op` must be one of a|b; remove unknown field `foo` ``.
//! Only schema facts and property names are reported; argument values are never echoed.

use serde_json::Value;

/// Maximum nesting depth inspected (top-level fields plus `edits[i]`-style item objects).
const MAX_DEPTH: usize = 3;
/// Maximum issues listed per category so the message stays one short line.
const MAX_LISTED: usize = 3;
/// Maximum characters of a model-supplied (unknown) property name shown back.
const MAX_NAME_CHARS: usize = 32;
/// Maximum characters of an enum choice list.
const MAX_ENUM_CHARS: usize = 120;

/// Mismatches between a tool call's arguments and the tool's JSON Schema.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ArgDiagnostics {
    /// Required fields that are absent or `null` (dotted path, e.g. `edits[0].new_string`).
    pub missing: Vec<String>,
    /// `(field, allowed choices)` for string values outside a schema `enum`.
    pub bad_enum: Vec<(String, Vec<String>)>,
    /// `(field, expected JSON type)` for values of the wrong type.
    pub wrong_type: Vec<(String, String)>,
    /// Properties not declared in the schema (names sanitized and clipped).
    pub unknown: Vec<String>,
    /// A top-level required field is missing (nested item requirements only annotate, since
    /// handlers may accept alternate item shapes such as hashline `edits` in replace mode).
    top_level_missing: bool,
}

impl ArgDiagnostics {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty()
            && self.bad_enum.is_empty()
            && self.wrong_type.is_empty()
            && self.unknown.is_empty()
    }

    /// `true` when a top-level required field is absent; every tool would reject such a call, so
    /// callers may fail fast with [`Self::message`].
    pub fn has_missing_required(&self) -> bool {
        self.top_level_missing
    }

    /// One-line summary prefixed with `tool`, or `None` when the arguments match the schema.
    pub fn message(&self, tool: &str) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut parts: Vec<String> = Vec::new();
        if !self.missing.is_empty() {
            parts.push(format!("missing required {}", backtick_list(&self.missing)));
        }
        for (field, choices) in self.bad_enum.iter().take(MAX_LISTED) {
            let mut list = choices.join("|");
            if list.chars().count() > MAX_ENUM_CHARS {
                list = list.chars().take(MAX_ENUM_CHARS).collect::<String>() + "…";
            }
            parts.push(format!("`{field}` must be one of {list}"));
        }
        for (field, ty) in self.wrong_type.iter().take(MAX_LISTED) {
            parts.push(format!("`{field}` must be {ty}"));
        }
        if !self.unknown.is_empty() {
            let noun = if self.unknown.len() == 1 {
                "field"
            } else {
                "fields"
            };
            parts.push(format!(
                "remove unknown {noun} {}",
                backtick_list(&self.unknown)
            ));
        }
        Some(format!("{tool}: {}", parts.join("; ")))
    }
}

fn backtick_list(items: &[String]) -> String {
    let mut out = items
        .iter()
        .take(MAX_LISTED)
        .map(|s| format!("`{s}`"))
        .collect::<Vec<_>>()
        .join(", ");
    if items.len() > MAX_LISTED {
        out.push_str(&format!(" (+{} more)", items.len() - MAX_LISTED));
    }
    out
}

/// Checks `args` against the tool parameter `schema` (required fields, `enum`, simple `type`,
/// and undeclared properties). Schemas without `properties` produce no diagnostics.
pub fn diagnose_tool_arguments(args: &Value, schema: &Value) -> ArgDiagnostics {
    let mut diag = ArgDiagnostics::default();
    check_object(args, schema, "", 0, &mut diag);
    diag
}

fn join_path(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_string()
    } else {
        format!("{prefix}.{key}")
    }
}

fn sanitize_name(name: &str) -> String {
    let mut out: String = name
        .chars()
        .filter(|c| !c.is_control() && *c != '`')
        .take(MAX_NAME_CHARS)
        .collect();
    if name.chars().count() > MAX_NAME_CHARS {
        out.push('…');
    }
    out
}

fn check_object(
    value: &Value,
    schema: &Value,
    prefix: &str,
    depth: usize,
    diag: &mut ArgDiagnostics,
) {
    let (Some(map), Some(props)) = (
        value.as_object(),
        schema.get("properties").and_then(Value::as_object),
    ) else {
        return;
    };
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if map.get(key).is_none_or(Value::is_null) {
                diag.top_level_missing |= depth == 0;
                diag.missing.push(join_path(prefix, key));
            }
        }
    }
    for (key, val) in map {
        let Some(prop) = props.get(key) else {
            diag.unknown.push(join_path(prefix, &sanitize_name(key)));
            continue;
        };
        if val.is_null() {
            continue;
        }
        check_value(val, prop, &join_path(prefix, key), depth, diag);
    }
}

fn check_value(val: &Value, prop: &Value, path: &str, depth: usize, diag: &mut ArgDiagnostics) {
    if let Some(expected) = prop.get("type").and_then(Value::as_str)
        && !matches_type(val, expected)
    {
        diag.wrong_type
            .push((path.to_string(), expected_label(expected).to_string()));
        return;
    }
    if let (Some(s), Some(choices)) = (val.as_str(), prop.get("enum").and_then(Value::as_array))
        && !choices.iter().any(|c| c.as_str() == Some(s))
    {
        let names = choices
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        diag.bad_enum.push((path.to_string(), names));
        return;
    }
    if depth + 1 >= MAX_DEPTH {
        return;
    }
    match val {
        Value::Object(_) => check_object(val, prop, path, depth + 1, diag),
        Value::Array(items) => {
            if let Some(item_schema) = prop.get("items") {
                for (i, item) in items.iter().enumerate() {
                    let item_path = format!("{path}[{i}]");
                    if item.is_object() {
                        check_object(item, item_schema, &item_path, depth + 1, diag);
                    } else {
                        check_value(item, item_schema, &item_path, depth + 1, diag);
                    }
                }
            }
        }
        _ => {}
    }
}

fn matches_type(val: &Value, expected: &str) -> bool {
    match expected {
        "string" => val.is_string(),
        "integer" => val.is_i64() || val.is_u64(),
        "number" => val.is_number(),
        "boolean" => val.is_boolean(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => true,
    }
}

fn expected_label(expected: &str) -> &str {
    match expected {
        "string" => "a string",
        "integer" => "an integer",
        "number" => "a number",
        "boolean" => "a boolean",
        "array" => "an array",
        "object" => "an object",
        other => other,
    }
}

/// Short `unknown tool` error listing the offered tool names, e.g.
/// ``there is no tool called `foo`; available: read, grep, bash``.
pub fn unknown_tool_message(name: &str, offered: &[&str]) -> String {
    let shown = sanitize_name(name);
    if offered.is_empty() {
        return format!("there is no tool called `{shown}` (no tools are available)");
    }
    const MAX_NAMES: usize = 24;
    let mut list = offered
        .iter()
        .take(MAX_NAMES)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    if offered.len() > MAX_NAMES {
        list.push_str(&format!(", … (+{} more)", offered.len() - MAX_NAMES));
    }
    format!("there is no tool called `{shown}`; available: {list}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn edit_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "mode": { "type": "string", "enum": ["replace", "append"] },
                "count": { "type": "integer" },
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "old": { "type": "string" }, "new": { "type": "string" } },
                        "required": ["old", "new"]
                    }
                }
            },
            "required": ["path"]
        })
    }

    #[test]
    fn reports_missing_enum_type_and_unknown_without_values() {
        let args = json!({
            "mode": "SECRET_MODE_VALUE",
            "count": "SECRET_COUNT",
            "foo": "SECRET_FOO_VALUE",
            "edits": [{ "old": "a" }]
        });
        let diag = diagnose_tool_arguments(&args, &edit_schema());
        let msg = diag.message("edit").unwrap();
        assert!(diag.has_missing_required());
        assert!(
            msg.starts_with("edit: missing required `path`, `edits[0].new`"),
            "{msg}"
        );
        assert!(
            msg.contains("`mode` must be one of replace|append"),
            "{msg}"
        );
        assert!(msg.contains("`count` must be an integer"), "{msg}");
        assert!(msg.contains("remove unknown field `foo`"), "{msg}");
        assert!(
            !msg.contains("SECRET"),
            "values must never be echoed: {msg}"
        );

        // Nested item requirements alone never fail fast.
        let nested =
            diagnose_tool_arguments(&json!({ "path": "a", "edits": [{}] }), &edit_schema());
        assert!(!nested.has_missing_required(), "{nested:?}");
        assert!(nested.message("edit").unwrap().contains("`edits[0].old`"));
    }

    #[test]
    fn valid_arguments_and_null_optionals_produce_no_message() {
        let args = json!({ "path": "a.rs", "mode": "append", "count": 2, "edits": null });
        let diag = diagnose_tool_arguments(&args, &edit_schema());
        assert!(diag.is_empty(), "{diag:?}");
        assert_eq!(diag.message("edit"), None);
    }

    #[test]
    fn unknown_names_are_sanitized_and_clipped() {
        let long = format!("`x`\n{}", "y".repeat(80));
        let args = json!({ "path": "a", long: 1 });
        let msg = diagnose_tool_arguments(&args, &edit_schema())
            .message("edit")
            .unwrap();
        assert!(!msg.contains('\n') && msg.contains('…'), "{msg}");
        assert!(msg.chars().count() < 80, "{msg}");
    }

    #[test]
    fn unknown_tool_message_lists_offered_names() {
        assert_eq!(
            unknown_tool_message("nope", &["read", "bash"]),
            "there is no tool called `nope`; available: read, bash"
        );
    }
}
