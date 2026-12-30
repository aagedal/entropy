//! Pure utility helpers for path canonicalization, parsing, formatting, and config mutation.

use std::path::{Path, PathBuf};

use entropy::{ApprovalPolicy, Chat, EntropyConfig};
use serde_json::Value;

use super::{MAX_SUBAGENT_STEP_OUTPUT_BYTES, SubagentStep};

/// Canonicalizes a workspace path and strips Windows verbatim `\\?\` prefixes (for standard
/// local drive paths) so `/cd .`, `project_id_for_path`, and UI headers match `current_dir()`.
pub(crate) fn canonicalize_workspace_path(path: &Path) -> std::io::Result<PathBuf> {
    let canon = std::fs::canonicalize(path)?;
    #[cfg(windows)]
    {
        if let Some(s) = canon.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                return Ok(PathBuf::from(format!(r"\\{rest}")));
            }
            if let Some(rest) = s.strip_prefix(r"\\?\")
                && rest.len() < 260
            {
                return Ok(PathBuf::from(rest));
            }
        }
    }
    Ok(canon)
}

/// Parses a human-friendly context window size (`"32k"`, `"128k"`, `"1m"`, `"65536"`, `"131_072"`).
pub fn parse_context_window_arg(raw: &str) -> Option<u64> {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|&c| c != '_' && c != ',')
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    if let Some(m_str) = cleaned.strip_suffix('m') {
        let m: f64 = m_str.trim().parse().ok()?;
        if !m.is_finite() || m <= 0.0 || m > 128.0 {
            return None;
        }
        let tokens = (m * 1_048_576.0).round() as u64;
        return (tokens > 0).then_some(tokens);
    }
    if let Some(k_str) = cleaned.strip_suffix('k') {
        let k: f64 = k_str.trim().parse().ok()?;
        if !k.is_finite() || k <= 0.0 || k > 131_072.0 {
            return None;
        }
        let tokens = (k * 1_024.0).round() as u64;
        return (tokens > 0).then_some(tokens);
    }
    cleaned.parse::<u64>().ok().filter(|&n| n > 0)
}

/// Formats a duration in milliseconds compactly (`320ms`, `4.2s`, `1m 12s`).
pub fn fmt_duration_ms(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 59_950 {
        // Below 59.95s so one-decimal rounding never prints `60.0s` instead of `1m 00s`.
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let total_secs = (ms / 1_000).max(60);
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins}m {secs:02}s")
    }
}

pub(super) fn extract_user_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub(super) fn extract_subagent_steps_from_chat(child: &Chat) -> (String, Vec<SubagentStep>, Option<String>) {
    let mut prompt = String::new();
    let mut steps: Vec<SubagentStep> = Vec::new();
    let mut result: Option<String> = None;

    for msg in &child.messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                if prompt.is_empty() {
                    prompt = extract_user_text(&msg["content"]);
                }
            }
            "assistant" => {
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for c in calls {
                        let step_id = c["id"].as_str().unwrap_or("").to_string();
                        let name = c["function"]["name"].as_str().unwrap_or("tool");
                        let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                        let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
                        let verb = match name {
                            "read" => "Read",
                            "glob" | "grep" => "Search",
                            other => other,
                        }
                        .to_string();
                        let subject = args["path"]
                            .as_str()
                            .or_else(|| args["pattern"].as_str())
                            .unwrap_or("")
                            .to_string();
                        steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "done".into(),
                            output: String::new(),
                        });
                    }
                }
                if let Some(text) = msg["content"].as_str()
                    && !text.trim().is_empty()
                {
                    result = Some(text.trim().to_string());
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let content = msg["content"].as_str().unwrap_or("");
                if let Some(step) = steps.iter_mut().find(|s| s.step_id == call_id) {
                    step.status = if content.starts_with("Error:") {
                        "failed"
                    } else {
                        "done"
                    }
                    .into();
                    step.output = entropy::clip(content, MAX_SUBAGENT_STEP_OUTPUT_BYTES);
                }
            }
            _ => {}
        }
    }

    (prompt, steps, result)
}


/// Safely loads an existing `config.toml` (refusing to clobber malformed TOML), applies `mutate`,
/// and saves it atomically back to `path`, preserving comments and formatting of untouched keys.
pub(crate) fn mutate_global_config_file(
    path: &Path,
    mutate: impl FnOnce(&mut EntropyConfig),
) -> Result<(), String> {
    if path.exists() {
        EntropyConfig::load_file(path).map_err(|e| format!("existing config couldn't be parsed ({e:#})"))?;
    }
    EntropyConfig::edit_file(path, |cfg| {
        mutate(cfg);
        Ok(())
    })
    .map_err(|e| format!("{e:#}"))
}

pub fn approval_label(policy: ApprovalPolicy) -> &'static str {
    policy.short_label()
}

/// Updates a cumulative streaming buffer in O(1), bumping `rev` on any change and `epoch` only
/// when the buffer shrinks, clears, or diverges at its old boundary.
pub(super) fn update_streaming_field(buf: &mut String, rev: &mut u64, epoch: &mut u64, next: String) {
    let old_len = buf.len();
    let new_len = next.len();
    if new_len == old_len {
        if new_len == 0 {
            return;
        }
        let unchanged = if new_len <= 128 {
            buf.as_bytes() == next.as_bytes()
        } else {
            let mid = new_len / 2;
            let tail = new_len - 32;
            buf.as_bytes()[..32] == next.as_bytes()[..32]
                && buf.as_bytes()[mid - 16..mid + 16] == next.as_bytes()[mid - 16..mid + 16]
                && buf.as_bytes()[tail..] == next.as_bytes()[tail..]
        };
        if unchanged {
            return;
        }
        *buf = next;
        *epoch = epoch.wrapping_add(1);
        *rev = rev.wrapping_add(1);
        return;
    }
    if new_len > old_len && old_len > 0 {
        let check_start = old_len.saturating_sub(32);
        let is_append = buf.as_bytes()[check_start..old_len] == next.as_bytes()[check_start..old_len]
            && buf.as_bytes()[..old_len.min(32)] == next.as_bytes()[..old_len.min(32)];
        *buf = next;
        if !is_append {
            *epoch = epoch.wrapping_add(1);
        }
        *rev = rev.wrapping_add(1);
        return;
    }
    // Shrunk, cleared, or started fresh from empty.
    *buf = next;
    *epoch = epoch.wrapping_add(1);
    *rev = rev.wrapping_add(1);
}

pub(super) fn rewrite_profile_references(cfg: &mut EntropyConfig, old_name: &str, new_name: &str) {
    if cfg.modes.plan_profile.as_deref() == Some(old_name) {
        cfg.modes.plan_profile = Some(new_name.to_string());
    }
    if cfg.modes.build_profile.as_deref() == Some(old_name) {
        cfg.modes.build_profile = Some(new_name.to_string());
    }
    if cfg.subagent.profile.as_deref() == Some(old_name) {
        cfg.subagent.profile = Some(new_name.to_string());
    }
    if cfg.oracle.profile.as_deref() == Some(old_name) {
        cfg.oracle.profile = Some(new_name.to_string());
    }
}

/// Splits a stdio MCP command line into `(command, args)`, respecting single/double quotes.
///
/// Backslash only escapes a quote character (and, outside quotes, whitespace), so Windows paths
/// such as `C:\tools\mcp.exe` or `"C:\Program Files\node.exe"` keep their separators. Explicit
/// empty arguments (`""` / `''`) are preserved; an empty command is rejected.
pub(crate) fn parse_mcp_command_line(raw: &str) -> Option<(String, Vec<String>)> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = raw.trim().chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some(q) => {
                if ch == '\\' && chars.peek() == Some(&q) {
                    cur.push(q);
                    chars.next();
                } else if ch == q {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch == '\\'
                    && let Some(next) = chars.next_if(|&n| n == '"' || n == '\'' || n.is_whitespace())
                {
                    cur.push(next);
                    in_token = true;
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_token = true;
                } else if ch.is_whitespace() {
                    if in_token {
                        parts.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        parts.push(cur);
    }
    let mut iter = parts.into_iter();
    let cmd = iter.next().filter(|c| !c.is_empty())?;
    Some((cmd, iter.collect()))
}

pub fn truncate_inline(s: &str, max_cols: usize) -> String {
    crate::ui::format::truncate_inline_display(s, max_cols)
}
