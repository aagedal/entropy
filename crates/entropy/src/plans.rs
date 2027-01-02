//! Plan files: the only writes allowed in Plan mode.
//!
//! Plans live per project root at `.entropy/plans/<name>/` as `overview.md` plus optional part
//! files (e.g. `01-storage.md`). The existing `write` / `edit` tools accept these paths in Plan
//! mode (no extra tool schema, so the tool list stays byte-identical across Plan ↔ Build), and
//! the path resolver confines every Plan-mode write to them after symlink resolution.

use serde_json::Value;
use std::path::{Component, Path};

/// Workspace-relative directory holding plan folders.
pub const PLANS_DIR: &str = ".entropy/plans";

/// Longest accepted plan name / part file name, in bytes.
const MAX_NAME_LEN: usize = 64;

fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Returns `(plan_name, file_name)` when `rel` (relative to the project root, no `..`) is exactly
/// `.entropy/plans/<plan_name>/<file_name>.md` with slug-safe names.
pub fn plan_file_parts(rel: &Path) -> Option<(String, String)> {
    let mut parts = Vec::with_capacity(4);
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => parts.push(s.to_str()?),
            Component::CurDir => {}
            _ => return None,
        }
    }
    let [dot_entropy, plans, name, file] = parts.as_slice() else {
        return None;
    };
    (*dot_entropy == ".entropy"
        && *plans == "plans"
        && is_safe_name(name)
        && is_safe_name(file)
        && file.len() > 3
        && file.ends_with(".md"))
    .then(|| (name.to_string(), file.to_string()))
}

/// Workspace-relative plan directory (`.entropy/plans/<name>/`) for a raw `write`/`edit` path
/// argument, accepting relative paths and absolute paths under `main`.
fn plan_dir_for_arg(raw: &str, main: &Path) -> Option<String> {
    let path = Path::new(raw.trim());
    let rel = if path.is_absolute() {
        let normalized = crate::path_rules::lexical_normalize(path);
        normalized.strip_prefix(main).ok()?.to_path_buf()
    } else {
        path.to_path_buf()
    };
    plan_file_parts(&rel).map(|(name, _)| format!("{PLANS_DIR}/{name}/"))
}

/// Plan directories this conversation wrote successfully via `write` / `edit`, oldest first
/// (deduplicated, keeping each plan's most recent position).
pub fn written_plan_dirs(messages: &[Value], main: &Path) -> Vec<String> {
    let failed: std::collections::HashSet<&str> = messages
        .iter()
        .filter(|m| m["role"].as_str() == Some("tool"))
        .filter(|m| {
            m["content"]
                .as_str()
                .is_none_or(|c| c.trim_start().starts_with("Error"))
        })
        .filter_map(|m| m["tool_call_id"].as_str())
        .collect();
    let answered: std::collections::HashSet<&str> = messages
        .iter()
        .filter(|m| m["role"].as_str() == Some("tool"))
        .filter_map(|m| m["tool_call_id"].as_str())
        .collect();
    let mut dirs: Vec<String> = Vec::new();
    for msg in messages
        .iter()
        .filter(|m| m["role"].as_str() == Some("assistant"))
    {
        let Some(calls) = msg["tool_calls"].as_array() else {
            continue;
        };
        for call in calls {
            let name = call["function"]["name"].as_str().unwrap_or_default();
            let id = call["id"].as_str().unwrap_or_default();
            let raw_args = call["function"]["arguments"].as_str().unwrap_or_default();
            if !matches!(name, "write" | "edit")
                || !raw_args.contains(PLANS_DIR)
                || !answered.contains(id)
                || failed.contains(id)
            {
                continue;
            }
            let Some(args) = crate::wire::parse_tool_args_object(raw_args) else {
                continue;
            };
            if let Some(dir) = args["path"]
                .as_str()
                .and_then(|p| plan_dir_for_arg(p, main))
            {
                dirs.retain(|d| d != &dir);
                dirs.push(dir);
            }
        }
    }
    dirs
}

/// One-line Build-mode handoff naming the plan(s) this conversation wrote, or `None`.
///
/// Appended to the Build system prompt so a Plan → Build switch carries it in the append-only
/// `<runtime_update>` delta (the cached prefix stays intact).
pub fn handoff_line(messages: &[Value], main: &Path) -> Option<String> {
    let dirs = written_plan_dirs(messages, main);
    if dirs.is_empty() {
        return None;
    }
    let list = dirs
        .iter()
        .map(|d| format!("`{d}`"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Plan written in Plan mode: {list}; read it and implement it."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plan_file_parts_accepts_only_slug_markdown_files_two_levels_deep() {
        let ok = |p: &str| plan_file_parts(Path::new(p)).is_some();
        assert_eq!(
            plan_file_parts(Path::new(".entropy/plans/auth-flow/overview.md")),
            Some(("auth-flow".into(), "overview.md".into()))
        );
        assert!(ok("./.entropy/plans/v2_rewrite/01-storage.md"));
        for bad in [
            ".entropy/plans/overview.md",
            ".entropy/plans/a/b/overview.md",
            ".entropy/plans/../src/main.md",
            ".entropy/plans/a/../../x/overview.md",
            ".entropy/plans/.hidden/overview.md",
            ".entropy/plans/a/.gitignore",
            ".entropy/plans/a/notes.txt",
            ".entropy/plans/a/.md",
            ".entropy/plans/a b/overview.md",
            ".entropy/plans/a..b/overview.md",
            "/.entropy/plans/a/overview.md",
            ".entropy/SYSTEM.md",
            "src/.entropy/plans/a/overview.md",
            ".Entropy/plans/a/overview.md",
        ] {
            assert!(!ok(bad), "{bad} must be rejected");
        }
        assert!(!ok(&format!(
            ".entropy/plans/{}/overview.md",
            "a".repeat(65)
        )));
    }

    #[test]
    fn handoff_line_lists_successfully_written_plans_once() {
        let main = Path::new("/repo");
        let call = |id: &str, name: &str, path: &str| {
            json!({"id": id, "type": "function", "function": {"name": name,
                "arguments": json!({"path": path, "content": "x"}).to_string()}})
        };
        let messages = vec![
            json!({"role": "user", "content": "plan it"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                call("a", "write", ".entropy/plans/auth/overview.md"),
                call("b", "write", "/repo/.entropy/plans/auth/01-db.md"),
                call("c", "write", ".entropy/plans/failed/overview.md"),
                call("d", "write", "src/main.rs"),
                call("e", "read", ".entropy/plans/read-only/overview.md"),
            ]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "Wrote 1 line"}),
            json!({"role": "tool", "tool_call_id": "b", "content": "Wrote 1 line"}),
            json!({"role": "tool", "tool_call_id": "c", "content": "Error: nope"}),
            json!({"role": "tool", "tool_call_id": "d", "content": "Wrote"}),
            json!({"role": "tool", "tool_call_id": "e", "content": "x"}),
        ];
        assert_eq!(
            written_plan_dirs(&messages, main),
            vec![".entropy/plans/auth/"]
        );
        let line = handoff_line(&messages, main).unwrap();
        assert!(line.contains("`.entropy/plans/auth/`"), "{line}");
        assert!(handoff_line(&messages[..1], main).is_none());
    }
}
