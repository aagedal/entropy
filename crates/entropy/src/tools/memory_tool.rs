//! Opt-in structured project memory tool (`memory`) for `.entropy/MEMORY.md`.
//!
//! Lets autonomous `/goal` and swarm sessions read, add, or remove durable project lessons
//! while enforcing [`crate::prompt::MAX_MEMORY_CHARS`], symlink containment, and path rules.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::path_rules::PathBoundaryRules;
use crate::prompt::{
    MAX_MEMORY_CHARS, PROJECT_MEMORY_FILE, append_project_memory, parse_memory_notes,
    project_memory_path, remove_project_memory_note_at,
};
use super::{OutputCallback, ReplayPolicy, ToolProvider};

/// Opt-in [`ToolProvider`] managing durable project memory in `.entropy/MEMORY.md`.
#[derive(Clone)]
pub struct MemoryToolProvider {
    workspace_root: PathBuf,
    path_rules: PathBoundaryRules,
    writable: bool,
}

impl MemoryToolProvider {
    pub fn new(workspace_root: PathBuf, path_rules: PathBoundaryRules, writable: bool) -> Self {
        Self {
            workspace_root,
            path_rules,
            writable,
        }
    }

    fn is_memory_hidden(&self) -> bool {
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());
        let mem_path = project_memory_path(&canon_root);
        self.path_rules.is_hidden(&mem_path, &[canon_root])
    }

    fn is_memory_write_protected(&self) -> bool {
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());
        let mem_path = project_memory_path(&canon_root);
        self.path_rules
            .matching_write_protected_rule(&mem_path, &[canon_root])
            .is_some()
    }
}

impl ToolProvider for MemoryToolProvider {
    fn definitions(&self) -> Vec<Value> {
        let ops = if self.writable {
            json!(["read", "add", "remove"])
        } else {
            json!(["read"])
        };
        let mut props = serde_json::Map::new();
        props.insert("op".into(), json!({ "type": "string", "enum": ops }));
        if self.writable {
            props.insert("note".into(), json!({ "type": "string", "description": "Concise bullet for add" }));
            props.insert("index".into(), json!({ "type": "integer", "description": "1-based index for remove" }));
        }
        vec![json!({
            "type": "function",
            "function": {
                "name": "memory",
                "description": "Read or update durable project lessons in `.entropy/MEMORY.md` (capped at 3000 chars).",
                "parameters": {
                    "type": "object",
                    "properties": Value::Object(props),
                    "required": ["op"]
                }
            }
        })]
    }

    fn handles(&self, name: &str) -> bool {
        name == "memory"
    }

    fn needs_approval(&self, _name: &str, policy: crate::engine::ApprovalPolicy) -> bool {
        policy == crate::engine::ApprovalPolicy::Everything
    }

    fn needs_approval_for_args(
        &self,
        name: &str,
        arguments: &str,
        policy: crate::engine::ApprovalPolicy,
    ) -> bool {
        policy == crate::engine::ApprovalPolicy::Everything
            && super::replay_policy_for_args(name, arguments) == ReplayPolicy::Unsafe
    }

    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Unsafe
    }

    fn replay_policy_for_args(&self, name: &str, arguments: &str) -> ReplayPolicy {
        super::replay_policy_for_args(name, arguments)
    }

    fn run(
        &self,
        _name: &str,
        arguments: &str,
        _cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let raw_args = arguments.to_string();
        let defs = self.definitions();
        let root = self.workspace_root.clone();
        let path_rules = self.path_rules.clone();
        let writable = self.writable;
        let hidden = self.is_memory_hidden();
        let write_protected = self.is_memory_write_protected();
        Box::pin(async move {
            if hidden {
                return format!("Error: `{PROJECT_MEMORY_FILE}` is blocked by a hidden path rule.");
            }
            let schema = crate::wire::find_tool_parameters_schema(&defs, "memory");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if raw_args.trim().is_empty() { "{}" } else { &raw_args },
                schema,
            );
            let args: Value = match serde_json::from_str(&repaired) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => return "Error: `memory` expects a JSON object with `op`.".into(),
            };
            let op = args
                .get("op")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "read".into());

            match op.as_str() {
                "read" | "list" => {
                    let raw = tokio::task::spawn_blocking(move || {
                        let roots = [root.clone()];
                        crate::prompt::load_project_memory_unclipped_with_rules(
                            &root,
                            &path_rules,
                            &roots,
                        )
                    })
                    .await
                    .ok()
                    .flatten();
                    match raw {
                        Some(body) => {
                            let notes = parse_memory_notes(&body);
                            if notes.is_empty() {
                                format!("{PROJECT_MEMORY_FILE} is empty.")
                            } else {
                                let mut out = format!(
                                    "{PROJECT_MEMORY_FILE} ({}/{MAX_MEMORY_CHARS} chars):\n",
                                    body.chars().count()
                                );
                                for (i, note) in notes.iter().enumerate() {
                                    out.push_str(&format!("{}. {note}\n", i + 1));
                                }
                                out.trim_end().to_string()
                            }
                        }
                        None => format!("{PROJECT_MEMORY_FILE} has no notes yet."),
                    }
                }
                "add" => {
                    if !writable {
                        return "Error: writing project memory is disabled in read-only mode.".into();
                    }
                    if write_protected {
                        return format!(
                            "Error: `{PROJECT_MEMORY_FILE}` is blocked by a write-protected path rule."
                        );
                    }
                    let Some(note) = args
                        .get("note")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                    else {
                        return "Error: `memory(op=\"add\")` requires a non-empty `note`.".into();
                    };
                    match tokio::task::spawn_blocking(move || append_project_memory(&root, &note))
                        .await
                    {
                        Ok(Ok((_, true))) => format!("Added note to `{PROJECT_MEMORY_FILE}`."),
                        Ok(Ok((_, false))) => {
                            format!("Note already exists in `{PROJECT_MEMORY_FILE}` (unchanged).")
                        }
                        Ok(Err(e)) => format!("Error: {e}"),
                        Err(e) => format!("Error: memory task failed: {e}"),
                    }
                }
                "remove" => {
                    if !writable {
                        return "Error: modifying project memory is disabled in read-only mode."
                            .into();
                    }
                    if write_protected {
                        return format!(
                            "Error: `{PROJECT_MEMORY_FILE}` is blocked by a write-protected path rule."
                        );
                    }
                    let Some(idx_1) = args
                        .get("index")
                        .and_then(Value::as_u64)
                        .filter(|&n| n >= 1)
                    else {
                        return "Error: `memory(op=\"remove\")` requires 1-based `index`.".into();
                    };
                    let Ok(idx0) = usize::try_from(idx_1 - 1) else {
                        return format!(
                            "Error: no note at index {idx_1} in `{PROJECT_MEMORY_FILE}`."
                        );
                    };
                    match tokio::task::spawn_blocking(move || {
                        remove_project_memory_note_at(&root, idx0)
                    })
                    .await
                    {
                        Ok(Ok(true)) => {
                            format!("Removed note #{idx_1} from `{PROJECT_MEMORY_FILE}`.")
                        }
                        Ok(Ok(false)) => {
                            format!("Error: no note at index {idx_1} in `{PROJECT_MEMORY_FILE}`.")
                        }
                        Ok(Err(e)) => format!("Error: {e}"),
                        Err(e) => format!("Error: memory task failed: {e}"),
                    }
                }
                other => format!(
                    "Error: unsupported `memory` op `{other}` (use read, add, or remove)."
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn memory_tool_reads_adds_dedups_removes_and_respects_readonly() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-memory-tool-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let (_tx, rx) = watch::channel(false);

        let prov = MemoryToolProvider::new(dir.clone(), PathBoundaryRules::default(), true);
        assert_eq!(
            prov.replay_policy_for_args("memory", r#"{"op":"read"}"#),
            ReplayPolicy::Safe
        );
        assert_eq!(
            prov.replay_policy_for_args("memory", r#"{"op":"add","note":"x"}"#),
            ReplayPolicy::Unsafe
        );
        assert!(!prov.needs_approval_for_args(
            "memory",
            r#"{"op":"read"}"#,
            crate::engine::ApprovalPolicy::Everything
        ));
        assert!(prov.needs_approval_for_args(
            "memory",
            r#"{"op":"add","note":"x"}"#,
            crate::engine::ApprovalPolicy::Everything
        ));
        let empty = prov.run("memory", r#"{"op":"read"}"#, rx.clone(), None).await;
        assert!(empty.contains("no notes yet"), "{empty}");

        let added = prov
            .run(
                "memory",
                r#"{"op":"add","note":"Use cargo test --workspace"}"#,
                rx.clone(),
                None,
            )
            .await;
        assert!(added.contains("Added note"), "{added}");

        let dup = prov
            .run(
                "memory",
                r#"{"op":"add","note":"use cargo test --workspace"}"#,
                rx.clone(),
                None,
            )
            .await;
        assert!(dup.contains("already exists"), "{dup}");

        let read = prov.run("memory", r#"{"op":"read"}"#, rx.clone(), None).await;
        assert!(read.contains("1. Use cargo test --workspace"), "{read}");

        let removed = prov
            .run("memory", r#"{"op":"remove","index":1}"#, rx.clone(), None)
            .await;
        assert!(removed.contains("Removed note #1"), "{removed}");

        let ro = MemoryToolProvider::new(dir.clone(), PathBoundaryRules::default(), false);
        let blocked = ro
            .run("memory", r#"{"op":"add","note":"blocked"}"#, rx, None)
            .await;
        assert!(blocked.contains("disabled in read-only"), "{blocked}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
