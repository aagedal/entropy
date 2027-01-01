//! Interrupted-edit recovery: content fingerprints recorded for `write` / `edit` / `apply_patch`
//! calls before they execute, so a call cut off by process termination can be reconciled on
//! resume as *applied*, *not applied*, or *changed otherwise* instead of the generic "may have
//! partially executed".
//!
//! Records hold no file content, only `len:fnv1a64` fingerprints of the pre-call state and (when it
//! can be computed up front: `write`, `apply_patch`) the intended post-call state. `edit` uses the
//! forgiving matcher at execution time, so only its pre-call state is recorded.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Fingerprint of a file that does not exist.
const ABSENT: &str = "absent";
/// Files larger than this are not fingerprinted (the call falls back to the generic receipt).
const MAX_FINGERPRINT_BYTES: u64 = 16 * 1024 * 1024;

/// Pre-execution record for one mutating call (keyed by tool-call id in [`crate::chat::Chat`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingEdit {
    pub targets: Vec<EditTarget>,
}

/// One file a pending call is about to change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditTarget {
    /// The path as the model named it (for display).
    pub path: String,
    /// Resolved absolute path that was fingerprinted.
    pub abs: PathBuf,
    /// Fingerprint before the call ran.
    pub before: String,
    /// Intended fingerprint after the call, when computable before execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Stable fingerprint of file content.
pub fn fingerprint_bytes(bytes: &[u8]) -> String {
    format!("{}:{:016x}", bytes.len(), fnv1a64(bytes))
}

/// Reads `path` and returns `(fingerprint, content)`; `None` when it cannot be read reliably.
fn read_state(path: &Path) -> Option<(String, Option<Vec<u8>>)> {
    match std::fs::metadata(path) {
        Ok(meta) if !meta.is_file() || meta.len() > MAX_FINGERPRINT_BYTES => return None,
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Some((ABSENT.to_string(), None));
        }
        Err(_) => return None,
    }
    let bytes = std::fs::read(path).ok()?;
    Some((fingerprint_bytes(&bytes), Some(bytes)))
}

/// Current fingerprint of `path`, or `None` when unreadable / too large.
pub fn fingerprint_path(path: &Path) -> Option<String> {
    read_state(path).map(|(fp, _)| fp)
}

fn resolve(raw: &str, root: &Path) -> Option<PathBuf> {
    let raw = raw.trim();
    if raw.is_empty() || raw.starts_with('~') {
        return None;
    }
    let p = Path::new(raw);
    Some(if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    })
}

fn target(
    raw: &str,
    root: &Path,
    after: impl FnOnce(Option<&[u8]>) -> Option<String>,
) -> Option<EditTarget> {
    let abs = resolve(raw, root)?;
    let (before, bytes) = read_state(&abs)?;
    let after = after(bytes.as_deref());
    Some(EditTarget {
        path: raw.trim().to_string(),
        abs,
        before,
        after,
    })
}

/// Builds the pre-execution record for a `write` / `edit` / `apply_patch` call whose relative
/// paths resolve against `root`. Returns `None` for other tools, dry runs, unparseable arguments,
/// or any target that cannot be fingerprinted (the generic receipt is used then).
pub fn record_for_call(name: &str, raw_args: &str, root: &Path) -> Option<PendingEdit> {
    let args = crate::wire::parse_tool_args_object(raw_args)?;
    let str_arg = |k: &str| args.get(k).and_then(Value::as_str);
    let targets = match name {
        "write" => {
            let content = str_arg("content")?;
            let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
            vec![target(str_arg("path")?, root, |before| {
                let mut next = if append {
                    before.map(<[u8]>::to_vec).unwrap_or_default()
                } else {
                    Vec::new()
                };
                next.extend_from_slice(content.as_bytes());
                Some(fingerprint_bytes(&next))
            })?]
        }
        "edit" => vec![target(str_arg("path")?, root, |_| None)?],
        "apply_patch" => {
            if args
                .get("dry_run")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return None;
            }
            let ops = crate::tools::parse_patch(str_arg("patch")?).ok()?;
            let mut targets = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    crate::tools::PatchOp::Add { path, content } => {
                        targets.push(target(&path, root, |_| {
                            Some(fingerprint_bytes(content.as_bytes()))
                        })?);
                    }
                    crate::tools::PatchOp::Delete { path } => {
                        targets.push(target(&path, root, |_| Some(ABSENT.to_string()))?);
                    }
                    crate::tools::PatchOp::Update {
                        path,
                        move_to,
                        hunks,
                    } => {
                        let mut new_text: Option<String> = None;
                        let src = target(&path, root, |before| {
                            let text = std::str::from_utf8(before?).ok()?;
                            new_text = crate::tools::apply_hunks_to_text(&path, text, &hunks).ok();
                            if move_to.is_some() {
                                Some(ABSENT.to_string())
                            } else {
                                new_text.as_deref().map(|t| fingerprint_bytes(t.as_bytes()))
                            }
                        })?;
                        targets.push(src);
                        if let Some(dst) = move_to {
                            targets.push(target(&dst, root, |_| {
                                new_text.as_deref().map(|t| fingerprint_bytes(t.as_bytes()))
                            })?);
                        }
                    }
                }
            }
            targets
        }
        _ => return None,
    };
    (!targets.is_empty()).then_some(PendingEdit { targets })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetState {
    /// Current content matches the intended post-call state.
    Applied,
    /// Current content still matches the pre-call state.
    NotApplied,
    /// Changed, but the intended result is unknown (`edit`).
    Changed,
    /// Changed, and does not match the intended result.
    Diverged,
}

impl EditTarget {
    fn state(&self) -> Option<TargetState> {
        let now = fingerprint_path(&self.abs)?;
        Some(if self.after.as_deref() == Some(now.as_str()) {
            TargetState::Applied
        } else if now == self.before {
            TargetState::NotApplied
        } else if self.after.is_some() {
            TargetState::Diverged
        } else {
            TargetState::Changed
        })
    }
}

impl PendingEdit {
    /// Model-facing receipt for this interrupted call comparing each target's current content to
    /// the recorded states, or `None` when any target can no longer be read (use the generic one).
    pub fn interrupted_receipt(&self, name: &str) -> Option<String> {
        let states = self
            .targets
            .iter()
            .map(|t| t.state().map(|s| (t.path.as_str(), s)))
            .collect::<Option<Vec<_>>>()?;
        let paths = |want: &[TargetState]| {
            states
                .iter()
                .filter(|(_, s)| want.contains(s))
                .map(|(p, _)| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let all = |s: TargetState| states.iter().all(|(_, st)| *st == s);
        let head = format!("Interrupted: this `{name}` call was cut off by process termination;");
        Some(if all(TargetState::Applied) {
            format!(
                "{head} {} already match the intended result, so the change WAS applied. Do not re-apply it.",
                paths(&[TargetState::Applied])
            )
        } else if all(TargetState::NotApplied) {
            format!(
                "{head} {} are unchanged, so the change was NOT applied. Retry it if still needed.",
                paths(&[TargetState::NotApplied])
            )
        } else if states
            .iter()
            .all(|(_, s)| matches!(s, TargetState::Applied | TargetState::Changed))
        {
            format!(
                "{head} {} changed since the call started, so it was most likely applied. Re-read before retrying.",
                paths(&[TargetState::Applied, TargetState::Changed])
            )
        } else {
            let mut parts = Vec::new();
            for (label, want) in [
                ("applied", &[TargetState::Applied][..]),
                ("not applied", &[TargetState::NotApplied][..]),
                (
                    "changed otherwise",
                    &[TargetState::Changed, TargetState::Diverged][..],
                ),
            ] {
                let p = paths(want);
                if !p.is_empty() {
                    parts.push(format!("{label}: {p}"));
                }
            }
            format!(
                "{head} it is only partly applied or the files changed otherwise ({}). Re-read them before retrying.",
                parts.join("; ")
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("entropy-edit-journal-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_record_distinguishes_applied_not_applied_and_changed_otherwise() {
        let dir = tmp("write");
        std::fs::write(dir.join("a.txt"), "old\n").unwrap();
        let args = json!({"path": "a.txt", "content": "new\n"}).to_string();
        let rec = record_for_call("write", &args, &dir).unwrap();

        let not_applied = rec.interrupted_receipt("write").unwrap();
        assert!(
            not_applied.contains("NOT applied") && not_applied.contains("`a.txt`"),
            "{not_applied}"
        );

        std::fs::write(dir.join("a.txt"), "new\n").unwrap();
        let applied = rec.interrupted_receipt("write").unwrap();
        assert!(applied.contains("WAS applied"), "{applied}");

        std::fs::write(dir.join("a.txt"), "something else\n").unwrap();
        let other = rec.interrupted_receipt("write").unwrap();
        assert!(other.contains("changed otherwise: `a.txt`"), "{other}");

        // Round-trips through the chat file format.
        let back: PendingEdit =
            serde_json::from_value(serde_json::to_value(&rec).unwrap()).unwrap();
        assert_eq!(back, rec);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn new_file_write_and_edit_records() {
        let dir = tmp("edit");
        let rec = record_for_call(
            "write",
            &json!({"path": "n.txt", "content": "x"}).to_string(),
            &dir,
        )
        .unwrap();
        assert_eq!(rec.targets[0].before, ABSENT);
        assert!(
            rec.interrupted_receipt("write")
                .unwrap()
                .contains("NOT applied")
        );

        std::fs::write(dir.join("e.rs"), "fn a() {}\n").unwrap();
        let args = json!({"path": "e.rs", "old_string": "a", "new_string": "b"}).to_string();
        let rec = record_for_call("edit", &args, &dir).unwrap();
        assert!(rec.targets[0].after.is_none());
        assert!(
            rec.interrupted_receipt("edit")
                .unwrap()
                .contains("NOT applied")
        );
        std::fs::write(dir.join("e.rs"), "fn b() {}\n").unwrap();
        assert!(
            rec.interrupted_receipt("edit")
                .unwrap()
                .contains("most likely applied")
        );

        // Unreadable target afterwards (replaced by a directory) falls back to the generic receipt.
        std::fs::remove_file(dir.join("e.rs")).unwrap();
        std::fs::create_dir(dir.join("e.rs")).unwrap();
        assert!(rec.interrupted_receipt("edit").is_none());
        assert!(record_for_call("read", &json!({"path": "e.rs"}).to_string(), &dir).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_patch_record_computes_intended_results_and_reports_partial_application() {
        let dir = tmp("patch");
        std::fs::write(dir.join("u.txt"), "one\ntwo\n").unwrap();
        let patch = "*** Begin Patch\n*** Update File: u.txt\n@@\n one\n-two\n+TWO\n*** Add File: added.txt\n+hi\n*** End Patch\n";
        let rec =
            record_for_call("apply_patch", &json!({"patch": patch}).to_string(), &dir).unwrap();
        assert_eq!(rec.targets.len(), 2);
        assert!(rec.targets.iter().all(|t| t.after.is_some()));
        assert!(
            rec.interrupted_receipt("apply_patch")
                .unwrap()
                .contains("NOT applied")
        );

        std::fs::write(dir.join("u.txt"), "one\nTWO\n").unwrap();
        let partial = rec.interrupted_receipt("apply_patch").unwrap();
        assert!(
            partial.contains("applied: `u.txt`") && partial.contains("not applied: `added.txt`"),
            "{partial}"
        );
        std::fs::write(dir.join("added.txt"), "hi\n").unwrap();
        assert!(
            rec.interrupted_receipt("apply_patch")
                .unwrap()
                .contains("WAS applied")
        );

        let dry = json!({"patch": patch, "dry_run": true}).to_string();
        assert!(record_for_call("apply_patch", &dry, &dir).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
