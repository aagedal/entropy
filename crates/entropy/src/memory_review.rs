//! Reviewable pending memory and skill suggestions (inspired by Hermes v1.1.2).
//!
//! Instead of silently mutating `.entropy/MEMORY.md` or `.entropy/skills/` after a turn,
//! optional background distillation stages proposed notes/skills in a [`PendingReviewQueue`]
//! so the user can inspect and explicitly approve or dismiss each item.
//!
//! Memory notes that update an existing bullet (same subject with a changed value, or an
//! explicit "now"/"instead of"/"no longer" cue; see [`crate::memory_supersede`]) are offered as
//! "replace line N" rather than appended, so contradicted notes don't pile up. The replacement
//! still only happens on explicit approval, and is re-checked against the file at that moment.
//!
//! Producers today: `/learn` ([`crate::prompt::save_learned_memory_bullets`]) and the TUI's
//! `/memory add` stage superseding notes via [`PendingReviewQueue::push_memory_update`]; plain
//! new notes are still appended directly.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::memory_supersede::MemoryReplacement;

/// Destination of a staged review suggestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SuggestionTarget {
    /// Append a concise durable bullet to `.entropy/MEMORY.md`.
    ProjectMemory,
    /// Save/update a reusable project skill under `.entropy/skills/<name>/SKILL.md`.
    Skill { name: String, description: String },
}

/// One proposed memory bullet or skill update awaiting explicit user review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingMemorySuggestion {
    pub id: u64,
    pub target: SuggestionTarget,
    pub content: String,
    pub reason: String,
    /// For [`SuggestionTarget::ProjectMemory`]: the existing bullet this note would replace,
    /// as last shown to the user (see [`PendingReviewQueue::refresh_replacements`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<MemoryReplacement>,
}

/// How an approved memory note is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApproveMode {
    /// Apply the suggested action: replace the superseded line if one was offered, otherwise
    /// append.
    #[default]
    Suggested,
    /// Append even if the note looks like it supersedes an existing line (keep both).
    Append,
}

/// In-session queue of staged memory/skill suggestions awaiting approval.
#[derive(Debug, Clone, Default)]
pub struct PendingReviewQueue {
    next_id: u64,
    items: Vec<PendingMemorySuggestion>,
}

impl PendingReviewQueue {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn items(&self) -> &[PendingMemorySuggestion] {
        &self.items
    }

    /// Stages a new suggestion (deduplicating identical `(target, content)` entries).
    pub fn push(&mut self, target: SuggestionTarget, content: String, reason: String) -> Option<u64> {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return None;
        }
        let norm = trimmed.to_ascii_lowercase();
        let target_matches = |a: &SuggestionTarget, b: &SuggestionTarget| match (a, b) {
            (SuggestionTarget::ProjectMemory, SuggestionTarget::ProjectMemory) => true,
            (
                SuggestionTarget::Skill { name: na, .. },
                SuggestionTarget::Skill { name: nb, .. },
            ) => crate::skills::slugify(na) == crate::skills::slugify(nb),
            _ => false,
        };
        if self
            .items
            .iter()
            .any(|i| target_matches(&i.target, &target) && i.content.trim().to_ascii_lowercase() == norm)
        {
            return None;
        }
        self.next_id += 1;
        let id = self.next_id;
        self.items.push(PendingMemorySuggestion {
            id,
            target,
            content: trimmed.to_string(),
            reason: reason.trim().to_string(),
            replaces: None,
        });
        Some(id)
    }

    /// Stages a project-memory note that would replace existing `MEMORY.md` line
    /// `replaces.line`, so the update is shown as "replace line N" and only applied on approval.
    /// Returns `None` for an empty note or one already queued.
    pub fn push_memory_update(
        &mut self,
        content: String,
        reason: String,
        replaces: MemoryReplacement,
    ) -> Option<u64> {
        let id = self.push(SuggestionTarget::ProjectMemory, content, reason)?;
        if let Some(item) = self.items.iter_mut().find(|i| i.id == id) {
            item.replaces = Some(replaces);
        }
        Some(id)
    }

    pub fn dismiss(&mut self, id: u64) -> bool {
        let before = self.items.len();
        self.items.retain(|i| i.id != id);
        self.items.len() < before
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Recomputes, against the current `.entropy/MEMORY.md`, which existing bullet (if any)
    /// each pending memory note would replace. Call before showing the queue to the user.
    /// An unreadable memory file yields no replacements (approval reports the error).
    pub fn refresh_replacements(&mut self, workspace_root: &Path) {
        for item in &mut self.items {
            if item.target == SuggestionTarget::ProjectMemory {
                item.replaces =
                    crate::prompt::project_memory_replacement(workspace_root, &item.content)
                        .ok()
                        .flatten();
            }
        }
    }

    /// Approves and applies suggestion `id` to `workspace_root` with [`ApproveMode::Suggested`].
    pub fn approve(&mut self, id: u64, workspace_root: &Path) -> anyhow::Result<String> {
        self.approve_with(id, workspace_root, ApproveMode::Suggested)
    }

    /// Approves and applies suggestion `id` to `workspace_root`, removing it from the queue on
    /// success and returning a concise confirmation message.
    ///
    /// For memory notes in [`ApproveMode::Suggested`], the replace-vs-append decision is
    /// recomputed first; if it differs from what was last shown (`replaces`), nothing is
    /// written, the item is updated, and an error asks the user to review it again.
    pub fn approve_with(
        &mut self,
        id: u64,
        workspace_root: &Path,
        mode: ApproveMode,
    ) -> anyhow::Result<String> {
        let pos = self
            .items
            .iter()
            .position(|i| i.id == id)
            .ok_or_else(|| anyhow::anyhow!("No pending review item #{id}."))?;
        let item = self.items[pos].clone();
        let msg = match &item.target {
            SuggestionTarget::ProjectMemory => {
                let fresh = match mode {
                    ApproveMode::Append => None,
                    ApproveMode::Suggested => {
                        let fresh = crate::prompt::project_memory_replacement(
                            workspace_root,
                            &item.content,
                        )?;
                        if fresh != item.replaces {
                            let plan = match &fresh {
                                Some(r) => format!("replace line {}: \"{}\"", r.line, r.old),
                                None => "append as a new note".to_string(),
                            };
                            self.items[pos].replaces = fresh;
                            anyhow::bail!(
                                "Project memory changed since review item #{id} was listed; it would now {plan}. Run the approval again to confirm."
                            );
                        }
                        fresh
                    }
                };
                match fresh {
                    Some(r) => {
                        let path = crate::prompt::replace_project_memory_line(
                            workspace_root,
                            r.line,
                            &r.old,
                            &item.content,
                        )?;
                        format!(
                            "Approved memory update → replaced line {} (\"{}\") in {}",
                            r.line,
                            r.old,
                            path.display()
                        )
                    }
                    None => {
                        let (path, added) =
                            crate::prompt::append_project_memory(workspace_root, &item.content)?;
                        if added {
                            format!("Approved memory note → {}", path.display())
                        } else {
                            format!("Memory note already present in {}", path.display())
                        }
                    }
                }
            }
            SuggestionTarget::Skill { name, description } => {
                let base_dir = workspace_root.join(".entropy").join("skills");
                let saved = crate::skills::save_skill_in(
                    &base_dir,
                    crate::skills::SkillScope::Project,
                    name,
                    description,
                    &item.content,
                )?;
                format!("Approved skill `/{}` → {}", saved.name, saved.path.display())
            }
        };
        self.items.remove(pos);
        Ok(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_deduplicates_approves_memory_and_skill_and_dismisses() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-memory-review-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut q = PendingReviewQueue::default();
        let id1 = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Run cargo test --workspace before committing".into(),
                "repeated CI lesson".into(),
            )
            .unwrap();
        // Duplicate ignored.
        assert!(q
            .push(
                SuggestionTarget::ProjectMemory,
                "run cargo test --workspace before committing".into(),
                "dup".into(),
            )
            .is_none());
        let id2 = q
            .push(
                SuggestionTarget::Skill {
                    name: "release-check".into(),
                    description: "Verify release checklist".into(),
                },
                "1. Run cargo test\n2. Check CHANGELOG.md".into(),
                "reusable workflow".into(),
            )
            .unwrap();
        assert_eq!(q.len(), 2);

        let msg1 = q.approve(id1, &dir).unwrap();
        assert!(msg1.contains("MEMORY.md"), "{msg1}");
        assert!(dir.join(".entropy/MEMORY.md").is_file());

        let msg2 = q.approve(id2, &dir).unwrap();
        assert!(msg2.contains("/release-check"), "{msg2}");
        assert!(dir.join(".entropy/skills/release-check/SKILL.md").is_file());
        assert!(q.is_empty());

        let id3 = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Discard me".into(),
                "test".into(),
            )
            .unwrap();
        assert!(q.dismiss(id3));
        assert!(q.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp_ws(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "entropy-memory-review-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".entropy")).unwrap();
        dir
    }

    const MEMORY: &str = "# Project Memory\n\nSome intro prose.\n\n- Keep commits small\n- Tests run with `cargo test`\n- Default branch is main\n";

    #[test]
    fn superseding_note_is_offered_as_replace_and_replaces_in_place() {
        let dir = temp_ws("replace");
        let mem = dir.join(".entropy/MEMORY.md");
        std::fs::write(&mem, MEMORY).unwrap();

        let mut q = PendingReviewQueue::default();
        let id = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Tests run with `cargo nextest`".into(),
                "ci".into(),
            )
            .unwrap();
        let plain = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Prefer `rg` over grep".into(),
                "tip".into(),
            )
            .unwrap();
        q.refresh_replacements(&dir);
        assert_eq!(
            q.items()[0].replaces,
            Some(MemoryReplacement {
                line: 6,
                old: "Tests run with `cargo test`".into()
            })
        );
        assert_eq!(q.items()[1].replaces, None);

        let msg = q.approve(id, &dir).unwrap();
        assert!(msg.contains("replaced line 6"), "{msg}");
        let after = std::fs::read_to_string(&mem).unwrap();
        assert_eq!(
            after,
            "# Project Memory\n\nSome intro prose.\n\n- Keep commits small\n- Tests run with `cargo nextest`\n- Default branch is main\n"
        );

        q.approve(plain, &dir).unwrap();
        assert!(
            std::fs::read_to_string(&mem)
                .unwrap()
                .ends_with("- Prefer `rg` over grep\n")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_or_unshown_replacement_requires_reconfirmation() {
        let dir = temp_ws("stale");
        let mem = dir.join(".entropy/MEMORY.md");
        std::fs::write(&mem, MEMORY).unwrap();

        let mut q = PendingReviewQueue::default();
        let id = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Default branch is dev".into(),
                "git".into(),
            )
            .unwrap();
        // Never listed: the replacement was not shown, so approval refuses and records the plan.
        let err = q.approve(id, &dir).unwrap_err().to_string();
        assert!(err.contains("replace line 7"), "{err}");
        assert_eq!(std::fs::read_to_string(&mem).unwrap(), MEMORY);
        assert_eq!(q.items()[0].replaces.as_ref().map(|r| r.line), Some(7));

        // The file changes underneath (line removed): the plan flips to append, refuse again.
        std::fs::write(&mem, "# Project Memory\n\n- Keep commits small\n").unwrap();
        let err = q.approve(id, &dir).unwrap_err().to_string();
        assert!(err.contains("append"), "{err}");
        q.approve(id, &dir).unwrap();
        assert_eq!(
            std::fs::read_to_string(&mem).unwrap(),
            "# Project Memory\n\n- Keep commits small\n- Default branch is dev\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_mode_keeps_the_old_line() {
        let dir = temp_ws("append");
        let mem = dir.join(".entropy/MEMORY.md");
        std::fs::write(&mem, MEMORY).unwrap();
        let mut q = PendingReviewQueue::default();
        let id = q
            .push(
                SuggestionTarget::ProjectMemory,
                "Default branch is dev".into(),
                "git".into(),
            )
            .unwrap();
        q.refresh_replacements(&dir);
        q.approve_with(id, &dir, ApproveMode::Append).unwrap();
        let after = std::fs::read_to_string(&mem).unwrap();
        assert!(
            after.contains("- Default branch is main\n- Default branch is dev\n"),
            "{after}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replace_line_refuses_mismatched_line() {
        let dir = temp_ws("mismatch");
        let mem = dir.join(".entropy/MEMORY.md");
        std::fs::write(&mem, MEMORY).unwrap();
        let err =
            crate::prompt::replace_project_memory_line(&dir, 5, "Default branch is main", "x y z")
                .unwrap_err()
                .to_string();
        assert!(err.contains("line 5"), "{err}");
        // Non-bullet lines are never replaced, even if the text matches.
        assert!(
            crate::prompt::replace_project_memory_line(&dir, 3, "Some intro prose.", "x").is_err()
        );
        // Replacing with a note that already exists elsewhere is refused.
        assert!(
            crate::prompt::replace_project_memory_line(
                &dir,
                7,
                "Default branch is main",
                "keep commits small"
            )
            .is_err()
        );
        assert_eq!(std::fs::read_to_string(&mem).unwrap(), MEMORY);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn learned_superseding_bullets_are_held_back_and_queued_as_replacements() {
        let dir = temp_ws("learn");
        let mem = dir.join(".entropy/MEMORY.md");
        std::fs::write(&mem, MEMORY).unwrap();

        let res = crate::prompt::save_learned_memory_bullets(
            &dir,
            &[
                "Default branch is dev".into(),
                "Prefer `rg` over grep".into(),
                "- keep commits small".into(),
            ],
        )
        .unwrap();
        assert_eq!(res.added, vec!["Prefer `rg` over grep".to_string()]);
        assert_eq!(res.skipped_duplicates, 1);
        let replaces = MemoryReplacement {
            line: 7,
            old: "Default branch is main".into(),
        };
        assert_eq!(
            res.superseding,
            vec![("Default branch is dev".to_string(), replaces.clone())]
        );
        // The superseding note was not appended; the old line is untouched.
        let after = std::fs::read_to_string(&mem).unwrap();
        assert!(after.contains("- Default branch is main\n") && !after.contains("is dev"));

        let mut q = PendingReviewQueue::default();
        let (note, r) = res.superseding[0].clone();
        let id = q
            .push_memory_update(note.clone(), "/learn".into(), r)
            .unwrap();
        assert_eq!(q.items()[0].replaces, Some(replaces));
        // Re-queuing the same update is a no-op.
        assert!(
            q.push_memory_update(note, "/learn".into(), res.superseding[0].1.clone())
                .is_none()
        );
        let msg = q.approve(id, &dir).unwrap();
        assert!(msg.contains("replaced line 7"), "{msg}");
        let after = std::fs::read_to_string(&mem).unwrap();
        assert!(after.contains("- Default branch is dev\n") && !after.contains("is main"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
