//! Reviewable pending memory and skill suggestions (inspired by Hermes v1.1.2).
//!
//! Instead of silently mutating `.entropy/MEMORY.md` or `.entropy/skills/` after a turn,
//! optional background distillation stages proposed notes/skills in a [`PendingReviewQueue`]
//! so the user can inspect and explicitly approve or dismiss each item.

use std::path::Path;

use serde::{Deserialize, Serialize};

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
        });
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

    /// Approves and applies suggestion `id` to `workspace_root`, removing it from the queue on
    /// success and returning a concise confirmation message.
    pub fn approve(&mut self, id: u64, workspace_root: &Path) -> anyhow::Result<String> {
        let pos = self
            .items
            .iter()
            .position(|i| i.id == id)
            .ok_or_else(|| anyhow::anyhow!("No pending review item #{id}."))?;
        let item = self.items[pos].clone();
        let msg = match &item.target {
            SuggestionTarget::ProjectMemory => {
                let (path, added) =
                    crate::prompt::append_project_memory(workspace_root, &item.content)?;
                if added {
                    format!("Approved memory note → {}", path.display())
                } else {
                    format!("Memory note already present in {}", path.display())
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
}
