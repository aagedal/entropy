//! Per-turn file checkpoints for `/undo` and turn rewind.
//!
//! Before `write` or `edit` modifies any file during an agent turn, [`CheckpointRecorder`]
//! snapshots the file's original pre-turn bytes (or `None` if the file did not yet exist).
//! Only the first snapshot per path in a turn is kept, so restoring a [`TurnCheckpoint`]
//! cleanly reverts all edits made during that turn.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Immutable snapshot of all files touched during a single agent turn.
#[derive(Debug, Clone)]
pub struct TurnCheckpoint {
    /// Message index in `Chat::messages` where this turn began (the triggering user message).
    pub turn_message_index: usize,
    /// Short human-readable label (e.g. first line of the user prompt).
    pub label: String,
    /// Original file bytes before the turn began (`None` means the file was created in this turn).
    pub files: BTreeMap<PathBuf, Option<Vec<u8>>>,
}

/// Summary of restoring a [`TurnCheckpoint`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RestoreReport {
    pub restored: Vec<PathBuf>,
    pub removed: Vec<PathBuf>,
}

impl TurnCheckpoint {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Restores every file recorded in this checkpoint to its pre-turn state.
    pub fn restore(&self) -> anyhow::Result<RestoreReport> {
        let mut report = RestoreReport::default();
        for (path, original) in &self.files {
            match original {
                Some(bytes) => {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(path, bytes)?;
                    report.restored.push(path.clone());
                }
                None => {
                    if path.exists() {
                        std::fs::remove_file(path)?;
                    }
                    report.removed.push(path.clone());
                }
            }
        }
        Ok(report)
    }
}

/// Thread-safe recorder attached to a [`crate::tools::Workspace`] for the duration of a turn.
#[derive(Debug)]
pub struct CheckpointRecorder {
    turn_message_index: usize,
    label: String,
    files: Mutex<BTreeMap<PathBuf, Option<Vec<u8>>>>,
}

impl CheckpointRecorder {
    pub fn new(turn_message_index: usize, label: impl Into<String>) -> Self {
        Self {
            turn_message_index,
            label: label.into(),
            files: Mutex::new(BTreeMap::new()),
        }
    }

    /// Captures the current on-disk state of `path` if not already captured during this turn.
    pub fn record_before_write(&self, path: &Path) {
        let mut guard = self.files.lock().unwrap();
        if guard.contains_key(path) {
            return;
        }
        let snapshot = if path.exists() {
            std::fs::read(path).ok()
        } else {
            None
        };
        guard.insert(path.to_path_buf(), snapshot);
    }

    /// Consumes the recorded snapshots into a [`TurnCheckpoint`], or `None` if no files changed.
    pub fn finish(&self) -> Option<TurnCheckpoint> {
        let files = self.files.lock().unwrap().clone();
        if files.is_empty() {
            return None;
        }
        Some(TurnCheckpoint {
            turn_message_index: self.turn_message_index,
            label: self.label.clone(),
            files,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_first_snapshot_and_restores_modified_and_created_files() {
        let dir = std::env::temp_dir().join(format!("entropy-ckpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let existing = dir.join("a.txt");
        let created = dir.join("b.txt");
        std::fs::write(&existing, "v1\n").unwrap();

        let rec = CheckpointRecorder::new(0, "edit files");
        // First edit to existing file.
        rec.record_before_write(&existing);
        std::fs::write(&existing, "v2\n").unwrap();
        // Second edit to same file in the same turn must NOT overwrite the v1 snapshot.
        rec.record_before_write(&existing);
        std::fs::write(&existing, "v3\n").unwrap();
        // Newly created file.
        rec.record_before_write(&created);
        std::fs::write(&created, "new\n").unwrap();

        let ckpt = rec.finish().unwrap();
        assert_eq!(ckpt.file_count(), 2);

        let report = ckpt.restore().unwrap();
        assert_eq!(report.restored, vec![existing.clone()]);
        assert_eq!(report.removed, vec![created.clone()]);
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "v1\n");
        assert!(!created.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
