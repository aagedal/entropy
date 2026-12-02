//! Per-turn file checkpoints for `/undo` and turn rewind.
//!
//! Before `write` or `edit` modifies any file during an agent turn, [`CheckpointRecorder`]
//! snapshots the file's original pre-turn bytes (or `None` if the file did not yet exist).
//! Only the first snapshot per path in a turn is kept, so restoring a [`TurnCheckpoint`]
//! cleanly reverts all edits made during that turn.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use base64::Engine as _;
use serde::{Deserialize, Serialize};

/// Maximum single-file snapshot size persisted in a checkpoint (4 MiB).
/// Larger files are skipped during snapshot recording to avoid bloating disk/RAM.
const MAX_CHECKPOINT_FILE_BYTES: u64 = 4 << 20;

/// Immutable snapshot of all files touched during a single agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    /// Message index in `Chat::messages` where this turn began (the triggering user message).
    pub turn_message_index: usize,
    /// Short human-readable label (e.g. first line of the user prompt).
    pub label: String,
    /// Original file bytes before the turn began (`None` means the file was created in this turn).
    #[serde(with = "base64_snapshot_map")]
    pub files: BTreeMap<PathBuf, Option<Vec<u8>>>,
}

mod base64_snapshot_map {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(
        map: &BTreeMap<PathBuf, Option<Vec<u8>>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let encoded: BTreeMap<String, Option<String>> = map
            .iter()
            .map(|(path, bytes)| {
                let key = path.to_string_lossy().into_owned();
                let val = bytes
                    .as_ref()
                    .map(|b| base64::engine::general_purpose::STANDARD.encode(b));
                (key, val)
            })
            .collect();
        encoded.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<PathBuf, Option<Vec<u8>>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let encoded = BTreeMap::<String, Option<String>>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (path, b64) in encoded {
            let bytes = match b64 {
                Some(s) => Some(
                    base64::engine::general_purpose::STANDARD
                        .decode(&s)
                        .map_err(serde::de::Error::custom)?,
                ),
                None => None,
            };
            out.insert(PathBuf::from(path), bytes);
        }
        Ok(out)
    }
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
        self.restore_with_redo().map(|(report, _)| report)
    }

    /// Restores every file recorded in this checkpoint to its pre-turn state, strictly confining
    /// writes and deletions to `allowed_roots` and rejecting symlinked ancestor directories.
    pub fn restore_in(&self, allowed_roots: &[PathBuf]) -> anyhow::Result<RestoreReport> {
        self.restore_with_redo_in(allowed_roots)
            .map(|(report, _)| report)
    }

    /// Restores every file recorded in this checkpoint to its pre-turn state AND returns an
    /// inverse [`TurnCheckpoint`] capturing the pre-restore on-disk state so the operation can be
    /// re-applied with `/redo`.
    pub fn restore_with_redo(&self) -> anyhow::Result<(RestoreReport, TurnCheckpoint)> {
        self.restore_with_redo_inner(None)
    }

    /// Workspace-contained variant of [`Self::restore_with_redo`]: rejects any checkpoint path
    /// escaping `allowed_roots` or traversing a symlink inside an allowed root.
    pub fn restore_with_redo_in(
        &self,
        allowed_roots: &[PathBuf],
    ) -> anyhow::Result<(RestoreReport, TurnCheckpoint)> {
        self.restore_with_redo_inner(Some(allowed_roots))
    }

    fn restore_with_redo_inner(
        &self,
        allowed_roots: Option<&[PathBuf]>,
    ) -> anyhow::Result<(RestoreReport, TurnCheckpoint)> {
        let canon_roots: Option<Vec<PathBuf>> = match allowed_roots {
            Some(roots) => {
                let mut out = Vec::with_capacity(roots.len());
                for r in roots {
                    out.push(std::fs::canonicalize(r).map_err(|e| {
                        anyhow::anyhow!("cannot resolve allowed checkpoint root `{}`: {e}", r.display())
                    })?);
                }
                Some(out)
            }
            None => None,
        };

        let mut redo_files = BTreeMap::new();
        let mut oversized_paths = BTreeSet::new();
        for path in self.files.keys() {
            validate_checkpoint_target(path, canon_roots.as_deref())?;
            let current = match std::fs::symlink_metadata(path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => {
                    anyhow::bail!(
                        "cannot inspect checkpoint target `{}`: {err}",
                        path.display()
                    );
                }
                Ok(meta) if meta.file_type().is_symlink() => {
                    anyhow::bail!(
                        "refusing to restore checkpoint over symlink `{}`",
                        path.display()
                    );
                }
                Ok(meta) if meta.is_file() && meta.len() <= MAX_CHECKPOINT_FILE_BYTES => {
                    Some(std::fs::read(path)?)
                }
                Ok(meta) if meta.is_file() => {
                    oversized_paths.insert(path.clone());
                    continue;
                }
                Ok(_) => {
                    anyhow::bail!(
                        "refusing to restore checkpoint over non-regular path `{}`",
                        path.display()
                    );
                }
            };
            redo_files.insert(path.clone(), current);
        }

        let mut report = RestoreReport::default();
        for (path, original) in &self.files {
            if oversized_paths.contains(path) {
                // Skip overwriting files too large to capture in `redo_files` to avoid silent data loss.
                continue;
            }
            match original {
                Some(bytes) => {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    validate_checkpoint_target(path, canon_roots.as_deref())?;
                    if let Ok(meta) = std::fs::symlink_metadata(path)
                        && meta.file_type().is_symlink()
                    {
                        anyhow::bail!(
                            "refusing to overwrite symlink `{}` during checkpoint restore",
                            path.display()
                        );
                    }
                    std::fs::write(path, bytes)?;
                    report.restored.push(path.clone());
                }
                None => {
                    if let Ok(meta) = std::fs::symlink_metadata(path)
                        && !meta.file_type().is_symlink()
                    {
                        std::fs::remove_file(path)?;
                        report.removed.push(path.clone());
                    }
                }
            }
        }
        let redo = TurnCheckpoint {
            turn_message_index: self.turn_message_index,
            label: self.label.clone(),
            files: redo_files,
        };
        Ok((report, redo))
    }
}

fn validate_checkpoint_target(path: &Path, canon_roots: Option<&[PathBuf]>) -> anyhow::Result<()> {
    if path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        anyhow::bail!(
            "refusing to restore checkpoint path containing `..`: `{}`",
            path.display()
        );
    }
    // Check immediate existing parent is not a symlink (and when `canon_roots` is provided,
    // verify the resolved nearest existing ancestor is inside an allowed root and walk every
    // component below that root to ensure no intermediate directory was swapped for a symlink).
    if let Some(roots) = canon_roots {
        let mut ancestor = path.parent().unwrap_or(path).to_path_buf();
        while !ancestor.exists() {
            if !ancestor.pop() {
                break;
            }
        }
        let canon_ancestor = std::fs::canonicalize(&ancestor).map_err(|e| {
            anyhow::anyhow!(
                "cannot resolve ancestor for checkpoint path `{}`: {e}",
                path.display()
            )
        })?;
        let Some(matched_root) = roots.iter().find(|r| canon_ancestor.starts_with(r)) else {
            anyhow::bail!(
                "refusing to restore checkpoint path `{}` outside workspace",
                path.display()
            );
        };
        // Walk every component of `path` below `matched_root` (checking both raw and canonical
        // prefixes) so a symlinked subdirectory like `src/sub -> /etc` is caught immediately.
        if let Ok(rel) = path.strip_prefix(matched_root) {
            let mut cur = matched_root.clone();
            for comp in rel.components() {
                cur.push(comp);
                if let Ok(meta) = std::fs::symlink_metadata(&cur)
                    && meta.file_type().is_symlink()
                {
                    anyhow::bail!(
                        "refusing to restore checkpoint through symlink `{}`",
                        cur.display()
                    );
                }
            }
        } else if let Some(parent) = path.parent()
            && let Ok(meta) = std::fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            anyhow::bail!(
                "refusing to restore checkpoint through symlinked parent `{}`",
                parent.display()
            );
        }
    } else if let Some(parent) = path.parent()
        && let Ok(meta) = std::fs::symlink_metadata(parent)
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "refusing to restore checkpoint through symlinked parent `{}`",
            parent.display()
        );
    }
    Ok(())
}

/// Thread-safe recorder attached to a [`crate::tools::Workspace`] for the duration of a turn.
#[derive(Debug)]
pub struct CheckpointRecorder {
    turn_message_index: usize,
    label: String,
    files: Mutex<BTreeMap<PathBuf, Option<Vec<u8>>>>,
    skipped: Mutex<BTreeSet<PathBuf>>,
}

impl CheckpointRecorder {
    pub fn new(turn_message_index: usize, label: impl Into<String>) -> Self {
        Self {
            turn_message_index,
            label: label.into(),
            files: Mutex::new(BTreeMap::new()),
            skipped: Mutex::new(BTreeSet::new()),
        }
    }

    /// Captures the current on-disk state of `path` if not already captured during this turn.
    pub fn record_before_write(&self, path: &Path) {
        let mut guard = self.files.lock().unwrap();
        let mut skipped = self.skipped.lock().unwrap();
        if guard.contains_key(path) || skipped.contains(path) {
            return;
        }
        match std::fs::symlink_metadata(path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                guard.insert(path.to_path_buf(), None);
            }
            Err(_) => {
                // Unreadable/permission error on an existing or indeterminate path: never record
                // `None` (which would cause `/undo` to delete a pre-existing file).
                skipped.insert(path.to_path_buf());
            }
            Ok(meta) => {
                if !meta.is_file() || meta.len() > MAX_CHECKPOINT_FILE_BYTES {
                    skipped.insert(path.to_path_buf());
                    return;
                }
                match std::fs::read(path) {
                    Ok(bytes) => {
                        guard.insert(path.to_path_buf(), Some(bytes));
                    }
                    Err(_) => {
                        skipped.insert(path.to_path_buf());
                    }
                }
            }
        }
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

    #[test]
    fn checkpoint_roundtrips_json_including_binary_and_created_files() {
        let mut files = BTreeMap::new();
        files.insert(PathBuf::from("/tmp/bin.dat"), Some(vec![0u8, 1, 255, 42]));
        files.insert(PathBuf::from("/tmp/new.rs"), None);
        let ckpt = TurnCheckpoint {
            turn_message_index: 3,
            label: "Modify binary and create file".into(),
            files,
        };
        let encoded = serde_json::to_string(&ckpt).unwrap();
        let decoded: TurnCheckpoint = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, ckpt);
    }

    #[test]
    fn restore_with_redo_roundtrips_modified_and_created_files() {
        let dir = std::env::temp_dir().join(format!("entropy-ckpt-redo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let existing = dir.join("a.txt");
        let created = dir.join("b.txt");
        std::fs::write(&existing, "before\n").unwrap();

        let rec = CheckpointRecorder::new(1, "redo turn");
        rec.record_before_write(&existing);
        std::fs::write(&existing, "after\n").unwrap();
        rec.record_before_write(&created);
        std::fs::write(&created, "brand new\n").unwrap();

        let undo_ckpt = rec.finish().unwrap();
        let (undo_rep, redo_ckpt) = undo_ckpt.restore_with_redo().unwrap();
        assert_eq!(undo_rep.restored, vec![existing.clone()]);
        assert_eq!(undo_rep.removed, vec![created.clone()]);
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "before\n");
        assert!(!created.exists());

        // Redo brings back both the modified and newly created file.
        let (redo_rep, undo_again) = redo_ckpt.restore_with_redo().unwrap();
        assert_eq!(redo_rep.restored, vec![existing.clone(), created.clone()]);
        assert!(redo_rep.removed.is_empty());
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "after\n");
        assert_eq!(std::fs::read_to_string(&created).unwrap(), "brand new\n");

        // Second undo restores original state cleanly again.
        let _ = undo_again.restore().unwrap();
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "before\n");
        assert!(!created.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
