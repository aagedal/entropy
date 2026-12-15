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
pub(crate) const MAX_CHECKPOINT_FILE_BYTES: u64 = 4 << 20;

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
        serializer.collect_map(map.iter().map(|(path, bytes)| {
            let key = path.to_string_lossy();
            let val = bytes
                .as_ref()
                .map(|b| base64::engine::general_purpose::STANDARD.encode(b));
            (key, val)
        }))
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
    pub skipped_oversized: Vec<PathBuf>,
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
                    match read_checkpoint_regular_file(path)? {
                        CheckpointRead::Ok(bytes) => Some(bytes),
                        CheckpointRead::Oversized => {
                            oversized_paths.insert(path.clone());
                            continue;
                        }
                        CheckpointRead::NotRegular => {
                            anyhow::bail!(
                                "refusing to restore checkpoint over non-regular path `{}`",
                                path.display()
                            );
                        }
                    }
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
                // Skip overwriting files too large to capture in `redo_files` to avoid silent data loss,
                // and report them explicitly so callers can inform the user.
                report.skipped_oversized.push(path.clone());
                continue;
            }
            match original {
                Some(bytes) => {
                    validate_checkpoint_target(path, canon_roots.as_deref())?;
                    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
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
                    write_checkpoint_regular_file(path, bytes)?;
                    report.restored.push(path.clone());
                }
                None => {
                    validate_checkpoint_target(path, canon_roots.as_deref())?;
                    if let Ok(meta) = std::fs::symlink_metadata(path)
                        && !meta.file_type().is_symlink()
                    {
                        #[cfg(windows)]
                        if meta.permissions().readonly() {
                            let mut perms = meta.permissions();
                            #[allow(clippy::permissions_set_readonly_false)]
                            perms.set_readonly(false);
                            let _ = std::fs::set_permissions(path, perms);
                        }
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

enum CheckpointRead {
    Ok(Vec<u8>),
    Oversized,
    NotRegular,
}

fn read_checkpoint_regular_file(path: &Path) -> anyhow::Result<CheckpointRead> {
    use std::io::Read;
    let file = match crate::fs_util::open_regular_file_nonblocking(path, true) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::InvalidInput => {
            return Ok(CheckpointRead::NotRegular);
        }
        Err(err) => return Err(err.into()),
    };
    let meta = file.metadata()?;
    if meta.len() > MAX_CHECKPOINT_FILE_BYTES {
        return Ok(CheckpointRead::Oversized);
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_CHECKPOINT_FILE_BYTES + 1)
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_CHECKPOINT_FILE_BYTES {
        return Ok(CheckpointRead::Oversized);
    }
    Ok(CheckpointRead::Ok(buf))
}

fn write_checkpoint_regular_file(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let existing_perms = match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                anyhow::bail!(
                    "refusing to write checkpoint over non-regular path `{}`",
                    path.display()
                );
            }
            Some(meta.permissions())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let pid = std::process::id();
    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".entropy-ckpt-tmp-{pid}-{seq}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let (tmp_path, mut file) = match (tmp_path, tmp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => anyhow::bail!(
            "couldn't create temporary checkpoint file in `{}`",
            parent.display()
        ),
    };

    let write_res = (|| -> anyhow::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        #[cfg(unix)]
        if let Some(perms) = existing_perms.as_ref() {
            let _ = file.set_permissions(perms.clone());
        }
        drop(file);
        // On Windows, `rename` cannot overwrite an existing read-only file; clear the read-only
        // attribute on the target first and re-apply it after replacing.
        #[cfg(windows)]
        #[allow(clippy::permissions_set_readonly_false)]
        if let Some(perms) = existing_perms.as_ref()
            && perms.readonly()
        {
            let mut writable = perms.clone();
            writable.set_readonly(false);
            let _ = std::fs::set_permissions(path, writable);
        }
        std::fs::rename(&tmp_path, path)?;
        #[cfg(windows)]
        if let Some(perms) = existing_perms.as_ref()
            && perms.readonly()
        {
            let _ = std::fs::set_permissions(path, perms.clone());
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

fn validate_checkpoint_target(path: &Path, canon_roots: Option<&[PathBuf]>) -> anyhow::Result<()> {
    let cwd = if path.is_absolute() {
        None
    } else {
        Some(std::env::current_dir()?)
    };
    validate_checkpoint_target_with_cwd(path, canon_roots, cwd.as_deref())
}

fn validate_checkpoint_target_with_cwd(
    path: &Path,
    canon_roots: Option<&[PathBuf]>,
    cwd: Option<&Path>,
) -> anyhow::Result<()> {
    if path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        anyhow::bail!(
            "refusing to restore checkpoint path containing `..`: `{}`",
            path.display()
        );
    }
    let abs_path = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(path)
    } else {
        std::env::current_dir()?.join(path)
    };
    if let Ok(meta) = std::fs::symlink_metadata(&abs_path)
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "refusing to restore checkpoint over symlink `{}`",
            path.display()
        );
    }

    // When `canon_roots` is provided, locate the nearest existing (or dangling symlink) ancestor
    // via `symlink_metadata`, verify it resolves inside an allowed root, then walk EVERY component
    // below the matched root up to `abs_path` (handling non-canonical OS prefixes like `/tmp` vs
    // `/private/tmp` on macOS) so no intermediate symlink is ever traversed.
    if let Some(roots) = canon_roots {
        let mut ancestor = abs_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        while std::fs::symlink_metadata(&ancestor).is_err() {
            if !ancestor.pop() {
                break;
            }
        }
        if let Ok(meta) = std::fs::symlink_metadata(&ancestor)
            && meta.file_type().is_symlink()
        {
            anyhow::bail!(
                "refusing to restore checkpoint through symlink `{}`",
                ancestor.display()
            );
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
        let mut lexical_root: Option<PathBuf> = None;
        let mut probe = ancestor;
        loop {
            if probe.as_os_str().is_empty() {
                break;
            }
            if let Ok(canon_probe) = std::fs::canonicalize(&probe)
                && canon_probe == *matched_root
            {
                lexical_root = Some(probe.clone());
                break;
            }
            if !probe.pop() {
                break;
            }
        }
        let Some(lexical_root) = lexical_root else {
            anyhow::bail!(
                "refusing to restore checkpoint path `{}` traversing symlinked ancestor into workspace",
                path.display()
            );
        };
        if let Ok(meta) = std::fs::symlink_metadata(&lexical_root)
            && meta.file_type().is_symlink()
        {
            anyhow::bail!(
                "refusing to restore checkpoint through symlinked root `{}`",
                lexical_root.display()
            );
        }
        let Ok(rel) = abs_path.strip_prefix(&lexical_root) else {
            anyhow::bail!(
                "refusing to restore checkpoint path `{}` outside resolved root `{}`",
                path.display(),
                lexical_root.display()
            );
        };
        let mut cur = lexical_root;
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
    } else if let Some(parent) = abs_path.parent() {
        // Without explicit workspace roots, check all existing (and dangling symlink) ancestor
        // components, skipping only OS top-level root entries directly under `/` (such as macOS
        // `/var -> private/var` and `/tmp -> private/tmp`).
        let mut cur = parent.to_path_buf();
        loop {
            if let Ok(meta) = std::fs::symlink_metadata(&cur) {
                let is_top_level_root_entry = cur.parent() == Some(Path::new("/"));
                if meta.file_type().is_symlink() && !is_top_level_root_entry {
                    anyhow::bail!(
                        "refusing to restore checkpoint through symlinked ancestor `{}`",
                        cur.display()
                    );
                }
            }
            if !cur.pop() || cur.as_os_str().is_empty() {
                break;
            }
        }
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

    /// Returns `true` if `path` has already been captured or skipped during this turn.
    pub fn has_recorded(&self, path: &Path) -> bool {
        let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(path) {
            return true;
        }
        drop(guard);
        let skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        skipped.contains(path)
    }

    /// Captures the current on-disk state of `path` if not already captured during this turn.
    ///
    /// Never holds the recorder mutexes across filesystem metadata or file-read I/O so concurrent
    /// tool workers do not block one another while snapshotting large files.
    pub fn record_before_write(&self, path: &Path) {
        {
            let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
            let skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
            if guard.contains_key(path) || skipped.contains(path) {
                return;
            }
        }

        enum Captured {
            Snapshot(Option<Vec<u8>>),
            Skip,
        }

        let captured = match std::fs::symlink_metadata(path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Captured::Snapshot(None),
            Err(_) => {
                // Unreadable/permission error on an existing or indeterminate path: never record
                // `None` (which would cause `/undo` to delete a pre-existing file).
                Captured::Skip
            }
            Ok(meta) => {
                if !meta.is_file() || meta.len() > MAX_CHECKPOINT_FILE_BYTES {
                    Captured::Skip
                } else {
                    match read_checkpoint_regular_file(path) {
                        Ok(CheckpointRead::Ok(bytes)) => Captured::Snapshot(Some(bytes)),
                        Ok(CheckpointRead::Oversized | CheckpointRead::NotRegular) | Err(_) => {
                            Captured::Skip
                        }
                    }
                }
            }
        };

        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let mut skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(path) || skipped.contains(path) {
            return;
        }
        match captured {
            Captured::Snapshot(bytes) => {
                guard.insert(path.to_path_buf(), bytes);
            }
            Captured::Skip => {
                skipped.insert(path.to_path_buf());
            }
        }
    }

    /// Records an explicit pre-change snapshot for `path` (e.g. `HEAD` bytes or `None` for newly
    /// created untracked files detected after a `bash` command) if not already recorded this turn.
    pub fn record_initial_bytes(&self, path: &Path, original: Option<Vec<u8>>) {
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let mut skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(path) || skipped.contains(path) {
            return;
        }
        if original
            .as_ref()
            .is_some_and(|b| b.len() as u64 > MAX_CHECKPOINT_FILE_BYTES)
        {
            skipped.insert(path.to_path_buf());
            return;
        }
        guard.insert(path.to_path_buf(), original);
    }

    /// Clones the recorded snapshots into a [`TurnCheckpoint`], or `None` if no files changed.
    pub fn finish(&self) -> Option<TurnCheckpoint> {
        let files = self.files.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if files.is_empty() {
            return None;
        }
        Some(TurnCheckpoint {
            turn_message_index: self.turn_message_index,
            label: self.label.clone(),
            files,
        })
    }

    /// Moves the recorded snapshots out into a [`TurnCheckpoint`] without cloning file buffers,
    /// or returns `None` if no files changed. Clears the recorder's internal maps.
    pub fn take_finish(&self) -> Option<TurnCheckpoint> {
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let mut skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        let files = std::mem::take(&mut *guard);
        skipped.clear();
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

    #[cfg(unix)]
    #[test]
    fn rejects_dangling_and_intermediate_symlinks_under_workspace_root() {
        let base = std::env::temp_dir().join(format!("entropy-ckpt-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        let outside = base.join("outside");
        std::fs::create_dir_all(ws.join("real_target/nested")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // 1. Dangling symlink at target file itself.
        let dangling_file = ws.join("dangling.txt");
        std::os::unix::fs::symlink(outside.join("nonexistent.txt"), &dangling_file).unwrap();
        let mut files = BTreeMap::new();
        files.insert(dangling_file.clone(), Some(b"data".to_vec()));
        let ckpt_dangling_file = TurnCheckpoint {
            turn_message_index: 0,
            label: "dangling file".into(),
            files,
        };
        assert!(ckpt_dangling_file.restore_in(std::slice::from_ref(&ws)).is_err());
        assert!(ckpt_dangling_file.restore().is_err());

        // 2. Dangling symlink as parent directory (`ws/dangling_dir/sub/file.txt`).
        let dangling_dir = ws.join("dangling_dir");
        std::os::unix::fs::symlink(outside.join("missing_dir"), &dangling_dir).unwrap();
        let mut files = BTreeMap::new();
        files.insert(dangling_dir.join("sub/file.txt"), Some(b"data".to_vec()));
        let ckpt_dangling_dir = TurnCheckpoint {
            turn_message_index: 0,
            label: "dangling dir".into(),
            files,
        };
        assert!(ckpt_dangling_dir.restore_in(std::slice::from_ref(&ws)).is_err());
        assert!(ckpt_dangling_dir.restore().is_err());
        assert!(!outside.join("missing_dir").exists());

        // 3. Intermediate symlink pointing inside workspace (`ws/alias -> ws/real_target`).
        let alias = ws.join("alias");
        std::os::unix::fs::symlink(ws.join("real_target"), &alias).unwrap();
        let mut files = BTreeMap::new();
        files.insert(alias.join("nested/file.txt"), Some(b"data".to_vec()));
        let ckpt_intermediate = TurnCheckpoint {
            turn_message_index: 0,
            label: "intermediate symlink".into(),
            files,
        };
        assert!(ckpt_intermediate.restore_in(std::slice::from_ref(&ws)).is_err());
        assert!(ckpt_intermediate.restore().is_err());
        assert!(!ws.join("real_target/nested/file.txt").exists());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn reports_skipped_oversized_files_on_restore() {
        let dir = std::env::temp_dir().join(format!("entropy-ckpt-big-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let small = dir.join("small.txt");
        let big = dir.join("big.bin");
        std::fs::write(&small, "after\n").unwrap();
        std::fs::write(&big, vec![b'X'; (MAX_CHECKPOINT_FILE_BYTES as usize) + 64]).unwrap();

        let mut files = BTreeMap::new();
        files.insert(small.clone(), Some(b"before\n".to_vec()));
        files.insert(big.clone(), Some(b"tiny".to_vec()));
        let ckpt = TurnCheckpoint {
            turn_message_index: 0,
            label: "mixed sizes".into(),
            files,
        };

        let report = ckpt.restore_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(report.restored, vec![small.clone()]);
        assert_eq!(report.skipped_oversized, vec![big.clone()]);
        assert_eq!(std::fs::read_to_string(&small).unwrap(), "before\n");
        assert_eq!(
            std::fs::metadata(&big).unwrap().len(),
            MAX_CHECKPOINT_FILE_BYTES + 64
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_handles_bare_relative_filename() {
        // Test validate_checkpoint_target and bare-filename parent handling directly without
        // mutating process-wide cwd (which would race with parallel tests).
        let cwd = std::env::current_dir().unwrap();
        let canon_cwd = std::fs::canonicalize(&cwd).unwrap();
        validate_checkpoint_target(
            Path::new("nonexistent-bare-file.txt"),
            Some(std::slice::from_ref(&canon_cwd)),
        )
            .expect("bare relative filename inside cwd must validate cleanly");
        assert!(
            Path::new("foo.txt")
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .is_none()
        );
        // Nested nonexistent relative path inside cwd must also validate cleanly.
        validate_checkpoint_target(
            Path::new("nonexistent-subdir/nested/file.txt"),
            Some(std::slice::from_ref(&canon_cwd)),
        )
        .expect("relative path with nonexistent nested parents must validate cleanly");
        // Relative path when cwd is a subdirectory of the allowed root must also validate cleanly.
        if let Some(parent_root) = canon_cwd.parent() {
            validate_checkpoint_target(
                Path::new("nonexistent-bare-file.txt"),
                Some(&[parent_root.to_path_buf()]),
            )
            .expect("relative path inside subdirectory of allowed root must validate cleanly");
        }
    }

    #[cfg(unix)]
    #[test]
    fn relative_checkpoint_path_rejects_intermediate_symlink_and_handles_nested_cwd() {
        let base = std::env::temp_dir().join(format!("entropy-ckpt-rel-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        let real_nested = ws.join("real_target/nested");
        let sub_cwd = ws.join("sub");
        std::fs::create_dir_all(&real_nested).unwrap();
        std::fs::create_dir_all(&sub_cwd).unwrap();
        std::os::unix::fs::symlink(ws.join("real_target"), ws.join("alias")).unwrap();

        let canon_ws = std::fs::canonicalize(&ws).unwrap();
        // Relative path without `./` traversing intermediate symlink `alias/nested/file.txt` MUST fail.
        assert!(
            validate_checkpoint_target_with_cwd(
                Path::new("alias/nested/file.txt"),
                Some(std::slice::from_ref(&canon_ws)),
                Some(&ws),
            )
            .is_err()
        );
        // Relative path into a nonexistent nested dir from a nested cwd inside `ws` MUST succeed.
        validate_checkpoint_target_with_cwd(
            Path::new("newdir/file.txt"),
            Some(std::slice::from_ref(&canon_ws)),
            Some(&sub_cwd),
        )
        .expect("relative path from nested cwd inside root should succeed");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn restore_succeeds_on_readonly_file_and_preserves_mode() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("entropy-ckpt-ro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let file = dir.join("readonly.txt");
        std::fs::write(&file, "after edit\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o444)).unwrap();

        let mut files = BTreeMap::new();
        files.insert(file.clone(), Some(b"before edit\n".to_vec()));
        let ckpt = TurnCheckpoint {
            turn_message_index: 0,
            label: "readonly restore".into(),
            files,
        };

        let report = ckpt.restore_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(report.restored, vec![file.clone()]);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "before edit\n");
        let mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o444);

        let _ = std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_record_before_write_and_take_finish_preserve_first_snapshots() {
        use std::sync::Arc;

        let dir = std::env::temp_dir().join(format!("entropy-ckpt-conc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let paths: Vec<PathBuf> = (0..8)
            .map(|i| {
                let p = dir.join(format!("file_{i}.txt"));
                std::fs::write(&p, format!("initial-{i}\n")).unwrap();
                p
            })
            .collect();
        let nonexistent = dir.join("brand_new.txt");

        let rec = Arc::new(CheckpointRecorder::new(4, "concurrent turn"));
        let mut handles = Vec::new();
        for t in 0..4 {
            let rec = Arc::clone(&rec);
            let paths = paths.clone();
            let nonexistent = nonexistent.clone();
            handles.push(std::thread::spawn(move || {
                for idx in 0..paths.len() {
                    rec.record_before_write(&paths[(idx + t) % paths.len()]);
                }
                rec.record_before_write(&nonexistent);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let ckpt = rec.take_finish().expect("expected non-empty checkpoint");
        assert_eq!(ckpt.file_count(), paths.len() + 1);
        for (i, p) in paths.iter().enumerate() {
            assert_eq!(
                ckpt.files.get(p).and_then(|v| v.as_deref()),
                Some(format!("initial-{i}\n").as_bytes())
            );
        }
        assert_eq!(ckpt.files.get(&nonexistent), Some(&None));
        // `take_finish` moved the map out and cleared the recorder.
        assert!(rec.take_finish().is_none());
        assert!(rec.finish().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_checkpoint_regular_file_handles_non_regular_paths_via_fs_util() {
        let dir = std::env::temp_dir().join(format!("entropy-ckpt-nonreg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(matches!(
            read_checkpoint_regular_file(&dir).unwrap(),
            CheckpointRead::NotRegular
        ));

        #[cfg(unix)]
        {
            let target = dir.join("target.txt");
            std::fs::write(&target, "hello").unwrap();
            let link = dir.join("link.txt");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(read_checkpoint_regular_file(&link).is_err());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
