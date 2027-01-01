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
///
/// Supports both portable per-file base64 snapshots (`files`) and optional deduplicated
/// Git-tree snapshots (`git_tree_before` + `git_repo_root`) captured via a temporary
/// `GIT_INDEX_FILE` (`git add -A` + `git write-tree`) without touching the user's real index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    /// Message index in `Chat::messages` where this turn began (the triggering user message).
    pub turn_message_index: usize,
    /// Short human-readable label (e.g. first line of the user prompt).
    pub label: String,
    /// Original file bytes before the turn began (`None` means the file was created in this turn).
    #[serde(default, with = "base64_snapshot_map")]
    pub files: BTreeMap<PathBuf, Option<Vec<u8>>>,
    /// Optional Git tree OID capturing the full working-tree state before the turn began.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_tree_before: Option<String>,
    /// Git repository root associated with `git_tree_before`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_repo_root: Option<PathBuf>,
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

/// Unified diff and line-change summary for a single agent turn checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnDiff {
    pub diff: String,
    pub files_changed: usize,
    pub additions: usize,
    pub deletions: usize,
}

impl TurnDiff {
    pub fn is_empty(&self) -> bool {
        self.diff.trim().is_empty()
    }

    /// Compact human-readable stat badge (e.g. `"3 files +42 -11"`).
    pub fn summary(&self) -> String {
        if self.is_empty() {
            return "no changes".into();
        }
        let noun = if self.files_changed == 1 {
            "file"
        } else {
            "files"
        };
        format!(
            "{} {noun} +{} -{}",
            self.files_changed, self.additions, self.deletions
        )
    }
}

/// Counts changed files, additions, and deletions from a unified diff string.
fn count_unified_diff_stats(diff: &str) -> (usize, usize, usize) {
    let mut files = 0usize;
    let mut additions = 0usize;
    let mut deletions = 0usize;
    for line in diff.lines() {
        if line.starts_with("diff --git ") {
            files += 1;
        } else if line.starts_with('+') && !line.starts_with("+++ ") {
            additions += 1;
        } else if line.starts_with('-') && !line.starts_with("--- ") {
            deletions += 1;
        }
    }
    (files, additions, deletions)
}

/// Collects repo-relative paths emitted in a Git unified diff (`diff --git`, `---`/`+++`,
/// `rename`/`copy` headers) so hybrid checkpoints do not duplicate files already covered by
/// `diff_git_trees`.
fn collect_unified_diff_paths(diff: &str, out: &mut std::collections::HashSet<String>) {
    let mut in_header = false;
    let mut pending_diff_git: Option<&str> = None;
    let mut had_explicit = false;
    let mut header_seen = std::collections::HashSet::new();
    let mut header_paths = Vec::new();

    let flush_pending = |in_header: &mut bool,
                         pending_diff_git: &mut Option<&str>,
                         had_explicit: &mut bool,
                         header_seen: &mut std::collections::HashSet<String>,
                         header_paths: &mut Vec<String>,
                         out: &mut std::collections::HashSet<String>| {
        if !*in_header {
            return;
        }
        *in_header = false;
        if let Some(rest) = pending_diff_git.take()
            && !*had_explicit
        {
            header_seen.clear();
            header_paths.clear();
            crate::subagent::parse_diff_git_header(rest, header_seen, header_paths);
            for p in header_paths.drain(..) {
                out.insert(p);
            }
        }
        *had_explicit = false;
    };

    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_pending(
                &mut in_header,
                &mut pending_diff_git,
                &mut had_explicit,
                &mut header_seen,
                &mut header_paths,
                out,
            );
            in_header = true;
            pending_diff_git = Some(rest);
            had_explicit = false;
            continue;
        }
        if !in_header {
            continue;
        }
        if line.starts_with("@@ ") || line == "GIT binary patch" {
            flush_pending(
                &mut in_header,
                &mut pending_diff_git,
                &mut had_explicit,
                &mut header_seen,
                &mut header_paths,
                out,
            );
            continue;
        }
        if let Some(raw) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            had_explicit = true;
            let path_part = raw.split('\t').next().unwrap_or("");
            let unescaped = crate::subagent::unescape_git_diff_path(path_part);
            let path = unescaped
                .strip_prefix("b/")
                .or_else(|| unescaped.strip_prefix("a/"))
                .unwrap_or(&unescaped);
            if !path.is_empty() && path != "/dev/null" {
                out.insert(path.to_string());
            }
        } else if let Some(raw) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            had_explicit = true;
            let unescaped = crate::subagent::unescape_git_diff_path(raw);
            if !unescaped.is_empty() {
                out.insert(unescaped);
            }
        }
    }
    flush_pending(
        &mut in_header,
        &mut pending_diff_git,
        &mut had_explicit,
        &mut header_seen,
        &mut header_paths,
        out,
    );
}

/// Computes the unified diff for `checkpoints[index]` up to the next checkpoint that touched
/// each file (or the live working tree if no later checkpoint touched it), enforcing
/// `path_rules.hidden_paths`.
pub fn diff_turn_at(
    checkpoints: &[TurnCheckpoint],
    index: usize,
    workspace_root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<TurnDiff> {
    diff_turn_at_in(
        checkpoints,
        index,
        workspace_root,
        &[workspace_root.to_path_buf()],
        path_rules,
    )
}

/// Variant of [`diff_turn_at`] accepting explicit `allowed_roots` for multi-folder workspaces so
/// edits in extra writable folders are included in the diff while still validating containment.
pub fn diff_turn_at_in(
    checkpoints: &[TurnCheckpoint],
    index: usize,
    workspace_root: &Path,
    allowed_roots: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<TurnDiff> {
    let Some(cp) = checkpoints.get(index) else {
        anyhow::bail!("turn checkpoint index {index} out of range");
    };
    cp.diff_against_following_in(
        &checkpoints[index + 1..],
        workspace_root,
        allowed_roots,
        path_rules,
    )
}

impl TurnCheckpoint {
    /// Computes a unified diff covering ONLY this turn (from this checkpoint's pre-turn snapshot up
    /// to `next`'s pre-turn snapshot, or the live working tree when `next` is `None`), filtering
    /// any paths matching `path_rules.hidden_paths`.
    ///
    /// Supports both deduplicated Git-tree checkpoints (`git_tree_before`) and per-file base64
    /// checkpoints (`files`).
    pub fn diff_against(
        &self,
        next: Option<&TurnCheckpoint>,
        workspace_root: &Path,
        path_rules: &crate::path_rules::PathBoundaryRules,
    ) -> anyhow::Result<TurnDiff> {
        let slice = next.map(std::slice::from_ref).unwrap_or(&[]);
        self.diff_against_following(slice, workspace_root, path_rules)
    }

    /// Computes a unified diff covering ONLY this turn using all `following` turn checkpoints so
    /// per-file snapshots resolve against the *first* later turn that touched each file (instead
    /// of leaking later turns' edits from disk when an intervening turn touched other files), and
    /// hybrid Git-tree + per-file checkpoints include both tracked and `.gitignore`d / extra-folder
    /// files.
    pub fn diff_against_following(
        &self,
        following: &[TurnCheckpoint],
        workspace_root: &Path,
        path_rules: &crate::path_rules::PathBoundaryRules,
    ) -> anyhow::Result<TurnDiff> {
        self.diff_against_following_in(
            following,
            workspace_root,
            &[workspace_root.to_path_buf()],
            path_rules,
        )
    }

    /// Variant of [`Self::diff_against_following`] validating per-file snapshots against all
    /// `allowed_roots` (for multi-folder workspaces).
    pub fn diff_against_following_in(
        &self,
        following: &[TurnCheckpoint],
        workspace_root: &Path,
        allowed_roots: &[PathBuf],
        path_rules: &crate::path_rules::PathBoundaryRules,
    ) -> anyhow::Result<TurnDiff> {
        let canon_ws = std::fs::canonicalize(workspace_root)
            .unwrap_or_else(|_| workspace_root.to_path_buf());
        let mut canon_allowed: Vec<PathBuf> = Vec::with_capacity(allowed_roots.len().max(1));
        for root in allowed_roots {
            let c = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
            if !canon_allowed.contains(&c) {
                canon_allowed.push(c);
            }
        }
        if !canon_allowed.contains(&canon_ws) {
            canon_allowed.insert(0, canon_ws.clone());
        }
        let mut rule_roots = canon_allowed.clone();
        for root in allowed_roots {
            if !rule_roots.contains(root) {
                rule_roots.push(root.clone());
            }
        }
        if !rule_roots.iter().any(|r| r == workspace_root) {
            rule_roots.push(workspace_root.to_path_buf());
        }

        let mut combined = String::new();
        let mut git_emitted_repo_paths: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut git_canon_repo: Option<PathBuf> = None;
        if let (Some(from_tree), Some(repo_root)) = (
            self.git_tree_before.as_deref(),
            self.git_repo_root.as_deref(),
        ) {
            let canon_repo = std::fs::canonicalize(repo_root).map_err(|e| {
                anyhow::anyhow!(
                    "cannot resolve git checkpoint repo `{}`: {e}",
                    repo_root.display()
                )
            })?;
            if canon_repo != canon_ws && !canon_repo.starts_with(&canon_ws) {
                anyhow::bail!(
                    "refusing to diff git checkpoint outside workspace root: `{}`",
                    repo_root.display()
                );
            }
            if git_root_matching_workspace(&canon_repo).is_none() {
                anyhow::bail!(
                    "refusing to diff git checkpoint: `{}` is not a git repository root",
                    repo_root.display()
                );
            }
            let next_tree = following.iter().find_map(|n| {
                let same_repo = n
                    .git_repo_root
                    .as_deref()
                    .and_then(|r| std::fs::canonicalize(r).ok())
                    .is_some_and(|r| r == canon_repo);
                same_repo.then_some(n.git_tree_before.as_deref()).flatten()
            });
            let raw_diff = diff_git_trees(&canon_repo, from_tree, next_tree)?;
            let ws_prefix = crate::git::workspace_repo_rel_prefix(&canon_ws, &canon_repo);
            let filtered = crate::git::filter_git_diff_hidden_paths_with_prefix(
                &raw_diff,
                path_rules,
                ws_prefix.as_deref(),
            );
            collect_unified_diff_paths(&filtered, &mut git_emitted_repo_paths);
            git_canon_repo = Some(canon_repo);
            combined.push_str(&filtered);
        }

        if self.files.is_empty() {
            let (files_changed, additions, deletions) = count_unified_diff_stats(&combined);
            return Ok(TurnDiff {
                diff: combined,
                files_changed,
                additions,
                deletions,
            });
        }

        for (path, before_opt) in &self.files {
            if !path_rules.hidden_paths.is_empty() && path_rules.is_hidden(path, &rule_roots) {
                continue;
            }
            // Validate containment against allowed workspace roots so malformed checkpoints cannot
            // probe arbitrary host files.
            if validate_checkpoint_target(path, Some(&canon_allowed)).is_err() {
                continue;
            }
            let canon_p = std::fs::canonicalize(path).ok();
            if !path_rules.hidden_paths.is_empty()
                && let Some(ref cp) = canon_p
                && path_rules.is_hidden(cp, &rule_roots)
            {
                continue;
            }
            // In hybrid checkpoints (Git tree + retained force-tracked/un-ignored files), skip any
            // path already emitted by `diff_git_trees` so hunks and stats are never duplicated.
            if let Some(ref canon_repo) = git_canon_repo
                && !git_emitted_repo_paths.is_empty()
            {
                let already_in_git = crate::path_rules::strip_prefix_posix_fs(path, canon_repo)
                    .or_else(|| {
                        canon_p
                            .as_deref()
                            .and_then(|cp| crate::path_rules::strip_prefix_posix_fs(cp, canon_repo))
                    })
                    .is_some_and(|rel| git_emitted_repo_paths.contains(rel.as_ref()));
                if already_in_git {
                    continue;
                }
            }

            let after_opt: Option<Vec<u8>> = if let Some(next_before) =
                following.iter().find_map(|cp| cp.files.get(path))
            {
                next_before.clone()
            } else {
                match read_checkpoint_regular_file(path) {
                    Ok(CheckpointRead::Ok(bytes)) => Some(bytes),
                    Ok(CheckpointRead::Oversized | CheckpointRead::NotRegular) => continue,
                    Err(_) => None,
                }
            };

            if before_opt.as_ref() == after_opt.as_ref() {
                continue;
            }

            let rel = crate::path_rules::strip_prefix_posix_fs(path, &canon_ws)
                .or_else(|| crate::path_rules::strip_prefix_posix_fs(path, workspace_root))
                .map(|c| c.into_owned())
                .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"));

            let before_bytes = before_opt.as_deref();
            let after_bytes = after_opt.as_deref();
            let is_binary = before_bytes
                .is_some_and(|b| b[..b.len().min(8192)].contains(&0))
                || after_bytes.is_some_and(|b| b[..b.len().min(8192)].contains(&0));

            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&format!("diff --git a/{rel} b/{rel}\n"));
            if is_binary {
                combined.push_str(&format!("Binary files a/{rel} and b/{rel} differ\n"));
                continue;
            }
            let before_text = before_bytes
                .map(|b| String::from_utf8_lossy(b))
                .unwrap_or_default();
            let after_text = after_bytes
                .map(|b| String::from_utf8_lossy(b))
                .unwrap_or_default();
            let body = crate::edit::unified_diff(&rel, &before_text, &after_text, 3, 4_000);
            if before_opt.is_none() {
                combined.push_str("new file mode 100644\n--- /dev/null\n");
                combined.push_str(&format!("+++ b/{rel}\n"));
            } else if after_opt.is_none() {
                combined.push_str("deleted file mode 100644\n");
                combined.push_str(&format!("--- a/{rel}\n+++ /dev/null\n"));
            } else {
                combined.push_str(&format!("--- a/{rel}\n+++ b/{rel}\n"));
            }
            // `crate::edit::unified_diff` emits `--- {rel}` / `+++ {rel}` as its first two lines;
            // skip them since we emitted canonical git-diff headers above.
            for line in body.lines().skip(2) {
                combined.push_str(line);
                combined.push('\n');
            }
        }

        let (files_changed, additions, deletions) = count_unified_diff_stats(&combined);
        Ok(TurnDiff {
            diff: combined,
            files_changed,
            additions,
            deletions,
        })
    }

    /// Constructs a Git-tree-backed checkpoint for a turn.
    pub fn with_git_tree(
        turn_message_index: usize,
        label: impl Into<String>,
        repo_root: PathBuf,
        tree_oid: String,
    ) -> Self {
        Self {
            turn_message_index,
            label: label.into(),
            files: BTreeMap::new(),
            git_tree_before: Some(tree_oid),
            git_repo_root: Some(repo_root),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.git_tree_before.is_none()
    }

    pub fn file_count(&self) -> usize {
        if !self.files.is_empty() {
            self.files.len()
        } else {
            usize::from(self.git_tree_before.is_some())
        }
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
        let mut combined_report = RestoreReport::default();
        let mut redo_git_tree: Option<String> = None;
        let mut redo_git_repo: Option<PathBuf> = None;

        let canon_roots: Option<Vec<PathBuf>> = match allowed_roots {
            Some(roots) => {
                let mut out = Vec::with_capacity(roots.len());
                for r in roots {
                    out.push(std::fs::canonicalize(r).map_err(|e| {
                        anyhow::anyhow!(
                            "cannot resolve allowed checkpoint root `{}`: {e}",
                            r.display()
                        )
                    })?);
                }
                Some(out)
            }
            None => None,
        };

        // Validate git repo containment AND confirm `repo_root` is actually the Git repository
        // toplevel BEFORE any filesystem validation or mutation (so a checkpoint pointing at a
        // subdirectory or deleted `.git` cannot mutate an enclosing parent repo outside `allowed_roots`).
        let validated_git_repo: Option<PathBuf> = if let (Some(_tree_oid), Some(repo_root)) =
            (self.git_tree_before.as_deref(), self.git_repo_root.as_deref())
        {
            let canon_repo = std::fs::canonicalize(repo_root).map_err(|e| {
                anyhow::anyhow!(
                    "cannot resolve git checkpoint repo `{}`: {e}",
                    repo_root.display()
                )
            })?;
            if let Some(roots) = canon_roots.as_deref() {
                let allowed = roots
                    .iter()
                    .any(|cr| canon_repo == *cr || canon_repo.starts_with(cr));
                if !allowed {
                    anyhow::bail!(
                        "refusing to restore git checkpoint outside allowed workspace roots: `{}`",
                        repo_root.display()
                    );
                }
            }
            if git_root_matching_workspace(&canon_repo).is_none() {
                anyhow::bail!(
                    "refusing to restore git checkpoint: `{}` is not a git repository root",
                    repo_root.display()
                );
            }
            Some(canon_repo)
        } else {
            None
        };

        // Validate every per-file checkpoint target and capture its redo snapshot BEFORE mutating
        // either the Git working tree or any file on disk, so a validation error never leaves the
        // workspace half-restored.
        let mut redo_files = BTreeMap::new();
        let mut oversized_paths = BTreeSet::new();
        for (path, original) in &self.files {
            validate_checkpoint_target(path, canon_roots.as_deref())?;
            let current = match std::fs::symlink_metadata(path) {
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    None
                }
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
                Ok(meta)
                    if meta.is_dir()
                        && original.is_some()
                        && (self.files.iter().any(|(other, orig)| {
                            orig.is_none() && other != path && other.starts_with(path)
                        }) || std::fs::read_dir(path)
                            .is_ok_and(|mut entries| entries.next().is_none())) =>
                {
                    // File-to-directory turn (e.g. file `a` was replaced by directory `a/`
                    // containing `a/b`, or by an empty directory `a/`): Pass 1 will remove
                    // checkpointed descendants and prune empty directories before Pass 2 writes
                    // the original regular file back.
                    None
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

        if let (Some(tree_oid), Some(repo_root)) =
            (self.git_tree_before.as_deref(), validated_git_repo.as_deref())
        {
            let current_tree = capture_git_tree_snapshot(repo_root).ok_or_else(|| {
                anyhow::anyhow!(
                    "could not capture current git working tree snapshot in `{}`",
                    repo_root.display()
                )
            })?;
            redo_git_tree = Some(current_tree.clone());
            redo_git_repo = Some(repo_root.to_path_buf());
            let git_report = restore_git_tree_snapshot_with_current(
                repo_root,
                tree_oid,
                Some(current_tree.as_str()),
            )?;
            combined_report.restored.extend(git_report.restored);
            combined_report.removed.extend(git_report.removed);
            combined_report
                .skipped_oversized
                .extend(git_report.skipped_oversized);
            if self.files.is_empty() {
                let redo = TurnCheckpoint {
                    turn_message_index: self.turn_message_index,
                    label: self.label.clone(),
                    files: BTreeMap::new(),
                    git_tree_before: redo_git_tree,
                    git_repo_root: redo_git_repo,
                };
                return Ok((combined_report, redo));
            }
        }

        let mut report = combined_report;
        let mut to_remove: Vec<&PathBuf> = Vec::new();
        let mut to_restore: Vec<(&PathBuf, &[u8])> = Vec::new();
        for (path, original) in &self.files {
            if oversized_paths.contains(path) {
                // Skip overwriting files too large to capture in `redo_files` to avoid silent data loss,
                // and report them explicitly so callers can inform the user.
                report.skipped_oversized.push(path.clone());
                continue;
            }
            match original {
                Some(bytes) => to_restore.push((path, bytes.as_slice())),
                None => to_remove.push(path),
            }
        }

        // Pass 1: Remove newly created files before restoring original files, then prune newly
        // empty parent directories deepest-first so file-to-directory replacements (e.g. file `a`
        // replaced by `a/b`) clear directory `a/` before Pass 2 writes regular file `a` back.
        for path in &to_remove {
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
                match std::fs::remove_file(path) {
                    Ok(()) => report.removed.push((*path).clone()),
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                        ) => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        to_remove.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        for path in &to_remove {
            let mut cur = path.parent();
            while let Some(dir) = cur {
                if dir.as_os_str().is_empty() {
                    break;
                }
                let can_prune = if let Some(roots) = canon_roots.as_deref() {
                    std::fs::canonicalize(dir).ok().is_some_and(|canon_dir| {
                        roots
                            .iter()
                            .any(|r| canon_dir != *r && canon_dir.starts_with(r))
                    })
                } else {
                    // Without explicit workspace roots, only prune directories obstructing (or
                    // nested inside) a file being restored in this checkpoint.
                    to_restore
                        .iter()
                        .any(|(restore_path, _)| dir == *restore_path || dir.starts_with(restore_path))
                };
                if !can_prune {
                    break;
                }
                if std::fs::remove_dir(dir).is_err() {
                    break;
                }
                cur = dir.parent();
            }
        }

        // Pass 2: Restore all snapshotted regular files.
        for (path, bytes) in to_restore {
            validate_checkpoint_target(path, canon_roots.as_deref())?;
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            validate_checkpoint_target(path, canon_roots.as_deref())?;
            if let Ok(meta) = std::fs::symlink_metadata(path) {
                if meta.file_type().is_symlink() {
                    anyhow::bail!(
                        "refusing to overwrite symlink `{}` during checkpoint restore",
                        path.display()
                    );
                }
                if meta.is_dir() {
                    let _ = std::fs::remove_dir(path);
                }
            }
            write_checkpoint_regular_file(path, bytes)?;
            report.restored.push(path.clone());
        }
        let redo = TurnCheckpoint {
            turn_message_index: self.turn_message_index,
            label: self.label.clone(),
            files: redo_files,
            git_tree_before: redo_git_tree,
            git_repo_root: redo_git_repo,
        };
        Ok((report, redo))
    }
}

/// Builds a hardened `git` command with hooks, fsmonitor, system config/attributes, LFS filters,
/// external diff, and ext protocol disabled so checkpoint operations never execute untrusted
/// repository helpers.
fn hardened_git_cmd(repo_root: &Path) -> std::process::Command {
    #[cfg(windows)]
    let dev_null = "NUL";
    #[cfg(not(windows))]
    let dev_null = "/dev/null";
    let mut cmd = std::process::Command::new("git");
    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        &format!("core.hooksPath={dev_null}"),
        "-c",
        &format!("core.attributesFile={dev_null}"),
        "-c",
        "filter.lfs.clean=",
        "-c",
        "filter.lfs.smudge=",
        "-c",
        "filter.lfs.process=",
        "-c",
        "filter.lfs.required=false",
        "-c",
        "diff.external=",
        "-c",
        "protocol.ext.allow=never",
    ])
    .current_dir(crate::fs_util::strip_windows_verbatim_prefix(
        repo_root.to_path_buf(),
    ))
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN")
    .stdin(std::process::Stdio::null());
    crate::secrets::strip_provider_env(&mut cmd, &[]);
    cmd
}

const CHECKPOINT_GIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const GIT_FILTER_INSPECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
const MAX_CHECKPOINT_GIT_STDOUT_BYTES: u64 = 64 * 1024 * 1024;

/// Runs a synchronous git command with a hard wall-clock timeout, draining stdout and stderr
/// concurrently so large outputs never deadlock, capping stdout to avoid OOM, and killing the
/// child process group on timeout.
fn run_git_cmd_with_timeout(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
) -> std::io::Result<std::process::Output> {
    use std::io::Read as _;
    use std::process::Stdio;

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    let mut child = cmd.spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stdout {
            let _ = s
                .take(MAX_CHECKPOINT_GIT_STDOUT_BYTES + 1)
                .read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stderr {
            let _ = s.take(256 * 1024).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if std::time::Instant::now() >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("git command timed out after {}s", timeout.as_secs()),
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    };
    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    if (stdout_bytes.len() as u64) > MAX_CHECKPOINT_GIT_STDOUT_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "git command stdout exceeded {} MiB limit",
                MAX_CHECKPOINT_GIT_STDOUT_BYTES / (1024 * 1024)
            ),
        ));
    }
    Ok(std::process::Output {
        status,
        stdout: stdout_bytes,
        stderr: stderr_bytes,
    })
}

/// Runs a synchronous git command that consumes `stdin_bytes` with a hard wall-clock timeout,
/// feeding stdin and draining stdout/stderr concurrently so large inputs or outputs never deadlock,
/// capping stdout to avoid OOM, and killing the child process group on timeout.
fn run_git_cmd_with_stdin_and_timeout(
    cmd: &mut std::process::Command,
    stdin_bytes: Vec<u8>,
    timeout: std::time::Duration,
) -> std::io::Result<std::process::Output> {
    use std::io::{Read as _, Write as _};
    use std::process::Stdio;

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(cmd, 0);
    let mut child = cmd.spawn()?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let in_handle = std::thread::spawn(move || {
        if let Some(mut s) = stdin {
            let _ = s.write_all(&stdin_bytes);
        }
    });
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stdout {
            let _ = s
                .take(MAX_CHECKPOINT_GIT_STDOUT_BYTES + 1)
                .read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = stderr {
            let _ = s.take(256 * 1024).read_to_end(&mut buf);
        }
        buf
    });

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if std::time::Instant::now() >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = in_handle.join();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("git command timed out after {}s", timeout.as_secs()),
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    };
    let _ = in_handle.join();
    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();
    if (stdout_bytes.len() as u64) > MAX_CHECKPOINT_GIT_STDOUT_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "git command stdout exceeded {} MiB limit",
                MAX_CHECKPOINT_GIT_STDOUT_BYTES / (1024 * 1024)
            ),
        ));
    }
    Ok(std::process::Output {
        status,
        stdout: stdout_bytes,
        stderr: stderr_bytes,
    })
}

fn encode_nul_paths(paths: &[String]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(paths.iter().map(|p| p.len() + 1).sum());
    for rel in paths {
        bytes.extend_from_slice(rel.as_bytes());
        bytes.push(0);
    }
    bytes
}

/// Discovers any configured `filter.<name>.{clean,smudge,process,required}` or
/// `merge.<name>.driver` keys across effective Git config scopes (repo-local `.git/config`,
/// worktree config, `[include]`, global config) and returns `-c` override arguments that
/// neutralize every custom filter and merge driver so `.gitattributes` entries can never execute
/// arbitrary commands during host-side `git status`, `git diff`, `git add`, `git apply --3way`,
/// `git worktree`, or `git checkout-index`. Fails closed if `git config` errors or a subsection
/// contains characters (`=`, `\n`, `\r`, or invalid UTF-8) that cannot be safely overridden via
/// `-c`.
pub(crate) fn collect_git_filter_override_args(repo_root: &Path) -> anyhow::Result<Vec<String>> {
    use std::collections::BTreeSet;

    #[cfg(windows)]
    let dev_null = "NUL";
    #[cfg(not(windows))]
    let dev_null = "/dev/null";

    let mut cmd = std::process::Command::new("git");
    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        &format!("core.hooksPath={dev_null}"),
        "config",
        "--null",
        "--name-only",
        "--get-regexp",
        r"^(filter\..*\.(clean|smudge|process|required)|merge\..*\.driver)$",
    ])
    .current_dir(crate::fs_util::strip_windows_verbatim_prefix(
        repo_root.to_path_buf(),
    ))
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN");
    crate::secrets::strip_provider_env(&mut cmd, &[]);
    let out = run_git_cmd_with_timeout(&mut cmd, GIT_FILTER_INSPECT_TIMEOUT)?;

    match out.status.code() {
        Some(1) => return Ok(Vec::new()),
        Some(0) => {}
        _ => {
            anyhow::bail!(
                "failed to inspect git filter/merge configuration: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
    }

    let mut filter_subsections: BTreeSet<String> = BTreeSet::new();
    let mut merge_subsections: BTreeSet<String> = BTreeSet::new();
    for raw_key in out.stdout.split(|&b| b == 0).filter(|s| !s.is_empty()) {
        let key = std::str::from_utf8(raw_key).map_err(|_| {
            anyhow::anyhow!("refusing to run git command with non-UTF-8 filter/merge config key")
        })?;
        let (is_filter, rest) = if let Some(rest) = key.strip_prefix("filter.") {
            (true, rest)
        } else if let Some(rest) = key.strip_prefix("merge.") {
            (false, rest)
        } else {
            anyhow::bail!("unexpected git filter/merge config key `{key}`");
        };
        let (subsection, _leaf) = rest.rsplit_once('.').ok_or_else(|| {
            anyhow::anyhow!("malformed git filter/merge config key `{key}`")
        })?;
        if subsection.is_empty()
            || subsection.contains('=')
            || subsection.contains('\n')
            || subsection.contains('\r')
        {
            anyhow::bail!(
                "refusing to run git command with un-overridable subsection `{subsection}`"
            );
        }
        if is_filter {
            if subsection != "lfs" {
                filter_subsections.insert(subsection.to_string());
            }
        } else {
            merge_subsections.insert(subsection.to_string());
        }
    }

    let mut args =
        Vec::with_capacity(filter_subsections.len() * 8 + merge_subsections.len() * 2);
    for sub in filter_subsections {
        args.push("-c".to_string());
        args.push(format!("filter.{sub}.clean="));
        args.push("-c".to_string());
        args.push(format!("filter.{sub}.smudge="));
        args.push("-c".to_string());
        args.push(format!("filter.{sub}.process="));
        args.push("-c".to_string());
        args.push(format!("filter.{sub}.required=false"));
    }
    for sub in merge_subsections {
        args.push("-c".to_string());
        args.push(format!("merge.{sub}.driver=false"));
    }
    Ok(args)
}

/// Builds a [`hardened_git_cmd`] with pre-collected custom `filter.<name>.*` override arguments
/// so every command in a checkpoint snapshot/restore pipeline (including `add`, `write-tree`,
/// `read-tree`, `diff-tree`, and `checkout-index`) is protected against `.gitattributes` filters.
fn hardened_git_cmd_with_overrides(
    repo_root: &Path,
    filter_args: &[String],
) -> std::process::Command {
    let mut cmd = hardened_git_cmd(repo_root);
    if !filter_args.is_empty() {
        cmd.args(filter_args);
    }
    cmd
}

/// Resolves the Git repository root (`--show-toplevel`) only when `workspace_root` itself is the
/// repository root (preventing accidental snapshots of a parent Git repo outside the workspace).
/// Returns `true` when `dir` is unsafe for automatic Git snapshotting:
/// - filesystem root (`/` or `C:\`),
/// - the user's `$HOME` directory (often a massive tree or dotfiles repo), or
/// - equal to or an ancestor of Entropy's own config or application-data directories.
pub(crate) fn is_unsafe_git_snapshot_dir(dir: &Path) -> bool {
    let home = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
    let mut protected = Vec::new();
    if let Some(cfg_dir) = crate::config::EntropyConfig::global_path()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        protected.push(cfg_dir);
    }
    if let Some(proj) = directories::ProjectDirs::from("me", "aagedal", "Entropy") {
        protected.push(proj.data_dir().to_path_buf());
    }
    is_unsafe_git_snapshot_dir_with(dir, home.as_deref(), &protected)
}

fn normalize_snapshot_guard_path(path: &Path) -> PathBuf {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    crate::fs_util::strip_windows_verbatim_prefix(resolved)
}

fn is_unsafe_git_snapshot_dir_with(
    dir: &Path,
    home: Option<&Path>,
    protected_dirs: &[PathBuf],
) -> bool {
    let norm = normalize_snapshot_guard_path(dir);
    if norm.parent().is_none() {
        return true;
    }
    if let Some(home_dir) = home {
        let norm_home = normalize_snapshot_guard_path(home_dir);
        if norm == norm_home {
            return true;
        }
    }
    for state_dir in protected_dirs {
        let norm_state = normalize_snapshot_guard_path(state_dir);
        if norm_state.starts_with(&norm) {
            return true;
        }
    }
    false
}

fn git_root_matching_workspace(workspace_root: &Path) -> Option<PathBuf> {
    if is_unsafe_git_snapshot_dir(workspace_root) {
        return None;
    }

    let mut rev_cmd = hardened_git_cmd(workspace_root);
    rev_cmd.args(["rev-parse", "--show-toplevel"]);
    let out = run_git_cmd_with_timeout(&mut rev_cmd, GIT_FILTER_INSPECT_TIMEOUT).ok()?;
    if !out.status.success() {
        return None;
    }
    let toplevel = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let canon_ws = std::fs::canonicalize(workspace_root).ok()?;
    let canon_top = std::fs::canonicalize(&toplevel).ok()?;
    if canon_ws == canon_top && !is_unsafe_git_snapshot_dir(&canon_top) {
        Some(canon_top)
    } else {
        None
    }
}

/// RAII guard for a private temporary `GIT_INDEX_FILE` inside a dedicated `0700` directory.
struct PrivateTempIndex {
    dir: PathBuf,
    index_path: PathBuf,
}

impl PrivateTempIndex {
    fn create(kind: &str) -> Option<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static IDX_SEQ: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        for _ in 0..32 {
            let seq = IDX_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut rand_bytes = [0u8; 8];
            let _ = getrandom::fill(&mut rand_bytes);
            let rand_hex = hex::encode(rand_bytes);
            let dir = base.join(format!(
                "entropy-git-{kind}-{}-{seq}-{rand_hex}",
                std::process::id()
            ));
            let create_res = {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt as _;
                    let mut builder = std::fs::DirBuilder::new();
                    builder.mode(0o700);
                    builder.create(&dir)
                }
                #[cfg(not(unix))]
                {
                    std::fs::create_dir(&dir)
                }
            };
            match create_res {
                Ok(()) => {
                    let index_path = dir.join("index");
                    return Some(Self { dir, index_path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return None,
            }
        }
        None
    }

    fn path(&self) -> &Path {
        &self.index_path
    }
}

impl Drop for PrivateTempIndex {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.index_path);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Captures a deduplicated Git tree OID of the full working tree (tracked + untracked non-ignored
/// files) using an isolated temporary `GIT_INDEX_FILE` so the repository's real `.git/index` is
/// never modified. Returns `None` outside a Git repo or if `git` fails.
pub fn capture_git_tree_snapshot(repo_root: &Path) -> Option<String> {
    if is_unsafe_git_snapshot_dir(repo_root) {
        return None;
    }

    let tmp_guard = PrivateTempIndex::create("ckpt")?;
    let tmp_index = tmp_guard.path();

    let filter_args = collect_git_filter_override_args(repo_root).ok()?;

    // Confirm `repo_root` is STILL the exact git work-tree root (blocking mid-turn `core.worktree`
    // tampering in `.git/config` from staging files outside `repo_root`, e.g. `$HOME`) and resolve
    // the real index path so we can seed `tmp_index` with its existing stat-cache entries.
    let mut probe_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
    probe_cmd.args([
        "rev-parse",
        "--is-inside-work-tree",
        "--show-toplevel",
        "--git-dir",
        "--git-path",
        "index",
    ]);
    let probe = run_git_cmd_with_timeout(&mut probe_cmd, CHECKPOINT_GIT_TIMEOUT).ok()?;
    if !probe.status.success() {
        return None;
    }
    let probe_out = String::from_utf8_lossy(&probe.stdout);
    let mut probe_lines = probe_out.lines();
    if probe_lines.next().map(str::trim) != Some("true") {
        return None;
    }
    let toplevel = probe_lines.next().map(str::trim).filter(|s| !s.is_empty())?;
    let canon_repo = std::fs::canonicalize(repo_root).ok()?;
    let canon_top = std::fs::canonicalize(toplevel).ok()?;
    if canon_top != canon_repo || is_unsafe_git_snapshot_dir(&canon_top) {
        return None;
    }
    let git_dir_raw = probe_lines.next().map(str::trim).filter(|s| !s.is_empty());
    if let Some(index_rel) = probe_lines.next().map(str::trim).filter(|s| !s.is_empty()) {
        let real_index = {
            let p = Path::new(index_rel);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                crate::fs_util::join_git_rel_path(repo_root, index_rel)
            }
        };
        let within_git_dir = git_dir_raw.is_some_and(|gd| {
            let gd_path = {
                let p = Path::new(gd);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    crate::fs_util::join_git_rel_path(repo_root, gd)
                }
            };
            let Ok(canon_gd) = std::fs::canonicalize(&gd_path) else {
                return false;
            };
            let Ok(canon_idx) = std::fs::canonicalize(&real_index) else {
                return false;
            };
            canon_idx.starts_with(&canon_gd)
        });
        if within_git_dir
            && let Ok(meta) = std::fs::symlink_metadata(&real_index)
            && meta.is_file()
            && !meta.file_type().is_symlink()
        {
            let _ = std::fs::copy(&real_index, tmp_index);
        }
    }

    // Stage the entire working tree into the temporary index file without line-ending translation
    // or clean/process filters so Windows `core.autocrlf=true` never corrupts bytes and custom
    // repo-local `[filter "<name>"]` commands can never execute.
    let mut add_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
    add_cmd
        .args(["-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "add", "-A"])
        .env("GIT_INDEX_FILE", tmp_index);
    let add = run_git_cmd_with_timeout(&mut add_cmd, CHECKPOINT_GIT_TIMEOUT).ok()?;
    if !add.status.success() {
        return None;
    }

    // `git write-tree` may also re-invoke clean/process filters for racy-git index entries, so it
    // must receive the same custom filter overrides.
    let mut write_tree_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
    write_tree_cmd
        .args(["write-tree"])
        .env("GIT_INDEX_FILE", tmp_index);
    let write_tree = run_git_cmd_with_timeout(&mut write_tree_cmd, CHECKPOINT_GIT_TIMEOUT).ok()?;
    if !write_tree.status.success() {
        return None;
    }
    let oid = String::from_utf8_lossy(&write_tree.stdout).trim().to_string();
    if oid.len() >= 7 && oid.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(oid)
    } else {
        None
    }
}

fn validate_git_tree_oid(oid: &str) -> anyhow::Result<()> {
    if oid.len() < 7 || oid.len() > 64 || !oid.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("invalid git tree OID `{oid}`");
    }
    Ok(())
}

/// Computes a unified diff between two Git tree OIDs (or between `from_tree` and a fresh working
/// tree snapshot when `to_tree` is `None`).
pub fn diff_git_trees(
    repo_root: &Path,
    from_tree: &str,
    to_tree: Option<&str>,
) -> anyhow::Result<String> {
    validate_git_tree_oid(from_tree)?;
    let target = match to_tree {
        Some(t) => {
            validate_git_tree_oid(t)?;
            t.to_string()
        }
        None => capture_git_tree_snapshot(repo_root)
            .ok_or_else(|| anyhow::anyhow!("unable to snapshot current git working tree"))?,
    };
    let filter_args = collect_git_filter_override_args(repo_root)?;
    let mut diff_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
    diff_cmd.args([
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "diff-tree",
        "-p",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        from_tree,
        &target,
        "--",
    ]);
    let out = run_git_cmd_with_timeout(&mut diff_cmd, CHECKPOINT_GIT_TIMEOUT)?;
    if !out.status.success() {
        anyhow::bail!(
            "git diff-tree failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Restores the working tree under `repo_root` to match `tree_oid` using a temporary
/// `GIT_INDEX_FILE` so the user's staged index is preserved. Files created since `tree_oid`
/// (excluding `.gitignore`d artifacts) are removed and only modified/deleted files are checked out.
pub fn restore_git_tree_snapshot(repo_root: &Path, tree_oid: &str) -> anyhow::Result<RestoreReport> {
    restore_git_tree_snapshot_with_current(repo_root, tree_oid, None)
}

fn restore_git_tree_snapshot_with_current(
    repo_root: &Path,
    tree_oid: &str,
    precomputed_current_tree: Option<&str>,
) -> anyhow::Result<RestoreReport> {
    if tree_oid.len() < 7 || !tree_oid.bytes().all(|b| b.is_ascii_hexdigit()) {
        anyhow::bail!("invalid git tree OID `{tree_oid}`");
    }
    if git_root_matching_workspace(repo_root).is_none() {
        anyhow::bail!("refusing to restore git checkpoint outside matching repository root");
    }
    let filter_args = collect_git_filter_override_args(repo_root)?;
    let current_tree = match precomputed_current_tree {
        Some(oid) => oid.to_string(),
        None => capture_git_tree_snapshot(repo_root)
            .ok_or_else(|| anyhow::anyhow!("could not inspect current git working tree"))?,
    };

    // Compute exact changed/added/deleted paths between `tree_oid` and `current_tree`.
    let mut diff_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
    diff_cmd.args([
        "diff-tree",
        "-r",
        "--no-renames",
        "--name-status",
        "-z",
        tree_oid,
        &current_tree,
    ]);
    let diff = run_git_cmd_with_timeout(&mut diff_cmd, CHECKPOINT_GIT_TIMEOUT)?;
    if !diff.status.success() {
        anyhow::bail!(
            "git diff-tree failed: {}",
            String::from_utf8_lossy(&diff.stderr).trim()
        );
    }

    let mut to_remove: Vec<(String, PathBuf)> = Vec::new();
    let mut to_restore: Vec<PathBuf> = Vec::new();
    let mut to_restore_rel: Vec<String> = Vec::new();
    let parts: Vec<&[u8]> = diff.stdout.split(|&b| b == 0).filter(|s| !s.is_empty()).collect();
    let mut i = 0usize;
    while i + 1 < parts.len() {
        let status = String::from_utf8_lossy(parts[i]);
        let rel = String::from_utf8_lossy(parts[i + 1]).into_owned();
        i += 2;
        if rel.is_empty()
            || Path::new(&rel).components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            continue;
        }
        if status.starts_with('A') {
            let full = crate::fs_util::join_git_rel_path(repo_root, &rel);
            to_remove.push((rel, full));
        } else {
            to_restore.push(crate::fs_util::join_git_rel_path(repo_root, &rel));
            to_restore_rel.push(rel);
        }
    }

    let mut report = RestoreReport::default();
    if to_remove.is_empty() && to_restore.is_empty() {
        return Ok(report);
    }

    let tmp_guard = PrivateTempIndex::create("restore")
        .ok_or_else(|| anyhow::anyhow!("failed to create private temporary git index directory"))?;
    let tmp_index = tmp_guard.path();

    // Load `tree_oid` into the temporary index BEFORE deleting any newly added files so an invalid
    // or GC'd tree OID aborts cleanly without permanently removing working-tree files.
    if !to_restore_rel.is_empty() {
        let mut rt_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
        rt_cmd
            .args(["read-tree", tree_oid])
            .env("GIT_INDEX_FILE", tmp_index);
        let rt = run_git_cmd_with_timeout(&mut rt_cmd, CHECKPOINT_GIT_TIMEOUT)?;
        if !rt.status.success() {
            anyhow::bail!(
                "git read-tree failed: {}",
                String::from_utf8_lossy(&rt.stderr).trim()
            );
        }
    }

    // If any `.gitignore` file was added, modified, or removed during the turn:
    // 1. Restore pre-turn `.gitignore` entries from `tree_oid` FIRST so pre-existing gitignored
    //    directories (which may themselves contain nested `.gitignore` files) are recognized as
    //    ignored again before removing anything.
    // 2. Process `added_gitignores` shallowest-first, querying `git check-ignore --no-index` at
    //    each depth so pre-existing gitignored nested `.gitignore` files are preserved while
    //    genuinely turn-added `.gitignore` files are removed before checking deeper paths.
    // 3. Exclude any remaining `to_remove` paths that are ignored under `tree_oid` so `/undo`
    //    never deletes pre-existing gitignored user files.
    // Fail closed if restoring `.gitignore`, removing a turn-added `.gitignore`, or querying
    // `git check-ignore` fails so we never delete gitignored user files on an error/timeout.
    let mut added_gitignores: Vec<(String, PathBuf)> = Vec::new();
    let mut non_gitignore_to_remove: Vec<(String, PathBuf)> = Vec::with_capacity(to_remove.len());
    for entry in to_remove {
        if entry.0 == ".gitignore" || entry.0.ends_with("/.gitignore") {
            added_gitignores.push(entry);
        } else {
            non_gitignore_to_remove.push(entry);
        }
    }
    let mut to_remove = non_gitignore_to_remove;

    let gitignore_restore_rels: Vec<String> = to_restore_rel
        .iter()
        .filter(|rel| *rel == ".gitignore" || rel.ends_with("/.gitignore"))
        .cloned()
        .collect();
    let check_ignore_rels = |rels: &[String]| -> anyhow::Result<BTreeSet<String>> {
        if rels.is_empty() {
            return Ok(BTreeSet::new());
        }
        let mut ci_cmd = hardened_git_cmd(repo_root);
        ci_cmd.args(["check-ignore", "--no-index", "--stdin", "-z"]);
        let ci_out = run_git_cmd_with_stdin_and_timeout(
            &mut ci_cmd,
            encode_nul_paths(rels),
            CHECKPOINT_GIT_TIMEOUT,
        )
        .map_err(|e| {
            anyhow::anyhow!("failed to check ignored paths before pruning new files: {e}")
        })?;
        if !ci_out.status.success() && ci_out.status.code() != Some(1) {
            anyhow::bail!(
                "git check-ignore failed during restore: {}",
                String::from_utf8_lossy(&ci_out.stderr).trim()
            );
        }
        Ok(ci_out
            .stdout
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
            .collect())
    };

    if !gitignore_restore_rels.is_empty() && (!to_remove.is_empty() || !added_gitignores.is_empty())
    {
        let mut gi_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
        gi_cmd
            .args([
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.safecrlf=false",
                "checkout-index",
                "-f",
                "--stdin",
                "-z",
            ])
            .env("GIT_INDEX_FILE", tmp_index);
        let gi_out = run_git_cmd_with_stdin_and_timeout(
            &mut gi_cmd,
            encode_nul_paths(&gitignore_restore_rels),
            CHECKPOINT_GIT_TIMEOUT,
        )
        .map_err(|e| {
            anyhow::anyhow!("failed to restore .gitignore before pruning new files: {e}")
        })?;
        if !gi_out.status.success() {
            anyhow::bail!(
                "git checkout-index (.gitignore) failed: {}",
                String::from_utf8_lossy(&gi_out.stderr).trim()
            );
        }
    }

    let mut removed_any_added_gitignore = false;
    if !added_gitignores.is_empty() {
        added_gitignores.sort_by_key(|(rel, _)| rel.matches('/').count());
        let mut idx = 0usize;
        while idx < added_gitignores.len() {
            let depth = added_gitignores[idx].0.matches('/').count();
            let mut end = idx + 1;
            while end < added_gitignores.len()
                && added_gitignores[end].0.matches('/').count() == depth
            {
                end += 1;
            }
            let level = &added_gitignores[idx..end];
            let level_rels: Vec<String> = level.iter().map(|(rel, _)| rel.clone()).collect();
            let ignored_gi = check_ignore_rels(&level_rels)?;
            for (rel, path) in level {
                if ignored_gi.contains(rel) {
                    continue;
                }
                if let Ok(meta) = std::fs::symlink_metadata(path) {
                    #[cfg(windows)]
                    if meta.permissions().readonly() {
                        let mut perms = meta.permissions();
                        #[allow(clippy::permissions_set_readonly_false)]
                        perms.set_readonly(false);
                        let _ = std::fs::set_permissions(path, perms);
                    }
                    #[cfg(not(windows))]
                    let _ = meta;
                    if let Err(err) = std::fs::remove_file(path) {
                        if !to_remove.is_empty() || end < added_gitignores.len() {
                            anyhow::bail!(
                                "failed to remove added .gitignore {} before pruning new files: {err}",
                                path.display()
                            );
                        }
                    } else {
                        removed_any_added_gitignore = true;
                        report.removed.push(path.clone());
                        let mut parent = path.parent();
                        while let Some(dir) = parent {
                            if dir == repo_root || !dir.starts_with(repo_root) {
                                break;
                            }
                            if std::fs::remove_dir(dir).is_err() {
                                break;
                            }
                            parent = dir.parent();
                        }
                    }
                }
            }
            idx = end;
        }
    }

    if !to_remove.is_empty()
        && (!gitignore_restore_rels.is_empty() || removed_any_added_gitignore)
    {
        let rels: Vec<String> = to_remove.iter().map(|(rel, _)| rel.clone()).collect();
        let ignored_rels = check_ignore_rels(&rels)?;
        if !ignored_rels.is_empty() {
            to_remove.retain(|(rel, _)| !ignored_rels.contains(rel));
        }
    }

    // Remove newly added files (and prune any newly empty directories blocking restored files)
    // BEFORE `git checkout-index` so file-to-directory replacements restore cleanly.
    let canon_roots = std::fs::canonicalize(repo_root).ok().map(|r| vec![r]);
    for (_, path) in to_remove {
        validate_checkpoint_target(&path, canon_roots.as_deref())?;
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            #[cfg(windows)]
            if meta.permissions().readonly() {
                let mut perms = meta.permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = std::fs::set_permissions(&path, perms);
            }
            let remove_res = if !meta.file_type().is_symlink() && meta.is_dir() {
                std::fs::remove_dir(&path)
            } else {
                std::fs::remove_file(&path)
            };
            match remove_res {
                Ok(()) => {
                    report.removed.push(path.clone());
                    let mut parent = path.parent();
                    while let Some(dir) = parent {
                        if dir == repo_root || !dir.starts_with(repo_root) {
                            break;
                        }
                        if std::fs::remove_dir(dir).is_err() {
                            break;
                        }
                        parent = dir.parent();
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) => {}
                Err(e) => return Err(e.into()),
            }
        }
    }

    // If a tracked file was replaced by an empty directory during the turn, remove the obstructing
    // empty directory before `git checkout-index` so restoration doesn't fail with EISDIR.
    for path in &to_restore {
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && !meta.file_type().is_symlink()
            && meta.is_dir()
        {
            let _ = std::fs::remove_dir(path);
        }
    }

    if !to_restore_rel.is_empty() {
        let mut co_cmd = hardened_git_cmd_with_overrides(repo_root, &filter_args);
        co_cmd
            .args([
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.safecrlf=false",
                "checkout-index",
                "-f",
                "--stdin",
                "-z",
            ])
            .env("GIT_INDEX_FILE", tmp_index);
        let co = run_git_cmd_with_stdin_and_timeout(
            &mut co_cmd,
            encode_nul_paths(&to_restore_rel),
            CHECKPOINT_GIT_TIMEOUT,
        )?;
        if !co.status.success() {
            anyhow::bail!(
                "git checkout-index failed: {}",
                String::from_utf8_lossy(&co.stderr).trim()
            );
        }
        report.restored = to_restore;
    }
    Ok(report)
}

/// Filters `files` down to paths that the Git-tree snapshot cannot restore on its own:
/// - paths ignored by the current `.gitignore`,
/// - pre-existing files (`Some(_)`) that were absent from `tree_before` (e.g. gitignored before
///   the turn even if `.gitignore` was later edited so they are no longer ignored), and
/// - newly created files (`None`) absent from `tree_before` when `.gitignore` changed during the
///   turn (since `/undo` restores pre-turn `.gitignore` before pruning `to_remove`).
fn retain_git_ignored_files(
    repo_root: &Path,
    tree_before: &str,
    tree_after: &str,
    files: BTreeMap<PathBuf, Option<Vec<u8>>>,
) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    if files.is_empty() {
        return files;
    }
    let mut rel_to_orig: Vec<(String, PathBuf)> = Vec::with_capacity(files.len());
    for p in files.keys() {
        let canon = crate::fs_util::resolve_real_path(p).unwrap_or_else(|| p.clone());
        if let Ok(rel) = canon.strip_prefix(repo_root) {
            let rel_posix = rel.to_string_lossy().replace('\\', "/");
            if !rel_posix.is_empty() {
                rel_to_orig.push((rel_posix, p.clone()));
            }
        }
    }
    if rel_to_orig.is_empty() {
        return BTreeMap::new();
    }
    let rels: Vec<String> = rel_to_orig.iter().map(|(rel, _)| rel.clone()).collect();
    let mut ci_cmd = hardened_git_cmd(repo_root);
    ci_cmd.args(["check-ignore", "--no-index", "--stdin", "-z"]);
    let Ok(out) = run_git_cmd_with_stdin_and_timeout(
        &mut ci_cmd,
        encode_nul_paths(&rels),
        CHECKPOINT_GIT_TIMEOUT,
    ) else {
        return files;
    };
    // `git check-ignore` exits 0 when at least one path is ignored, 1 when none are ignored.
    if !out.status.success() && out.status.code() != Some(1) {
        return files;
    }
    let ignored_rels: BTreeSet<String> = out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
        .collect();

    // Query which candidate paths actually existed in `tree_before` so pre-turn gitignored files
    // whose `.gitignore` rule was removed during the turn keep their per-file pre-turn snapshot.
    let mut in_tree_before: BTreeSet<String> = BTreeSet::new();
    for chunk in rels.chunks(256) {
        let mut ls_cmd = hardened_git_cmd(repo_root);
        ls_cmd
            .args(["ls-tree", "-r", "--name-only", "-z", tree_before, "--"])
            .args(chunk);
        let Ok(ls_out) = run_git_cmd_with_timeout(&mut ls_cmd, CHECKPOINT_GIT_TIMEOUT) else {
            return files;
        };
        if !ls_out.status.success() {
            return files;
        }
        for s in ls_out.stdout.split(|&b| b == 0).filter(|s| !s.is_empty()) {
            in_tree_before.insert(String::from_utf8_lossy(s).replace('\\', "/"));
        }
    }

    let gitignore_changed = {
        let mut dt_cmd = hardened_git_cmd(repo_root);
        dt_cmd.args([
            "diff-tree",
            "-r",
            "--no-renames",
            "--name-only",
            "-z",
            tree_before,
            tree_after,
        ]);
        match run_git_cmd_with_timeout(&mut dt_cmd, CHECKPOINT_GIT_TIMEOUT) {
            Ok(dt_out) if dt_out.status.success() => dt_out
                .stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .any(|s| {
                    let p = String::from_utf8_lossy(s).replace('\\', "/");
                    p == ".gitignore" || p.ends_with("/.gitignore")
                }),
            _ => true,
        }
    };

    let orig_to_rel: BTreeMap<PathBuf, String> = rel_to_orig
        .into_iter()
        .map(|(rel, orig)| (orig, rel))
        .collect();
    files
        .into_iter()
        .filter(|(p, contents)| {
            let Some(rel) = orig_to_rel.get(p) else {
                return false;
            };
            if ignored_rels.contains(rel) {
                return true;
            }
            if !in_tree_before.contains(rel) {
                return contents.is_some() || gitignore_changed;
            }
            false
        })
        .collect()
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

    #[cfg(unix)]
    let existing_mode: Option<u32> = {
        use std::os::unix::fs::PermissionsExt as _;
        existing_perms.as_ref().map(|p| p.mode() & 0o777)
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
            opts.mode(existing_mode.unwrap_or(0o666));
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
        #[cfg(unix)]
        if let Some(mode) = existing_mode {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = file.set_permissions(std::fs::Permissions::from_mode(mode));
        }
        file.sync_all()?;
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
        crate::fs_util::sync_parent_dir(path);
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
    git_baseline: std::sync::OnceLock<(PathBuf, String)>,
}

impl CheckpointRecorder {
    pub fn new(turn_message_index: usize, label: impl Into<String>) -> Self {
        Self {
            turn_message_index,
            label: label.into(),
            files: Mutex::new(BTreeMap::new()),
            skipped: Mutex::new(BTreeSet::new()),
            git_baseline: std::sync::OnceLock::new(),
        }
    }

    /// Captures a deduplicated pre-turn Git tree OID for `workspace_root` (if it is the root of a
    /// Git repository) and stores it on this recorder. Safe to invoke on a blocking worker pool
    /// after constructing [`Self::new`] so UI/async loops never block on `git add -A`.
    pub fn capture_git_baseline_in_workspace(&self, workspace_root: &Path) {
        if self.git_baseline.get().is_some() {
            return;
        }
        if let Some(repo_root) = git_root_matching_workspace(workspace_root)
            && let Some(tree_oid) = capture_git_tree_snapshot(&repo_root)
        {
            let _ = self.git_baseline.set((repo_root, tree_oid));
        }
    }

    /// Creates a checkpoint recorder bound to `workspace_root`. When `workspace_root` is itself
    /// the root of a Git repository, captures a deduplicated pre-turn Git tree OID using a
    /// temporary `GIT_INDEX_FILE` so turns inside Git repos produce compact Git-tree checkpoints
    /// (falling back seamlessly to per-file base64 snapshots outside Git repos).
    pub fn new_in_workspace(
        turn_message_index: usize,
        label: impl Into<String>,
        workspace_root: &Path,
    ) -> Self {
        let rec = Self::new(turn_message_index, label);
        rec.capture_git_baseline_in_workspace(workspace_root);
        rec
    }

    /// Returns `true` if `path` has already been captured or skipped during this turn.
    pub fn has_recorded(&self, path: &Path) -> bool {
        let key = crate::fs_util::strip_windows_verbatim_prefix(path.to_path_buf());
        let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(&key) {
            return true;
        }
        drop(guard);
        let skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        skipped.contains(&key)
    }

    /// Captures the current on-disk state of `path` if not already captured during this turn.
    ///
    /// Never holds the recorder mutexes across filesystem metadata or file-read I/O so concurrent
    /// tool workers do not block one another while snapshotting large files.
    pub fn record_before_write(&self, path: &Path) {
        let key = crate::fs_util::strip_windows_verbatim_prefix(path.to_path_buf());
        {
            let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
            let skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
            if guard.contains_key(&key) || skipped.contains(&key) {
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
        if guard.contains_key(&key) || skipped.contains(&key) {
            return;
        }
        match captured {
            Captured::Snapshot(bytes) => {
                guard.insert(key, bytes);
            }
            Captured::Skip => {
                skipped.insert(key);
            }
        }
    }

    /// Records an explicit pre-change snapshot for `path` (e.g. `HEAD` bytes or `None` for newly
    /// created untracked files detected after a `bash` command) if not already recorded this turn.
    pub fn record_initial_bytes(&self, path: &Path, original: Option<Vec<u8>>) {
        let key = crate::fs_util::strip_windows_verbatim_prefix(path.to_path_buf());
        let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let mut skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(&key) || skipped.contains(&key) {
            return;
        }
        if original
            .as_ref()
            .is_some_and(|b| b.len() as u64 > MAX_CHECKPOINT_FILE_BYTES)
        {
            skipped.insert(key);
            return;
        }
        guard.insert(key, original);
    }

    /// Returns `true` when this recorder already holds a Git-tree baseline covering
    /// `canon_workspace`, so per-`bash` `git status` snapshots of non-ignored files would be
    /// redundant and discarded at turn end.
    pub(crate) fn has_git_baseline_for(&self, canon_workspace: &Path) -> bool {
        self.git_baseline
            .get()
            .is_some_and(|(repo_root, _)| canon_workspace.starts_with(repo_root))
    }

    /// Clones the recorded snapshots into a [`TurnCheckpoint`], or `None` if no files changed.
    pub fn finish(&self) -> Option<TurnCheckpoint> {
        let files = self.files.lock().unwrap_or_else(|e| e.into_inner()).clone();
        self.build_checkpoint(files)
    }

    /// Moves the recorded snapshots out into a [`TurnCheckpoint`] without cloning file buffers,
    /// or returns `None` if no files changed. Clears the recorder's internal maps.
    pub fn take_finish(&self) -> Option<TurnCheckpoint> {
        let files = {
            let mut guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
            let mut skipped = self.skipped.lock().unwrap_or_else(|e| e.into_inner());
            let files = std::mem::take(&mut *guard);
            skipped.clear();
            files
        };
        self.build_checkpoint(files)
    }

    fn build_checkpoint(
        &self,
        files: BTreeMap<PathBuf, Option<Vec<u8>>>,
    ) -> Option<TurnCheckpoint> {
        if let Some((repo_root, tree_before)) = self.git_baseline.get() {
            let tree_after = capture_git_tree_snapshot(repo_root);
            let Some(tree_after) = tree_after else {
                // With a baseline, per-`bash` snapshots were skipped, so the git tree is the only
                // record of shell-made changes. The after-snapshot failing (a file the agent made
                // unreadable, e.g. root-owned output from `docker run`, or a timeout) must not
                // drop it: restore recomputes the current tree itself, and fails loudly if it
                // still can't, instead of `/undo` silently skipping the shell changes. Keep every
                // per-file snapshot too, since ignored files can't be told apart without it.
                tracing::warn!(
                    repo = %repo_root.display(),
                    "end-of-turn git snapshot failed; keeping the turn-start tree for /undo"
                );
                return Some(TurnCheckpoint {
                    turn_message_index: self.turn_message_index,
                    label: self.label.clone(),
                    files,
                    git_tree_before: Some(tree_before.clone()),
                    git_repo_root: Some(repo_root.clone()),
                });
            };
            if tree_after != *tree_before {
                let mut in_repo = BTreeMap::new();
                let mut outside_repo = BTreeMap::new();
                for (p, contents) in files {
                    let canon = crate::fs_util::resolve_real_path(&p).unwrap_or_else(|| p.clone());
                    if canon.starts_with(repo_root) {
                        in_repo.insert(p, contents);
                    } else {
                        outside_repo.insert(p, contents);
                    }
                }
                // Keep per-file snapshots for `.gitignore`d in-repo files (which empty-index
                // `git add -A` skips, including pre-turn ignored files whose `.gitignore` changed)
                // plus any files edited in extra writable folders outside the git repository so
                // `/undo` restores both the repo tree and external edits.
                let mut retained =
                    retain_git_ignored_files(repo_root, tree_before, &tree_after, in_repo);
                retained.extend(outside_repo);
                return Some(TurnCheckpoint {
                    turn_message_index: self.turn_message_index,
                    label: self.label.clone(),
                    files: retained,
                    git_tree_before: Some(tree_before.clone()),
                    git_repo_root: Some(repo_root.clone()),
                });
            }
            if files.is_empty() {
                return None;
            }
        }
        if files.is_empty() {
            return None;
        }
        Some(TurnCheckpoint {
            turn_message_index: self.turn_message_index,
            label: self.label.clone(),
            files,
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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
            git_tree_before: None,
            git_repo_root: None,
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

    #[test]
    fn workspace_recorder_uses_git_tree_checkpoints_inside_git_repo_and_falls_back_outside() {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!(
            "entropy-ckpt-git-auto-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("app.rs");
        std::fs::write(&file, "fn main() { println!(\"v1\"); }\n").unwrap();

        // 1. Outside a Git repo: falls back to portable per-file base64 snapshots.
        let rec_plain = CheckpointRecorder::new_in_workspace(0, "plain edit", &dir);
        rec_plain.record_before_write(&file);
        std::fs::write(&file, "fn main() { println!(\"v2\"); }\n").unwrap();
        let ckpt_plain = rec_plain.take_finish().expect("expected file checkpoint");
        assert!(ckpt_plain.git_tree_before.is_none());
        assert_eq!(ckpt_plain.files.len(), 1);
        ckpt_plain.restore_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "fn main() { println!(\"v1\"); }\n"
        );

        // 2. Inside a Git repo: automatically produces a deduplicated Git-tree checkpoint.
        if Command::new("git").arg("init").current_dir(&dir).status().is_ok_and(|s| s.success()) {
            let rec_git = CheckpointRecorder::new_in_workspace(1, "git edit", &dir);
            rec_git.record_before_write(&file);
            std::fs::write(&file, "fn main() { println!(\"v3\"); }\n").unwrap();
            let extra = dir.join("created.txt");
            std::fs::write(&extra, "hello\n").unwrap();

            let ckpt_git = rec_git.take_finish().expect("expected git-tree checkpoint");
            assert!(
                ckpt_git.files.is_empty() && ckpt_git.git_tree_before.is_some(),
                "expected compact git-tree checkpoint: {ckpt_git:?}"
            );
            let (report, redo) = ckpt_git.restore_with_redo_in(std::slice::from_ref(&dir)).unwrap();
            assert_eq!(
                std::fs::read_to_string(&file).unwrap(),
                "fn main() { println!(\"v1\"); }\n"
            );
            assert!(!extra.exists(), "created file should be removed on restore");
            assert!(!report.restored.is_empty() || !report.removed.is_empty());
            assert!(redo.git_tree_before.is_some());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn git_tree_checkpoint_survives_a_failed_end_of_turn_snapshot() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        if unsafe { libc::geteuid() } == 0 {
            // Root can read the 0000 file, so the end-of-turn snapshot would not fail.
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "entropy-ckpt-git-snapfail-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        if !Command::new("git")
            .arg("init")
            .current_dir(&dir)
            .status()
            .is_ok_and(|s| s.success())
        {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let tracked = dir.join("main.rs");
        std::fs::write(&tracked, "v1\n").unwrap();

        let rec = CheckpointRecorder::new_in_workspace(0, "shell edit", &dir);
        assert!(rec.has_git_baseline_for(&dir.canonicalize().unwrap()));
        // A shell command changes a tracked file (no per-file snapshot, the baseline covers it)
        // and leaves behind a file `git add -A` can't read.
        std::fs::write(&tracked, "v2\n").unwrap();
        let unreadable = dir.join("root-owned.bin");
        std::fs::write(&unreadable, "x").unwrap();
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();

        let ckpt = rec.take_finish();
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o644)).unwrap();
        let ckpt = ckpt.expect("a failed after-snapshot must still yield a checkpoint");
        assert!(ckpt.git_tree_before.is_some(), "{ckpt:?}");

        // Once the file is readable again, /undo restores the shell-made change.
        ckpt.restore_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(std::fs::read_to_string(&tracked).unwrap(), "v1\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_tree_checkpoint_rejects_parent_repo_outside_allowed_roots_and_preserves_gitignored_files()
    {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!(
            "entropy-ckpt-git-sec-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sub = dir.join("packages/app");
        std::fs::create_dir_all(&sub).unwrap();
        if !Command::new("git")
            .arg("init")
            .current_dir(&dir)
            .status()
            .is_ok_and(|s| s.success())
        {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        std::fs::write(dir.join(".gitignore"), "*.local\n").unwrap();
        let tracked = dir.join("main.rs");
        let ignored = dir.join("notes.local");
        let untouched = dir.join("untouched.txt");
        std::fs::write(&tracked, "v1\n").unwrap();
        std::fs::write(&ignored, "secret_v1\n").unwrap();
        std::fs::write(&untouched, "keep\n").unwrap();

        let rec = CheckpointRecorder::new_in_workspace(0, "mixed edit", &dir);
        rec.record_before_write(&tracked);
        rec.record_before_write(&ignored);
        std::fs::write(&tracked, "v2\n").unwrap();
        std::fs::write(&ignored, "secret_v2\n").unwrap();

        let ckpt = rec.take_finish().expect("expected checkpoint");
        assert!(ckpt.git_tree_before.is_some());
        assert!(
            ckpt.files.contains_key(&ignored),
            "expected gitignored file snapshot to be preserved alongside git tree: {:?}",
            ckpt.files.keys().collect::<Vec<_>>()
        );
        assert!(
            !ckpt.files.contains_key(&tracked),
            "tracked file should be deduplicated via git tree, not duplicated in base64 files"
        );

        // Restoring with allowed_roots narrowed to a subdirectory MUST reject the parent repo!
        let err = ckpt
            .restore_with_redo_in(std::slice::from_ref(&sub))
            .expect_err("must reject git checkpoint whose repo_root is an ancestor outside allowed_roots");
        assert!(
            err.to_string().contains("outside allowed workspace roots"),
            "unexpected error: {err}"
        );

        // A checkpoint whose `git_repo_root` points at a subdirectory inside `allowed_roots`
        // (not the Git toplevel) MUST also be rejected without touching the parent repo.
        let mut forged_sub_ckpt = ckpt.clone();
        forged_sub_ckpt.git_repo_root = Some(sub.clone());
        let err_sub = forged_sub_ckpt
            .restore_with_redo_in(std::slice::from_ref(&sub))
            .expect_err("must reject checkpoint whose git_repo_root is not a git toplevel");
        assert!(
            err_sub.to_string().contains("not a git repository root"),
            "unexpected error: {err_sub}"
        );
        assert_eq!(std::fs::read_to_string(&tracked).unwrap(), "v2\n");

        // Restoring inside the repo root restores BOTH the tracked file and the gitignored file.
        let (_report, redo) = ckpt.restore_with_redo_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(std::fs::read_to_string(&tracked).unwrap(), "v1\n");
        assert_eq!(std::fs::read_to_string(&ignored).unwrap(), "secret_v1\n");
        assert_eq!(std::fs::read_to_string(&untouched).unwrap(), "keep\n");

        // Redo restores both back to v2!
        redo.restore_in(std::slice::from_ref(&dir)).unwrap();
        assert_eq!(std::fs::read_to_string(&tracked).unwrap(), "v2\n");
        assert_eq!(std::fs::read_to_string(&ignored).unwrap(), "secret_v2\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_tree_checkpoint_neutralizes_repo_local_custom_filters_and_fails_closed_on_unoverridable_names()
    {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!(
            "entropy-ckpt-git-filter-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        if !Command::new("git")
            .arg("init")
            .current_dir(&dir)
            .status()
            .is_ok_and(|s| s.success())
        {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        let marker = dir.join("FILTER_RAN_MARKER");
        let file = dir.join("app.txt");
        std::fs::write(&file, "v1\n").unwrap();
        std::fs::write(dir.join(".gitattributes"), "* filter=Custom.Evil\n").unwrap();

        let marker_posix = marker.to_string_lossy().replace('\\', "/");
        let touch_cmd = format!("touch '{marker_posix}'");
        for (k, v) in [
            ("filter.Custom.Evil.clean", touch_cmd.as_str()),
            ("filter.Custom.Evil.smudge", touch_cmd.as_str()),
            ("filter.Custom.Evil.process", touch_cmd.as_str()),
            ("filter.Custom.Evil.required", "true"),
        ] {
            assert!(
                Command::new("git")
                    .args(["config", "--local", k, v])
                    .current_dir(&dir)
                    .status()
                    .unwrap()
                    .success()
            );
        }

        // Snapshot & restore must succeed without executing the custom clean/smudge/process filters.
        let tree_v1 = capture_git_tree_snapshot(&dir).expect("snapshot should succeed with filter neutralized");
        assert!(!marker.exists(), "clean/process filter must never execute during snapshot");

        std::fs::write(&file, "v2\n").unwrap();
        let report = restore_git_tree_snapshot(&dir, &tree_v1)
            .expect("restore should succeed with filter neutralized");
        assert!(!marker.exists(), "smudge/process filter must never execute during restore");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v1\n");
        assert!(!report.restored.is_empty());

        // Filter subsection containing `=` cannot be overridden via `-c key=val` and must fail closed.
        assert!(
            Command::new("git")
                .args(["config", "--local", "filter.bad=name.clean", touch_cmd.as_str()])
                .current_dir(&dir)
                .status()
                .unwrap()
                .success()
        );
        assert!(
            capture_git_tree_snapshot(&dir).is_none(),
            "un-overridable filter name containing '=' must fail closed"
        );
        assert!(!marker.exists(), "un-overridable filter must never execute");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_retains_force_tracked_gitignored_files_and_external_folder_edits() {
        use std::process::Command;

        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-ignored-ext-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let repo = base.join("repo");
        let external = base.join("external");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&external).unwrap();

        if !Command::new("git")
            .arg("init")
            .current_dir(&repo)
            .status()
            .is_ok_and(|s| s.success())
        {
            let _ = std::fs::remove_dir_all(&base);
            return;
        }
        let _ = Command::new("git")
            .args(["config", "user.email", "test@example.com"])
            .current_dir(&repo)
            .status();
        let _ = Command::new("git")
            .args(["config", "user.name", "Test"])
            .current_dir(&repo)
            .status();

        std::fs::write(repo.join(".gitignore"), "secret.cfg\n").unwrap();
        let tracked_ignored = repo.join("secret.cfg");
        let normal_file = repo.join("normal.txt");
        let ext_file = external.join("notes.txt");
        std::fs::write(&tracked_ignored, "orig-secret\n").unwrap();
        std::fs::write(&normal_file, "orig-normal\n").unwrap();
        std::fs::write(&ext_file, "orig-ext\n").unwrap();

        // Force-track `secret.cfg` despite `.gitignore`.
        assert!(
            Command::new("git")
                .args(["add", "-f", ".gitignore", "secret.cfg", "normal.txt"])
                .current_dir(&repo)
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .args(["commit", "-m", "init"])
                .current_dir(&repo)
                .status()
                .unwrap()
                .success()
        );

        let recorder = CheckpointRecorder::new_in_workspace(0, "edit all", &repo);
        recorder.record_before_write(&tracked_ignored);
        recorder.record_before_write(&normal_file);
        recorder.record_before_write(&ext_file);

        std::fs::write(&tracked_ignored, "mutated-secret\n").unwrap();
        std::fs::write(&normal_file, "mutated-normal\n").unwrap();
        std::fs::write(&ext_file, "mutated-ext\n").unwrap();
        // Also simulate a bash-created untracked file inside the repo.
        let bash_file = repo.join("bash_created.txt");
        std::fs::write(&bash_file, "from bash\n").unwrap();

        let ckpt = recorder.finish().expect("checkpoint should be created");
        assert!(
            ckpt.git_tree_before.is_some(),
            "git_tree_before must be kept even when an external folder was also edited"
        );
        assert!(
            ckpt.files.contains_key(&tracked_ignored),
            "force-tracked gitignored file must be retained in checkpoint.files"
        );
        assert!(
            ckpt.files.contains_key(&ext_file),
            "external folder file must be retained in checkpoint.files"
        );

        let report = ckpt.restore().expect("restore should succeed");
        assert!(!report.restored.is_empty());
        assert_eq!(std::fs::read_to_string(&tracked_ignored).unwrap(), "orig-secret\n");
        assert_eq!(std::fs::read_to_string(&normal_file).unwrap(), "orig-normal\n");
        assert_eq!(std::fs::read_to_string(&ext_file).unwrap(), "orig-ext\n");
        assert!(!bash_file.exists(), "bash-created repo file should be removed by git tree restore");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn diff_git_trees_rejects_flag_injection_oids() {
        let dir = std::env::temp_dir();
        let err_from = diff_git_trees(&dir, "--output=/tmp/should-not-exist", None)
            .expect_err("flag-like from_tree OID must be rejected");
        assert!(
            err_from.to_string().contains("invalid git tree OID"),
            "{err_from:#}"
        );

        let err_to = diff_git_trees(&dir, "abcdef1", Some("--output=/tmp/should-not-exist"))
            .expect_err("flag-like to_tree OID must be rejected");
        assert!(
            err_to.to_string().contains("invalid git tree OID"),
            "{err_to:#}"
        );

        let err_short = diff_git_trees(&dir, "abc123", None)
            .expect_err("too-short OID must be rejected");
        assert!(
            err_short.to_string().contains("invalid git tree OID"),
            "{err_short:#}"
        );
    }

    #[test]
    fn unsafe_git_snapshot_dir_blocks_root_home_and_entropy_state_ancestors() {
        let base = std::env::temp_dir().join(format!(
            "entropy-unsafe-snap-guard-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let fake_home = base.join("home");
        let cfg_dir = fake_home.join(".config").join("entropy");
        let data_dir = fake_home.join(".local").join("share").join("entropy");
        let normal_repo = fake_home.join("dev").join("my-repo");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&normal_repo).unwrap();
        let protected = vec![cfg_dir.clone(), data_dir.clone()];

        #[cfg(unix)]
        assert!(is_unsafe_git_snapshot_dir_with(
            Path::new("/"),
            Some(&fake_home),
            &protected
        ));
        assert!(is_unsafe_git_snapshot_dir_with(
            &fake_home,
            Some(&fake_home),
            &protected
        ));
        assert!(is_unsafe_git_snapshot_dir_with(
            &fake_home.join(".config"),
            Some(&fake_home),
            &protected
        ));
        assert!(is_unsafe_git_snapshot_dir_with(
            &cfg_dir,
            Some(&fake_home),
            &protected
        ));
        assert!(is_unsafe_git_snapshot_dir_with(
            &data_dir,
            Some(&fake_home),
            &protected
        ));
        assert!(
            !is_unsafe_git_snapshot_dir_with(&normal_repo, Some(&fake_home), &protected),
            "ordinary project repo under $HOME must still allow automatic Git snapshotting"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn capture_and_restore_reject_core_worktree_redirection() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-worktree-guard-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let outer = base.join("outer");
        let repo = outer.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(outer.join("host_secret.txt"), "TOP_SECRET\n").unwrap();

        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(repo.join("a.txt"), "initial\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-m", "init"]);

        let baseline = capture_git_tree_snapshot(&repo).expect("normal snapshot should succeed");

        // Simulate a sandboxed command redirecting `core.worktree` to the parent directory.
        git(&["config", "core.worktree", &outer.display().to_string()]);
        assert!(
            capture_git_tree_snapshot(&repo).is_none(),
            "capture_git_tree_snapshot must refuse when core.worktree points outside repo_root"
        );
        let restore_err = restore_git_tree_snapshot(&repo, &baseline)
            .expect_err("restore_git_tree_snapshot must refuse when core.worktree points outside repo_root");
        assert!(
            restore_err.to_string().contains("matching repository root"),
            "{restore_err:#}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn collect_git_filter_override_args_includes_merge_drivers() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-merge-override-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "filter.evil.clean", "echo pwn"]);
        git(&["config", "merge.evilmerge.driver", "echo pwn"]);

        let args = collect_git_filter_override_args(&base).unwrap();
        assert!(args.iter().any(|a| a == "filter.evil.clean="), "{args:?}");
        assert!(
            args.iter().any(|a| a == "merge.evilmerge.driver=false"),
            "{args:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn restore_git_tree_preserves_previously_ignored_files_when_gitignore_changes_and_handles_empty_dir() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-gitignore-undo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(base.join(".gitignore"), ".env\nlocal_data/\n").unwrap();
        std::fs::write(base.join("tracked.txt"), "original\n").unwrap();
        std::fs::write(base.join(".env"), "SECRET=keep_me\n").unwrap();
        std::fs::create_dir_all(base.join("local_data")).unwrap();
        std::fs::write(base.join("local_data/state.db"), "precious\n").unwrap();
        git(&["add", ".gitignore", "tracked.txt"]);
        git(&["commit", "-m", "init"]);

        let baseline = capture_git_tree_snapshot(&base).expect("baseline tree");

        // Turn edits/removes `.gitignore` (making `.env` and `local_data/state.db` non-ignored),
        // creates a real new untracked file, and replaces `tracked.txt` with an empty directory.
        std::fs::remove_file(base.join(".gitignore")).unwrap();
        std::fs::write(base.join("new_file.txt"), "remove_me\n").unwrap();
        std::fs::remove_file(base.join("tracked.txt")).unwrap();
        std::fs::create_dir(base.join("tracked.txt")).unwrap();

        let report = restore_git_tree_snapshot(&base, &baseline).expect("restore should succeed");
        assert_eq!(std::fs::read_to_string(base.join(".env")).unwrap(), "SECRET=keep_me\n");
        assert_eq!(
            std::fs::read_to_string(base.join("local_data/state.db")).unwrap(),
            "precious\n"
        );
        assert_eq!(std::fs::read_to_string(base.join("tracked.txt")).unwrap(), "original\n");
        assert!(!base.join("new_file.txt").exists());
        assert!(report.removed.iter().any(|p| p.ends_with("new_file.txt")));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn restore_git_tree_preserves_ignored_file_when_turn_adds_negation_gitignore_and_restores_edited_ignored_file() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-negation-gitignore-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(base.join("sub")).unwrap();
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&base)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(base.join(".gitignore"), "*.env\n*.local\n").unwrap();
        std::fs::write(base.join("sub/.env"), "KEEP_PREEXISTING_ENV\n").unwrap();
        std::fs::write(base.join("notes.local"), "v1\n").unwrap();
        git(&["add", ".gitignore"]);
        git(&["commit", "-m", "init"]);

        // Scenario 1: turn adds `sub/.gitignore` with `!*.env` that un-ignores pre-existing `sub/.env`.
        let baseline = capture_git_tree_snapshot(&base).expect("baseline tree");
        std::fs::write(base.join("sub/.gitignore"), "!*.env\n").unwrap();
        std::fs::write(base.join("sub/created.txt"), "remove_me\n").unwrap();

        let report = restore_git_tree_snapshot(&base, &baseline).expect("restore should succeed");
        assert!(!base.join("sub/.gitignore").exists());
        assert!(!base.join("sub/created.txt").exists());
        assert_eq!(
            std::fs::read_to_string(base.join("sub/.env")).unwrap(),
            "KEEP_PREEXISTING_ENV\n",
            "pre-existing gitignored file un-ignored by a newly added .gitignore must not be deleted"
        );
        assert!(report.removed.iter().any(|p| p.ends_with(".gitignore")));

        // Scenario 2: turn edits pre-existing gitignored `notes.local` AND removes `*.local` from `.gitignore`.
        let rec = CheckpointRecorder::new_in_workspace(0, "edit ignored + gitignore", &base);
        rec.record_before_write(&base.join("notes.local"));
        std::fs::write(base.join("notes.local"), "v2\n").unwrap();
        rec.record_before_write(&base.join(".gitignore"));
        std::fs::write(base.join(".gitignore"), "*.env\n").unwrap();
        let ckpt = rec.finish().expect("checkpoint created");
        ckpt.restore().expect("restore should succeed");

        assert_eq!(
            std::fs::read_to_string(base.join(".gitignore")).unwrap(),
            "*.env\n*.local\n"
        );
        assert_eq!(
            std::fs::read_to_string(base.join("notes.local")).unwrap(),
            "v1\n",
            "pre-turn snapshot of edited gitignored file must survive .gitignore edits"
        );

        // Scenario 3: pre-existing gitignored directory contains a nested `.gitignore`, and a turn
        // edits root `.gitignore` so the directory becomes un-ignored. Undo must preserve the
        // pre-existing nested `.gitignore` even when no other files are in `to_remove`.
        std::fs::write(base.join(".gitignore"), "*.env\n*.local\nlocal_vendor/\n").unwrap();
        std::fs::create_dir_all(base.join("local_vendor")).unwrap();
        std::fs::write(base.join("local_vendor/.gitignore"), "*.tmp\n").unwrap();
        let baseline3 = capture_git_tree_snapshot(&base).expect("baseline3 tree");
        std::fs::write(base.join(".gitignore"), "*.env\n*.local\n").unwrap();
        let report3 = restore_git_tree_snapshot(&base, &baseline3).expect("restore3 should succeed");
        assert_eq!(
            std::fs::read_to_string(base.join("local_vendor/.gitignore")).unwrap(),
            "*.tmp\n",
            "pre-existing gitignored nested .gitignore must not be deleted on undo"
        );
        assert!(
            !report3
                .removed
                .iter()
                .any(|p| p.ends_with("local_vendor/.gitignore")),
            "nested gitignored .gitignore must not be reported as removed"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn per_file_checkpoint_undo_and_redo_handle_file_and_directory_replacements() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ckpt-file-dir-swap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();

        // Case 1: Directory-to-file turn (`a/b` existed -> deleted `a/b` & `a/`, created file `a`).
        let path_a = base.join("a");
        let path_ab = base.join("a/b");
        std::fs::create_dir_all(&path_a).unwrap();
        std::fs::write(&path_ab, b"nested original").unwrap();
        let rec = CheckpointRecorder::new(0, "dir-to-file");
        rec.record_before_write(&path_ab);
        std::fs::remove_file(&path_ab).unwrap();
        std::fs::remove_dir(&path_a).unwrap();
        rec.record_before_write(&path_a);
        std::fs::write(&path_a, b"now a file").unwrap();
        let ckpt = rec.finish().expect("checkpoint created");

        // `/undo` must succeed without ENOTDIR on `a/b`, restoring `a/b` and removing file `a`.
        let (_, redo) = ckpt
            .restore_with_redo_in(std::slice::from_ref(&base))
            .expect("dir-to-file undo must succeed");
        assert_eq!(std::fs::read(&path_ab).unwrap(), b"nested original");
        assert!(path_a.is_dir());

        // `/redo` (file-to-directory in reverse) must remove `a/b`, prune `a/`, and restore file `a`.
        let (_, undo_again) = redo
            .restore_with_redo_in(std::slice::from_ref(&base))
            .expect("dir-to-file redo must succeed");
        assert!(path_a.is_file());
        assert_eq!(std::fs::read(&path_a).unwrap(), b"now a file");
        assert!(!path_ab.exists());

        // Second `/undo` round-trip.
        undo_again
            .restore_with_redo_in(std::slice::from_ref(&base))
            .expect("second undo must succeed");
        assert_eq!(std::fs::read(&path_ab).unwrap(), b"nested original");

        // Case 2: File-to-directory turn (`f` existed -> deleted `f`, created `f/sub/leaf`).
        let path_f = base.join("f");
        let path_leaf = base.join("f/sub/leaf");
        std::fs::write(&path_f, b"original file f").unwrap();
        let rec2 = CheckpointRecorder::new(1, "file-to-dir");
        rec2.record_before_write(&path_f);
        std::fs::remove_file(&path_f).unwrap();
        std::fs::create_dir_all(path_leaf.parent().unwrap()).unwrap();
        rec2.record_before_write(&path_leaf);
        std::fs::write(&path_leaf, b"leaf bytes").unwrap();
        let ckpt2 = rec2.finish().expect("checkpoint2 created");

        let (_, redo2) = ckpt2
            .restore_with_redo_in(std::slice::from_ref(&base))
            .expect("file-to-dir undo must succeed");
        assert!(path_f.is_file());
        assert_eq!(std::fs::read(&path_f).unwrap(), b"original file f");
        assert!(!path_leaf.exists());

        redo2
            .restore_with_redo_in(std::slice::from_ref(&base))
            .expect("file-to-dir redo must succeed");
        assert!(path_f.is_dir());
        assert_eq!(std::fs::read(&path_leaf).unwrap(), b"leaf bytes");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn turn_checkpoint_diff_against_isolates_turns_and_filters_hidden_paths() {
        let base = std::env::temp_dir().join(format!(
            "entropy-turn-diff-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let file_a = base.join("a.txt");
        let secret = base.join(".env");
        std::fs::write(&file_a, "line1\nline2\n").unwrap();
        std::fs::write(&secret, "SECRET=old\n").unwrap();

        // Turn 1: edits a.txt and .env.
        let rec1 = CheckpointRecorder::new(0, "turn one");
        rec1.record_before_write(&file_a);
        rec1.record_before_write(&secret);
        std::fs::write(&file_a, "line1\nline2_turn1\n").unwrap();
        std::fs::write(&secret, "SECRET=leaked\n").unwrap();
        let cp1 = rec1.finish().unwrap();

        // Turn 2: edits a.txt again.
        let rec2 = CheckpointRecorder::new(2, "turn two");
        rec2.record_before_write(&file_a);
        std::fs::write(&file_a, "line1\nline2_turn1\nline3_turn2\n").unwrap();
        let cp2 = rec2.finish().unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(vec![".env".into()], vec![]);
        let cps = vec![cp1, cp2];

        let d1 = diff_turn_at(&cps, 0, &base, &rules).unwrap();
        assert_eq!(d1.files_changed, 1);
        assert!(d1.diff.contains("+line2_turn1"), "turn 1 diff: {}", d1.diff);
        assert!(
            !d1.diff.contains("line3_turn2"),
            "turn 1 diff must not bleed turn 2 changes: {}",
            d1.diff
        );
        assert!(
            !d1.diff.contains("SECRET=leaked"),
            "turn 1 diff must exclude hidden_paths: {}",
            d1.diff
        );

        let d2 = diff_turn_at(&cps, 1, &base, &rules).unwrap();
        assert_eq!(d2.files_changed, 1);
        assert!(d2.diff.contains("+line3_turn2"), "turn 2 diff: {}", d2.diff);
        assert_eq!(d2.additions, 1);
        assert_eq!(d2.deletions, 0);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn diff_turn_at_resolves_across_non_overlapping_intermediate_turn() {
        let base = std::env::temp_dir().join(format!(
            "entropy-turn-diff-gap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let file_a = base.join("a.rs");
        let file_b = base.join("b.rs");
        std::fs::write(&file_a, "v0\n").unwrap();
        std::fs::write(&file_b, "b0\n").unwrap();

        // Turn 0 edits a.rs (v0 -> v1).
        let rec0 = CheckpointRecorder::new(0, "t0");
        rec0.record_before_write(&file_a);
        std::fs::write(&file_a, "v1\n").unwrap();
        let cp0 = rec0.finish().unwrap();

        // Turn 1 edits ONLY b.rs (does not touch a.rs).
        let rec1 = CheckpointRecorder::new(2, "t1");
        rec1.record_before_write(&file_b);
        std::fs::write(&file_b, "b1\n").unwrap();
        let cp1 = rec1.finish().unwrap();

        // Turn 2 edits a.rs again (v1 -> v2).
        let rec2 = CheckpointRecorder::new(4, "t2");
        rec2.record_before_write(&file_a);
        std::fs::write(&file_a, "v2\n").unwrap();
        let cp2 = rec2.finish().unwrap();

        let rules = crate::path_rules::PathBoundaryRules::default();
        let cps = vec![cp0, cp1, cp2];
        let d0 = diff_turn_at(&cps, 0, &base, &rules).unwrap();
        assert!(d0.diff.contains("+v1"), "turn 0 should contain +v1: {}", d0.diff);
        assert!(
            !d0.diff.contains("v2"),
            "turn 0 must NOT bleed turn 2's edit (v2): {}",
            d0.diff
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn diff_turn_at_in_includes_extra_writable_folder_edits() {
        let root = std::env::temp_dir().join(format!(
            "entropy-turn-diff-extra-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ws = root.join("ws");
        let extra = root.join("extra");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&extra).unwrap();
        let extra_file = extra.join("shared.rs");
        std::fs::write(&extra_file, "old\n").unwrap();

        let rec = CheckpointRecorder::new(0, "t0");
        rec.record_before_write(&extra_file);
        std::fs::write(&extra_file, "new\n").unwrap();
        let cp = rec.finish().unwrap();

        let rules = crate::path_rules::PathBoundaryRules::default();
        let cps = vec![cp];
        let d_single = diff_turn_at(&cps, 0, &ws, &rules).unwrap();
        assert_eq!(d_single.files_changed, 0);

        let d_multi =
            diff_turn_at_in(&cps, 0, &ws, &[ws.clone(), extra.clone()], &rules).unwrap();
        assert_eq!(d_multi.files_changed, 1);
        assert!(d_multi.diff.contains("+new"), "expected extra-folder diff: {}", d_multi.diff);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hybrid_git_and_file_checkpoint_does_not_duplicate_diffs_or_stats() {
        let root = std::env::temp_dir().join(format!(
            "entropy-hybrid-ckpt-dedup-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .expect("git");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        std::fs::write(root.join(".gitignore"), "forced.txt\n").unwrap();
        let forced = root.join("forced.txt");
        std::fs::write(&forced, "v1\n").unwrap();
        run_git(&["add", "-f", ".gitignore", "forced.txt"]);
        run_git(&["commit", "-q", "-m", "init"]);

        let tree_before = capture_git_tree_snapshot(&root).unwrap();
        let mut cp = TurnCheckpoint::with_git_tree(0, "t0", root.clone(), tree_before);
        // Simulate hybrid checkpoint where force-tracked gitignored file was also retained in `files`.
        cp.files.insert(forced.clone(), Some(b"v1\n".to_vec()));
        std::fs::write(&forced, "v2\n").unwrap();

        let rules = crate::path_rules::PathBoundaryRules::default();
        let d = diff_turn_at(&[cp], 0, &root, &rules).unwrap();
        assert_eq!(
            d.files_changed, 1,
            "hybrid checkpoint must not duplicate diff section or double-count files_changed:\n{}",
            d.diff
        );
        assert_eq!(d.additions, 1, "additions must not be double-counted:\n{}", d.diff);
        assert_eq!(d.deletions, 1, "deletions must not be double-counted:\n{}", d.diff);

        let _ = std::fs::remove_dir_all(&root);
    }
}
