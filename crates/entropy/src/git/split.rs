//! Working-tree snapshots and verification for `/commit split`.
//!
//! Before an agent splits uncommitted changes into several commits, [`snapshot_working_tree`]
//! records the committable working tree as a dangling commit using a temporary index, so the
//! user's real index is never touched. After the agent finishes, [`verify_commit_split`] checks
//! that the resulting `HEAD` tree is byte-identical to that snapshot and reports how to recover
//! when it is not.
//!
//! "Committable" means tracked files (as the real index tracks them) plus non-ignored untracked
//! files, except files that should stay out of history: likely secrets (`.env`, keys,
//! credentials), editor/OS junk, large files, and files the user deliberately removed from the
//! index with `git rm --cached`. Those are recorded as [`LeftUntrackedFile`]s: the agent is told
//! to leave them untracked, and verification accepts them as long as they are still untracked and
//! unchanged afterwards.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

/// Ref that keeps the most recent `/commit split` snapshot reachable (protects it from `git gc`).
pub const COMMIT_SPLIT_BACKUP_REF: &str = "refs/entropy/commit-split-backup";

/// Untracked files larger than this are never snapshotted or committed by `/commit split`.
pub const COMMIT_SPLIT_MAX_UNTRACKED_BYTES: u64 = 10 * 1024 * 1024;
/// Untracked *binary* files larger than this are never snapshotted or committed.
pub const COMMIT_SPLIT_MAX_UNTRACKED_BINARY_BYTES: u64 = 1024 * 1024;

/// Why an untracked file is left out of a `/commit split` snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeftUntrackedReason {
    /// Name looks like a secret (`.env`, private keys, credentials files, ...).
    LikelySecret,
    /// Editor/OS junk (`.DS_Store`, swap files, `*.orig`, ...).
    Junk,
    /// Over [`COMMIT_SPLIT_MAX_UNTRACKED_BYTES`] (or the binary limit).
    Large,
    /// Tracked in `HEAD` but removed from the index (`git rm --cached`) while still on disk: the
    /// removal is committed and the file stays untracked.
    RemovedFromIndex,
}

impl LeftUntrackedReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::LikelySecret => "likely secret",
            Self::Junk => "editor/OS junk",
            Self::Large => "large file",
            Self::RemovedFromIndex => "removed from the index with `git rm --cached`",
        }
    }
}

/// An untracked file deliberately left out of the snapshot, with a cheap fingerprint (size and
/// mtime, so large files are never hashed) used to check it was left alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeftUntrackedFile {
    /// Path relative to the repository top level, `/`-separated.
    pub path: String,
    pub reason: LeftUntrackedReason,
    pub len: u64,
    pub modified_ns: Option<u64>,
}

/// Repository state captured right before `/commit split` hands control to the agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingTreeSnapshot {
    /// `HEAD` commit before splitting (`None` on an unborn branch).
    pub head: Option<String>,
    /// Tree object of the committable working tree (see the module docs).
    pub tree: String,
    /// Dangling commit wrapping `tree` (parented on `head`), also stored at
    /// [`COMMIT_SPLIT_BACKUP_REF`] for recovery.
    pub commit: String,
    /// Untracked files that are not part of `tree` and must stay untracked.
    #[serde(default)]
    pub left_untracked: Vec<LeftUntrackedFile>,
}

/// High-level result of comparing the post-split repository with its [`WorkingTreeSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitSplitOutcome {
    /// `HEAD`'s tree equals the snapshot: every change was committed exactly.
    Success,
    /// `HEAD` does not contain everything yet, but the working tree still equals the snapshot
    /// (no work lost; some changes remain uncommitted).
    Incomplete,
    /// Neither `HEAD` nor the working tree matches the snapshot.
    Mismatch,
}

/// Verification report produced by [`verify_commit_split`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSplitReport {
    pub outcome: CommitSplitOutcome,
    /// `<short-sha> <subject>` for each commit created on top of the original `HEAD` (oldest first).
    pub commits: Vec<String>,
    /// `true` when the original `HEAD` is no longer an ancestor of the new `HEAD`.
    pub history_rewritten: bool,
    /// `true` when the current working tree still equals the snapshot.
    pub worktree_matches: bool,
    /// Files from [`WorkingTreeSnapshot::left_untracked`] that are no longer untracked or whose
    /// size/mtime changed (they were edited, deleted, staged, or committed).
    #[serde(default)]
    pub left_untracked_changed: Vec<String>,
    pub snapshot: WorkingTreeSnapshot,
}

const MAX_LISTED_FILES: usize = 20;

/// Formats `files` as an inline Markdown list, capped at [`MAX_LISTED_FILES`] entries.
fn list_files<'a>(files: impl ExactSizeIterator<Item = (&'a str, Option<&'static str>)>) -> String {
    let total = files.len();
    let mut parts: Vec<String> = files
        .take(MAX_LISTED_FILES)
        .map(|(path, label)| match label {
            Some(label) => format!("`{path}` ({label})"),
            None => format!("`{path}`"),
        })
        .collect();
    if total > MAX_LISTED_FILES {
        parts.push(format!("… and {} more", total - MAX_LISTED_FILES));
    }
    parts.join(", ")
}

impl CommitSplitReport {
    /// `true` when the split needs the user's attention (anything other than a clean success).
    pub fn has_problems(&self) -> bool {
        self.outcome != CommitSplitOutcome::Success || !self.left_untracked_changed.is_empty()
    }

    /// Formats the report as a concise Markdown notice, including recovery steps on mismatch.
    pub fn to_markdown(&self) -> String {
        let snap = short(&self.snapshot.commit);
        let mut out = String::new();
        match self.outcome {
            CommitSplitOutcome::Success => {
                out.push_str(&format!(
                    "✓ `/commit split` verified: HEAD tree matches the original working tree ({} commit{}).",
                    self.commits.len(),
                    if self.commits.len() == 1 { "" } else { "s" }
                ));
            }
            CommitSplitOutcome::Incomplete => {
                out.push_str(&format!(
                    "⚠ `/commit split` incomplete: {} commit{} created, but some changes are still uncommitted. Your working tree is unchanged — run `/commit` or `/commit split` again for the rest (`git status` to inspect).",
                    self.commits.len(),
                    if self.commits.len() == 1 { "" } else { "s" }
                ));
            }
            CommitSplitOutcome::Mismatch => {
                out.push_str(
                    "⚠ `/commit split` mismatch: neither HEAD nor the working tree matches the snapshot taken before splitting.",
                );
            }
        }
        if !self.commits.is_empty() {
            out.push('\n');
            for c in &self.commits {
                out.push_str(&format!("\n- `{c}`"));
            }
        }
        let left: Vec<&LeftUntrackedFile> = self
            .snapshot
            .left_untracked
            .iter()
            .filter(|f| !self.left_untracked_changed.contains(&f.path))
            .collect();
        if !left.is_empty() {
            out.push_str("\n\nLeft untracked (not committed): ");
            out.push_str(&list_files(
                left.iter().map(|f| (f.path.as_str(), Some(f.reason.label()))),
            ));
        }
        if !self.left_untracked_changed.is_empty() {
            out.push_str(
                "\n\n⚠ These files were meant to stay untracked and untouched, but were modified, deleted, staged, or committed: ",
            );
            out.push_str(&list_files(
                self.left_untracked_changed
                    .iter()
                    .map(|p| (p.as_str(), None)),
            ));
        }
        if self.history_rewritten {
            out.push_str("\n\nNote: the original HEAD is no longer an ancestor of HEAD (history was rewritten).");
        }
        if self.outcome == CommitSplitOutcome::Success && !self.worktree_matches {
            out.push_str(
                "\n\nNote: the working tree has changed since the split (files were edited after committing).",
            );
        }
        if self.outcome == CommitSplitOutcome::Mismatch || self.history_rewritten {
            out.push_str(&format!(
                "\n\nYour original working tree is saved as commit `{snap}` (`{COMMIT_SPLIT_BACKUP_REF}`; files left untracked are not in it). To recover:\n\
                 - Inspect differences: `git diff {snap}`\n\
                 - Restore every original file into the working tree: `git restore --source={snap} --worktree -- :/`"
            ));
            if let Some(head) = &self.snapshot.head {
                out.push_str(&format!(
                    "\n- Undo the split commits but keep all changes staged: `git reset --soft {}`",
                    short(head)
                ));
            }
        }
        out
    }
}

fn short(sha: &str) -> &str {
    &sha[..sha.len().min(10)]
}

fn git(root: &Path) -> Command {
    let mut cmd = Command::new("git");
    super::cmd::apply_user_git_env(&mut cmd);
    cmd.current_dir(crate::fs_util::strip_windows_verbatim_prefix(
        root.to_path_buf(),
    ))
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::piped());
    cmd
}

fn run_raw(cmd: &mut Command, what: &str) -> anyhow::Result<Vec<u8>> {
    let out = cmd.output().with_context(|| format!("running `{what}`"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("`{what}` failed: {stderr}");
    }
    Ok(out.stdout)
}

fn run(cmd: &mut Command, what: &str) -> anyhow::Result<String> {
    Ok(String::from_utf8_lossy(&run_raw(cmd, what)?).trim().to_string())
}

fn git_out(root: &Path, args: &[&str]) -> anyhow::Result<String> {
    run(git(root).args(args), &format!("git {}", args.join(" ")))
}

/// Runs git and splits its `-z` output into paths.
fn git_paths_z(root: &Path, args: &[&str]) -> anyhow::Result<Vec<String>> {
    let raw = run_raw(git(root).args(args), &format!("git {}", args.join(" ")))?;
    Ok(raw
        .split(|b| *b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).into_owned())
        .collect())
}

fn git_path(root: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let raw = git_out(root, &["rev-parse", "--git-path", name])?;
    let p = PathBuf::from(raw);
    Ok(if p.is_absolute() { p } else { root.join(p) })
}

fn toplevel(root: &Path) -> anyhow::Result<PathBuf> {
    let top = git_out(root, &["rev-parse", "--show-toplevel"])
        .map_err(|_| anyhow::anyhow!("This folder is not a Git repository."))?;
    Ok(PathBuf::from(top))
}

/// Returns a human-readable description of an in-progress merge, rebase, cherry-pick, revert,
/// or bisect, or `None` when the repository is in a normal state.
pub fn repo_operation_in_progress(root: &Path) -> Option<&'static str> {
    const MARKERS: &[(&str, &str)] = &[
        ("rebase-merge", "a rebase"),
        ("rebase-apply", "a rebase or `git am`"),
        ("MERGE_HEAD", "a merge"),
        ("CHERRY_PICK_HEAD", "a cherry-pick"),
        ("REVERT_HEAD", "a revert"),
        ("BISECT_LOG", "a bisect"),
    ];
    MARKERS.iter().find_map(|(name, label)| {
        git_path(root, name)
            .ok()
            .filter(|p| p.exists())
            .map(|_| *label)
    })
}

fn rev_parse_opt(root: &Path, spec: &str) -> Option<String> {
    git_out(root, &["rev-parse", "--verify", "-q", spec])
        .ok()
        .filter(|s| !s.is_empty())
}

/// Classifies an untracked file name (case-insensitive) that should not be committed.
fn classify_untracked_name(path: &str) -> Option<LeftUntrackedReason> {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    let ext = name.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
    const JUNK_NAMES: &[&str] = &[".ds_store", "thumbs.db", "desktop.ini"];
    const JUNK_EXTS: &[&str] = &["swp", "swo", "orig", "rej"];
    if JUNK_NAMES.contains(&name.as_str()) || JUNK_EXTS.contains(&ext) || name.ends_with('~') {
        return Some(LeftUntrackedReason::Junk);
    }
    // Templates and public keys are meant to be shared.
    const SAFE_EXTS: &[&str] = &["example", "sample", "template", "dist", "pub"];
    if SAFE_EXTS.contains(&ext) {
        return None;
    }
    const SECRET_NAMES: &[&str] = &[
        ".env", ".netrc", ".npmrc", ".pypirc", ".pgpass", ".htpasswd", "credentials",
    ];
    const SECRET_EXTS: &[&str] = &[
        "pem", "key", "p12", "pfx", "jks", "keystore", "ppk", "tfstate", "tfvars",
    ];
    const SECRET_PREFIXES: &[&str] = &["id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".env."];
    // `credentials.json`, `secrets.yaml`, ... but not source files such as `credentials.rs`.
    const CONFIG_EXTS: &[&str] = &[
        "json", "yaml", "yml", "toml", "ini", "cfg", "conf", "xml", "csv", "txt", "env",
    ];
    let stem = name.split('.').next().unwrap_or("");
    let secret_config = matches!(stem, "credentials" | "secret" | "secrets")
        && CONFIG_EXTS.contains(&ext);
    if SECRET_NAMES.contains(&name.as_str())
        || SECRET_EXTS.contains(&ext)
        || SECRET_PREFIXES.iter().any(|p| name.starts_with(p))
        || name.contains(".tfstate")
        || secret_config
    {
        return Some(LeftUntrackedReason::LikelySecret);
    }
    None
}

/// `true` when the first 8 KiB of `path` contain a NUL byte (Git's binary heuristic).
fn looks_binary(path: &Path) -> bool {
    use std::io::Read;
    let mut buf = [0u8; 8000];
    std::fs::File::open(path)
        .and_then(|mut f| f.read(&mut buf))
        .map(|n| buf[..n].contains(&0))
        .unwrap_or(false)
}

/// Classifies an untracked file that `/commit split` must leave alone (never read or hashed).
fn classify_untracked(top: &Path, path: &str) -> Option<LeftUntrackedReason> {
    if let Some(reason) = classify_untracked_name(path) {
        return Some(reason);
    }
    let meta = std::fs::symlink_metadata(top.join(path)).ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = meta.len();
    if len > COMMIT_SPLIT_MAX_UNTRACKED_BYTES
        || (len > COMMIT_SPLIT_MAX_UNTRACKED_BINARY_BYTES && looks_binary(&top.join(path)))
    {
        return Some(LeftUntrackedReason::Large);
    }
    None
}

fn fingerprint(top: &Path, path: &str) -> Option<(u64, Option<u64>)> {
    let meta = std::fs::symlink_metadata(top.join(path)).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64);
    Some((meta.len(), modified))
}

struct TreeScan {
    tree: String,
    /// Untracked files excluded from `tree` (only newly classified ones carry fingerprints taken
    /// now; entries passed in via `known_left` are returned unchanged).
    left_untracked: Vec<LeftUntrackedFile>,
    /// Every currently untracked (non-ignored) path.
    untracked: HashSet<String>,
}

/// Writes the committable working tree (see the module docs) as a tree object using a throwaway
/// index seeded from the real one, leaving the user's index untouched. `top` must be the
/// repository top level. Untracked paths in `known_left` are excluded; others are classified
/// with [`classify_untracked`]. With `detect_index_removals`, untracked files that the index
/// deletes relative to `HEAD` (`git rm --cached`) are excluded as well.
fn write_worktree_tree(
    top: &Path,
    known_left: &[LeftUntrackedFile],
    detect_index_removals: bool,
) -> anyhow::Result<TreeScan> {
    let untracked = git_paths_z(top, &["ls-files", "-z", "--others", "--exclude-standard"])?;
    let removals: HashSet<String> = if detect_index_removals && rev_parse_opt(top, "HEAD").is_some()
    {
        git_paths_z(
            top,
            &["diff", "--cached", "--name-only", "--no-renames", "--diff-filter=D", "-z"],
        )?
        .into_iter()
        .collect()
    } else {
        HashSet::new()
    };

    let mut left_untracked = Vec::new();
    let mut include = Vec::new();
    for path in &untracked {
        if let Some(known) = known_left.iter().find(|f| &f.path == path) {
            left_untracked.push(known.clone());
            continue;
        }
        let reason = if removals.contains(path) {
            Some(LeftUntrackedReason::RemovedFromIndex)
        } else if path.ends_with('/') {
            // Untracked nested repository: snapshotted as a gitlink, like `git add -A`.
            None
        } else {
            classify_untracked(top, path)
        };
        match reason {
            Some(reason) => {
                let (len, modified_ns) = fingerprint(top, path).unwrap_or((0, None));
                left_untracked.push(LeftUntrackedFile {
                    path: path.clone(),
                    reason,
                    len,
                    modified_ns,
                });
            }
            None => include.push(path.as_str()),
        }
    }

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_base = format!("entropy-split-{}-{nonce}", std::process::id());
    let tmp_index = git_path(top, &format!("{tmp_base}.index"))?;
    let tmp_paths = git_path(top, &format!("{tmp_base}.paths"))?;
    struct Cleanup(Vec<PathBuf>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    let _cleanup = Cleanup(vec![tmp_index.clone(), tmp_paths.clone()]);

    // Seed from the real index so unchanged files reuse cached stat info (fast on large repos)
    // and index-only intent (`git rm --cached`, `git add -N`) is respected.
    let real_index = git_path(top, "index")?;
    if real_index.is_file() {
        std::fs::copy(&real_index, &tmp_index).context("copying git index")?;
    }
    // No pathspec: from the top level `add -u` covers the whole tree, and unlike `:/` it does not
    // fail on an empty index.
    run(
        git(top)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["add", "-u"]),
        "git add -u (temporary index)",
    )?;
    if !include.is_empty() {
        let mut list = include.join("\0").into_bytes();
        list.push(0);
        std::fs::write(&tmp_paths, list).context("writing pathspec file")?;
        let mut from_file = std::ffi::OsString::from("--pathspec-from-file=");
        from_file.push(&tmp_paths);
        run(
            git(top)
                .env("GIT_INDEX_FILE", &tmp_index)
                .args(["--literal-pathspecs", "add", "--pathspec-file-nul"])
                .arg(from_file),
            "git add <untracked files> (temporary index)",
        )?;
    }
    let tree = run(
        git(top)
            .env("GIT_INDEX_FILE", &tmp_index)
            .arg("write-tree"),
        "git write-tree",
    )?;
    Ok(TreeScan {
        tree,
        left_untracked,
        untracked: untracked.into_iter().collect(),
    })
}

/// Records the committable working tree before `/commit split` (blocking; runs several git
/// commands and hashes untracked files, so call it off the UI thread).
///
/// Fails when `root` is not a Git repository, a merge/rebase/cherry-pick is in progress, or
/// there are no committable changes. The snapshot commit is also stored at
/// [`COMMIT_SPLIT_BACKUP_REF`] so it survives garbage collection for later recovery.
pub fn snapshot_working_tree(root: &Path) -> anyhow::Result<WorkingTreeSnapshot> {
    let top = toplevel(root)?;
    if let Some(op) = repo_operation_in_progress(&top) {
        bail!("Git is in the middle of {op}. Finish or abort it before running `/commit split`.");
    }
    let head = rev_parse_opt(&top, "HEAD^{commit}");
    let scan = write_worktree_tree(&top, &[], true)?;
    let tree = scan.tree;
    let base_tree = match &head {
        Some(_) => rev_parse_opt(&top, "HEAD^{tree}"),
        // The empty tree: an unborn branch with no files has nothing to split.
        None => Some(git_out(&top, &["hash-object", "-t", "tree", "--stdin"]).unwrap_or_default())
            .filter(|s| !s.is_empty()),
    };
    if base_tree.as_deref() == Some(tree.as_str()) {
        if scan.left_untracked.is_empty() {
            bail!("No uncommitted changes to split.");
        }
        bail!(
            "No committable changes to split; these untracked files are left alone: {}",
            list_files(
                scan.left_untracked
                    .iter()
                    .map(|f| (f.path.as_str(), Some(f.reason.label())))
            )
        );
    }
    let mut commit_cmd = git(&top);
    commit_cmd.args([
        "-c",
        "user.name=Entropy",
        "-c",
        "user.email=entropy@localhost",
        "-c",
        "commit.gpgsign=false",
        "commit-tree",
        &tree,
        "-m",
        "entropy: /commit split snapshot of the working tree",
    ]);
    if let Some(h) = &head {
        commit_cmd.args(["-p", h]);
    }
    let commit = run(&mut commit_cmd, "git commit-tree")?;
    // Best effort: a failure to write the backup ref must not block splitting.
    let _ = git_out(
        &top,
        &[
            "update-ref",
            // Keep a reflog so an earlier, not-yet-recovered snapshot survives a later split.
            "--create-reflog",
            "-m",
            "entropy /commit split snapshot",
            COMMIT_SPLIT_BACKUP_REF,
            &commit,
        ],
    );
    Ok(WorkingTreeSnapshot {
        head,
        tree,
        commit,
        left_untracked: scan.left_untracked,
    })
}

/// Compares the repository after `/commit split` with `snapshot` (blocking).
pub fn verify_commit_split(
    root: &Path,
    snapshot: &WorkingTreeSnapshot,
) -> anyhow::Result<CommitSplitReport> {
    let top = toplevel(root)?;
    let head_tree = rev_parse_opt(&top, "HEAD^{tree}");
    let scan = write_worktree_tree(&top, &snapshot.left_untracked, false)?;
    let worktree_matches = scan.tree == snapshot.tree;
    let left_untracked_changed: Vec<String> = snapshot
        .left_untracked
        .iter()
        .filter(|f| {
            !scan.untracked.contains(&f.path)
                || fingerprint(&top, &f.path) != Some((f.len, f.modified_ns))
        })
        .map(|f| f.path.clone())
        .collect();
    let outcome = if head_tree.as_deref() == Some(snapshot.tree.as_str()) {
        CommitSplitOutcome::Success
    } else if worktree_matches {
        CommitSplitOutcome::Incomplete
    } else {
        CommitSplitOutcome::Mismatch
    };
    let (range, history_rewritten) = match &snapshot.head {
        Some(orig) => {
            let is_ancestor = git(&top)
                .args(["merge-base", "--is-ancestor", orig, "HEAD"])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            (format!("{orig}..HEAD"), !is_ancestor)
        }
        None => ("HEAD".to_string(), false),
    };
    let commits = if head_tree.is_some() {
        git_out(
            &top,
            &[
                "log",
                "--reverse",
                "--no-color",
                "--format=%h %s",
                "-n",
                "200",
                &range,
            ],
        )
        .map(|s| s.lines().map(str::to_string).collect())
        .unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok(CommitSplitReport {
        outcome,
        commits,
        history_rewritten,
        worktree_matches,
        left_untracked_changed,
        snapshot: snapshot.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "entropy-split-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for args in [
            &["init", "-q"][..],
            &["config", "user.name", "Entropy Test"],
            &["config", "user.email", "test@example.com"],
            &["config", "commit.gpgsign", "false"],
        ] {
            git_out(&dir, args).unwrap();
        }
        dir
    }

    fn commit_all(dir: &Path, msg: &str) {
        git_out(dir, &["add", "-A"]).unwrap();
        git_out(dir, &["commit", "-q", "-m", msg]).unwrap();
    }

    #[test]
    fn snapshot_refuses_clean_tree_and_captures_untracked_without_touching_index() {
        let dir = repo("clean");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        std::fs::write(dir.join(".gitignore"), "ignored.log\n").unwrap();
        commit_all(&dir, "init");
        let err = snapshot_working_tree(&dir).unwrap_err();
        assert!(
            err.to_string().contains("No uncommitted changes"),
            "{err:#}"
        );

        // Ignored files alone are not changes.
        std::fs::write(dir.join("ignored.log"), "noise\n").unwrap();
        assert!(snapshot_working_tree(&dir).is_err());

        std::fs::write(dir.join("a.txt"), "a2\n").unwrap();
        std::fs::write(dir.join("new.txt"), "new\n").unwrap();
        let snap = snapshot_working_tree(&dir).unwrap();
        assert!(snap.head.is_some());
        // Real index untouched: nothing staged.
        assert_eq!(
            git_out(&dir, &["diff", "--cached", "--name-only"]).unwrap(),
            ""
        );
        let files = git_out(&dir, &["ls-tree", "-r", "--name-only", &snap.tree]).unwrap();
        assert!(files.contains("new.txt"), "{files}");
        assert!(!files.contains("ignored.log"), "{files}");
        assert_eq!(
            git_out(&dir, &["rev-parse", COMMIT_SPLIT_BACKUP_REF]).unwrap(),
            snap.commit
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_reports_success_incomplete_and_mismatch() {
        let dir = repo("verify");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        commit_all(&dir, "init");
        std::fs::write(dir.join("a.txt"), "a2\n").unwrap();
        std::fs::write(dir.join("b.txt"), "b\n").unwrap();
        let snap = snapshot_working_tree(&dir).unwrap();

        // Nothing committed yet: working tree intact → incomplete.
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Incomplete);
        assert!(r.commits.is_empty());

        git_out(&dir, &["add", "a.txt"]).unwrap();
        git_out(&dir, &["commit", "-q", "-m", "Update a"]).unwrap();
        git_out(&dir, &["add", "b.txt"]).unwrap();
        git_out(&dir, &["commit", "-q", "-m", "Add b"]).unwrap();
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Success);
        assert!(r.worktree_matches && !r.history_rewritten);
        assert_eq!(r.commits.len(), 2);
        assert!(r.commits[0].ends_with("Update a") && r.commits[1].ends_with("Add b"));
        assert!(r.to_markdown().contains("verified"));

        // Lost work: file contents changed vs the snapshot.
        std::fs::write(dir.join("b.txt"), "changed\n").unwrap();
        commit_all(&dir, "Clobber b");
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Mismatch);
        let md = r.to_markdown();
        assert!(md.contains("git restore --source="), "{md}");
        assert!(md.contains(&snap.commit[..10]), "{md}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_works_on_unborn_branch_and_refuses_during_merge() {
        let dir = repo("unborn");
        assert!(snapshot_working_tree(&dir).is_err());
        std::fs::write(dir.join("first.txt"), "1\n").unwrap();
        let snap = snapshot_working_tree(&dir).unwrap();
        assert!(snap.head.is_none());
        commit_all(&dir, "First");
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Success);
        assert_eq!(r.commits.len(), 1);

        std::fs::write(git_path(&dir, "MERGE_HEAD").unwrap(), "deadbeef\n").unwrap();
        std::fs::write(dir.join("first.txt"), "2\n").unwrap();
        let err = snapshot_working_tree(&dir).unwrap_err();
        assert!(err.to_string().contains("a merge"), "{err:#}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn classifies_secret_junk_and_safe_names() {
        use LeftUntrackedReason::*;
        for (path, want) in [
            (".env", Some(LikelySecret)),
            ("app/.env.local", Some(LikelySecret)),
            (".env.example", None),
            ("certs/server.PEM", Some(LikelySecret)),
            ("tls.key", Some(LikelySecret)),
            ("id_ed25519", Some(LikelySecret)),
            ("id_ed25519.pub", None),
            ("credentials.json", Some(LikelySecret)),
            ("credentials", Some(LikelySecret)),
            ("src/credentials.rs", None),
            ("terraform.tfstate.backup", Some(LikelySecret)),
            (".DS_Store", Some(Junk)),
            ("notes.txt~", Some(Junk)),
            ("src/main.rs.orig", Some(Junk)),
            ("src/main.rs", None),
        ] {
            assert_eq!(classify_untracked_name(path), want, "{path}");
        }
    }

    #[test]
    fn secrets_and_large_files_are_left_untracked_and_accepted() {
        let dir = repo("secrets");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        commit_all(&dir, "init");
        std::fs::write(dir.join("a.txt"), "a2\n").unwrap();
        std::fs::write(dir.join(".env"), "TOKEN=hunter2\n").unwrap();
        std::fs::create_dir_all(dir.join("keys")).unwrap();
        std::fs::write(dir.join("keys/deploy.pem"), "-----BEGIN-----\n").unwrap();
        let mut big = vec![0u8; (COMMIT_SPLIT_MAX_UNTRACKED_BINARY_BYTES + 1) as usize];
        big[0] = 1;
        std::fs::write(dir.join("model.bin"), &big).unwrap();
        std::fs::write(dir.join("new.txt"), "new\n").unwrap();

        let snap = snapshot_working_tree(&dir).unwrap();
        let files = git_out(&dir, &["ls-tree", "-r", "--name-only", &snap.tree]).unwrap();
        assert!(files.contains("new.txt"), "{files}");
        for skipped in [".env", "deploy.pem", "model.bin"] {
            assert!(!files.contains(skipped), "{skipped} in {files}");
        }
        let mut left: Vec<(&str, LeftUntrackedReason)> = snap
            .left_untracked
            .iter()
            .map(|f| (f.path.as_str(), f.reason))
            .collect();
        left.sort_by_key(|(p, _)| *p);
        assert_eq!(
            left,
            vec![
                (".env", LeftUntrackedReason::LikelySecret),
                ("keys/deploy.pem", LeftUntrackedReason::LikelySecret),
                ("model.bin", LeftUntrackedReason::Large),
            ]
        );
        // The large blob never entered the object database.
        let big_oid = git_out(&dir, &["hash-object", "model.bin"]).unwrap();
        assert!(git_out(&dir, &["cat-file", "-e", &big_oid]).is_err());

        git_out(&dir, &["add", "a.txt", "new.txt"]).unwrap();
        git_out(&dir, &["commit", "-q", "-m", "Update"]).unwrap();
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Success);
        assert!(!r.has_problems(), "{r:?}");
        let md = r.to_markdown();
        assert!(md.contains("Left untracked"), "{md}");
        assert!(md.contains("`.env` (likely secret)"), "{md}");

        // Committing a file that was meant to stay untracked is flagged.
        git_out(&dir, &["add", ".env"]).unwrap();
        git_out(&dir, &["commit", "-q", "-m", "Oops"]).unwrap();
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Mismatch);
        assert_eq!(r.left_untracked_changed, vec![".env".to_string()]);
        assert!(r.has_problems());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_secret_changes_are_not_splittable() {
        let dir = repo("only-secret");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        commit_all(&dir, "init");
        std::fs::write(dir.join(".env"), "TOKEN=x\n").unwrap();
        let err = snapshot_working_tree(&dir).unwrap_err().to_string();
        assert!(err.contains("No committable changes"), "{err}");
        assert!(err.contains("`.env` (likely secret)"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn git_rm_cached_is_committed_as_a_removal() {
        let dir = repo("rm-cached");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        std::fs::write(dir.join("generated.txt"), "gen\n").unwrap();
        commit_all(&dir, "init");
        git_out(&dir, &["rm", "-q", "--cached", "generated.txt"]).unwrap();
        std::fs::write(dir.join("a.txt"), "a2\n").unwrap();

        // Snapshot from a subdirectory: paths are still repository-relative.
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let snap = snapshot_working_tree(&dir.join("sub")).unwrap();
        let files = git_out(&dir, &["ls-tree", "-r", "--name-only", &snap.tree]).unwrap();
        assert!(!files.contains("generated.txt"), "{files}");
        assert_eq!(snap.left_untracked.len(), 1);
        assert_eq!(snap.left_untracked[0].path, "generated.txt");
        assert_eq!(
            snap.left_untracked[0].reason,
            LeftUntrackedReason::RemovedFromIndex
        );

        // Nothing committed yet: the working tree still matches (removal pending) → incomplete.
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Incomplete);
        assert!(r.left_untracked_changed.is_empty(), "{r:?}");

        git_out(&dir, &["commit", "-q", "-m", "Stop tracking generated.txt"]).unwrap();
        git_out(&dir, &["add", "a.txt"]).unwrap();
        git_out(&dir, &["commit", "-q", "-m", "Update a"]).unwrap();
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Success, "{r:?}");
        assert!(!r.has_problems(), "{r:?}");
        assert!(dir.join("generated.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn editing_a_left_untracked_file_is_reported() {
        let dir = repo("left-edit");
        std::fs::write(dir.join("a.txt"), "a\n").unwrap();
        commit_all(&dir, "init");
        std::fs::write(dir.join("a.txt"), "a2\n").unwrap();
        std::fs::write(dir.join(".env"), "A=1\n").unwrap();
        let snap = snapshot_working_tree(&dir).unwrap();
        git_out(&dir, &["commit", "-q", "-am", "Update a"]).unwrap();
        std::fs::write(dir.join(".env"), "A=1\nB=2\n").unwrap();
        let r = verify_commit_split(&dir, &snap).unwrap();
        assert_eq!(r.outcome, CommitSplitOutcome::Success);
        assert_eq!(r.left_untracked_changed, vec![".env".to_string()]);
        assert!(r.has_problems());
        assert!(r.to_markdown().contains("meant to stay untracked"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
