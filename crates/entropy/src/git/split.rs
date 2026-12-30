//! Working-tree snapshots and verification for `/commit split`.
//!
//! Before an agent splits uncommitted changes into several commits, [`snapshot_working_tree`]
//! records the complete working tree (tracked + untracked, non-ignored files) as a dangling
//! commit using a temporary index, so the user's real index is never touched. After the agent
//! finishes, [`verify_commit_split`] checks that the resulting `HEAD` tree is byte-identical to
//! that snapshot and reports how to recover when it is not.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

/// Ref that keeps the most recent `/commit split` snapshot reachable (protects it from `git gc`).
pub const COMMIT_SPLIT_BACKUP_REF: &str = "refs/entropy/commit-split-backup";

/// Repository state captured right before `/commit split` hands control to the agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingTreeSnapshot {
    /// `HEAD` commit before splitting (`None` on an unborn branch).
    pub head: Option<String>,
    /// Tree object of the full working tree (tracked + untracked, honouring `.gitignore`).
    pub tree: String,
    /// Dangling commit wrapping `tree` (parented on `head`), also stored at
    /// [`COMMIT_SPLIT_BACKUP_REF`] for recovery.
    pub commit: String,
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
    pub snapshot: WorkingTreeSnapshot,
}

impl CommitSplitReport {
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
                "\n\nYour original working tree is saved as commit `{snap}` (`{COMMIT_SPLIT_BACKUP_REF}`). To recover:\n\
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

fn run(cmd: &mut Command, what: &str) -> anyhow::Result<String> {
    let out = cmd.output().with_context(|| format!("running `{what}`"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("`{what}` failed: {stderr}");
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn git_out(root: &Path, args: &[&str]) -> anyhow::Result<String> {
    run(git(root).args(args), &format!("git {}", args.join(" ")))
}

fn git_path(root: &Path, name: &str) -> anyhow::Result<PathBuf> {
    let raw = git_out(root, &["rev-parse", "--git-path", name])?;
    let p = PathBuf::from(raw);
    Ok(if p.is_absolute() { p } else { root.join(p) })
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

/// Writes the full working tree (tracked + untracked, non-ignored) as a tree object using a
/// throwaway index seeded from the real one, leaving the user's index untouched.
fn write_worktree_tree(root: &Path) -> anyhow::Result<String> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_index = git_path(
        root,
        &format!("entropy-split-{}-{nonce}.index", std::process::id()),
    )?;
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = Cleanup(tmp_index.clone());

    // Seed from the real index so unchanged files reuse cached stat info (fast on large repos).
    let real_index = git_path(root, "index")?;
    if real_index.is_file() {
        std::fs::copy(&real_index, &tmp_index).context("copying git index")?;
    }
    run(
        git(root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["add", "-A", "--", ":/"]),
        "git add -A (temporary index)",
    )?;
    run(
        git(root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .arg("write-tree"),
        "git write-tree",
    )
}

/// Records the complete working tree before `/commit split`.
///
/// Fails when `root` is not a Git repository, a merge/rebase/cherry-pick is in progress, or
/// there are no uncommitted changes. The snapshot commit is also stored at
/// [`COMMIT_SPLIT_BACKUP_REF`] so it survives garbage collection for later recovery.
pub fn snapshot_working_tree(root: &Path) -> anyhow::Result<WorkingTreeSnapshot> {
    git_out(root, &["rev-parse", "--is-inside-work-tree"])
        .map_err(|_| anyhow::anyhow!("This folder is not a Git repository."))?;
    if let Some(op) = repo_operation_in_progress(root) {
        bail!("Git is in the middle of {op}. Finish or abort it before running `/commit split`.");
    }
    let head = rev_parse_opt(root, "HEAD^{commit}");
    let tree = write_worktree_tree(root)?;
    let base_tree = match &head {
        Some(_) => rev_parse_opt(root, "HEAD^{tree}"),
        // The empty tree: an unborn branch with no files has nothing to split.
        None => Some(git_out(root, &["hash-object", "-t", "tree", "--stdin"]).unwrap_or_default())
            .filter(|s| !s.is_empty()),
    };
    if base_tree.as_deref() == Some(tree.as_str()) {
        bail!("No uncommitted changes to split.");
    }
    let mut commit_cmd = git(root);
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
        root,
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
    Ok(WorkingTreeSnapshot { head, tree, commit })
}

/// Compares the repository after `/commit split` with `snapshot`.
pub fn verify_commit_split(
    root: &Path,
    snapshot: &WorkingTreeSnapshot,
) -> anyhow::Result<CommitSplitReport> {
    let head_tree = rev_parse_opt(root, "HEAD^{tree}");
    let worktree_tree = write_worktree_tree(root)?;
    let worktree_matches = worktree_tree == snapshot.tree;
    let outcome = if head_tree.as_deref() == Some(snapshot.tree.as_str()) {
        CommitSplitOutcome::Success
    } else if worktree_matches {
        CommitSplitOutcome::Incomplete
    } else {
        CommitSplitOutcome::Mismatch
    };
    let (range, history_rewritten) = match &snapshot.head {
        Some(orig) => {
            let is_ancestor = git(root)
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
            root,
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
}
