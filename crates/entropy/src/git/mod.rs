//! Git and GitHub CLI (`gh`) operations for Entropy: status, commit, push, PR drafting, and PR creation.

mod cmd;
mod diff_review;
mod patch;
mod split;
mod worktree;

#[cfg(test)]
mod tests;

pub(crate) use cmd::apply_hardened_git_config;
pub use cmd::{
    parse_porcelain_v2, parse_porcelain_v2_with_files, probe_summary, probe_summary_with_files,
    status_short, status_summary, status_summary_with_files,
};
#[cfg(test)]
pub(crate) use diff_review::filter_git_diff_hidden_paths;
pub(crate) use diff_review::{
    filter_git_diff_hidden_paths_for_patch, filter_git_diff_hidden_paths_with_prefix,
    filter_git_stat_hidden_paths, is_hidden_git_rel_path, workspace_repo_rel_prefix,
};
pub use diff_review::{
    collect_review_diff, collect_review_diff_with_rules, commit, create_pr, current_pr,
    generate_commit_message, generate_commit_message_for_scope,
    generate_commit_message_for_scope_with_rules, generate_pr_draft, generate_pr_draft_with_rules,
    has_staged_changes, parse_pr_draft, push, working_diff,
};
pub use patch::{
    PreparedPatch, apply_patch_file, apply_patch_file_with_options, apply_patch_file_with_rules,
    apply_prepared_patch, check_prepared_patch, patch_contains_symlink_entries, prepare_patch_file,
};
pub use split::{
    COMMIT_SPLIT_BACKUP_REF, COMMIT_SPLIT_MAX_UNTRACKED_BINARY_BYTES, COMMIT_SPLIT_MAX_UNTRACKED_BYTES,
    CommitSplitOutcome, CommitSplitReport, LeftUntrackedFile, LeftUntrackedReason, WorkingTreeSnapshot,
    repo_operation_in_progress, snapshot_working_tree, verify_commit_split,
};
#[cfg(test)]
pub(crate) use worktree::{
    create_or_attach_session_worktree_under, sync_worktree_includes_sync_with_rules,
};
pub use worktree::{
    EphemeralWorktree, GitWorktreeEntry, SessionWorktreeInfo, WORKTREE_INCLUDE_FILE,
    create_or_attach_session_worktree, create_or_attach_session_worktree_with_rules,
    list_git_worktrees, parse_git_worktree_porcelain, repo_root_for, run_worktree_setup_command,
};

use std::time::Duration;

use serde::{Deserialize, Serialize};

const GIT_TIMEOUT: Duration = Duration::from_secs(60);
const GH_TIMEOUT: Duration = Duration::from_secs(30);
const PR_CHECK_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_DIFF_CHARS: usize = 6_000;

/// Compact Git status summary displayed in UI headers and status views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitSummary {
    pub branch: String,
    pub detached: bool,
    pub upstream: Option<String>,
    pub dirty: usize,
    pub ahead: usize,
    pub behind: usize,
}

impl GitSummary {
    pub fn badge(&self) -> String {
        let mut out = self.branch.clone();
        if self.dirty > 0 {
            out.push_str(&format!(" *{}", self.dirty));
        }
        if self.ahead > 0 {
            out.push_str(&format!(" ↑{}", self.ahead));
        }
        if self.behind > 0 {
            out.push_str(&format!(" ↓{}", self.behind));
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitResult {
    pub hash: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushResult {
    pub branch: String,
    pub remote: String,
    pub set_upstream: bool,
    pub output: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullRequestInfo {
    pub number: u64,
    pub title: String,
    pub url: String,
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrDraft {
    pub title: String,
    pub body: String,
}

/// Target diff scope for built-in `/review`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewTarget {
    /// All uncommitted changes (`git diff HEAD` + untracked files).
    Uncommitted,
    /// Staged index changes (`git diff --cached`).
    Staged,
    /// Branch/commit comparison against a base ref (`git diff <base>...HEAD`).
    Base(String),
}

/// Collected git diff payload fed into an isolated read-only review sub-agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewDiff {
    pub label: String,
    pub stat: String,
    pub diff: String,
    pub untracked: Vec<String>,
}

/// Collected changes produced inside an [`EphemeralWorktree`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorktreeChanges {
    pub stat: String,
    pub diff: String,
    pub untracked: Vec<String>,
}

impl WorktreeChanges {
    pub fn is_empty(&self) -> bool {
        self.diff.trim().is_empty() && self.untracked.is_empty()
    }
}
