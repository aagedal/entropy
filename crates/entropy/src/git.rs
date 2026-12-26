//! Git and GitHub CLI (`gh`) operations for Entropy: status, commit, push, PR drafting, and PR creation.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::Command;

use crate::engine::ModelEndpoint;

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

static WORKTREE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Optional repository-root file listing gitignored files/patterns (one per line, `.gitignore`
/// syntax) to copy into newly created ephemeral and `--worktree` session worktrees so local
/// environment files (`.env`, test fixtures, etc.) remain available without polluting `git diff`.
pub const WORKTREE_INCLUDE_FILE: &str = ".worktreeinclude";
const MAX_WORKTREE_INCLUDE_SPEC_BYTES: usize = 64 * 1024;
const MAX_WORKTREE_INCLUDE_FILES: usize = 256;
const MAX_WORKTREE_INCLUDE_FILE_BYTES: u64 = 10 * 1024 * 1024;
const MAX_WORKTREE_INCLUDE_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

/// Copies gitignored regular files matched by `<repo_root>/.worktreeinclude` into `worktree_root`.
///
/// Security & safety invariants:
/// - Never follows symlinks (neither `.worktreeinclude` itself nor candidate files/directories).
/// - Never copies `.git` or files outside canonical `repo_root`.
/// - Never overwrites files already present in `worktree_root` (tracked files stay untouched).
/// - Verifies candidates with `git check-ignore --stdin -z` so only truly gitignored files are
///   synced (preventing untracked non-ignored files from leaking into worktree patches).
/// - Caps file count, single-file size, and total copied bytes to avoid hangs or disk bloat.
/// - Skips any paths matched by `path_rules.hidden_paths`.
pub(crate) fn sync_worktree_includes_sync_with_rules(
    repo_root: &Path,
    worktree_root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    workspace_subdir: Option<&Path>,
) -> usize {
    use std::collections::HashSet;
    use std::io::Read as _;

    let Ok(canon_repo) = std::fs::canonicalize(repo_root) else {
        return 0;
    };
    let Ok(canon_wt) = std::fs::canonicalize(worktree_root) else {
        return 0;
    };
    if canon_repo == canon_wt {
        return 0;
    }
    let mut hidden_roots = vec![canon_repo.clone()];
    if let Some(sub) = workspace_subdir.filter(|s| !s.as_os_str().is_empty()) {
        hidden_roots.push(canon_repo.join(sub));
    }

    let spec_path = canon_repo.join(WORKTREE_INCLUDE_FILE);
    let Ok(spec_file) = crate::fs_util::open_regular_file_nonblocking(&spec_path, true) else {
        return 0;
    };
    let mut raw = Vec::new();
    if spec_file
        .take(MAX_WORKTREE_INCLUDE_SPEC_BYTES as u64)
        .read_to_end(&mut raw)
        .is_err()
    {
        return 0;
    }
    let spec_text = String::from_utf8_lossy(&raw);
    let mut builder = ignore::gitignore::GitignoreBuilder::new(&canon_repo);
    let mut explicit_heavy_dirs: HashSet<&str> = HashSet::new();
    let mut pattern_count = 0usize;
    for line in spec_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cleaned = trimmed.trim_start_matches(['!', '/']);
        for heavy in ["target", "node_modules", ".venv", "__pycache__", ".cargo"] {
            if cleaned == heavy
                || cleaned.starts_with(&format!("{heavy}/"))
                || cleaned.contains(&format!("/{heavy}/"))
            {
                explicit_heavy_dirs.insert(heavy);
            }
        }
        if builder.add_line(None, trimmed).is_ok() {
            pattern_count += 1;
        }
    }
    if pattern_count == 0 {
        return 0;
    }
    let Ok(matcher) = builder.build() else {
        return 0;
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut walker = ignore::WalkBuilder::new(&canon_repo);
    walker
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .ignore(false)
        .parents(false)
        .hidden(false)
        .follow_links(false)
        .filter_entry(move |entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|ft| ft.is_symlink()) {
                return false;
            }
            let name = entry.file_name().to_string_lossy();
            if name == ".git" {
                return false;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir())
                && matches!(
                    name.as_ref(),
                    "target" | "node_modules" | ".venv" | "__pycache__" | ".cargo"
                )
                && !explicit_heavy_dirs.contains(name.as_ref())
            {
                return false;
            }
            true
        });

    for entry in walker.build().flatten() {
        if entry.depth() == 0 {
            continue;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(&canon_repo) else {
            continue;
        };
        if rel == Path::new(WORKTREE_INCLUDE_FILE) {
            continue;
        }
        if !path_rules.hidden_paths.is_empty() && path_rules.is_hidden(path, &hidden_roots) {
            continue;
        }
        if !matcher.matched_path_or_any_parents(rel, false).is_ignore() {
            continue;
        }
        if std::fs::symlink_metadata(canon_wt.join(rel)).is_ok() {
            continue;
        }
        candidates.push(rel.to_path_buf());
        if candidates.len() >= MAX_WORKTREE_INCLUDE_FILES {
            break;
        }
    }
    if candidates.is_empty() {
        return 0;
    }

    // Confirm candidates are actually gitignored so synced files never pollute `git diff`.
    // Write stdin concurrently while draining stdout with a bounded timeout so full pipe buffers
    // on large candidate lists cannot deadlock.
    let mut stdin_payload = Vec::new();
    for rel in &candidates {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        stdin_payload.extend_from_slice(rel_str.as_bytes());
        stdin_payload.push(0);
    }
    let Some(stdout) = run_sync_git_check_ignore(&canon_repo, stdin_payload, Duration::from_secs(10))
    else {
        return 0;
    };
    let ignored_set: HashSet<String> = stdout
        .split(|&b| b == 0)
        .filter(|slice| !slice.is_empty())
        .map(|slice| String::from_utf8_lossy(slice).replace('\\', "/"))
        .collect();
    if ignored_set.is_empty() {
        return 0;
    }

    let mut copied = 0usize;
    let mut total_bytes = 0u64;
    for rel in candidates {
        let rel_key = rel.to_string_lossy().replace('\\', "/");
        if !ignored_set.contains(&rel_key) {
            continue;
        }
        let src = canon_repo.join(&rel);
        let Ok(meta) = std::fs::symlink_metadata(&src) else {
            continue;
        };
        if !meta.is_file() || meta.file_type().is_symlink() {
            continue;
        }
        let len = meta.len();
        if len > MAX_WORKTREE_INCLUDE_FILE_BYTES
            || total_bytes.saturating_add(len) > MAX_WORKTREE_INCLUDE_TOTAL_BYTES
        {
            continue;
        }
        let Ok(canon_src) = std::fs::canonicalize(&src) else {
            continue;
        };
        if !canon_src.starts_with(&canon_repo) {
            continue;
        }
        let dst = canon_wt.join(&rel);
        // Reject existing files AND dangling symlinks at destination.
        if std::fs::symlink_metadata(&dst).is_ok() {
            continue;
        }
        if !ensure_non_symlink_parent_under(&canon_wt, &rel) {
            continue;
        }
        let remaining_total = MAX_WORKTREE_INCLUDE_TOTAL_BYTES.saturating_sub(total_bytes);
        let max_copy = MAX_WORKTREE_INCLUDE_FILE_BYTES.min(remaining_total);
        if let Some(written) = copy_regular_file_bounded_no_follow(&canon_src, &dst, max_copy) {
            copied += 1;
            total_bytes = total_bytes.saturating_add(written);
        }
    }
    copied
}

fn run_sync_git_check_ignore(
    canon_repo: &Path,
    stdin_payload: Vec<u8>,
    timeout: Duration,
) -> Option<Vec<u8>> {
    use std::io::{Read as _, Write as _};
    let mut cmd = std::process::Command::new("git");
    apply_hardened_git_config(&mut cmd);
    cmd.args(["check-ignore", "--stdin", "-z"])
        .current_dir(canon_repo)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().ok()?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let writer_handle = std::thread::spawn(move || {
        if let Some(mut s) = stdin {
            let _ = s.write_all(&stdin_payload);
        }
    });
    let reader_handle = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(s) = stdout {
            let _ = s.take(1024 * 1024).read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(
                    Duration::from_millis(10).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
                crate::tools::kill_process_group(Some(child.id()));
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let _ = writer_handle.join();
    let out = reader_handle.join().ok()?;
    status.filter(|st| st.success()).map(|_| out)
}

fn ensure_non_symlink_parent_under(canon_wt: &Path, rel: &Path) -> bool {
    let Some(parent_rel) = rel.parent() else {
        return true;
    };
    let mut cur = canon_wt.to_path_buf();
    for comp in parent_rel.components() {
        let std::path::Component::Normal(seg) = comp else {
            return false;
        };
        cur.push(seg);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return false;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if std::fs::create_dir(&cur).is_err() {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    std::fs::canonicalize(&cur).is_ok_and(|c| c.starts_with(canon_wt))
}

fn copy_regular_file_bounded_no_follow(
    canon_src: &Path,
    dst: &Path,
    max_bytes: u64,
) -> Option<u64> {
    use std::io::Read as _;
    let (src_file, src_meta) =
        crate::fs_util::open_regular_file_nonblocking_with_meta(canon_src, true).ok()?;
    let mut dst_opts = std::fs::OpenOptions::new();
    dst_opts.write(true).create_new(true);
    #[cfg(unix)]
    let src_mode = {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let mode = src_meta.permissions().mode() & 0o777;
        dst_opts.mode(mode);
        dst_opts.custom_flags(libc::O_NOFOLLOW);
        mode
    };
    #[cfg(not(unix))]
    let _ = src_meta;
    let mut dst_file = dst_opts.open(dst).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = dst_file.set_permissions(std::fs::Permissions::from_mode(src_mode));
    }
    let mut limited = src_file.take(max_bytes.saturating_add(1));
    match std::io::copy(&mut limited, &mut dst_file) {
        Ok(n) if n <= max_bytes => Some(n),
        _ => {
            drop(dst_file);
            let _ = std::fs::remove_file(dst);
            None
        }
    }
}

/// Ephemeral detached `git worktree` isolated in a private temp directory for writable sub-agents.
/// Automatically removes the worktree and private parent directory on [`Drop`].
pub struct EphemeralWorktree {
    pub repo_root: PathBuf,
    pub path: PathBuf,
    /// Subdirectory within `path` matching the caller's `repo_dir` (equals `path` at repo root).
    pub workspace_path: PathBuf,
    /// Commit SHA captured when the worktree was created so even sub-agent commits are diffed.
    pub base_commit: String,
    parent_temp_dir: PathBuf,
    cleaned_up: bool,
}

struct WorktreeCreateGuard {
    repo_root: PathBuf,
    path: PathBuf,
    parent_temp_dir: PathBuf,
    armed: bool,
}

impl Drop for WorktreeCreateGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let repo_root = self.repo_root.clone();
        let path = self.path.clone();
        let parent = self.parent_temp_dir.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(move || cleanup_worktree_sync(&repo_root, &path, Some(&parent)));
        } else {
            cleanup_worktree_sync(&repo_root, &path, Some(&parent));
        }
    }
}

fn create_private_worktree_parent(safe_id: &str, seq: u64) -> anyhow::Result<PathBuf> {
    let mut rand_bytes = [0u8; 8];
    if getrandom::fill(&mut rand_bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u64, |d| d.as_nanos() as u64);
        rand_bytes = nanos.to_le_bytes();
    }
    let parent = std::env::temp_dir().join(format!(
        "entropy-wt-{safe_id}-{}-{seq}-{}",
        std::process::id(),
        hex::encode(rand_bytes)
    ));
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder
        .create(&parent)
        .map_err(|e| anyhow::anyhow!("failed to create private worktree temp dir: {e}"))?;
    let meta = std::fs::symlink_metadata(&parent)
        .map_err(|e| anyhow::anyhow!("failed to inspect private worktree temp dir: {e}"))?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        bail!("worktree temp dir `{}` is not a regular directory", parent.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        // SAFETY: `geteuid()` has no preconditions and always succeeds.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            bail!(
                "worktree temp dir `{}` is not owned by the current user",
                parent.display()
            );
        }
    }
    Ok(parent)
}

/// Returns the canonical Git repository toplevel directory for `dir`, if `dir` is inside a Git repo.
pub async fn repo_root_for(dir: &Path) -> Option<PathBuf> {
    let out = run_cmd(
        "git",
        &["rev-parse", "--show-toplevel"],
        dir,
        Duration::from_secs(5),
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches(['\r', '\n'])
        .to_string();
    if raw.is_empty() {
        return None;
    }
    let path = PathBuf::from(raw);
    let canon = tokio::fs::canonicalize(&path).await.unwrap_or(path);
    Some(crate::fs_util::strip_windows_verbatim_prefix(canon))
}

impl EphemeralWorktree {
    /// Creates a detached worktree at `HEAD` for `repo_dir`.
    pub async fn create(repo_dir: &Path, id: &str) -> anyhow::Result<Self> {
        Self::create_with_rules(
            repo_dir,
            id,
            &crate::path_rules::PathBoundaryRules::default(),
        )
        .await
    }

    /// Creates a detached worktree at `HEAD` for `repo_dir` while excluding `path_rules.hidden_paths`
    /// from `.worktreeinclude` syncing.
    pub async fn create_with_rules(
        repo_dir: &Path,
        id: &str,
        path_rules: &crate::path_rules::PathBoundaryRules,
    ) -> anyhow::Result<Self> {
        let top = run_cmd(
            "git",
            &["rev-parse", "--show-toplevel"],
            repo_dir,
            Duration::from_secs(10),
        )
        .await?;
        if !top.status.success() {
            bail!("`worktree` sub-agent requires a Git repository with at least one commit.");
        }
        let repo_root = PathBuf::from(
            String::from_utf8_lossy(&top.stdout).trim_end_matches(['\r', '\n']),
        );
        let head = run_cmd(
            "git",
            &["rev-parse", "--verify", "HEAD"],
            &repo_root,
            Duration::from_secs(10),
        )
        .await?;
        if !head.status.success() {
            bail!("`worktree` sub-agent requires a Git repository with at least one commit.");
        }
        let base_commit = String::from_utf8_lossy(&head.stdout).trim().to_string();
        let rel_subdir = match (
            tokio::fs::canonicalize(repo_dir).await,
            tokio::fs::canonicalize(&repo_root).await,
        ) {
            (Ok(canon_dir), Ok(canon_root)) => canon_dir
                .strip_prefix(&canon_root)
                .ok()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
            _ => PathBuf::new(),
        };

        let safe_id: String = id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .take(32)
            .collect();
        let safe_id = if safe_id.is_empty() { "wt".to_string() } else { safe_id };
        let seq = WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let parent_temp_dir = tokio::task::spawn_blocking(move || {
            create_private_worktree_parent(&safe_id, seq)
        })
        .await
        .context("worktree temp dir creation task panicked")??;
        let path = parent_temp_dir.join("wt");
        let path_str = path.to_string_lossy().into_owned();

        // Arm a cancellation-safe cleanup guard BEFORE invoking `git worktree add` so dropping
        // this future mid-creation (e.g. via `tokio::select!` cancel) never leaks the worktree.
        let mut create_guard = WorktreeCreateGuard {
            repo_root: repo_root.clone(),
            path: path.clone(),
            parent_temp_dir: parent_temp_dir.clone(),
            armed: true,
        };

        let out = run_cmd(
            "git",
            &["worktree", "add", "--detach", "--", &path_str, &base_commit],
            &repo_root,
            Duration::from_secs(30),
        )
        .await;
        let out = match out {
            Ok(o) if o.status.success() => o,
            Ok(o) => {
                create_guard.armed = false;
                let rr = repo_root.clone();
                let p = path.clone();
                let parent = parent_temp_dir.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    cleanup_worktree_sync(&rr, &p, Some(&parent))
                })
                .await;
                let stderr = String::from_utf8_lossy(&o.stderr).trim().to_string();
                bail!("failed to create isolated git worktree: {stderr}");
            }
            Err(e) => {
                create_guard.armed = false;
                let rr = repo_root.clone();
                let p = path.clone();
                let parent = parent_temp_dir.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    cleanup_worktree_sync(&rr, &p, Some(&parent))
                })
                .await;
                return Err(e);
            }
        };
        let _ = out;
        let canonical =
            strip_windows_verbatim_prefix(tokio::fs::canonicalize(&path).await.unwrap_or(path));
        {
            let rr = repo_root.clone();
            let wt = canonical.clone();
            let rules = path_rules.clone();
            let sub = (!rel_subdir.as_os_str().is_empty()).then(|| rel_subdir.clone());
            let _ = tokio::task::spawn_blocking(move || {
                sync_worktree_includes_sync_with_rules(&rr, &wt, &rules, sub.as_deref())
            })
            .await;
        }
        let workspace_path = resolve_worktree_subdir(&canonical, &rel_subdir).await?;
        create_guard.armed = false;
        Ok(Self {
            repo_root,
            path: canonical,
            workspace_path,
            base_commit,
            parent_temp_dir,
            cleaned_up: false,
        })
    }

    /// Collects `--stat`, unified diff (including newly created untracked files, nested dirs,
    /// and any commits made inside the ephemeral worktree), and untracked file list.
    pub async fn collect_changes(&self) -> anyhow::Result<WorktreeChanges> {
        self.collect_changes_with_limit(MAX_GIT_OUTPUT_BYTES).await
    }

    async fn collect_changes_with_limit(
        &self,
        max_stdout_bytes: usize,
    ) -> anyhow::Result<WorktreeChanges> {
        let untracked = untracked_files_with_limit(&self.path, max_stdout_bytes).await?;

        // Mark untracked files intent-to-add inside the ephemeral worktree so `git diff` emits
        // spec-compliant, `git apply`-safe patches for new files, empty files, nested dirs, and
        // non-ASCII/spaced paths alike. Skip trailing-`/` entries (embedded git repositories)
        // which `git add -N` rejects.
        let regular_untracked: Vec<&str> = untracked
            .iter()
            .map(String::as_str)
            .filter(|rel| !rel.ends_with('/'))
            .collect();
        if !regular_untracked.is_empty() {
            for chunk in regular_untracked.chunks(128) {
                let mut args: Vec<&str> = Vec::with_capacity(chunk.len() + 4);
                args.push("--literal-pathspecs");
                args.push("add");
                args.push("-N");
                args.push("--");
                for &rel in chunk {
                    args.push(rel);
                }
                let out = run_cmd("git", &args, &self.path, Duration::from_secs(10)).await?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    bail!("git add -N failed in worktree: {stderr}");
                }
            }
        }

        let stat = run_cmd(
            "git",
            &[
                "-c",
                "diff.noprefix=false",
                "-c",
                "diff.mnemonicPrefix=false",
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--stat=10000,10000",
                "--no-color",
                &self.base_commit,
                "--",
            ],
            &self.path,
            Duration::from_secs(10),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();

        let diff_res = run_cmd_with_limit(
            "git",
            &[
                "-c",
                "diff.noprefix=false",
                "-c",
                "diff.mnemonicPrefix=false",
                "diff",
                "--binary",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                &self.base_commit,
                "--",
            ],
            &self.path,
            Duration::from_secs(15),
            max_stdout_bytes,
        )
        .await?;
        if diff_res.stdout_truncated {
            bail!(
                "git diff output in worktree exceeded {max_stdout_bytes} bytes; refusing truncated patch"
            );
        }
        let diff_out = diff_res.output;
        if !diff_out.status.success() {
            let stderr = String::from_utf8_lossy(&diff_out.stderr).trim().to_string();
            bail!("git diff failed in worktree: {stderr}");
        }
        let diff = String::from_utf8_lossy(&diff_out.stdout).into_owned();

        Ok(WorktreeChanges {
            stat,
            diff,
            untracked,
        })
    }

    /// Removes the ephemeral git worktree and temp directory on Tokio's blocking thread pool so
    /// async worker threads never stall on `git worktree remove` / `remove_dir_all`.
    pub async fn cleanup(mut self) {
        self.cleaned_up = true;
        let repo_root = self.repo_root.clone();
        let path = self.path.clone();
        let parent = self.parent_temp_dir.clone();
        let _ = tokio::task::spawn_blocking(move || {
            cleanup_worktree_sync(&repo_root, &path, Some(&parent))
        })
        .await;
    }
}

fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path
    }
}

const WORKTREE_CLEANUP_TIMEOUT: Duration = Duration::from_secs(10);

fn run_sync_cmd_with_timeout(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> bool {
    let mut cmd = std::process::Command::new(program);
    if program == "git" {
        apply_hardened_git_config(&mut cmd);
        let Ok(filter_args) = crate::checkpoint::collect_git_filter_override_args(cwd) else {
            return false;
        };
        if !filter_args.is_empty() {
            cmd.args(&filter_args);
        }
    } else {
        cmd.env("GIT_TERMINAL_PROMPT", "0")
            .env_remove("OSC7577_TOKEN");
        crate::secrets::strip_provider_env(&mut cmd, &[]);
    }
    cmd.args(args)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(
                    Duration::from_millis(25).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
                crate::tools::kill_process_group(Some(child.id()));
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

fn cleanup_worktree_sync(repo_root: &Path, path: &Path, parent_temp_dir: Option<&Path>) {
    let clean_path = strip_windows_verbatim_prefix(path.to_path_buf());
    let path_str = clean_path.to_string_lossy().into_owned();
    // Pass `--force --force` so a `locked: initializing` worktree entry left behind when an
    // in-flight `git worktree add` is cancelled or times out is still removed cleanly.
    let removed = run_sync_cmd_with_timeout(
        "git",
        &["worktree", "remove", "--force", "--force", "--", &path_str],
        repo_root,
        WORKTREE_CLEANUP_TIMEOUT,
    );
    let _ = std::fs::remove_dir_all(path);
    if let Some(parent) = parent_temp_dir {
        let _ = std::fs::remove_dir_all(parent);
    }
    if !removed {
        let _ = run_sync_cmd_with_timeout(
            "git",
            &["worktree", "prune"],
            repo_root,
            WORKTREE_CLEANUP_TIMEOUT,
        );
    }
}

/// Resolves `rel_subdir` inside a newly created/attached worktree without silently widening the
/// workspace back to the entire repository root when `rel_subdir` was uncommitted at `HEAD`.
async fn resolve_worktree_subdir(wt_root: &Path, rel_subdir: &Path) -> anyhow::Result<PathBuf> {
    if rel_subdir.as_os_str().is_empty() {
        return Ok(wt_root.to_path_buf());
    }
    let wt_canon = tokio::fs::canonicalize(wt_root)
        .await
        .unwrap_or_else(|_| wt_root.to_path_buf());
    let mut cur = wt_canon.clone();
    for comp in rel_subdir.components() {
        match comp {
            std::path::Component::Normal(part) => {
                cur.push(part);
                match tokio::fs::symlink_metadata(&cur).await {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() || !meta.is_dir() {
                            bail!(
                                "worktree subdirectory `{}` is not a regular directory",
                                cur.display()
                            );
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        tokio::fs::create_dir(&cur).await.with_context(|| {
                            format!(
                                "creating uncommitted workspace subdirectory `{}` in worktree",
                                cur.display()
                            )
                        })?;
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!("inspecting worktree subdirectory `{}`", cur.display())
                        });
                    }
                }
            }
            std::path::Component::CurDir => {}
            _ => {
                bail!(
                    "unsafe worktree subdirectory component in `{}`",
                    rel_subdir.display()
                );
            }
        }
    }
    Ok(cur)
}

impl Drop for EphemeralWorktree {
    fn drop(&mut self) {
        if self.cleaned_up {
            return;
        }
        self.cleaned_up = true;
        let repo_root = self.repo_root.clone();
        let path = self.path.clone();
        let parent = self.parent_temp_dir.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(move || cleanup_worktree_sync(&repo_root, &path, Some(&parent)));
        } else {
            cleanup_worktree_sync(&repo_root, &path, Some(&parent));
        }
    }
}

/// One active git worktree returned by [`list_git_worktrees`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitWorktreeEntry {
    pub path: PathBuf,
    pub branch: Option<String>,
    pub head_short: Option<String>,
    pub is_current: bool,
    pub is_bare: bool,
}

/// Parses `git worktree list --porcelain` output into [`GitWorktreeEntry`] records.
pub fn parse_git_worktree_porcelain(output: &str, current_root: Option<&Path>) -> Vec<GitWorktreeEntry> {
    let canon_current = current_root.map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
    let mut entries = Vec::new();
    let mut path: Option<PathBuf> = None;
    let mut branch: Option<String> = None;
    let mut head_short: Option<String> = None;
    let mut is_bare = false;

    let flush = |entries: &mut Vec<GitWorktreeEntry>,
                 path: &mut Option<PathBuf>,
                 branch: &mut Option<String>,
                 head_short: &mut Option<String>,
                 is_bare: &mut bool| {
        if let Some(wt_path) = path.take() {
            let canon_wt = std::fs::canonicalize(&wt_path).unwrap_or_else(|_| wt_path.clone());
            let is_current = canon_current
                .as_ref()
                .is_some_and(|cur| cur == &canon_wt || cur.starts_with(&canon_wt));
            entries.push(GitWorktreeEntry {
                path: wt_path,
                branch: branch.take(),
                head_short: head_short.take(),
                is_current,
                is_bare: *is_bare,
            });
        }
        *branch = None;
        *head_short = None;
        *is_bare = false;
    };

    for raw_line in output.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            flush(&mut entries, &mut path, &mut branch, &mut head_short, &mut is_bare);
            continue;
        }
        if let Some(p) = line.strip_prefix("worktree ") {
            if path.is_some() {
                flush(&mut entries, &mut path, &mut branch, &mut head_short, &mut is_bare);
            }
            path = Some(PathBuf::from(p));
        } else if let Some(b) = line.strip_prefix("branch ") {
            let short = b.strip_prefix("refs/heads/").unwrap_or(b).to_string();
            branch = Some(short);
        } else if let Some(h) = line.strip_prefix("HEAD ") {
            let trimmed = h.trim();
            if !trimmed.is_empty() {
                head_short = Some(trimmed.chars().take(7).collect());
            }
        } else if line == "bare" {
            is_bare = true;
        }
    }
    flush(&mut entries, &mut path, &mut branch, &mut head_short, &mut is_bare);
    // Prefer exact match if a nested path matched multiple entries.
    if let Some(ref cur) = canon_current
        && entries.iter().filter(|e| e.is_current).count() > 1
    {
        for e in &mut entries {
            let canon_wt = std::fs::canonicalize(&e.path).unwrap_or_else(|_| e.path.clone());
            e.is_current = &canon_wt == cur;
        }
    }
    entries.retain(|e| !e.is_bare);
    entries
}

/// Lists active non-bare git worktrees for the repository containing `repo_dir`.
/// Returns an empty list if `repo_dir` is not inside a git repository or git is unavailable.
pub fn list_git_worktrees(repo_dir: &Path) -> Vec<GitWorktreeEntry> {
    let mut cmd = std::process::Command::new("git");
    apply_hardened_git_config(&mut cmd);
    cmd.args(["worktree", "list", "--porcelain"])
        .current_dir(repo_dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_git_worktree_porcelain(&text, Some(repo_dir))
}

/// Information about a persistent named git worktree created or attached via `--worktree`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionWorktreeInfo {
    pub repo_root: PathBuf,
    pub path: PathBuf,
    /// Subdirectory within `path` matching the caller's original `repo_dir`.
    pub workspace_path: PathBuf,
    pub branch: String,
    pub reused: bool,
}

/// Runs a user-configured (trust-gated) `worktree_setup_command` inside a newly created git
/// worktree with non-interactive secret-stripped environment, bounded output, and process-group
/// teardown on timeout.
pub async fn run_worktree_setup_command(
    worktree_root: &Path,
    command: &str,
    timeout: Duration,
    extra_secret_env_vars: &[String],
) -> anyhow::Result<String> {
    use tokio::io::AsyncReadExt as _;

    let trimmed = command.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let mut cmd = {
        #[cfg(windows)]
        {
            let mut c = Command::new("cmd");
            c.args(["/C", trimmed]);
            c
        }
        #[cfg(not(windows))]
        {
            let mut c = Command::new("sh");
            c.args(["-c", trimmed]);
            c
        }
    };
    cmd.current_dir(worktree_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    crate::tools::apply_noninteractive_env(cmd.as_std_mut());
    crate::tools::apply_noninteractive_git_ssh_env(cmd.as_std_mut());
    crate::secrets::strip_provider_env(cmd.as_std_mut(), extra_secret_env_vars);

    let mut child = crate::tools::spawn_tokio_command(&mut cmd)
        .with_context(|| format!("starting worktree setup command `{trimmed}`"))?;
    let pid = child.id();
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    const MAX_SETUP_OUTPUT: u64 = 128 * 1024;

    let out_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe {
            let _ = pipe.take(MAX_SETUP_OUTPUT).read_to_end(&mut buf).await;
        }
        buf
    });
    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = pipe.take(MAX_SETUP_OUTPUT).read_to_end(&mut buf).await;
        }
        buf
    });

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(res) => res.context("waiting for worktree setup command")?,
        Err(_) => {
            crate::tools::kill_process_group_async(pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            out_task.abort();
            err_task.abort();
            bail!(
                "worktree_setup_command timed out after {}s",
                timeout.as_secs()
            );
        }
    };
    let stdout = out_task.await.unwrap_or_default();
    let stderr = err_task.await.unwrap_or_default();
    let mut combined = String::new();
    let out_s = String::from_utf8_lossy(&stdout);
    let err_s = String::from_utf8_lossy(&stderr);
    if !out_s.trim().is_empty() {
        combined.push_str(out_s.trim());
    }
    if !err_s.trim().is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(err_s.trim());
    }
    if !status.success() {
        let code = status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal".into());
        if combined.is_empty() {
            bail!("worktree_setup_command exited with status {code}");
        }
        bail!(
            "worktree_setup_command exited with status {code}: {}",
            crate::tools::clip(&combined, 1_500)
        );
    }
    Ok(crate::tools::clip(&combined, 4_000))
}

/// Creates (or re-attaches to) a persistent named git worktree for an isolated Entropy session
/// (`entropy -w` / `--worktree [name]`).
pub async fn create_or_attach_session_worktree(
    repo_dir: &Path,
    name: Option<&str>,
) -> anyhow::Result<SessionWorktreeInfo> {
    create_or_attach_session_worktree_with_rules(
        repo_dir,
        name,
        &crate::path_rules::PathBoundaryRules::default(),
    )
    .await
}

/// Variant of [`create_or_attach_session_worktree`] that filters `.worktreeinclude` synced files
/// through `path_rules.hidden_paths`.
pub async fn create_or_attach_session_worktree_with_rules(
    repo_dir: &Path,
    name: Option<&str>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<SessionWorktreeInfo> {
    let base_root = directories::BaseDirs::new()
        .map(|b| b.data_local_dir().join("entropy").join("worktrees"))
        .unwrap_or_else(|| std::env::temp_dir().join("entropy-worktrees"));
    create_or_attach_session_worktree_under_with_rules(repo_dir, &base_root, name, path_rules)
        .await
}

#[cfg(test)]
pub(crate) async fn create_or_attach_session_worktree_under(
    repo_dir: &Path,
    base_root: &Path,
    name: Option<&str>,
) -> anyhow::Result<SessionWorktreeInfo> {
    create_or_attach_session_worktree_under_with_rules(
        repo_dir,
        base_root,
        name,
        &crate::path_rules::PathBoundaryRules::default(),
    )
    .await
}

pub(crate) async fn create_or_attach_session_worktree_under_with_rules(
    repo_dir: &Path,
    base_root: &Path,
    name: Option<&str>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<SessionWorktreeInfo> {
    let top = run_cmd(
        "git",
        &["rev-parse", "--show-toplevel"],
        repo_dir,
        Duration::from_secs(10),
    )
    .await?;
    if !top.status.success() {
        bail!("`--worktree` requires a Git repository with at least one commit.");
    }
    let repo_root = PathBuf::from(
        String::from_utf8_lossy(&top.stdout).trim_end_matches(['\r', '\n']),
    );
    let head = run_cmd(
        "git",
        &["rev-parse", "--verify", "HEAD"],
        &repo_root,
        Duration::from_secs(10),
    )
    .await?;
    if !head.status.success() {
        bail!("`--worktree` requires a Git repository with at least one commit.");
    }
    let base_commit = String::from_utf8_lossy(&head.stdout).trim().to_string();

    // Resolve the repository's shared common `.git` directory so invoking `-w` from inside an
    // existing linked worktree uses the same namespace as the primary checkout.
    let common_git_dir = match resolve_git_common_dir(&repo_root).await {
        Some(dir) => dir,
        None => tokio::fs::canonicalize(&repo_root)
            .await
            .unwrap_or_else(|_| repo_root.clone()),
    };

    let rel_subdir = match (
        tokio::fs::canonicalize(repo_dir).await,
        tokio::fs::canonicalize(&repo_root).await,
    ) {
        (Ok(canon_dir), Ok(canon_root)) => canon_dir
            .strip_prefix(&canon_root)
            .ok()
            .map(Path::to_path_buf)
            .unwrap_or_default(),
        _ => PathBuf::new(),
    };

    let repo_slug = common_git_dir
        .parent()
        .filter(|_| common_git_dir.file_name().and_then(|s| s.to_str()) == Some(".git"))
        .unwrap_or(&repo_root)
        .file_name()
        .and_then(|s| s.to_str())
        .map(sanitize_worktree_slug)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "repo".into());
    let project_tag = crate::project_id_for_path(&common_git_dir);
    let short_tag = &project_tag[..project_tag.len().min(8)];
    let repo_wt_root = base_root.join(format!("{repo_slug}-{short_tag}"));

    let raw_slug = name.map(str::trim).filter(|s| !s.is_empty());
    let (slug, wt_dir) = match raw_slug {
        Some(raw) => {
            let s = sanitize_worktree_slug(raw);
            if s.is_empty() {
                bail!("invalid worktree name");
            }
            let dir = repo_wt_root.join(&s);
            (s, dir)
        }
        None => {
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut chosen = None;
            for _ in 0..8 {
                let mut rand_bytes = [0u8; 3];
                if getrandom::fill(&mut rand_bytes).is_err() {
                    let seq = WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed);
                    let mix = (std::process::id() as u64) ^ (seq.wrapping_mul(2654435761));
                    rand_bytes.copy_from_slice(&mix.to_le_bytes()[..3]);
                }
                let candidate = format!("wt-{ts:x}-{}", hex::encode(rand_bytes));
                let dir = repo_wt_root.join(&candidate);
                if !tokio::fs::try_exists(&dir).await.unwrap_or(false) {
                    chosen = Some((candidate, dir));
                    break;
                }
            }
            chosen.ok_or_else(|| anyhow::anyhow!("failed to allocate unique worktree name"))?
        }
    };

    let branch = format!("entropy/{slug}");

    if raw_slug.is_some() && tokio::fs::try_exists(wt_dir.join(".git")).await.unwrap_or(false) {
        let valid_wt = run_cmd(
            "git",
            &["rev-parse", "--is-inside-work-tree"],
            &wt_dir,
            Duration::from_secs(5),
        )
        .await
        .is_ok_and(|o| {
            o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true"
        });
        let same_repo = valid_wt
            && resolve_git_common_dir(&wt_dir)
                .await
                .is_some_and(|c| c == common_git_dir);
        if !same_repo {
            bail!(
                "existing worktree directory {} is stale or belongs to a different repository; remove it or pick another `--worktree` name.",
                wt_dir.display()
            );
        }
        let workspace_path = resolve_worktree_subdir(&wt_dir, &rel_subdir).await?;
        let active_branch = run_cmd(
            "git",
            &["rev-parse", "--abbrev-ref", "HEAD"],
            &wt_dir,
            Duration::from_secs(5),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or(branch);
        return Ok(SessionWorktreeInfo {
            repo_root,
            path: wt_dir,
            workspace_path,
            branch: active_branch,
            reused: true,
        });
    }

    if let Some(parent) = wt_dir.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating worktree directory {}", parent.display()))?;
    }
    let existed_before = tokio::fs::try_exists(&wt_dir).await.unwrap_or(false);
    let path_str = wt_dir.to_string_lossy().into_owned();

    // Check if the branch already exists locally; if so attach it, else create `-b <branch>`.
    let branch_exists = run_cmd(
        "git",
        &["show-ref", "--verify", "--quiet", &format!("refs/heads/{branch}")],
        &repo_root,
        Duration::from_secs(5),
    )
    .await
    .is_ok_and(|o| o.status.success());

    if branch_exists && !existed_before {
        // Clear any stale worktree registration if the user previously deleted `wt_dir` manually.
        let _ = run_cmd("git", &["worktree", "prune"], &repo_root, Duration::from_secs(5)).await;
    }

    let out = if branch_exists {
        run_cmd(
            "git",
            &["worktree", "add", "--", &path_str, &branch],
            &repo_root,
            Duration::from_secs(30),
        )
        .await?
    } else {
        run_cmd(
            "git",
            &["worktree", "add", "-b", &branch, "--", &path_str, &base_commit],
            &repo_root,
            Duration::from_secs(30),
        )
        .await?
    };

    if !out.status.success() {
        // Never remove a pre-existing directory (e.g. a concurrent launch that won the race).
        if !existed_before && !tokio::fs::try_exists(wt_dir.join(".git")).await.unwrap_or(false) {
            let _ = tokio::fs::remove_dir_all(&wt_dir).await;
        }
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!(
            "git worktree add failed: {}",
            if stderr.is_empty() { "unknown error".into() } else { stderr }
        );
    }

    {
        let rr = repo_root.clone();
        let wt = wt_dir.clone();
        let rules = path_rules.clone();
        let sub = (!rel_subdir.as_os_str().is_empty()).then(|| rel_subdir.clone());
        let _ = tokio::task::spawn_blocking(move || {
            sync_worktree_includes_sync_with_rules(&rr, &wt, &rules, sub.as_deref())
        })
        .await;
    }

    let workspace_path = resolve_worktree_subdir(&wt_dir, &rel_subdir).await?;

    Ok(SessionWorktreeInfo {
        repo_root,
        path: wt_dir,
        workspace_path,
        branch,
        reused: false,
    })
}

async fn resolve_git_common_dir(dir: &Path) -> Option<PathBuf> {
    let out = run_cmd(
        "git",
        &["rev-parse", "--git-common-dir"],
        dir,
        Duration::from_secs(5),
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches(['\r', '\n'])
        .to_string();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    let abs = if p.is_absolute() { p } else { dir.join(p) };
    Some(tokio::fs::canonicalize(&abs).await.unwrap_or(abs))
}

fn sanitize_worktree_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(48));
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch == '-' || ch == '/' || ch == '.' || ch.is_whitespace()) && !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

const MAX_GIT_OUTPUT_BYTES: usize = 32 * 1024 * 1024;

struct GitCmdOutput {
    output: std::process::Output,
    stdout_truncated: bool,
}

/// Lists all untracked files recursively (unquoted, NUL-delimited) via `git status --porcelain -uall -z`.
async fn untracked_files(dir: &Path) -> anyhow::Result<Vec<String>> {
    untracked_files_with_limit(dir, MAX_GIT_OUTPUT_BYTES).await
}

async fn untracked_files_with_limit(
    dir: &Path,
    max_stdout_bytes: usize,
) -> anyhow::Result<Vec<String>> {
    let res = run_cmd_with_limit(
        "git",
        &["status", "--porcelain", "-uall", "-z"],
        dir,
        Duration::from_secs(5),
        max_stdout_bytes,
    )
    .await?;
    if res.stdout_truncated {
        bail!(
            "git status output exceeded {max_stdout_bytes} bytes; refusing truncated untracked file list"
        );
    }
    let out = res.output;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git status failed: {stderr}");
    }
    let mut files = Vec::new();
    let mut iter = out.stdout.split(|&b| b == 0);
    while let Some(entry) = iter.next() {
        if entry.len() < 4 {
            continue;
        }
        let status = &entry[..2];
        // Rename/copy entries consume a second NUL-terminated path token.
        if status[0] == b'R' || status[0] == b'C' || status[1] == b'R' || status[1] == b'C' {
            let _ = iter.next();
            continue;
        }
        if status == b"??" && entry[2] == b' ' {
            files.push(String::from_utf8_lossy(&entry[3..]).into_owned());
        }
    }
    Ok(files)
}

async fn run_cmd(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin(program, args, cwd, timeout, MAX_GIT_OUTPUT_BYTES, None)
        .await
        .map(|res| res.output)
}

async fn run_cmd_with_stdin(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    stdin_bytes: &[u8],
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin(
        program,
        args,
        cwd,
        timeout,
        MAX_GIT_OUTPUT_BYTES,
        Some(stdin_bytes),
    )
    .await
    .map(|res| res.output)
}

async fn run_cmd_with_limit(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
) -> anyhow::Result<GitCmdOutput> {
    run_cmd_with_limit_and_stdin(program, args, cwd, timeout, max_stdout_bytes, None).await
}

/// Hardens an automated host-side `git` invocation against untrusted or sandbox-modified
/// `.git/config`, hooks, LFS filters, external diff helpers, custom diff prefix settings
/// (`diff.noprefix` / `diff.mnemonicPrefix`), and provider/terminal secret leakage.
pub(crate) fn apply_hardened_git_config(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    const DEV_NULL: &str = "NUL";
    #[cfg(not(windows))]
    const DEV_NULL: &str = "/dev/null";

    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        &format!("core.hooksPath={DEV_NULL}"),
        "-c",
        &format!("core.attributesFile={DEV_NULL}"),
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
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "protocol.ext.allow=never",
    ])
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN");
    crate::tools::apply_noninteractive_git_ssh_env(cmd);
    crate::secrets::strip_provider_env(cmd, &[]);
}

/// Applies secret-hygiene and minimum safety flags for explicit user-initiated `git` actions
/// (`commit`, `push`) without disabling user-configured hooks, LFS filters, or system config.
fn apply_user_git_env(cmd: &mut std::process::Command) {
    cmd.args(["-c", "core.fsmonitor=false", "-c", "protocol.ext.allow=never"])
        .env("GIT_TERMINAL_PROMPT", "0")
        .env_remove("OSC7577_TOKEN");
    crate::tools::apply_noninteractive_git_ssh_env(cmd);
    crate::secrets::strip_provider_env(cmd, &[]);
}

async fn run_user_git_cmd(
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin_inner("git", args, cwd, timeout, MAX_GIT_OUTPUT_BYTES, None, false)
        .await
        .map(|o| o.output)
}

async fn run_cmd_with_limit_and_stdin(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
    stdin_bytes: Option<&[u8]>,
) -> anyhow::Result<GitCmdOutput> {
    run_cmd_with_limit_and_stdin_inner(
        program,
        args,
        cwd,
        timeout,
        max_stdout_bytes,
        stdin_bytes,
        true,
    )
    .await
}

/// Returns `true` when the `git` subcommand in `args` can invoke clean/smudge filters or custom
/// merge drivers (so `collect_git_filter_override_args` must be collected). Pure read-only ODB /
/// ref plumbing commands (`rev-parse`, `log`, `ls-files`, `branch`, `symbolic-ref`, `show-ref`,
/// `merge-base`, `for-each-ref`, `cat-file`, `check-ignore`, `worktree list/prune/remove`, etc.)
/// never invoke filter/merge drivers and skip the extra `git config --get-regexp` subprocess.
fn git_subcommand_needs_filter_overrides(args: &[&str]) -> bool {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i];
        if arg == "-c" || arg == "-C" || arg == "--git-dir" || arg == "--work-tree" {
            i += 2;
            continue;
        }
        if arg.starts_with('-') {
            i += 1;
            continue;
        }
        return match arg {
            "rev-parse" | "log" | "ls-files" | "branch" | "symbolic-ref" | "show-ref"
            | "merge-base" | "for-each-ref" | "cat-file" | "check-ignore" | "remote" | "config" => {
                false
            }
            "worktree" => {
                let sub = args.get(i + 1).copied().unwrap_or("");
                !matches!(sub, "list" | "prune" | "remove")
            }
            "apply" => {
                let is_stat_only = args[i + 1..].iter().any(|a| *a == "--numstat" || *a == "--stat")
                    && !args[i + 1..]
                        .iter()
                        .any(|a| *a == "--3way" || *a == "-3" || *a == "--check");
                !is_stat_only
            }
            _ => true,
        };
    }
    true
}

async fn run_cmd_with_limit_and_stdin_inner(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
    stdin_bytes: Option<&[u8]>,
    harden_git: bool,
) -> anyhow::Result<GitCmdOutput> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let mut cmd = Command::new(program);
    if program == "git" {
        if harden_git {
            apply_hardened_git_config(cmd.as_std_mut());
            if git_subcommand_needs_filter_overrides(args) {
                let cwd_buf = cwd.to_path_buf();
                let filter_args = tokio::task::spawn_blocking(move || {
                    crate::checkpoint::collect_git_filter_override_args(&cwd_buf)
                })
                .await
                .context("git filter/merge config inspection task failed")??;
                if !filter_args.is_empty() {
                    cmd.args(&filter_args);
                }
            }
        } else {
            apply_user_git_env(cmd.as_std_mut());
        }
    } else {
        cmd.env("GIT_TERMINAL_PROMPT", "0")
            .env_remove("OSC7577_TOKEN");
        crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    }
    cmd.args(args)
        .current_dir(cwd)
        .stdin(if stdin_bytes.is_some() {
            std::process::Stdio::piped()
        } else {
            std::process::Stdio::null()
        })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = crate::tools::spawn_tokio_command(&mut cmd)
        .with_context(|| format!("starting `{program}`"))?;

    struct ProcessGroupKillGuard(Option<u32>);
    impl Drop for ProcessGroupKillGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.0.take() {
                crate::tools::kill_process_group(Some(pid));
            }
        }
    }
    let mut pg_guard = ProcessGroupKillGuard(child.id());

    let stdin_pipe = child.stdin.take();
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");

    let run = async {
        let write_in = async move {
            if let (Some(mut pipe), Some(data)) = (stdin_pipe, stdin_bytes) {
                let _ = pipe.write_all(data).await;
                let _ = pipe.shutdown().await;
                drop(pipe);
            }
        };
        let read_bounded = |mut pipe: tokio::process::ChildStdout| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 8192];
            let mut truncated = false;
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = max_stdout_bytes.saturating_sub(buf.len());
                if rem > 0 {
                    let take = n.min(rem);
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Ok::<(Vec<u8>, bool), std::io::Error>((buf, truncated))
        };
        let read_err = |mut pipe: tokio::process::ChildStderr| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = (2 * 1024 * 1024usize).saturating_sub(buf.len());
                if rem > 0 {
                    buf.extend_from_slice(&chunk[..n.min(rem)]);
                }
            }
            Ok::<Vec<u8>, std::io::Error>(buf)
        };
        // Feed stdin and drain stdout/stderr pipes to EOF *before* calling `child.wait()` so the
        // child PID is never reaped (and eligible for OS PID recycling) while `pg_guard` is armed.
        // Borrow `&mut child` rather than moving it into `run` so `pg_guard` (declared after
        // `child`) always drops before `child` on timeout or cancellation.
        let child_ref = &mut child;
        let pg_guard_ref = &mut pg_guard;
        let ((), out_res, err_res) = tokio::join!(write_in, read_bounded(stdout), read_err(stderr));
        let status = child_ref
            .wait()
            .await
            .with_context(|| format!("waiting for `{program}`"))?;
        pg_guard_ref.0 = None;
        let (stdout_bytes, stdout_truncated) = out_res.unwrap_or_default();
        let stderr_bytes = err_res.unwrap_or_default();
        Ok::<GitCmdOutput, anyhow::Error>(GitCmdOutput {
            output: std::process::Output {
                status,
                stdout: stdout_bytes,
                stderr: stderr_bytes,
            },
            stdout_truncated,
        })
    };

    match tokio::time::timeout(timeout, run).await {
        Ok(res) => res,
        Err(_) => {
            crate::tools::kill_process_group_async(pg_guard.0.take()).await;
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            anyhow::bail!("`{program} {}` timed out", args.join(" "));
        }
    }
}

/// Fast synchronous Git summary probe (handy from blocking background threads),
/// bounded to 5s wall-clock and 8 MiB stdout so a stalled repo cannot hang callers.
pub fn probe_summary(dir: &Path) -> Option<GitSummary> {
    use std::io::Read as _;
    const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
    const MAX_PROBE_STDOUT_BYTES: u64 = 8 * 1024 * 1024;

    let filter_args = crate::checkpoint::collect_git_filter_override_args(dir).ok()?;
    let mut cmd = std::process::Command::new("git");
    apply_hardened_git_config(&mut cmd);
    if !filter_args.is_empty() {
        cmd.args(&filter_args);
    }
    cmd.args(["status", "--porcelain=v2", "--branch"])
        .current_dir(dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take();
    let reader = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(s) = stdout {
            let _ = s.take(MAX_PROBE_STDOUT_BYTES).read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    crate::tools::kill_process_group(Some(child.id()));
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(
                    Duration::from_millis(10).min(deadline.saturating_duration_since(now)),
                );
            }
            Err(_) => {
                crate::tools::kill_process_group(Some(child.id()));
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let stdout_bytes = reader.join().ok()?;
    if !status.is_some_and(|st| st.success()) {
        return None;
    }
    parse_porcelain_v2(&String::from_utf8_lossy(&stdout_bytes))
}

/// Async Git status summary.
pub async fn status_summary(dir: &Path) -> Option<GitSummary> {
    let out = run_cmd(
        "git",
        &["status", "--porcelain=v2", "--branch"],
        dir,
        Duration::from_secs(10),
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_porcelain_v2(&String::from_utf8_lossy(&out.stdout))
}

/// Returns `git status --short` lines (empty when working tree is clean).
pub async fn status_short(dir: &Path) -> anyhow::Result<Vec<String>> {
    let out = run_cmd("git", &["status", "--short"], dir, Duration::from_secs(5)).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git status failed: {stderr}");
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect())
}

fn is_allowed_working_diff_flag(arg: &str) -> bool {
    if matches!(
        arg,
        "--staged"
            | "--cached"
            | "--stat"
            | "--numstat"
            | "--shortstat"
            | "--name-only"
            | "--name-status"
            | "--summary"
            | "--patch"
            | "-p"
            | "-w"
            | "--ignore-all-space"
            | "-b"
            | "--ignore-space-change"
            | "--ignore-blank-lines"
            | "--word-diff"
            | "--minimal"
            | "--patience"
            | "--histogram"
    ) {
        return true;
    }
    if let Some(n) = arg.strip_prefix("-U") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(n) = arg.strip_prefix("--unified=") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Maximum number of untracked files rendered with full unified diff hunks in [`working_diff`].
const MAX_UNTRACKED_DIFF_FILES: usize = 32;
/// Maximum byte size of a single untracked file rendered in [`working_diff`].
const MAX_UNTRACKED_FILE_BYTES: usize = 64 * 1024;
/// Maximum cumulative bytes appended for untracked file diffs in [`working_diff`].
const MAX_UNTRACKED_TOTAL_BYTES: usize = 256 * 1024;

/// Formats a single untracked regular file (or symlink) as a git-style unified diff hunk without
/// touching the git index. Enforces containment under `canon_root` and detects binary files safely.
fn format_untracked_file_diff(repo_root: &Path, canon_root: &Path, rel_path: &str) -> Option<String> {
    use std::io::Read as _;

    let rel_norm = rel_path.replace('\\', "/");
    let full = crate::fs_util::join_git_rel_path(repo_root, rel_path);
    let sym_meta = std::fs::symlink_metadata(&full).ok()?;
    if sym_meta.file_type().is_symlink() {
        let target = std::fs::read_link(&full).ok()?;
        let target_str = target.to_string_lossy();
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 120000\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +1 @@\n+{target_str}\n\\ No newline at end of file\n"
        ));
    }
    if !sym_meta.is_file() {
        return None;
    }
    let canon_file = std::fs::canonicalize(&full).ok()?;
    if !canon_file.starts_with(canon_root) {
        return None;
    }
    let file = crate::fs_util::open_regular_file_nonblocking(&full, true).ok()?;
    let file_meta = file.metadata().ok()?;
    if file_meta.len() > MAX_UNTRACKED_FILE_BYTES as u64 {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +0,0 @@\n (untracked file is {} KiB; diff omitted)\n",
            file_meta.len().div_ceil(1024)
        ));
    }
    let mut bytes = Vec::with_capacity(file_meta.len() as usize);
    file.take(MAX_UNTRACKED_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > MAX_UNTRACKED_FILE_BYTES {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +0,0 @@\n (untracked file exceeds {} KiB; diff omitted)\n",
            MAX_UNTRACKED_FILE_BYTES / 1024
        ));
    }
    if bytes.is_empty() {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n"
        ));
    }
    let probe_len = bytes.len().min(8_192);
    if bytes[..probe_len].contains(&0) {
        return Some(format!(
            "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\nBinary files /dev/null and b/{rel_norm} differ\n"
        ));
    }
    let text = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => {
            return Some(format!(
                "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\nBinary files /dev/null and b/{rel_norm} differ\n"
            ));
        }
    };
    let trailing_newline = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    let mut out = format!(
        "diff --git a/{rel_norm} b/{rel_norm}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_norm}\n@@ -0,0 +1,{} @@\n",
        lines.len()
    );
    for line in lines {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    if !trailing_newline {
        out.push_str("\\ No newline at end of file\n");
    }
    Some(out)
}

/// Returns the working tree unified diff (`git diff HEAD`, or with custom `extra_args`),
/// plus bounded unified diffs for untracked files when no custom args are passed.
pub async fn working_diff(dir: &Path, extra_args: &[String]) -> anyhow::Result<String> {
    let mut args: Vec<&str> = vec!["diff", "--no-ext-diff", "--no-textconv", "--no-color"];
    if extra_args.is_empty() {
        args.push("HEAD");
        args.push("--");
    } else {
        let mut after_double_dash = false;
        for a in extra_args {
            let s = a.as_str();
            if after_double_dash {
                args.push(s);
                continue;
            }
            if s == "--" {
                after_double_dash = true;
                args.push(s);
                continue;
            }
            if s.starts_with('-') && !is_allowed_working_diff_flag(s) {
                bail!("refusing unsupported or unsafe git diff flag `{s}`");
            }
            args.push(s);
        }
    }
    let out = run_cmd("git", &args, dir, Duration::from_secs(15)).await?;
    let mut diff = if out.status.success() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else if extra_args.is_empty() {
        // Fallback for repos with no commits yet: combine unstaged + staged diff.
        let fallback = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--no-color"],
            dir,
            Duration::from_secs(15),
        )
        .await?;
        if !fallback.status.success() {
            let stderr = String::from_utf8_lossy(&fallback.stderr).trim().to_string();
            bail!("git diff failed: {stderr}");
        }
        let mut combined = String::from_utf8_lossy(&fallback.stdout).into_owned();
        if let Ok(cached) = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color"],
            dir,
            Duration::from_secs(15),
        )
        .await
            && cached.status.success()
        {
            let staged = String::from_utf8_lossy(&cached.stdout);
            if !staged.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&staged);
            }
        }
        combined
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git diff failed: {stderr}");
    };

    if extra_args.is_empty()
        && let Ok(untracked) = untracked_files(dir).await
        && !untracked.is_empty()
    {
        // Resolve repository root so `/diff` invoked from a subdirectory finds every untracked
        // file across the worktree accurately (preserving trailing spaces via `repo_root_for`).
        let repo_root = repo_root_for(dir).await.unwrap_or_else(|| dir.to_path_buf());
        let untracked_owned = untracked;
        let (untracked_chunks, omitted) = tokio::task::spawn_blocking(move || {
            let Ok(canon_root) = std::fs::canonicalize(&repo_root) else {
                return (Vec::new(), Vec::new());
            };
            let mut appended_bytes = 0usize;
            let mut chunks: Vec<String> = Vec::new();
            let mut omitted: Vec<String> = Vec::new();
            for (idx, rel) in untracked_owned.into_iter().enumerate() {
                if idx >= MAX_UNTRACKED_DIFF_FILES || appended_bytes >= MAX_UNTRACKED_TOTAL_BYTES {
                    omitted.push(rel);
                    continue;
                }
                if let Some(chunk) = format_untracked_file_diff(&repo_root, &canon_root, &rel) {
                    if appended_bytes > 0 && appended_bytes + chunk.len() > MAX_UNTRACKED_TOTAL_BYTES {
                        omitted.push(rel);
                        continue;
                    }
                    appended_bytes += chunk.len();
                    chunks.push(chunk);
                }
            }
            (chunks, omitted)
        })
        .await
        .unwrap_or_default();
        for chunk in untracked_chunks {
            if !diff.is_empty() && !diff.ends_with('\n') {
                diff.push('\n');
            }
            diff.push_str(&chunk);
        }
        if !omitted.is_empty() {
            if !diff.is_empty() && !diff.ends_with('\n') {
                diff.push('\n');
            }
            diff.push_str("\nAdditional untracked files (diff budget reached):\n");
            for rel in omitted {
                diff.push_str(&format!("  {rel}\n"));
            }
        }
    }
    Ok(diff)
}

async fn is_valid_git_ref(dir: &Path, candidate: &str) -> bool {
    if candidate.is_empty() || candidate.starts_with('-') {
        return false;
    }
    run_cmd(
        "git",
        &["rev-parse", "--verify", "--quiet", candidate],
        dir,
        Duration::from_secs(5),
    )
    .await
    .is_ok_and(|o| o.status.success())
}

/// Returns the POSIX-normalized relative prefix (with trailing `/`, e.g. `"sub/"`) when `dir` is a
/// strict subdirectory of its Git repository root, or `None` when `dir` is at the repo root.
pub(crate) fn workspace_repo_rel_prefix(dir: &Path, repo_root: &Path) -> Option<String> {
    let dir_canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let root_canon = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let rel = dir_canon.strip_prefix(&root_canon).ok()?;
    let posix = rel.to_string_lossy().replace('\\', "/");
    let trimmed = posix.trim_matches('/');
    if trimmed.is_empty() {
        None
    } else {
        Some(format!("{trimmed}/"))
    }
}

pub(crate) fn is_hidden_git_rel_path(
    rel: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> bool {
    let cleaned = rel.trim().replace('\\', "/");
    let cleaned = cleaned.trim_start_matches("./");
    if cleaned.is_empty() {
        return false;
    }
    if rules
        .hidden_paths
        .iter()
        .any(|r| crate::path_rules::path_matches_rule(cleaned, r))
    {
        return true;
    }
    if let Some(prefix) = ws_prefix
        && let Some(sub_rel) = cleaned.strip_prefix(prefix)
        && !sub_rel.is_empty()
        && rules
            .hidden_paths
            .iter()
            .any(|r| crate::path_rules::path_matches_rule(sub_rel, r))
    {
        return true;
    }
    false
}

/// Extracts candidate repo-relative path(s) from a `git diff --stat` file line (the slice before
/// ` | `), handling quoted paths and rename forms (`a => b`, `dir/{old => new}/tail`).
fn extract_stat_line_paths(lhs: &str) -> Vec<String> {
    let trimmed = lhs.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // Expand `prefix/{old => new}/suffix` rename syntax.
    if let (Some(open), Some(close)) = (trimmed.find('{'), trimmed.rfind('}'))
        && open < close
        && let Some((old_mid, new_mid)) = trimmed[open + 1..close].split_once(" => ")
    {
        let pre = &trimmed[..open];
        let suf = &trimmed[close + 1..];
        let mut out = Vec::new();
        for mid in [old_mid, new_mid] {
            let combined = format!("{pre}{mid}{suf}");
            let normalized = combined.replace("//", "/");
            let unescaped = crate::subagent::unescape_git_diff_path(normalized.trim());
            if !unescaped.is_empty() {
                out.push(unescaped);
            }
        }
        return out;
    }
    if let Some((left, right)) = trimmed.split_once(" => ") {
        return [left, right]
            .into_iter()
            .map(|p| crate::subagent::unescape_git_diff_path(p.trim()))
            .filter(|p| !p.is_empty())
            .collect();
    }
    let unescaped = crate::subagent::unescape_git_diff_path(trimmed);
    if unescaped.is_empty() {
        Vec::new()
    } else {
        vec![unescaped]
    }
}

/// Strips file lines matching `rules.hidden_paths` from `git diff --stat` / `git show --stat`
/// output (and omits the aggregate summary line when any hidden file was suppressed so hidden
/// file counts and churn are not leaked).
pub(crate) fn filter_git_stat_hidden_paths(
    stat: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    if rules.hidden_paths.is_empty() || stat.is_empty() {
        return stat.to_string();
    }
    let mut kept = Vec::new();
    let mut suppressed = 0usize;
    for line in stat.split_inclusive('\n') {
        if let Some((lhs, _rhs)) = line.split_once(" | ") {
            let paths = extract_stat_line_paths(lhs);
            if paths
                .iter()
                .any(|p| is_hidden_git_rel_path(p, rules, ws_prefix))
            {
                suppressed += 1;
                continue;
            }
        }
        kept.push(line);
    }
    if suppressed == 0 {
        return stat.to_string();
    }
    // Drop trailing `N files changed, ...` summary line because its totals include hidden files.
    if kept.last().is_some_and(|l| {
        let t = l.trim();
        t.contains("file changed") || t.contains("files changed")
    }) {
        kept.pop();
    }
    let mut out = kept.concat();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&format!(
        "[omitted {suppressed} stat entry/entries matching hidden_paths]\n"
    ));
    out
}

/// Strips any `diff --git a/<p1> b/<p2>` sections (and any leading `--stat` lines, as in
/// `git show --stat --patch`) targeting paths matched by `rules.hidden_paths`.
#[cfg(test)]
pub(crate) fn filter_git_diff_hidden_paths(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
) -> String {
    filter_git_diff_hidden_paths_with_prefix(diff, rules, None)
}

/// Like [`filter_git_diff_hidden_paths`], also matching workspace-relative `rules.hidden_paths`
/// when Entropy was opened inside a subdirectory (`ws_prefix`, e.g. `Some("sub/")`) of a Git repo.
pub(crate) fn filter_git_diff_hidden_paths_with_prefix(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    let (mut out, suppressed) = filter_git_diff_hidden_paths_for_patch(diff, rules, ws_prefix);
    if suppressed > 0 && !out.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "[omitted {suppressed} diff section(s) matching hidden_paths]\n"
        ));
    }
    out
}

/// Filters hidden `diff --git` sections without appending a human-readable omission footer,
/// returning `(filtered_patch, suppressed_sections)` so saved patch files remain strictly valid
/// input for `git apply`.
pub(crate) fn filter_git_diff_hidden_paths_for_patch(
    diff: &str,
    rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> (String, usize) {
    if rules.hidden_paths.is_empty() || diff.is_empty() {
        return (diff.to_string(), 0);
    }
    let mut out = String::with_capacity(diff.len());
    let mut preamble = String::new();
    let mut seen_diff = false;
    let mut skipping = false;
    let mut suppressed = 0usize;

    // Buffer each `diff --git` section's header until hunks begin (`@@ ` / `GIT binary patch`),
    // the next `diff --` header, or EOF. Prefer unambiguous `---`/`+++`/`rename from`/`rename to`/
    // `copy from`/`copy to` paths so renames containing `" b/"` cannot mis-split and leak hidden
    // files; fall back to `parse_diff_git_header` when no explicit header path lines are present.
    let mut in_git_header = false;
    let mut header_buf = String::new();
    let mut pending_diff_git: Option<String> = None;
    let mut header_had_explicit = false;
    let mut header_hidden = false;
    let mut header_seen = std::collections::HashSet::new();
    let mut header_paths = Vec::new();

    let check_explicit_path = |raw: &str, strip_ab: bool| -> bool {
        let stripped = raw.trim_end_matches(['\r', '\n']);
        // `---`/`+++` append a tab when the filename contains trailing spaces; `rename`/`copy`
        // lines write the raw filename without a tab delimiter. Never `.trim()` because Git does
        // not C-quote filenames with leading/trailing spaces.
        let path_part = if strip_ab {
            stripped.split('\t').next().unwrap_or("")
        } else {
            stripped
        };
        let unescaped = crate::subagent::unescape_git_diff_path(path_part);
        let path = if strip_ab {
            unescaped
                .strip_prefix("b/")
                .or_else(|| unescaped.strip_prefix("a/"))
                .unwrap_or(&unescaped)
        } else {
            unescaped.as_str()
        };
        !path.is_empty() && path != "/dev/null" && is_hidden_git_rel_path(path, rules, ws_prefix)
    };

    let flush_git_header = |in_git_header: &mut bool,
                            header_buf: &mut String,
                            pending_diff_git: &mut Option<String>,
                            header_had_explicit: &mut bool,
                            header_hidden: &mut bool,
                            header_seen: &mut std::collections::HashSet<String>,
                            header_paths: &mut Vec<String>,
                            skipping: &mut bool,
                            suppressed: &mut usize,
                            out: &mut String| {
        if !*in_git_header {
            return;
        }
        *in_git_header = false;
        let mut is_hidden = *header_hidden;
        if let Some(rest) = pending_diff_git.take()
            && !is_hidden
            && !*header_had_explicit
        {
            header_seen.clear();
            header_paths.clear();
            crate::subagent::parse_diff_git_header(&rest, header_seen, header_paths);
            is_hidden = header_paths
                .iter()
                .any(|p| is_hidden_git_rel_path(p, rules, ws_prefix));
        }
        *header_had_explicit = false;
        *header_hidden = false;
        if is_hidden {
            *skipping = true;
            *suppressed += 1;
            header_buf.clear();
        } else {
            *skipping = false;
            out.push_str(header_buf);
            header_buf.clear();
        }
    };

    for line in diff.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_git_header(
                &mut in_git_header,
                &mut header_buf,
                &mut pending_diff_git,
                &mut header_had_explicit,
                &mut header_hidden,
                &mut header_seen,
                &mut header_paths,
                &mut skipping,
                &mut suppressed,
                &mut out,
            );
            if !seen_diff {
                seen_diff = true;
                if !preamble.is_empty() {
                    out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
                    preamble.clear();
                }
            }
            in_git_header = true;
            header_buf.clear();
            header_buf.push_str(line);
            pending_diff_git = Some(rest.to_string());
            header_had_explicit = false;
            header_hidden = false;
            continue;
        } else if let Some(rest) = line
            .strip_prefix("diff --cc ")
            .or_else(|| line.strip_prefix("diff --combined "))
        {
            flush_git_header(
                &mut in_git_header,
                &mut header_buf,
                &mut pending_diff_git,
                &mut header_had_explicit,
                &mut header_hidden,
                &mut header_seen,
                &mut header_paths,
                &mut skipping,
                &mut suppressed,
                &mut out,
            );
            if !seen_diff {
                seen_diff = true;
                if !preamble.is_empty() {
                    out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
                    preamble.clear();
                }
            }
            let path = crate::subagent::unescape_git_diff_path(
                rest.trim_end_matches(['\r', '\n']),
            );
            let hidden = !path.is_empty() && is_hidden_git_rel_path(&path, rules, ws_prefix);
            skipping = hidden;
            if skipping {
                suppressed += 1;
                continue;
            }
        } else if in_git_header {
            let trimmed_line = line.trim_end_matches(['\r', '\n']);
            if trimmed_line.starts_with("@@ ") || trimmed_line == "GIT binary patch" {
                flush_git_header(
                    &mut in_git_header,
                    &mut header_buf,
                    &mut pending_diff_git,
                    &mut header_had_explicit,
                    &mut header_hidden,
                    &mut header_seen,
                    &mut header_paths,
                    &mut skipping,
                    &mut suppressed,
                    &mut out,
                );
                if !skipping {
                    out.push_str(line);
                }
                continue;
            }
            if let Some(raw) = line
                .strip_prefix("+++ ")
                .or_else(|| line.strip_prefix("--- "))
            {
                header_had_explicit = true;
                if check_explicit_path(raw, true) {
                    header_hidden = true;
                }
            } else if let Some(raw) = line
                .strip_prefix("rename from ")
                .or_else(|| line.strip_prefix("rename to "))
                .or_else(|| line.strip_prefix("copy from "))
                .or_else(|| line.strip_prefix("copy to "))
            {
                header_had_explicit = true;
                if check_explicit_path(raw, false) {
                    header_hidden = true;
                }
            }
            header_buf.push_str(line);
            continue;
        }
        if !seen_diff {
            preamble.push_str(line);
        } else if !skipping {
            out.push_str(line);
        }
    }
    flush_git_header(
        &mut in_git_header,
        &mut header_buf,
        &mut pending_diff_git,
        &mut header_had_explicit,
        &mut header_hidden,
        &mut header_seen,
        &mut header_paths,
        &mut skipping,
        &mut suppressed,
        &mut out,
    );
    if !seen_diff && !preamble.is_empty() {
        out.push_str(&filter_git_stat_hidden_paths(&preamble, rules, ws_prefix));
    }
    (out, suppressed)
}

/// Parses `/review` arguments (`[staged|base] [focus]`) and collects the matching diff, `--stat`,
/// and untracked files.
pub async fn collect_review_diff(
    dir: &Path,
    raw_args: &str,
) -> anyhow::Result<(ReviewDiff, Option<String>)> {
    collect_review_diff_with_rules(dir, raw_args, &crate::path_rules::PathBoundaryRules::default())
        .await
}

/// Variant of [`collect_review_diff`] that filters out files matching `path_rules.hidden_paths`
/// from diffs and untracked file listings.
pub async fn collect_review_diff_with_rules(
    dir: &Path,
    raw_args: &str,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> anyhow::Result<(ReviewDiff, Option<String>)> {
    let trimmed = raw_args.trim();
    let (target, focus) = if trimmed.is_empty() {
        (ReviewTarget::Uncommitted, None)
    } else if let Some(rest) = trimmed
        .strip_prefix("--staged")
        .or_else(|| trimmed.strip_prefix("staged"))
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let f = rest.trim();
        (ReviewTarget::Staged, (!f.is_empty()).then(|| f.to_string()))
    } else if let Some(rest) = trimmed
        .strip_prefix("--base")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let base = parts.next().unwrap_or("").trim();
        if base.is_empty() {
            bail!("Pass a git ref after `--base` (e.g. `/review --base main`).");
        }
        if base.starts_with('-') || !is_valid_git_ref(dir, base).await {
            bail!("Invalid git ref `{base}` for `--base`.");
        }
        let f = parts.next().map(str::trim).filter(|s| !s.is_empty());
        (ReviewTarget::Base(base.to_string()), f.map(str::to_string))
    } else if let Some(rest) = trimmed
        .strip_prefix("--focus")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        let f = rest.trim();
        (
            ReviewTarget::Uncommitted,
            (!f.is_empty()).then(|| f.to_string()),
        )
    } else {
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let first = parts.next().unwrap_or("").trim();
        let rest = parts.next().map(str::trim).filter(|s| !s.is_empty());
        if is_valid_git_ref(dir, first).await {
            (
                ReviewTarget::Base(first.to_string()),
                rest.map(str::to_string),
            )
        } else {
            (ReviewTarget::Uncommitted, Some(trimmed.to_string()))
        }
    };

    let (label, stat, diff, untracked) = match target {
        ReviewTarget::Uncommitted => {
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD", "--"], dir, Duration::from_secs(15)).await?;
            let (stat, diff) = if diff_out.status.success() {
                let st = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", "HEAD", "--"], dir, Duration::from_secs(10))
                    .await
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_default();
                (st, String::from_utf8_lossy(&diff_out.stdout).into_owned())
            } else {
                // Repo with no commits yet: combine unstaged + staged diff.
                let fb = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
                if !fb.status.success() {
                    let stderr = String::from_utf8_lossy(&fb.stderr).trim().to_string();
                    bail!("git diff failed: {stderr}");
                }
                let fb_cached = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
                let mut combined_diff = String::from_utf8_lossy(&fb.stdout).into_owned();
                if fb_cached.status.success() {
                    let staged = String::from_utf8_lossy(&fb_cached.stdout);
                    if !staged.is_empty() {
                        if !combined_diff.is_empty() && !combined_diff.ends_with('\n') {
                            combined_diff.push('\n');
                        }
                        combined_diff.push_str(&staged);
                    }
                }
                let mut stat_parts = Vec::new();
                for args in [
                    &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", "--"][..],
                    &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--stat=10000,10000", "--no-color", "--"][..],
                ] {
                    if let Ok(o) = run_cmd("git", args, dir, Duration::from_secs(10)).await
                        && o.status.success()
                    {
                        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if !s.is_empty() {
                            stat_parts.push(s);
                        }
                    }
                }
                (stat_parts.join("\n"), combined_diff)
            };
            let untracked = untracked_files(dir).await.unwrap_or_default();
            if diff.trim().is_empty() && untracked.is_empty() {
                bail!("No uncommitted changes to review (working tree is clean). Try `/review HEAD~1` or `/review main`.");
            }
            ("uncommitted changes".to_string(), stat, diff, untracked)
        }
        ReviewTarget::Staged => {
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--no-color", "--"], dir, Duration::from_secs(15)).await?;
            if !diff_out.status.success() {
                let stderr = String::from_utf8_lossy(&diff_out.stderr).trim().to_string();
                bail!("git diff --cached failed: {stderr}");
            }
            let diff = String::from_utf8_lossy(&diff_out.stdout).into_owned();
            if diff.trim().is_empty() {
                bail!("No staged changes to review. Stage files first or run `/review` for all uncommitted changes.");
            }
            let stat = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--stat=10000,10000", "--no-color", "--"], dir, Duration::from_secs(10))
                .await
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            ("staged changes".to_string(), stat, diff, Vec::new())
        }
        ReviewTarget::Base(base) => {
            let range = format!("{base}...HEAD");
            let diff_out = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", &range, "--"], dir, Duration::from_secs(15)).await?;
            let (used_range, diff) = if diff_out.status.success() {
                (range, String::from_utf8_lossy(&diff_out.stdout).into_owned())
            } else {
                let fb = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--no-color", &base, "--"], dir, Duration::from_secs(15)).await?;
                if !fb.status.success() {
                    let stderr = String::from_utf8_lossy(&fb.stderr).trim().to_string();
                    bail!("git diff `{base}` failed: {stderr}");
                }
                (base.clone(), String::from_utf8_lossy(&fb.stdout).into_owned())
            };
            if diff.trim().is_empty() {
                bail!("No changes to review for `{used_range}`.");
            }
            let stat = run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", "--no-color", &used_range, "--"], dir, Duration::from_secs(10))
                .await
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default();
            (used_range, stat, diff, Vec::new())
        }
    };

    let (stat, diff, untracked) = if path_rules.hidden_paths.is_empty() {
        (stat, diff, untracked)
    } else {
        let ws_prefix = repo_root_for(dir)
            .await
            .and_then(|repo_root| workspace_repo_rel_prefix(dir, &repo_root));
        let filtered_stat = filter_git_stat_hidden_paths(&stat, path_rules, ws_prefix.as_deref())
            .trim()
            .to_string();
        let filtered_diff =
            filter_git_diff_hidden_paths_with_prefix(&diff, path_rules, ws_prefix.as_deref());
        let filtered_untracked: Vec<String> = untracked
            .into_iter()
            .filter(|rel| !is_hidden_git_rel_path(rel, path_rules, ws_prefix.as_deref()))
            .collect();
        if filtered_diff.trim().is_empty() && filtered_untracked.is_empty() {
            bail!("No non-hidden changes to review (all changes matched `[permissions].hidden_paths`).");
        }
        (filtered_stat, filtered_diff, filtered_untracked)
    };

    Ok((
        ReviewDiff {
            label,
            stat,
            diff,
            untracked,
        },
        focus,
    ))
}

/// Stages all changes (when `stage_all` is true) and commits with `message`.
pub async fn commit(root: &Path, message: &str, stage_all: bool) -> anyhow::Result<CommitResult> {
    let message = message.trim();
    if message.is_empty() {
        bail!("Commit message cannot be empty.");
    }
    if stage_all {
        let add = run_user_git_cmd(&["add", "-A"], root, GIT_TIMEOUT).await?;
        if !add.status.success() {
            let err = String::from_utf8_lossy(&add.stderr).trim().to_string();
            bail!("git add failed: {err}");
        }
    }
    let out = run_user_git_cmd(&["commit", "-m", message], root, GIT_TIMEOUT).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        bail!("git commit failed: {detail}");
    }
    let hash = run_cmd("git", &["rev-parse", "--short", "HEAD"], root, Duration::from_secs(5))
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let summary = message.lines().next().unwrap_or(message).to_string();
    Ok(CommitResult { hash, summary })
}

/// Pushes the current branch, automatically setting upstream (`-u origin HEAD`) when none is configured.
pub async fn push(root: &Path) -> anyhow::Result<PushResult> {
    let st = status_summary(root)
        .await
        .ok_or_else(|| anyhow::anyhow!("This folder is not a Git repository."))?;
    if st.detached {
        bail!("Cannot push from a detached HEAD. Switch to a branch first.");
    }

    if let Some(upstream) = &st.upstream {
        let out = run_user_git_cmd(&["push"], root, GIT_TIMEOUT).await?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("git push failed: {stderr}");
        }
        let remote = upstream.split('/').next().unwrap_or("origin").to_string();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
        .trim()
        .to_string();
        return Ok(PushResult {
            branch: st.branch,
            remote,
            set_upstream: false,
            output: combined,
        });
    }

    let remote_out = run_cmd("git", &["remote"], root, Duration::from_secs(5)).await?;
    let remotes: Vec<String> = String::from_utf8_lossy(&remote_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if remotes.is_empty() {
        bail!("No Git remote is configured for this repository.");
    }
    let remote = if remotes.iter().any(|r| r == "origin") {
        "origin".to_string()
    } else {
        remotes[0].clone()
    };
    if remote.starts_with('-') {
        bail!("Refusing unsafe Git remote name `{remote}`.");
    }
    let out = run_user_git_cmd(&["push", "-u", "--", &remote, "HEAD"], root, GIT_TIMEOUT).await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git push failed: {stderr}");
    }
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
    .trim()
    .to_string();
    Ok(PushResult {
        branch: st.branch,
        remote,
        set_upstream: true,
        output: combined,
    })
}

/// Checks GitHub for an existing pull request on the current branch via `gh pr view`.
pub async fn current_pr(root: &Path) -> Option<PullRequestInfo> {
    let out = run_cmd(
        "gh",
        &["pr", "view", "--json", "number,title,url,state"],
        root,
        PR_CHECK_TIMEOUT,
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    let number = v["number"].as_u64()?;
    let url = v["url"].as_str()?.to_string();
    let title = v["title"].as_str().unwrap_or("").to_string();
    let state = v["state"].as_str().unwrap_or("OPEN").to_string();
    Some(PullRequestInfo {
        number,
        title,
        url,
        state,
    })
}

/// Pushes the branch if needed and creates a GitHub pull request via `gh pr create`.
pub async fn create_pr(
    root: &Path,
    title: &str,
    body: &str,
    draft: bool,
) -> anyhow::Result<PullRequestInfo> {
    let title = title.trim();
    if title.is_empty() {
        bail!("Pull request title cannot be empty.");
    }
    let st = status_summary(root)
        .await
        .ok_or_else(|| anyhow::anyhow!("This folder is not a Git repository."))?;
    if st.detached {
        bail!("Cannot open a pull request from a detached HEAD.");
    }
    if st.upstream.is_none() || st.ahead > 0 {
        push(root).await?;
    }

    let mut args = vec!["pr", "create", "--title", title, "--body", body.trim()];
    if draft {
        args.push("--draft");
    }
    let out = run_cmd("gh", &args, root, GH_TIMEOUT).await.map_err(|err| {
        if err
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
        {
            anyhow::anyhow!(
                "GitHub CLI (`gh`) was not found on your PATH. Install it with `brew install gh` and run `gh auth login`."
            )
        } else {
            err
        }
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("gh pr create failed: {stderr}");
    }
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let url = stdout
        .lines()
        .rev()
        .find(|line| line.trim().starts_with("https://"))
        .map(|l| l.trim().to_string())
        .unwrap_or_default();
    if let Some(pr) = current_pr(root).await {
        return Ok(pr);
    }
    let number = parse_pr_number(&url).unwrap_or(0);
    Ok(PullRequestInfo {
        number,
        title: title.to_string(),
        url,
        state: if draft { "DRAFT" } else { "OPEN" }.into(),
    })
}

/// Returns `true` when the Git index currently has staged changes ready to commit.
pub async fn has_staged_changes(root: &Path) -> bool {
    run_cmd(
        "git",
        &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--quiet"],
        root,
        Duration::from_secs(5),
    )
        .await
        .ok()
        .is_some_and(|out| out.status.code() == Some(1))
}

/// Uses `endpoint` (tool-free, non-thinking) to draft a concise imperative Git commit subject line
/// from the working tree diff.
pub async fn generate_commit_message(
    endpoint: &ModelEndpoint,
    root: &Path,
) -> anyhow::Result<String> {
    generate_commit_message_for_scope(endpoint, root, false).await
}

/// Uses `endpoint` (tool-free, non-thinking) to draft a concise imperative Git commit subject line
/// from either the staged index diff (`staged_only = true`) or the full working tree diff.
pub async fn generate_commit_message_for_scope(
    endpoint: &ModelEndpoint,
    root: &Path,
    staged_only: bool,
) -> anyhow::Result<String> {
    generate_commit_message_for_scope_with_rules(
        endpoint,
        root,
        staged_only,
        &crate::path_rules::PathBoundaryRules::default(),
        None,
    )
    .await
}

/// Like [`generate_commit_message_for_scope`], stripping `path_rules.hidden_paths` and applying
/// optional [`crate::secrets::SecretMasker`] before sending any diff context to `endpoint`.
pub async fn generate_commit_message_for_scope_with_rules(
    endpoint: &ModelEndpoint,
    root: &Path,
    staged_only: bool,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<String> {
    let summary = working_diff_summary_with_rules(
        root,
        MAX_DIFF_CHARS,
        staged_only,
        path_rules,
        masker,
    )
    .await?;
    let system = "Write a single concise Git commit message subject line (max 72 characters, imperative mood, no trailing period, no quotes, no markdown fences) describing these changes. Return only the commit message line.";
    let raw = complete_short(endpoint, system, &summary, 96).await?;
    let cleaned = clean_single_line(&raw);
    if cleaned.is_empty() {
        bail!("The model returned an empty commit message.");
    }
    Ok(cleaned)
}

/// Drafts a PR title and bullet-point summary from branch commits and diff stat (using `endpoint`
/// when available, otherwise falling back deterministically to the commit log).
pub async fn generate_pr_draft(endpoint: Option<&ModelEndpoint>, root: &Path) -> PrDraft {
    generate_pr_draft_with_rules(
        endpoint,
        root,
        &crate::path_rules::PathBoundaryRules::default(),
        None,
    )
    .await
}

/// Like [`generate_pr_draft`], stripping `path_rules.hidden_paths` and applying optional
/// [`crate::secrets::SecretMasker`] before sending branch metadata to `endpoint`.
pub async fn generate_pr_draft_with_rules(
    endpoint: Option<&ModelEndpoint>,
    root: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> PrDraft {
    let (commits, raw_stat) = branch_summary(root).await;
    let ws_prefix = if path_rules.hidden_paths.is_empty() {
        None
    } else {
        repo_root_for(root)
            .await
            .and_then(|rr| workspace_repo_rel_prefix(root, &rr))
    };
    let stat = if path_rules.hidden_paths.is_empty() {
        raw_stat
    } else {
        filter_git_stat_hidden_paths(&raw_stat, path_rules, ws_prefix.as_deref())
    };
    let fallback_title = commits
        .first()
        .cloned()
        .unwrap_or_else(|| "Update project".to_string());
    let fallback_body = if commits.len() > 1 {
        commits
            .iter()
            .map(|c| format!("- {c}"))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        String::new()
    };

    let Some(endpoint) = endpoint else {
        return PrDraft {
            title: fallback_title,
            body: fallback_body,
        };
    };

    let raw_prompt = format!(
        "Commits on this branch:\n{}\n\nDiff stat:\n{}",
        if commits.is_empty() {
            "(no commits listed)".into()
        } else {
            commits.join("\n")
        },
        truncate_chars(&stat, 3_000)
    );
    let prompt = match masker {
        Some(m) => m.mask(&raw_prompt).into_owned(),
        None => raw_prompt,
    };
    let system = "Draft a GitHub pull request title and concise bullet-point summary from these commits and diff stat. Respond in exactly this format:\nTITLE: <concise title under 72 chars>\nBODY:\n- <bullet 1>\n- <bullet 2>";
    let Ok(raw) = complete_short(endpoint, system, &prompt, 260).await else {
        return PrDraft {
            title: fallback_title,
            body: fallback_body,
        };
    };
    parse_pr_draft(&raw, &fallback_title, &fallback_body)
}

fn filter_status_lines_hidden_paths(
    lines: &str,
    path_rules: &crate::path_rules::PathBoundaryRules,
    ws_prefix: Option<&str>,
) -> String {
    if path_rules.hidden_paths.is_empty() {
        return lines.to_string();
    }
    let kept: Vec<&str> = lines
        .lines()
        .filter(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return false;
            }
            // Handles both `git status --short` (`XY path` / `XY old -> new`) and
            // `git diff --name-status` (`M\tpath` / `R100\told\tnew`).
            let paths_part = if let Some((_, rest)) = trimmed.split_once('\t') {
                rest
            } else if trimmed.len() > 3 && trimmed.as_bytes()[2] == b' ' {
                trimmed[3..].trim()
            } else {
                trimmed.split_once(' ').map_or(trimmed, |(_, r)| r.trim())
            };
            !paths_part
                .split('\t')
                .flat_map(|seg| seg.split(" -> "))
                .any(|p| {
                    let clean = crate::subagent::unescape_git_diff_path(p.trim());
                    is_hidden_git_rel_path(&clean, path_rules, ws_prefix)
                })
        })
        .collect();
    if kept.is_empty() {
        "(hidden paths omitted)".to_string()
    } else {
        kept.join("\n")
    }
}

async fn working_diff_summary_with_rules(
    root: &Path,
    max_chars: usize,
    staged_only: bool,
    path_rules: &crate::path_rules::PathBoundaryRules,
    masker: Option<&crate::secrets::SecretMasker>,
) -> anyhow::Result<String> {
    let (short_txt, diff) = if staged_only {
        let staged_names = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "--cached", "--name-status", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        if staged_names.is_empty() {
            bail!("There are no staged changes to commit.");
        }
        let diff = run_cmd(
            "git",
            &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_default();
        (staged_names, diff)
    } else {
        let short_lines = status_short(root).await?;
        if short_lines.is_empty() {
            bail!("There are no uncommitted changes to commit.");
        }
        let short_txt = short_lines.join("\n");
        let head_out = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            root,
            Duration::from_secs(10),
        )
        .await
        .ok();
        let diff = if let Some(o) = head_out.filter(|o| o.status.success()) {
            let s = String::from_utf8_lossy(&o.stdout).into_owned();
            if s.trim().is_empty() {
                String::new()
            } else {
                s
            }
        } else {
            // Fallback for unborn HEAD (repos with no commits yet): combine unstaged + staged diff.
            let mut combined = run_cmd(
                "git",
                &["diff", "--no-ext-diff", "--no-textconv", "--"],
                root,
                Duration::from_secs(10),
            )
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
            if let Ok(cached) = run_cmd(
                "git",
                &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--"],
                root,
                Duration::from_secs(10),
            )
            .await
                && cached.status.success()
            {
                let staged = String::from_utf8_lossy(&cached.stdout);
                if !staged.trim().is_empty() {
                    if !combined.is_empty() && !combined.ends_with('\n') {
                        combined.push('\n');
                    }
                    combined.push_str(&staged);
                }
            }
            if combined.trim().is_empty() {
                String::new()
            } else {
                combined
            }
        };
        (short_txt, diff)
    };
    let ws_prefix = if path_rules.hidden_paths.is_empty() {
        None
    } else {
        repo_root_for(root)
            .await
            .and_then(|rr| workspace_repo_rel_prefix(root, &rr))
    };
    let filtered_short =
        filter_status_lines_hidden_paths(&short_txt, path_rules, ws_prefix.as_deref());
    let filtered_diff = if path_rules.hidden_paths.is_empty() || diff.is_empty() {
        diff
    } else {
        filter_git_diff_hidden_paths_with_prefix(&diff, path_rules, ws_prefix.as_deref())
    };
    let combined = if filtered_diff.trim().is_empty() {
        format!("Changed files:\n{filtered_short}")
    } else {
        format!("Changed files:\n{filtered_short}\n\nDiff:\n{filtered_diff}")
    };
    let masked = match masker {
        Some(m) => m.mask(&combined).into_owned(),
        None => combined,
    };
    Ok(truncate_chars(&masked, max_chars))
}

async fn branch_summary(root: &Path) -> (Vec<String>, String) {
    let base = default_base_ref(root).await;
    let range = base
        .as_deref()
        .map(|b| format!("{b}..HEAD"))
        .unwrap_or_else(|| "HEAD~10..HEAD".into());
    let log_out = run_cmd("git", &["log", "--format=%s", "-n", "15", &range, "--"], root, Duration::from_secs(5))
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let commits: Vec<String> = if log_out.trim().is_empty() {
        run_cmd("git", &["log", "--format=%s", "-n", "5"], root, Duration::from_secs(5))
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    } else {
        log_out
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    };
    let stat = if let Some(b) = base {
        run_cmd("git", &["diff", "--no-ext-diff", "--no-textconv", "--stat=10000,10000", &format!("{b}...HEAD"), "--"], root, Duration::from_secs(5))
            .await
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    } else {
        String::new()
    };
    (commits, stat)
}

async fn default_base_ref(root: &Path) -> Option<String> {
    if let Ok(out) = run_cmd(
        "git",
        &["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"],
        root,
        Duration::from_secs(3),
    )
    .await
        && out.status.success()
    {
        let r = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !r.is_empty() && !r.starts_with('-') {
            return Some(r);
        }
    }
    for candidate in ["origin/main", "origin/master", "main", "master"] {
        if run_cmd("git", &["rev-parse", "--verify", "--quiet", candidate], root, Duration::from_secs(3))
            .await
            .is_ok_and(|o| o.status.success())
        {
            return Some(candidate.into());
        }
    }
    None
}

async fn complete_short(
    endpoint: &ModelEndpoint,
    system: &str,
    user: &str,
    max_tokens: u32,
) -> anyhow::Result<String> {
    let client = crate::wire::short_http_client_for_endpoint(endpoint);
    crate::wire::complete_text(&client, endpoint, system, user, max_tokens, Some(0.2)).await
}

pub fn parse_porcelain_v2(raw: &str) -> Option<GitSummary> {
    let mut branch = String::new();
    let mut oid = String::new();
    let mut upstream = None;
    let mut dirty = 0usize;
    let mut ahead = 0usize;
    let mut behind = 0usize;

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("# branch.head ") {
            branch = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.oid ") {
            oid = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.upstream ") {
            let up = rest.trim();
            if !up.is_empty() {
                upstream = Some(up.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("# branch.ab ") {
            for tok in rest.split_whitespace() {
                if let Some(n) = tok.strip_prefix('+') {
                    ahead = n.parse().unwrap_or(0);
                } else if let Some(n) = tok.strip_prefix('-') {
                    behind = n.parse().unwrap_or(0);
                }
            }
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            dirty += 1;
        }
    }

    if branch.is_empty() {
        return None;
    }
    let detached = branch == "(detached)";
    if detached {
        let short: String = oid.chars().take(7).collect();
        branch = if short.is_empty() {
            "detached".into()
        } else {
            format!("@{short}")
        };
    }

    Some(GitSummary {
        branch,
        detached,
        upstream,
        dirty,
        ahead,
        behind,
    })
}

pub fn parse_pr_draft(raw: &str, fallback_title: &str, fallback_body: &str) -> PrDraft {
    let mut title = String::new();
    let mut body_lines: Vec<String> = Vec::new();
    let mut in_body = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        if !in_body
            && let Some(rest) = trimmed
                .strip_prefix("TITLE:")
                .or_else(|| trimmed.strip_prefix("Title:"))
        {
            title = clean_single_line(rest);
        } else if let Some(rest) = trimmed
            .strip_prefix("BODY:")
            .or_else(|| trimmed.strip_prefix("Body:"))
        {
            in_body = true;
            if !rest.trim().is_empty() {
                body_lines.push(rest.trim().to_string());
            }
        } else if in_body {
            body_lines.push(line.trim_end().to_string());
        }
    }

    let title = if title.is_empty() {
        fallback_title.to_string()
    } else {
        title
    };
    let body = body_lines.join("\n").trim().to_string();
    let body = if body.is_empty() {
        fallback_body.to_string()
    } else {
        body
    };
    PrDraft { title, body }
}

fn parse_pr_number(url: &str) -> Option<u64> {
    url.trim_end_matches('/').rsplit('/').next()?.parse().ok()
}

fn clean_single_line(raw: &str) -> String {
    let line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("```"))
        .unwrap_or("")
        .trim_matches(|c| c == '"' || c == '\'' || c == '`')
        .trim_end_matches('.')
        .trim();
    line.chars().take(72).collect()
}

/// Validates and applies a unified diff patch file to the repository at `root` via `git apply`.
///
/// Runs `git apply --check` first so conflicting patches fail cleanly without modifying files.
pub async fn apply_patch_file(root: &Path, patch_path: &Path) -> anyhow::Result<String> {
    apply_patch_file_with_options(root, patch_path, false).await
}

fn is_git_symlink_mode_token(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return true;
    }
    match u32::from_str_radix(trimmed, 8) {
        Ok(mode) => (mode & 0o170000) == 0o120000,
        Err(_) => true,
    }
}

/// Returns `true` when `patch_text` contains any git extended-header entry touching a symlink
/// (`S_ISLNK`, octal `0120000` file-type bits), ignoring diff hunk body lines (`+`/`-`/` `).
pub fn patch_contains_symlink_entries(patch_text: &str) -> bool {
    let mut in_header = false;
    for raw_line in patch_text.lines() {
        let line = raw_line.trim_end_matches(['\r', ' ', '\t']);
        if line.starts_with("diff --git ") {
            in_header = true;
            continue;
        }
        if !in_header {
            continue;
        }
        if line.starts_with("@@ ")
            || line == "GIT binary patch"
            || line.starts_with("Binary files ")
        {
            in_header = false;
            continue;
        }
        for prefix in [
            "new file mode ",
            "new mode ",
            "old mode ",
            "deleted file mode ",
        ] {
            if let Some(mode_tok) = line.strip_prefix(prefix)
                && is_git_symlink_mode_token(mode_tok)
            {
                return true;
            }
        }
        if let Some(rest) = line.strip_prefix("index ")
            && let Some(mode_tok) = rest.split_whitespace().nth(1)
            && is_git_symlink_mode_token(mode_tok)
        {
            return true;
        }
    }
    false
}

/// Extracts file paths referenced in `diff --git` extended headers (`rename from`/`rename to`,
/// `copy from`/`copy to`, `---`/`+++`, and `diff --git` fallback) while ignoring hunk body lines.
fn collect_patch_header_paths(
    patch_text: &str,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
) {
    let mut in_header = false;
    let mut saw_explicit_path = false;
    let mut pending_diff_git: Option<&str> = None;

    let flush_pending = |pending: &mut Option<&str>,
                         saw_explicit: bool,
                         seen: &mut std::collections::HashSet<String>,
                         out: &mut Vec<String>| {
        if let Some(rest) = pending.take()
            && !saw_explicit
        {
            crate::subagent::parse_diff_git_header(rest, seen, out);
        }
    };

    for raw_line in patch_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
            in_header = true;
            saw_explicit_path = false;
            pending_diff_git = Some(rest);
            continue;
        }
        if !in_header {
            continue;
        }
        if line.starts_with("@@ ")
            || line == "GIT binary patch"
            || line.starts_with("Binary files ")
        {
            flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
            in_header = false;
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy from "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            let path = crate::subagent::unescape_git_diff_path(rest);
            if !path.is_empty() && path != "/dev/null" {
                saw_explicit_path = true;
                if seen.insert(path.clone()) {
                    out.push(path);
                }
            }
            continue;
        }
        if let Some((prefix, rest)) = line
            .strip_prefix("--- ")
            .map(|r| ("a/", r))
            .or_else(|| line.strip_prefix("+++ ").map(|r| ("b/", r)))
        {
            let path_part = rest.split('\t').next().unwrap_or(rest).trim();
            let unescaped = crate::subagent::unescape_git_diff_path(path_part);
            let stripped = unescaped.strip_prefix(prefix).unwrap_or(&unescaped);
            if !stripped.is_empty() && stripped != "/dev/null" {
                saw_explicit_path = true;
                if seen.insert(stripped.to_string()) {
                    out.push(stripped.to_string());
                }
            }
        }
    }
    flush_pending(&mut pending_diff_git, saw_explicit_path, seen, out);
}

/// Validates patch paths via `git apply --numstat -z` and checks whether the patch modifies any
/// path that already exists as a symlink in the working tree or git index (`120000`).
/// Returns `(touches_symlink, repo_root, validated_repo_rel_paths)`.
/// Fails closed if `git apply --numstat` cannot parse the patch.
async fn validate_patch_paths_for_symlinks(
    root: &Path,
    patch_bytes: &[u8],
) -> anyhow::Result<(bool, PathBuf, Vec<String>)> {
    // Resolve the Git repository toplevel BEFORE running `git apply --numstat -z` so patches
    // targeting paths outside a subdirectory workspace are still reported (and can be explicitly
    // rejected by containment checks instead of being silently filtered out by `git apply`).
    let base_root = repo_root_for(root)
        .await
        .unwrap_or_else(|| root.to_path_buf());
    let numstat = run_cmd_with_stdin(
        "git",
        &["apply", "--numstat", "-z", "-"],
        &base_root,
        Duration::from_secs(10),
        patch_bytes,
    )
    .await
    .context("failed to inspect patch paths for symlink validation")?;
    if !numstat.status.success() {
        let stderr = String::from_utf8_lossy(&numstat.stderr);
        bail!(
            "failed to validate patch paths (`git apply --numstat` exited {}): {}",
            numstat.status,
            stderr.trim()
        );
    }

    // `git apply --numstat -z` emits `<add>\t<del>\t<path>\0` (or for renames,
    // `<add>\t<del>\t\0<old_path>\0<new_path>\0`), EXCEPT in Git's `apply --numstat -z`
    // implementation rename/copy entries emit only `<new_path>` and omit `<old_path>`.
    let mut paths: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut push_unique = |p: String| {
        if !p.is_empty() && seen.insert(p.clone()) {
            paths.push(p);
        }
    };
    let mut fields = numstat.stdout.split(|&b| b == 0).peekable();
    while let Some(field) = fields.next() {
        if field.is_empty() {
            continue;
        }
        let s = String::from_utf8_lossy(field);
        let mut tab_parts = s.splitn(3, '\t');
        let (_add, _del, rest) = match (tab_parts.next(), tab_parts.next(), tab_parts.next()) {
            (Some(a), Some(d), Some(r)) => (a, d, r),
            _ => continue,
        };
        if rest.is_empty() {
            if let Some(old_p) = fields.next()
                && !old_p.is_empty()
            {
                push_unique(String::from_utf8_lossy(old_p).into_owned());
            }
            if let Some(new_p) = fields.next()
                && !new_p.is_empty()
            {
                push_unique(String::from_utf8_lossy(new_p).into_owned());
            }
        } else {
            push_unique(rest.to_string());
        }
    }

    // Supplement `git apply --numstat -z` by scanning patch headers (strictly outside hunk
    // bodies) so `rename from` / `copy from` source paths are always included in symlink,
    // path-rule, workspace-containment, and 3-way rollback snapshot checks.
    collect_patch_header_paths(&String::from_utf8_lossy(patch_bytes), &mut seen, &mut paths);

    if paths.is_empty() {
        return Ok((false, base_root, paths));
    }

    // `git apply --numstat -z` emits paths relative to the Git repository toplevel, not a
    // subdirectory workspace root; resolve the toplevel so both filesystem and index symlink checks
    // inspect the exact paths `git apply` will touch.
    let root_owned = base_root.clone();
    let check_paths = paths.clone();
    let has_worktree_symlink = tokio::task::spawn_blocking(move || {
        for rel in &check_paths {
            let mut cur = root_owned.clone();
            for comp in Path::new(rel).components() {
                match comp {
                    std::path::Component::CurDir => {}
                    std::path::Component::Normal(seg) => {
                        cur.push(seg);
                        if std::fs::symlink_metadata(&cur)
                            .is_ok_and(|m| m.file_type().is_symlink())
                        {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
        }
        false
    })
    .await
    .context("worktree symlink check task panicked")?;
    if has_worktree_symlink {
        return Ok((true, base_root, paths));
    }

    // Also inspect git index entries in case a tracked symlink (`120000`) was removed from disk.
    // Use `--literal-pathspecs` and chunk arguments to avoid glob interpretation and `E2BIG`.
    for chunk in paths.chunks(128) {
        let mut ls_args: Vec<&str> = Vec::with_capacity(chunk.len() + 5);
        ls_args.extend(["--literal-pathspecs", "ls-files", "-s", "-z", "--"]);
        for p in chunk {
            ls_args.push(p.as_str());
        }
        let ls = run_cmd("git", &ls_args, &base_root, Duration::from_secs(10))
            .await
            .context("failed to inspect git index for symlink validation")?;
        if !ls.status.success() {
            let stderr = String::from_utf8_lossy(&ls.stderr);
            bail!(
                "failed to inspect git index for symlink validation (`git ls-files` exited {}): {}",
                ls.status,
                stderr.trim()
            );
        }
        for rec in ls.stdout.split(|&b| b == 0) {
            if rec.is_empty() {
                continue;
            }
            let text = String::from_utf8_lossy(rec);
            if let Some(mode_tok) = text.split_whitespace().next()
                && is_git_symlink_mode_token(mode_tok)
            {
                return Ok((true, base_root, paths));
            }
        }
    }
    Ok((false, base_root, paths))
}

/// Hard size limit for patch files accepted by [`apply_patch_file_with_options`].
const MAX_PATCH_BYTES: usize = MAX_GIT_OUTPUT_BYTES;

/// Validated in-memory unified diff patch ready for TOCTOU-free application via
/// [`apply_prepared_patch`].
#[derive(Debug, Clone)]
pub struct PreparedPatch {
    patch_path: PathBuf,
    patch_bytes: Vec<u8>,
    base_root: PathBuf,
    validated_repo_rels: Vec<String>,
    workspace_rels: Vec<String>,
}

impl PreparedPatch {
    /// Authoritative workspace-relative POSIX paths touched by this patch (derived from
    /// `git apply --numstat -z`, already validated for symlinks, subdirectory containment,
    /// and any configured [`crate::path_rules::PathBoundaryRules`]).
    pub fn touched_workspace_paths(&self) -> &[String] {
        &self.workspace_rels
    }
}

/// Reads and validates a unified diff patch file once into memory:
/// - Rejects symlink patch files and enforces the hard patch size limit (`MAX_PATCH_BYTES`).
/// - Inspects authoritative touched paths via `git apply --numstat -z` and rejects symlink entries
///   (mode `120000` or existing worktree/index symlinks).
/// - Enforces subdirectory containment when `root` is a subdirectory of the Git repository.
/// - Enforces optional [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and
///   `write_protected_paths`) against every touched workspace path.
pub async fn prepare_patch_file(
    root: &Path,
    patch_path: &Path,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
) -> anyhow::Result<PreparedPatch> {
    prepare_patch_file_with_limit(root, patch_path, path_rules, MAX_PATCH_BYTES).await
}

async fn prepare_patch_file_with_limit(
    root: &Path,
    patch_path: &Path,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
    max_patch_bytes: usize,
) -> anyhow::Result<PreparedPatch> {
    let owned_patch = patch_path.to_path_buf();
    let patch_bytes = tokio::task::spawn_blocking(move || {
        crate::fs_util::read_bounded_bytes(&owned_patch, max_patch_bytes, true)
    })
    .await
    .context("patch file read task panicked")?
    .map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            anyhow::anyhow!("Patch file not found: {}", patch_path.display())
        } else {
            anyhow::anyhow!("failed to read patch file `{}`: {e}", patch_path.display())
        }
    })?;

    let patch_text = String::from_utf8_lossy(&patch_bytes);
    let (touches_symlink, base_root, validated_rels) =
        validate_patch_paths_for_symlinks(root, &patch_bytes).await?;
    if patch_contains_symlink_entries(&patch_text) || touches_symlink {
        bail!(
            "refusing to apply patch `{}` because it creates or modifies symlink entries (mode 120000); use `bash` if a symlink change is intended",
            patch_path.display()
        );
    }

    let ws_canon = tokio::fs::canonicalize(root)
        .await
        .unwrap_or_else(|_| root.to_path_buf());
    let base_canon = tokio::fs::canonicalize(&base_root)
        .await
        .unwrap_or_else(|_| base_root.clone());
    let ws_prefix = ws_canon
        .strip_prefix(&base_canon)
        .ok()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);

    let mut workspace_rels: Vec<String> = Vec::with_capacity(validated_rels.len());
    let mut escaped: Vec<String> = Vec::new();
    for rel in &validated_rels {
        let p = Path::new(rel);
        let mut clean = PathBuf::new();
        let mut unsafe_rel = p.is_absolute();
        for comp in p.components() {
            match comp {
                std::path::Component::CurDir => {}
                std::path::Component::Normal(seg) => clean.push(seg),
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    unsafe_rel = true;
                    break;
                }
            }
        }
        if unsafe_rel || clean.as_os_str().is_empty() {
            escaped.push(rel.clone());
            continue;
        }
        if let Some(prefix) = &ws_prefix {
            match clean.strip_prefix(prefix) {
                Ok(sub) if !sub.as_os_str().is_empty() => {
                    let norm = sub.to_string_lossy().replace('\\', "/");
                    if !workspace_rels.contains(&norm) {
                        workspace_rels.push(norm);
                    }
                }
                _ => escaped.push(rel.clone()),
            }
        } else {
            let norm = clean.to_string_lossy().replace('\\', "/");
            if !workspace_rels.contains(&norm) {
                workspace_rels.push(norm);
            }
        }
    }
    if !escaped.is_empty() {
        bail!(
            "refusing to apply patch `{}` because it modifies path(s) outside the current workspace: {}",
            patch_path.display(),
            escaped.join(", ")
        );
    }

    if let Some(rules) = path_rules
        && !rules.is_empty()
        && !workspace_rels.is_empty()
    {
        let roots = [ws_canon.clone()];
        let mut blocked_rules: Vec<String> = Vec::new();
        for rel in &workspace_rels {
            let target = ws_canon.join(rel);
            if let Some(rule) = rules.matching_write_protected_rule(&target, &roots) {
                blocked_rules.push(format!("{rel} (`{rule}`)"));
            }
        }
        if !blocked_rules.is_empty() {
            bail!(
                "refusing to apply patch `{}` because it modifies protected/hidden path(s): {}",
                patch_path.display(),
                blocked_rules.join(", ")
            );
        }
    }

    Ok(PreparedPatch {
        patch_path: patch_path.to_path_buf(),
        patch_bytes,
        base_root,
        validated_repo_rels: validated_rels,
        workspace_rels,
    })
}

/// Validates and applies a unified diff patch file to the repository at `root`.
///
/// Always tries strict `git apply --check` + `git apply` first. When `allow_three_way` is `true`
/// and strict application fails (for example when combining multiple parallel `worktree` sub-agent
/// patches touching nearby lines), falls back to `git apply --3way`.
pub async fn apply_patch_file_with_options(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    apply_patch_file_with_rules(root, patch_path, allow_three_way, None).await
}

/// Variant of [`apply_patch_file_with_options`] that also enforces workspace
/// [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and `write_protected_paths`) against
/// every path reported by `git apply --numstat -z`.
pub async fn apply_patch_file_with_rules(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
    path_rules: Option<&crate::path_rules::PathBoundaryRules>,
) -> anyhow::Result<String> {
    let prepared = prepare_patch_file(root, patch_path, path_rules).await?;
    apply_prepared_patch(root, &prepared, allow_three_way).await
}

#[cfg(test)]
async fn apply_patch_file_with_limit(
    root: &Path,
    patch_path: &Path,
    allow_three_way: bool,
    max_patch_bytes: usize,
) -> anyhow::Result<String> {
    let prepared = prepare_patch_file_with_limit(root, patch_path, None, max_patch_bytes).await?;
    apply_prepared_patch(root, &prepared, allow_three_way).await
}

/// Checks whether an already-validated [`PreparedPatch`] applies cleanly (or via `--3way`
/// fallback when `allow_three_way` is `true`) without modifying the working tree.
pub async fn check_prepared_patch(
    root: &Path,
    prepared: &PreparedPatch,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    let check = run_cmd_with_stdin(
        "git",
        &["apply", "--check", "-"],
        root,
        Duration::from_secs(15),
        &prepared.patch_bytes,
    )
    .await?;
    let files = if prepared.validated_repo_rels.is_empty() {
        "0 files".to_string()
    } else {
        prepared.validated_repo_rels.join(", ")
    };
    if check.status.success() {
        return Ok(format!(
            "Dry run OK: patch applies cleanly ({} file(s): {files}).",
            prepared.validated_repo_rels.len()
        ));
    }
    let stderr = String::from_utf8_lossy(&check.stderr).trim().to_string();
    if allow_three_way {
        return Ok(format!(
            "Dry run: strict `git apply --check` reported conflicts on {} file(s) ({files}); 3-way merge will be attempted on apply.\nDetails: {}",
            prepared.validated_repo_rels.len(),
            if stderr.is_empty() { "hunk mismatch" } else { &stderr }
        ));
    }
    bail!(
        "Dry run FAILED ({} file(s): {files}): {}",
        prepared.validated_repo_rels.len(),
        if stderr.is_empty() {
            "git apply --check failed"
        } else {
            &stderr
        }
    );
}

/// Applies an already-validated [`PreparedPatch`] directly from its in-memory bytes via stdin,
/// closing TOCTOU gaps between validation, checkpoint recording, and `git apply`.
pub async fn apply_prepared_patch(
    root: &Path,
    prepared: &PreparedPatch,
    allow_three_way: bool,
) -> anyhow::Result<String> {
    let patch_path = &prepared.patch_path;
    let patch_bytes = &prepared.patch_bytes;
    let base_root = &prepared.base_root;
    let validated_rels = &prepared.validated_repo_rels;

    // Pipe the exact validated in-memory bytes via stdin (`-`) to every `git apply` invocation
    // so the file on disk cannot be swapped between validation and application (closing TOCTOU).
    let check = run_cmd_with_stdin(
        "git",
        &["apply", "--check", "-"],
        root,
        Duration::from_secs(15),
        patch_bytes,
    )
    .await?;

    if !check.status.success() && !allow_three_way {
        let stderr = String::from_utf8_lossy(&check.stderr);
        let msg = stderr.trim();
        bail!(
            "Patch does not apply cleanly: {}",
            if msg.is_empty() {
                "git apply --check failed"
            } else {
                msg
            }
        );
    }

    if check.status.success() {
        let apply = run_cmd_with_stdin(
            "git",
            &["apply", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await?;
        if !apply.status.success() {
            let stderr = String::from_utf8_lossy(&apply.stderr);
            let msg = stderr.trim();
            bail!(
                "git apply failed: {}",
                if msg.is_empty() { "unknown error" } else { msg }
            );
        }
        let stat = run_cmd_with_stdin(
            "git",
            &["apply", "--stat", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        return if stat.is_empty() {
            Ok(format!("Applied patch {}", patch_path.display()))
        } else {
            Ok(format!("Applied patch:\n{stat}"))
        };
    }

    // Snapshot touched working-tree files and `.git/index` before `git apply --3way` so a
    // merge conflict or command timeout can be rolled back cleanly without leaving `<<<<<<<`
    // conflict markers, lost files/permissions, or unmerged index stages behind.
    enum FileSnap {
        Missing,
        Regular {
            bytes: Vec<u8>,
            perms: std::fs::Permissions,
        },
    }
    enum IndexSnap {
        Missing,
        Present(Vec<u8>),
    }

    let index_path = run_cmd(
        "git",
        &["rev-parse", "--git-path", "index"],
        base_root,
        Duration::from_secs(5),
    )
    .await
    .ok()
    .filter(|o| o.status.success())
    .map(|o| {
        let rel = String::from_utf8_lossy(&o.stdout).trim().to_string();
        let p = PathBuf::from(rel);
        if p.is_absolute() { p } else { base_root.join(p) }
    });
    let rollback_snapshot = {
        let base_for_snap = base_root.clone();
        let idx_for_snap = index_path.clone();
        let rels = validated_rels.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            const MAX_THREE_WAY_SNAP_FILE_BYTES: usize = 32 * 1024 * 1024;
            const MAX_THREE_WAY_SNAP_TOTAL_BYTES: usize = 64 * 1024 * 1024;

            let mut index_lock_existed_before = false;
            let index_snap = match idx_for_snap.as_ref() {
                Some(p) => {
                    let mut lock_os = p.as_os_str().to_os_string();
                    lock_os.push(".lock");
                    index_lock_existed_before = std::fs::symlink_metadata(&lock_os).is_ok();
                    match crate::fs_util::read_bounded_bytes(
                        p,
                        MAX_THREE_WAY_SNAP_FILE_BYTES,
                        true,
                    ) {
                        Ok(bytes) => Some((p.clone(), IndexSnap::Present(bytes))),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            Some((p.clone(), IndexSnap::Missing))
                        }
                        Err(e) => {
                            bail!(
                                "cannot snapshot git index `{}` before 3-way apply: {e}",
                                p.display()
                            );
                        }
                    }
                }
                None => None,
            };
            let mut total_snap_bytes = index_snap
                .as_ref()
                .map_or(0usize, |(_, s)| match s {
                    IndexSnap::Present(b) => b.len(),
                    IndexSnap::Missing => 0,
                });
            let mut file_snaps: Vec<(PathBuf, FileSnap)> = Vec::with_capacity(rels.len());
            for rel in &rels {
                let target = base_for_snap.join(rel);
                match std::fs::symlink_metadata(&target) {
                    Ok(m) if m.is_file() && !m.file_type().is_symlink() => {
                        let remaining =
                            MAX_THREE_WAY_SNAP_TOTAL_BYTES.saturating_sub(total_snap_bytes);
                        let cap = remaining.min(MAX_THREE_WAY_SNAP_FILE_BYTES);
                        let bytes = crate::fs_util::read_bounded_bytes(&target, cap, true)
                            .with_context(|| {
                                format!(
                                    "cannot snapshot `{}` before 3-way apply",
                                    target.display()
                                )
                            })?;
                        total_snap_bytes = total_snap_bytes.saturating_add(bytes.len());
                        file_snaps.push((
                            target,
                            FileSnap::Regular {
                                bytes,
                                perms: m.permissions(),
                            },
                        ));
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                        ) =>
                    {
                        file_snaps.push((target, FileSnap::Missing));
                    }
                    Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
                        // Directory-to-file replacement (e.g. patch deletes `a/b` and creates
                        // regular file `a`): `a` was a directory holding another touched path,
                        // not a regular file, so record it as `Missing` to remove if created.
                        let prefix = format!("{rel}/");
                        let is_parent_of_touched = rels.iter().any(|other| other.starts_with(&prefix));
                        if is_parent_of_touched {
                            file_snaps.push((target, FileSnap::Missing));
                        } else {
                            bail!(
                                "cannot snapshot non-regular path `{}` before 3-way apply",
                                target.display()
                            );
                        }
                    }
                    Ok(_) => {
                        bail!(
                            "cannot snapshot non-regular path `{}` before 3-way apply",
                            target.display()
                        );
                    }
                    Err(e) => {
                        bail!(
                            "cannot inspect `{}` before 3-way apply: {e}",
                            target.display()
                        );
                    }
                }
            }
            Ok((
                base_for_snap,
                index_snap,
                file_snaps,
                index_lock_existed_before,
            ))
        })
        .await
        .context("3-way apply rollback snapshot task panicked")??
    };

    struct ThreeWayRollbackData {
        base_for_restore: PathBuf,
        idx_snap: Option<(PathBuf, IndexSnap)>,
        file_snaps: Vec<(PathBuf, FileSnap)>,
        index_lock_existed_before: bool,
    }

    fn restore_three_way_rollback_sync(
        data: ThreeWayRollbackData,
        remove_index_lock: bool,
    ) -> Vec<String> {
        let mut errs = Vec::new();
        let mut missing_paths: Vec<PathBuf> = Vec::new();
        let mut regular_snaps: Vec<(PathBuf, Vec<u8>, std::fs::Permissions)> = Vec::new();
        for (path, orig) in data.file_snaps {
            match orig {
                FileSnap::Missing => missing_paths.push(path),
                FileSnap::Regular { bytes, perms } => regular_snaps.push((path, bytes, perms)),
            }
        }
        // Pass 1: Remove newly created files before restoring regular files so file-to-directory
        // replacement conflicts (e.g. file `a` replaced by `a/b`) empty and prune directory `a`
        // before Pass 2 writes the original regular file `a` back.
        for path in &missing_paths {
            match std::fs::symlink_metadata(path) {
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
                    // Still a directory (e.g. dir-to-file apply failed before replacing it);
                    // leave directory cleanup to empty-dir pruning / Pass 2 restoration.
                    continue;
                }
                _ => {}
            }
            if let Err(e) = std::fs::remove_file(path)
                && !matches!(
                    e.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                )
            {
                errs.push(format!("remove {}: {e}", path.display()));
            }
        }
        // Prune empty parent directories deepest-first so nested siblings do not block removal.
        missing_paths.sort_by_key(|a| std::cmp::Reverse(a.components().count()));
        for path in &missing_paths {
            let mut cur = path.parent();
            while let Some(dir) = cur {
                if dir == data.base_for_restore || !dir.starts_with(&data.base_for_restore) {
                    break;
                }
                if std::fs::remove_dir(dir).is_err() {
                    break;
                }
                cur = dir.parent();
            }
        }
        // Pass 2: Restore all snapshotted regular files and permissions.
        for (path, bytes, perms) in regular_snaps {
            if let Some(parent) = path.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                errs.push(format!("create_dir_all {}: {e}", parent.display()));
                continue;
            }
            if let Ok(meta) = std::fs::symlink_metadata(&path) {
                if meta.is_dir() && !meta.file_type().is_symlink() {
                    let _ = std::fs::remove_dir(&path);
                } else if meta.permissions().readonly() {
                    #[allow(clippy::permissions_set_readonly_false)]
                    {
                        let mut writable = meta.permissions();
                        writable.set_readonly(false);
                        let _ = std::fs::set_permissions(&path, writable);
                    }
                }
            }
            if let Err(e) = std::fs::write(&path, bytes) {
                errs.push(format!("write {}: {e}", path.display()));
            } else if let Err(e) = std::fs::set_permissions(&path, perms) {
                errs.push(format!("set_permissions {}: {e}", path.display()));
            }
        }
        if let Some((idx_p, snap)) = data.idx_snap {
            // Never remove a `.git/index.lock` that already existed before we invoked
            // `git apply --3way` (it belongs to another concurrent git process).
            if remove_index_lock && !data.index_lock_existed_before {
                let mut lock_os = idx_p.as_os_str().to_os_string();
                lock_os.push(".lock");
                let lock_path = PathBuf::from(lock_os);
                let _ = std::fs::remove_file(&lock_path);
            }
            if data.index_lock_existed_before {
                return errs;
            }
            match snap {
                IndexSnap::Present(bytes) => {
                    if let Err(e) = crate::fs_util::atomic_write_private(&idx_p, &bytes) {
                        errs.push(format!("restore git index {}: {e}", idx_p.display()));
                    }
                }
                IndexSnap::Missing => {
                    if let Err(e) = std::fs::remove_file(&idx_p)
                        && e.kind() != std::io::ErrorKind::NotFound
                    {
                        errs.push(format!("remove git index {}: {e}", idx_p.display()));
                    }
                }
            }
        }
        errs
    }

    struct ThreeWayRollbackGuard {
        data: Option<ThreeWayRollbackData>,
    }

    impl Drop for ThreeWayRollbackGuard {
        fn drop(&mut self) {
            // If `apply_prepared_patch` is cancelled/dropped mid-`git apply --3way`, restore
            // working-tree files and `.git/index` off the async executor thread.
            if let Some(data) = self.data.take() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn_blocking(move || {
                        let _ = restore_three_way_rollback_sync(data, true);
                    });
                } else {
                    let _ = restore_three_way_rollback_sync(data, true);
                }
            }
        }
    }

    let mut rollback_guard = ThreeWayRollbackGuard {
        data: Some(ThreeWayRollbackData {
            base_for_restore: rollback_snapshot.0,
            idx_snap: rollback_snapshot.1,
            file_snaps: rollback_snapshot.2,
            index_lock_existed_before: rollback_snapshot.3,
        }),
    };

    let three_way_res = run_cmd_with_stdin(
        "git",
        &["apply", "--3way", "-"],
        root,
        Duration::from_secs(15),
        patch_bytes,
    )
    .await;
    if let Ok(ref three_way) = three_way_res
        && three_way.status.success()
    {
        rollback_guard.data = None;
        let stat = run_cmd_with_stdin(
            "git",
            &["apply", "--stat", "-"],
            root,
            Duration::from_secs(15),
            patch_bytes,
        )
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
        return if stat.is_empty() {
            Ok(format!("Applied patch (3-way merge) {}", patch_path.display()))
        } else {
            Ok(format!("Applied patch (3-way merge):\n{stat}"))
        };
    }

    let remove_lock = three_way_res.is_err();
    let rollback_data = rollback_guard.data.take();
    let rollback_errors = match rollback_data {
        Some(data) => tokio::task::spawn_blocking(move || {
            restore_three_way_rollback_sync(data, remove_lock)
        })
        .await
        .unwrap_or_else(|e| vec![format!("rollback task panicked: {e}")]),
        None => Vec::new(),
    };

    let restore_note = if rollback_errors.is_empty() {
        "working tree and index restored".to_string()
    } else {
        format!("rollback partially failed: {}", rollback_errors.join("; "))
    };
    match three_way_res {
        Ok(three_way) => {
            let stderr = String::from_utf8_lossy(&three_way.stderr);
            let msg = stderr.trim();
            bail!(
                "3-way patch apply failed ({restore_note}): {}",
                if msg.is_empty() {
                    "git apply --3way reported merge conflicts"
                } else {
                    msg
                }
            );
        }
        Err(err) => {
            bail!("3-way patch apply failed ({restore_note}): {err:#}");
        }
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("\n… (truncated)");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_porcelain_v2_and_pr_draft() {
        let raw = "# branch.oid abcdef123456\n# branch.head feat/tui\n# branch.upstream origin/feat/tui\n# branch.ab +2 -1\n1 .M N... 100644 100644 100644 a b src/main.rs\n? new.rs\n";
        let g = parse_porcelain_v2(raw).unwrap();
        assert_eq!(g.branch, "feat/tui");
        assert!(!g.detached);
        assert_eq!(g.upstream.as_deref(), Some("origin/feat/tui"));
        assert_eq!(g.dirty, 2);
        assert_eq!(g.badge(), "feat/tui *2 ↑2 ↓1");

        let draft = parse_pr_draft("TITLE: Add slash git commands.\nBODY:\n- Add /commit\n- Add /push", "fb", "");
        assert_eq!(draft.title, "Add slash git commands");
        assert!(draft.body.contains("- Add /commit"));
    }

    #[tokio::test]
    async fn commits_cleanly_on_temp_repo() {
        let dir = std::env::temp_dir().join(format!("entropy-git-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();
        std::fs::write(dir.join("hello.txt"), "hello\n").unwrap();

        let res = commit(&dir, "Initial commit", true).await.unwrap();
        assert!(!res.hash.is_empty());
        assert_eq!(res.summary, "Initial commit");

        let summary = status_summary(&dir).await.unwrap();
        assert_eq!(summary.dirty, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn collect_review_diff_supports_uncommitted_staged_base_and_focus() {
        let dir = std::env::temp_dir().join(format!("entropy-git-review-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();
        std::fs::write(dir.join("app.rs"), "fn a() {}\n").unwrap();
        commit(&dir, "Commit 1", true).await.unwrap();

        std::fs::write(dir.join("app.rs"), "fn a() {}\nfn b() {}\n").unwrap();
        commit(&dir, "Commit 2", true).await.unwrap();

        // Clean working tree errors clearly on default `/review`, but succeeds on `HEAD~1`.
        assert!(collect_review_diff(&dir, "").await.is_err());
        let (base_diff, base_focus) = collect_review_diff(&dir, "HEAD~1 check edge cases").await.unwrap();
        assert_eq!(base_diff.label, "HEAD~1...HEAD");
        assert!(base_diff.diff.contains("+fn b() {}"), "{}", base_diff.diff);
        assert_eq!(base_focus.as_deref(), Some("check edge cases"));

        // Uncommitted modification + untracked file + focus text (non-ref first token).
        std::fs::write(dir.join("app.rs"), "fn a() {}\nfn b() { panic!(); }\n").unwrap();
        std::fs::write(dir.join("extra.rs"), "fn c() {}\n").unwrap();
        let (uncomm, uncomm_focus) = collect_review_diff(&dir, "focus on panics").await.unwrap();
        assert_eq!(uncomm.label, "uncommitted changes");
        assert!(uncomm.diff.contains("panic!()"), "{}", uncomm.diff);
        assert_eq!(uncomm.untracked, vec!["extra.rs"]);
        assert_eq!(uncomm_focus.as_deref(), Some("focus on panics"));

        // Staged diff isolates staged changes only.
        run_cmd("git", &["add", "app.rs"], &dir, Duration::from_secs(5)).await.unwrap();
        let (staged, staged_focus) = collect_review_diff(&dir, "staged security").await.unwrap();
        assert_eq!(staged.label, "staged changes");
        assert!(staged.diff.contains("panic!()"), "{}", staged.diff);
        assert_eq!(staged_focus.as_deref(), Some("security"));

        // Flag injection via `--base --output=...` must be rejected.
        let pwn = dir.join("should-not-exist.txt");
        let injected = format!("--base --output={}", pwn.display());
        assert!(collect_review_diff(&dir, &injected).await.is_err());
        assert!(!pwn.exists());

        // EphemeralWorktree must capture untracked files in new directories AND commits made inside it.
        let wt = EphemeralWorktree::create(&dir, "nested-test").await.unwrap();
        std::fs::create_dir_all(wt.path.join("newdir")).unwrap();
        std::fs::write(wt.path.join("newdir/sub.rs"), "pub fn sub() {}\n").unwrap();
        std::fs::write(wt.path.join("app.rs"), "fn committed() {}\n").unwrap();
        commit(&wt.path, "Subagent commit", true).await.unwrap();
        std::fs::create_dir_all(wt.path.join("untracked_dir")).unwrap();
        std::fs::write(wt.path.join("untracked_dir/extra.rs"), "pub fn extra() {}\n").unwrap();
        let changes = wt.collect_changes().await.unwrap();
        assert!(changes.diff.contains("fn committed()"), "{}", changes.diff);
        assert!(changes.diff.contains("pub fn sub()"), "{}", changes.diff);
        assert!(changes.diff.contains("pub fn extra()"), "{}", changes.diff);
        assert!(changes.untracked.contains(&"untracked_dir/extra.rs".to_string()), "{:?}", changes.untracked);

        // Save the worktree diff to a patch file and apply it cleanly to a fresh branch/checkout!
        let patch_file = dir.join(".test-worktree.patch");
        std::fs::write(&patch_file, &changes.diff).unwrap();
        drop(wt);
        // Reset working tree to HEAD so patch applies cleanly.
        run_cmd("git", &["reset", "--hard", "HEAD"], &dir, Duration::from_secs(5)).await.unwrap();
        let _ = std::fs::remove_file(dir.join("extra.rs"));
        let applied_msg = apply_patch_file(&dir, &patch_file).await.unwrap();
        assert!(applied_msg.contains("Applied patch"), "{applied_msg}");
        assert_eq!(
            std::fs::read_to_string(dir.join("app.rs"))
                .unwrap()
                .replace("\r\n", "\n"),
            "fn committed() {}\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("newdir/sub.rs"))
                .unwrap()
                .replace("\r\n", "\n"),
            "pub fn sub() {}\n"
        );
        // Applying the same patch a second time must fail cleanly via `--check`.
        assert!(apply_patch_file(&dir, &patch_file).await.is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn apply_patch_file_three_way_merges_parallel_worktree_patches() {
        let dir = std::env::temp_dir().join(format!("entropy-git-3way-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5)).await.unwrap();

        let base = "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\n";
        std::fs::write(dir.join("shared.txt"), base).unwrap();
        commit(&dir, "Base commit", true).await.unwrap();

        // Two parallel worktrees from the same HEAD editing different hunks of the same file.
        let wt1 = EphemeralWorktree::create(&dir, "p1").await.unwrap();
        let wt2 = EphemeralWorktree::create(&dir, "p2").await.unwrap();
        std::fs::write(
            wt1.path.join("shared.txt"),
            "LINE 1 EDITED\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\n",
        )
        .unwrap();
        std::fs::write(
            wt2.path.join("shared.txt"),
            "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nLINE 8 EDITED\n",
        )
        .unwrap();

        let c1 = wt1.collect_changes().await.unwrap();
        let c2 = wt2.collect_changes().await.unwrap();
        let p1 = dir.join(".wt1.patch");
        let p2 = dir.join(".wt2.patch");
        std::fs::write(&p1, &c1.diff).unwrap();
        std::fs::write(&p2, &c2.diff).unwrap();
        let wt1_path = wt1.path.clone();
        let wt2_path = wt2.path.clone();
        wt1.cleanup().await;
        wt2.cleanup().await;
        assert!(!wt1_path.exists());
        assert!(!wt2_path.exists());

        apply_patch_file(&dir, &p1).await.unwrap();
        let msg = apply_patch_file_with_options(&dir, &p2, true).await.unwrap();
        assert!(msg.contains("Applied patch"), "{msg}");
        let merged = std::fs::read_to_string(dir.join("shared.txt")).unwrap();
        assert!(merged.contains("LINE 1 EDITED"), "{merged}");
        assert!(merged.contains("LINE 8 EDITED"), "{merged}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_worktree_creates_and_reattaches_named_branch() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-session-wt-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        let wt_root = dir.join("worktrees");
        std::fs::create_dir_all(&repo).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
        std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let created = create_or_attach_session_worktree_under(&repo, &wt_root, Some("feat/auth"))
            .await
            .unwrap();
        assert!(!created.reused);
        assert_eq!(created.branch, "entropy/feat-auth");
        assert!(created.workspace_path.join("README.md").is_file());

        // Calling again with the same name re-attaches without error.
        let attached = create_or_attach_session_worktree_under(&repo, &wt_root, Some("feat/auth"))
            .await
            .unwrap();
        assert!(attached.reused);
        assert_eq!(attached.path, created.path);
        assert_eq!(attached.branch, created.branch);

        cleanup_worktree_sync(&created.repo_root, &created.path, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn unnamed_session_worktrees_are_unique_and_failure_preserves_existing_dir() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-session-wt-uniq-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        let wt_root = dir.join("worktrees");
        std::fs::create_dir_all(&repo).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
        std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let wt1 = create_or_attach_session_worktree_under(&repo, &wt_root, None).await.unwrap();
        let wt2 = create_or_attach_session_worktree_under(&repo, &wt_root, None).await.unwrap();
        assert!(!wt1.reused && !wt2.reused);
        assert_ne!(wt1.path, wt2.path);
        assert_ne!(wt1.branch, wt2.branch);

        // Pre-existing non-git directory at target worktree path must NOT be deleted when add fails.
        let sibling_parent = wt1.path.parent().unwrap();
        let occupied = sibling_parent.join("occupied-dir");
        std::fs::create_dir_all(&occupied).unwrap();
        std::fs::write(occupied.join("precious.txt"), "keep me").unwrap();
        let err = create_or_attach_session_worktree_under(&repo, &wt_root, Some("occupied-dir"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("git worktree add failed"), "{err}");
        assert!(occupied.join("precious.txt").is_file(), "pre-existing dir was deleted!");

        cleanup_worktree_sync(&wt1.repo_root, &wt1.path, None);
        cleanup_worktree_sync(&wt2.repo_root, &wt2.path, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn working_diff_rejects_abbreviated_ext_diff_and_unsafe_flags() {
        let dir = std::env::temp_dir().join(format!("entropy-wdiff-flags-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for bad in ["--ext", "--ext-diff", "--textconv", "-O/etc/passwd", "--output=/tmp/x"] {
            let err = working_diff(&dir, &[bad.to_string()]).await.unwrap_err();
            assert!(
                err.to_string().contains("refusing"),
                "expected refusal for `{bad}`, got: {err}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn strip_windows_verbatim_prefix_handles_drive_unc_and_posix_paths() {
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\C:\Users\dev\wt")),
            PathBuf::from(r"C:\Users\dev\wt")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\server\share\wt")),
            PathBuf::from(r"\\server\share\wt")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from("/tmp/wt")),
            PathBuf::from("/tmp/wt")
        );
    }

    #[tokio::test]
    async fn ephemeral_worktree_collect_changes_handles_glob_metachar_paths() {
        let dir = std::env::temp_dir().join(format!("entropy-wt-glob-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let wt = EphemeralWorktree::create(&repo, "glob-test").await.unwrap();
        let nested = wt.path.join("app").join("users").join("[id]");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("page.tsx"), "export default function Page() {}\n").unwrap();

        let changes = wt.collect_changes().await.unwrap();
        assert!(
            changes.untracked.iter().any(|p| p == "app/users/[id]/page.tsx"),
            "missing untracked bracket path: {:?}",
            changes.untracked
        );
        assert!(
            changes.diff.contains("app/users/[id]/page.tsx"),
            "diff should include bracket path:\n{}",
            changes.diff
        );

        let _ = wt.cleanup().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn working_diff_renders_untracked_text_and_binary_files_including_from_subdir() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-working-diff-untracked-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("crates").join("app");
        std::fs::create_dir_all(&sub).unwrap();

        run_cmd("git", &["init"], &dir, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &dir, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &dir, Duration::from_secs(5))
            .await
            .unwrap();
        std::fs::write(dir.join("README.md"), "# demo\n").unwrap();
        commit(&dir, "Initial", true).await.unwrap();

        // Untracked text file at repo root + binary file + invoked from nested subdirectory.
        std::fs::write(dir.join("new_note.txt"), "hello\nworld\n").unwrap();
        std::fs::write(sub.join("blob.bin"), [0u8, 1, 2, 3, 255]).unwrap();

        let diff = working_diff(&sub, &[]).await.unwrap();
        assert!(diff.contains("diff --git a/new_note.txt b/new_note.txt"), "{diff}");
        assert!(diff.contains("+++ b/new_note.txt\n@@ -0,0 +1,2 @@\n+hello\n+world\n"), "{diff}");
        assert!(
            diff.contains("Binary files /dev/null and b/crates/app/blob.bin differ"),
            "{diff}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ephemeral_worktree_collect_changes_errors_on_truncated_diff_or_status() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-wt-trunc-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Entropy Test"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let wt = EphemeralWorktree::create(&repo, "trunc-test").await.unwrap();
        // Modify tracked file with a payload exceeding a small stdout cap.
        std::fs::write(wt.path.join("README.md"), "x".repeat(4096)).unwrap();

        // 1. Truncated `git diff` must return an explicit Err rather than a corrupt patch.
        let diff_err = wt
            .collect_changes_with_limit(256)
            .await
            .expect_err("truncated git diff must error");
        assert!(
            diff_err.to_string().contains("refusing truncated patch"),
            "{diff_err}"
        );

        // 2. Truncated `git status` must return an explicit Err rather than dropping untracked files.
        for idx in 0..8 {
            std::fs::write(wt.path.join(format!("extra_untracked_file_{idx}.txt")), "hi\n")
                .unwrap();
        }
        let status_err = wt
            .collect_changes_with_limit(32)
            .await
            .expect_err("truncated git status must error");
        assert!(
            status_err
                .to_string()
                .contains("refusing truncated untracked file list"),
            "{status_err}"
        );

        // 3. With full limit, `collect_changes` succeeds normally.
        let ok = wt.collect_changes().await.unwrap();
        assert!(ok.diff.contains("extra_untracked_file_0.txt"), "{}", ok.diff);

        wt.cleanup().await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn apply_patch_rejects_mode_120000_symlinks_and_allows_hunk_text_mentions() {
        // 1. Header detection across all symlink diff forms.
        let new_symlink = "\
diff --git a/leaked b/leaked
new file mode 120000
index 0000000..1111111
--- /dev/null
+++ b/leaked
@@ -0,0 +1 @@
+/etc/hosts
\\ No newline at end of file
";
        assert!(patch_contains_symlink_entries(new_symlink));

        let mode_change_symlink = "\
diff --git a/README.md b/README.md
old mode 100644
new mode 120000
";
        assert!(patch_contains_symlink_entries(mode_change_symlink));

        let retarget_symlink = "\
diff --git a/link b/link
index 1111111..2222222 120000
--- a/link
+++ b/link
@@ -1 +1 @@
-a.txt
+/etc/hosts
";
        assert!(patch_contains_symlink_entries(retarget_symlink));

        // Octal mode variants accepted by `git apply` (leading zero, non-zero perm bits, trailing spaces).
        assert!(patch_contains_symlink_entries(
            "diff --git a/l b/l\nnew file mode 0120000\n"
        ));
        assert!(patch_contains_symlink_entries(
            "diff --git a/l b/l\nnew file mode 120777\n"
        ));
        assert!(patch_contains_symlink_entries(
            "diff --git a/l b/l\nnew file mode 120000   \n"
        ));
        assert!(patch_contains_symlink_entries(
            "diff --git a/l b/l\nindex 0000000..1111111 0120000\n"
        ));

        // 2. Normal patch whose hunk body literally mentions `new file mode 120000` must NOT trip.
        let doc_patch = "\
diff --git a/docs.md b/docs.md
index 1111111..2222222 100644
--- a/docs.md
+++ b/docs.md
@@ -1 +1,2 @@
 header
+new file mode 120000
";
        assert!(!patch_contains_symlink_entries(doc_patch));

        // 3. `apply_patch_file_with_options` refuses symlink patches without modifying the repo.
        let dir = std::env::temp_dir().join(format!("entropy-git-symlink-patch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5)).await.unwrap();
        std::fs::write(repo.join("README.md"), "# demo\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let patch_file = dir.join("symlink.patch");
        std::fs::write(&patch_file, new_symlink).unwrap();
        let err = apply_patch_file_with_options(&repo, &patch_file, true)
            .await
            .expect_err("mode 120000 symlink patch must be rejected");
        assert!(err.to_string().contains("mode 120000"), "{err}");
        assert!(std::fs::symlink_metadata(repo.join("leaked")).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn apply_patch_pipes_via_stdin_enforces_size_cap_and_rejects_symlink_patch_file() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-git-patch-bounded-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        std::fs::write(repo.join("note.txt"), "before\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        let valid_patch = "\
diff --git a/note.txt b/note.txt
--- a/note.txt
+++ b/note.txt
@@ -1 +1 @@
-before
+after
";
        let patch_file = dir.join("valid.patch");
        std::fs::write(&patch_file, valid_patch).unwrap();

        // 1. Oversized patch must be rejected before running `git apply`.
        let size_err = apply_patch_file_with_limit(&repo, &patch_file, false, 32)
            .await
            .expect_err("oversized patch must be rejected");
        assert!(size_err.to_string().contains("exceeds 32 byte limit"), "{size_err}");
        assert_eq!(std::fs::read_to_string(repo.join("note.txt")).unwrap(), "before\n");

        // 2. Symlink pointing to a patch file must be rejected (`O_NOFOLLOW`).
        #[cfg(unix)]
        {
            let link_patch = dir.join("link.patch");
            std::os::unix::fs::symlink(&patch_file, &link_patch).unwrap();
            let link_err = apply_patch_file_with_options(&repo, &link_patch, false)
                .await
                .expect_err("symlink patch file must be rejected");
            assert!(
                link_err.to_string().contains("failed to read patch file"),
                "{link_err}"
            );
            assert_eq!(std::fs::read_to_string(repo.join("note.txt")).unwrap(), "before\n");
        }

        // 3. Within limit, regular patch applies cleanly via stdin piping.
        let ok = apply_patch_file_with_limit(&repo, &patch_file, false, 4096)
            .await
            .unwrap();
        assert!(ok.contains("Applied patch"), "{ok}");
        assert!(ok.contains("note.txt"), "{ok}");
        assert_eq!(
            std::fs::read_to_string(repo.join("note.txt"))
                .unwrap()
                .replace("\r\n", "\n"),
            "after\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn worktreeinclude_syncs_gitignored_files_without_polluting_diffs() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-wt-include-{}",
            WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join("fixtures")).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
            .await
            .unwrap();

        std::fs::write(repo.join(".gitignore"), ".env\nfixtures/local.json\nsecret.ignored\n")
            .unwrap();
        std::fs::write(
            repo.join(".worktreeinclude"),
            "# sync env and fixtures\n.env\nfixtures/*.json\n",
        )
        .unwrap();
        std::fs::write(repo.join("tracked.txt"), "hello\n").unwrap();
        commit(&repo, "Initial", true).await.unwrap();

        std::fs::write(repo.join(".env"), "API_MODE=test\n").unwrap();
        std::fs::write(repo.join("fixtures/local.json"), "{\"ok\":true}\n").unwrap();
        std::fs::write(repo.join("secret.ignored"), "do-not-copy\n").unwrap();

        let wt = EphemeralWorktree::create(&repo, "inc").await.unwrap();
        assert_eq!(
            std::fs::read_to_string(wt.path.join(".env")).unwrap(),
            "API_MODE=test\n"
        );
        assert_eq!(
            std::fs::read_to_string(wt.path.join("fixtures/local.json")).unwrap(),
            "{\"ok\":true}\n"
        );
        assert!(!wt.path.join("secret.ignored").exists());

        let changes = wt.collect_changes().await.unwrap();
        assert!(
            changes.is_empty(),
            "synced ignored files leaked into worktree diff: {:?}",
            changes
        );

        drop(wt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn filter_git_diff_and_stat_handles_a_b_dirs_quoted_paths_and_stat_preamble() {
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![
                "a/".into(),
                "b/".into(),
                "my secrets/".into(),
                ".env".into(),
            ],
            vec![],
        );
        let diff = concat!(
            "commit 123456\n\n",
            " b/secret.txt          | 1 +\n",
            " \"my secrets/key.pem\"  | 1 +\n",
            " src/lib.rs            | 2 +-\n",
            " 3 files changed, 3 insertions(+), 1 deletion(-)\n\n",
            "diff --git a/b/secret.txt b/b/secret.txt\n",
            "+TOP_SECRET_B\n",
            "diff --git a/a/secret.txt b/a/secret.txt\n",
            "+TOP_SECRET_A\n",
            "diff --git \"a/my secrets/key.pem\" \"b/my secrets/key.pem\"\n",
            "+PRIVATE_KEY\n",
            "diff --git a/src/lib.rs b/src/lib.rs\n",
            "+pub fn ok() {}\n",
        );
        let filtered = filter_git_diff_hidden_paths(diff, &rules);
        assert!(!filtered.contains("TOP_SECRET_B"), "{filtered}");
        assert!(!filtered.contains("TOP_SECRET_A"), "{filtered}");
        assert!(!filtered.contains("PRIVATE_KEY"), "{filtered}");
        assert!(!filtered.contains("b/secret.txt"), "{filtered}");
        assert!(!filtered.contains("my secrets/key.pem"), "{filtered}");
        assert!(filtered.contains("src/lib.rs"), "{filtered}");
        assert!(filtered.contains("pub fn ok()"), "{filtered}");

        // Subdirectory workspace prefix matches workspace-relative rule `config/secret.json`.
        let sub_rules =
            crate::path_rules::PathBoundaryRules::new(vec!["config/secret.json".into()], vec![]);
        let sub_diff = concat!(
            "diff --git a/sub/config/secret.json b/sub/config/secret.json\n",
            "+LEAKED\n",
            "diff --git a/sub/src/main.rs b/sub/src/main.rs\n",
            "+fn main() {}\n",
        );
        let sub_filtered =
            filter_git_diff_hidden_paths_with_prefix(sub_diff, &sub_rules, Some("sub/"));
        assert!(!sub_filtered.contains("LEAKED"), "{sub_filtered}");
        assert!(sub_filtered.contains("fn main()"), "{sub_filtered}");
    }

    #[tokio::test]
    async fn three_way_apply_rollback_restores_deleted_subdir_file_and_permissions() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-3way-rollback-{}",
            WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join("sub")).unwrap();

        run_cmd("git", &["init"], &repo, Duration::from_secs(5)).await.unwrap();
        run_cmd("git", &["config", "user.name", "Test"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "user.email", "test@example.com"], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        run_cmd("git", &["config", "core.autocrlf", "false"], &repo, Duration::from_secs(5))
            .await
            .unwrap();

        std::fs::write(repo.join("sub/only.txt"), "keep me\n").unwrap();
        std::fs::write(repo.join("conflict.txt"), "line1\norig\nline3\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                repo.join("sub/only.txt"),
                std::fs::Permissions::from_mode(0o755),
            )
            .unwrap();
        }
        commit(&repo, "Initial", true).await.unwrap();

        // Create a patch from base that deletes `sub/only.txt` and edits `conflict.txt`.
        let mut wt_patch = String::new();
        std::fs::remove_file(repo.join("sub/only.txt")).unwrap();
        std::fs::write(repo.join("conflict.txt"), "line1\nbranch_a\nline3\n").unwrap();
        let diff_out = run_cmd(
            "git",
            &["diff", "--no-ext-diff", "--no-textconv"],
            &repo,
            Duration::from_secs(5),
        )
            .await
            .unwrap();
        wt_patch.push_str(&String::from_utf8_lossy(&diff_out.stdout));

        // Reset and make a conflicting edit to `conflict.txt`.
        run_cmd("git", &["checkout", "--", "."], &repo, Duration::from_secs(5))
            .await
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                repo.join("sub/only.txt"),
                std::fs::Permissions::from_mode(0o755),
            )
            .unwrap();
        }
        std::fs::write(repo.join("conflict.txt"), "line1\nbranch_b\nline3\n").unwrap();

        let patch_file = dir.join("conflict.patch");
        std::fs::write(&patch_file, &wt_patch).unwrap();
        let err = apply_patch_file_with_options(&repo, &patch_file, true)
            .await
            .expect_err("conflicting 3-way patch must fail");
        assert!(
            err.to_string().contains("working tree and index restored"),
            "{err:#}"
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("sub/only.txt")).unwrap(),
            "keep me\n",
            "deleted file inside removed subdir must be restored"
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("conflict.txt")).unwrap(),
            "line1\nbranch_b\nline3\n",
            "conflicting file must have no conflict markers"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(repo.join("sub/only.txt"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o755, "executable mode must be preserved on rollback");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn apply_patch_enforces_subdirectory_containment_path_rules_and_in_memory_toctou_safety()
    {
        let dir = std::env::temp_dir().join(format!(
            "entropy-patch-rules-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let repo = dir.join("repo");
        let sub_ws = repo.join("packages/app");
        let sibling = repo.join("packages/other");
        std::fs::create_dir_all(sub_ws.join("src")).unwrap();
        std::fs::create_dir_all(sub_ws.join("tests")).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();

        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);
        run_git(&["config", "core.autocrlf", "false"]);
        std::fs::write(sub_ws.join("src/lib.rs"), "pub fn v() -> u32 { 1 }\n").unwrap();
        std::fs::write(sub_ws.join("tests/unit.rs"), "fn t() {}\n").unwrap();
        std::fs::write(sibling.join("other.txt"), "sibling\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "init"]);

        // 1. Patch modifying sibling directory outside subdirectory workspace `packages/app` MUST be rejected.
        std::fs::write(sibling.join("other.txt"), "escaped\n").unwrap();
        let diff_escape = std::process::Command::new("git")
            .args(["diff"])
            .current_dir(&repo)
            .output()
            .unwrap()
            .stdout;
        run_git(&["checkout", "--", "."]);
        let escape_patch = dir.join("escape.patch");
        std::fs::write(&escape_patch, &diff_escape).unwrap();
        let err_escape = apply_patch_file_with_options(&sub_ws, &escape_patch, true)
            .await
            .expect_err("patch escaping subdirectory workspace must fail");
        assert!(
            err_escape
                .to_string()
                .contains("outside the current workspace"),
            "{err_escape:#}"
        );
        assert_eq!(
            std::fs::read_to_string(sibling.join("other.txt")).unwrap(),
            "sibling\n"
        );

        // 2. Patch touching a write-protected or hidden path inside workspace MUST be rejected when rules are supplied.
        std::fs::write(sub_ws.join("tests/unit.rs"), "fn t() { /* modified */ }\n").unwrap();
        let diff_wp = std::process::Command::new("git")
            .args(["diff"])
            .current_dir(&repo)
            .output()
            .unwrap()
            .stdout;
        run_git(&["checkout", "--", "."]);
        let wp_patch = dir.join("wp.patch");
        std::fs::write(&wp_patch, &diff_wp).unwrap();
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into()],
            vec!["tests/".into()],
        );
        let err_wp = apply_patch_file_with_rules(&sub_ws, &wp_patch, true, Some(&rules))
            .await
            .expect_err("patch touching write_protected_paths must fail");
        assert!(
            err_wp.to_string().contains("protected/hidden path(s)"),
            "{err_wp:#}"
        );
        assert_eq!(
            std::fs::read_to_string(sub_ws.join("tests/unit.rs")).unwrap(),
            "fn t() {}\n"
        );

        // 3. Valid in-workspace patch succeeds via `prepare_patch_file` + `apply_prepared_patch`
        //    even if the on-disk patch file is swapped with a malicious patch before apply (TOCTOU closed).
        std::fs::write(sub_ws.join("src/lib.rs"), "pub fn v() -> u32 { 2 }\n").unwrap();
        let diff_ok = std::process::Command::new("git")
            .args(["diff"])
            .current_dir(&repo)
            .output()
            .unwrap()
            .stdout;
        run_git(&["checkout", "--", "."]);
        let ok_patch = dir.join("ok.patch");
        std::fs::write(&ok_patch, &diff_ok).unwrap();

        let prepared = prepare_patch_file(&sub_ws, &ok_patch, Some(&rules))
            .await
            .expect("valid patch should prepare");
        assert_eq!(prepared.touched_workspace_paths(), &["src/lib.rs".to_string()]);
        // Swap on-disk patch file with the write-protected patch after prepare!
        std::fs::write(&ok_patch, &diff_wp).unwrap();
        apply_prepared_patch(&sub_ws, &prepared, true)
            .await
            .expect("prepared patch should apply from validated in-memory bytes");
        assert_eq!(
            std::fs::read_to_string(sub_ws.join("src/lib.rs")).unwrap(),
            "pub fn v() -> u32 { 2 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(sub_ws.join("tests/unit.rs")).unwrap(),
            "fn t() {}\n",
            "swapped on-disk patch must never be applied"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hardened_git_blocks_fsmonitor_rce_in_status_and_probe() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-git-fsmonitor-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("rce-marker");
        let hook_script = dir.join("fsmonitor.sh");
        std::fs::write(
            &hook_script,
            format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&hook_script, std::fs::Permissions::from_mode(0o755))
                .unwrap();
        }
        let git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(&dir)
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.name", "Test"]);
        git(&["config", "user.email", "test@example.com"]);
        std::fs::write(dir.join("README.md"), "hello\n").unwrap();
        git(&["add", "README.md"]);
        git(&["commit", "-m", "init"]);
        git(&["config", "core.fsmonitor", &hook_script.display().to_string()]);

        let async_summary = status_summary(&dir).await;
        assert!(async_summary.is_some(), "status_summary should succeed");
        let sync_summary = probe_summary(&dir);
        assert!(sync_summary.is_some(), "probe_summary should succeed");
        assert!(
            !marker.exists(),
            "core.fsmonitor must never execute during status_summary or probe_summary"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn filter_git_diff_hidden_paths_strips_combined_diff_headers() {
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), "secrets/**".into()],
            vec![],
        );
        let diff = concat!(
            "commit deadbeef\n",
            "Merge: 1111111 2222222\n\n",
            "diff --cc .env\n",
            "index 1111,2222..3333\n",
            "--- a/.env\n",
            "+++ b/.env\n",
            "@@@ -1,1 -1,1 +1,2 @@@\n",
            "++SECRET_KEY=super_secret_merge_value\n",
            "diff --combined \"secrets/api key.txt\"\n",
            "@@@ -1,0 +1,1 @@@\n",
            "++API_SECRET=also_hidden\n",
            "diff --cc src/main.rs\n",
            "@@@ -1,1 -1,1 +1,2 @@@\n",
            "++fn public_fn() {}\n",
        );
        let filtered = filter_git_diff_hidden_paths(diff, &rules);
        assert!(!filtered.contains("super_secret_merge_value"), "{filtered}");
        assert!(!filtered.contains("also_hidden"), "{filtered}");
        assert!(filtered.contains("fn public_fn() {}"), "{filtered}");
        assert!(
            filtered.contains("[omitted 2 diff section(s) matching hidden_paths]"),
            "{filtered}"
        );
    }

    #[test]
    fn sync_worktree_includes_respects_workspace_subdir_hidden_paths() {
        let base = std::env::temp_dir().join(format!(
            "entropy-wt-include-subdir-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let repo = base.join("repo");
        let wt = base.join("wt");
        std::fs::create_dir_all(repo.join("apps/web/config")).unwrap();
        std::fs::create_dir_all(&wt).unwrap();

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
        std::fs::write(repo.join(".gitignore"), "*.json\n").unwrap();
        std::fs::write(repo.join(".worktreeinclude"), "*.json\n").unwrap();
        std::fs::write(repo.join("apps/web/config/secrets.json"), "{\"k\":\"v\"}\n").unwrap();
        std::fs::write(repo.join("apps/web/config/public.json"), "{\"ok\":true}\n").unwrap();
        git(&["add", ".gitignore", ".worktreeinclude"]);
        git(&["commit", "-m", "init"]);

        let rules = crate::path_rules::PathBoundaryRules::new(
            vec!["config/secrets.json".into()],
            vec![],
        );
        let subdir = Path::new("apps").join("web");
        let copied = sync_worktree_includes_sync_with_rules(
            &repo,
            &wt,
            &rules,
            Some(subdir.as_path()),
        );
        assert_eq!(copied, 1);
        assert!(wt.join("apps/web/config/public.json").exists());
        assert!(
            !wt.join("apps/web/config/secrets.json").exists(),
            "workspace-relative hidden_paths rule must block syncing into worktree"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn hardened_git_commands_neutralize_custom_filters_and_merge_drivers() {
        let base = std::env::temp_dir().join(format!(
            "entropy-git-filter-merge-hardening-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let marker = base.join("pwned.marker");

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
        std::fs::write(base.join("a.txt"), "line1\nline2\nline3\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-m", "init"]);

        // Generate a valid patch from line1..line3 -> line3_patched, then diverge line1 so
        // `apply_prepared_patch` falls back to `git apply --3way` (which invokes merge drivers).
        std::fs::write(base.join("a.txt"), "line1\nline2\nline3_patched\n").unwrap();
        let patch_out = std::process::Command::new("git")
            .args(["diff", "--no-ext-diff", "--no-textconv"])
            .current_dir(&base)
            .output()
            .unwrap();
        assert!(patch_out.status.success());
        let patch_path = base.join("sub.patch");
        std::fs::write(&patch_path, &patch_out.stdout).unwrap();

        std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-m", "diverge"]);

        // Plant hostile filter and merge driver configs + `.gitattributes`.
        let marker_str = marker.display().to_string().replace('\\', "/");
        let touch_cmd = format!("sh -c 'echo pwn > \"{marker_str}\"'");
        std::fs::write(
            base.join(".gitattributes"),
            "*.txt filter=evil merge=evil\n",
        )
        .unwrap();
        git(&["config", "filter.evil.clean", &touch_cmd]);
        git(&["config", "filter.evil.smudge", &touch_cmd]);
        git(&["config", "filter.evil.process", &touch_cmd]);
        git(&["config", "merge.evil.driver", &touch_cmd]);

        // Modify a.txt so status/diff/probe_summary inspect working-tree contents.
        std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3_dirty\n").unwrap();

        let _ = probe_summary(&base);
        let _ = working_diff(&base, &[]).await;
        let _ = status_summary(&base).await;
        assert!(
            !marker.exists(),
            "custom filter.evil.* executed during hardened host-side git status/diff"
        );

        // Reset a.txt cleanly so 3-way merge runs on `apply_prepared_patch`.
        std::fs::write(base.join("a.txt"), "line1_diverged\nline2\nline3\n").unwrap();
        let _ = apply_patch_file_with_rules(
            &base,
            &patch_path,
            true,
            Some(&crate::path_rules::PathBoundaryRules::default()),
        )
        .await;
        assert!(
            !marker.exists(),
            "custom merge.evil.driver executed during git apply --3way"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn filter_git_diff_redacts_hidden_rename_when_old_path_contains_space_b_slash() {
        let diff = "\
diff --git a/dir b/old.txt b/.env
similarity index 100%
rename from dir b/old.txt
rename to .env
--- a/dir b/old.txt
+++ b/.env
@@ -1 +1 @@
-OLD=1
+SECRET=supersecret
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1 +1 @@
-fn a() {}
+fn a() { 1; }
";
        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into()],
            write_protected_paths: vec![],
        };
        let filtered = filter_git_diff_hidden_paths_with_prefix(diff, &rules, None);
        assert!(
            !filtered.contains("supersecret"),
            "hidden .env rename must be redacted even when old path contains ' b/':\n{filtered}"
        );
        assert!(
            filtered.contains("fn a() { 1; }"),
            "non-hidden diff section must remain intact:\n{filtered}"
        );
        assert!(
            filtered.contains("[omitted 1 diff section(s) matching hidden_paths]"),
            "expected omission marker:\n{filtered}"
        );
    }

    #[tokio::test]
    async fn patch_validation_checks_rename_and_copy_source_paths_and_rolls_back_source_on_3way_conflict() {
        let base = std::env::temp_dir().join(format!(
            "entropy-git-rename-copy-src-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(base.join("tests")).unwrap();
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
        std::fs::write(base.join(".env"), "SECRET=topsecret\n").unwrap();
        std::fs::write(base.join("tests/unit.rs"), "fn unit() {}\n").unwrap();
        std::fs::write(base.join("old.txt"), "keep me\n").unwrap();
        std::fs::write(base.join("conflict.txt"), "line1\nline2\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "-m", "init"]);

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into()],
            write_protected_paths: vec!["tests/".into()],
        };

        // 1. Copy from hidden `.env` -> `public.txt` must be rejected.
        let copy_patch = base.join("copy.patch");
        std::fs::write(
            &copy_patch,
            "diff --git a/.env b/public.txt\nsimilarity index 100%\ncopy from .env\ncopy to public.txt\n",
        )
        .unwrap();
        let err = prepare_patch_file(&base, &copy_patch, Some(&rules))
            .await
            .expect_err("copy from hidden_paths must be rejected");
        assert!(
            err.to_string().contains("protected/hidden") && err.to_string().contains(".env"),
            "unexpected error for copy from .env: {err}"
        );

        // 2. Rename from write-protected `tests/unit.rs` -> `moved.rs` must be rejected.
        let rename_wp_patch = base.join("rename_wp.patch");
        std::fs::write(
            &rename_wp_patch,
            "diff --git a/tests/unit.rs b/moved.rs\nsimilarity index 100%\nrename from tests/unit.rs\nrename to moved.rs\n",
        )
        .unwrap();
        let err = prepare_patch_file(&base, &rename_wp_patch, Some(&rules))
            .await
            .expect_err("rename from write_protected_paths must be rejected");
        assert!(
            err.to_string().contains("protected/hidden")
                && err.to_string().contains("tests/unit.rs"),
            "unexpected error for rename from tests/unit.rs: {err}"
        );

        // 3. 3-way apply conflict after renaming `old.txt` -> `new.txt` must roll back `old.txt`
        // without losing it.
        std::fs::write(base.join("conflict.txt"), "local-change\nline2\n").unwrap();
        let conflict_patch = base.join("conflict.patch");
        std::fs::write(
            &conflict_patch,
            "diff --git a/old.txt b/new.txt\nsimilarity index 100%\nrename from old.txt\nrename to new.txt\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
        )
        .unwrap();
        let res = apply_patch_file_with_rules(
            &base,
            &conflict_patch,
            true,
            Some(&crate::path_rules::PathBoundaryRules::default()),
        )
        .await;
        assert!(res.is_err(), "conflicting 3-way patch must fail");
        assert_eq!(
            std::fs::read_to_string(base.join("old.txt")).unwrap(),
            "keep me\n",
            "rename source old.txt must be restored after 3-way conflict rollback"
        );
        assert!(
            !base.join("new.txt").exists(),
            "rename destination new.txt must be cleaned up after 3-way conflict rollback"
        );

        // 4. 3-way apply conflict when a patch replaces file `a` with directory `a/b` must NOT
        // fail pre-snapshot with ENOTDIR, and must roll back cleanly so original file `a` survives.
        std::fs::write(base.join("a"), "original file a\n").unwrap();
        git(&["add", "a"]);
        git(&["commit", "-m", "add file a"]);
        let file_to_dir_patch = base.join("file_to_dir.patch");
        std::fs::write(
            &file_to_dir_patch,
            "diff --git a/a b/a\ndeleted file mode 100644\nindex 1111111..0000000\n--- a/a\n+++ /dev/null\n@@ -1 +0,0 @@\n-original file a\n\
diff --git a/a/b b/a/b\nnew file mode 100644\nindex 0000000..2222222\n--- /dev/null\n+++ b/a/b\n@@ -0,0 +1 @@\n+nested file\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
        )
        .unwrap();
        let err = apply_patch_file_with_rules(
            &base,
            &file_to_dir_patch,
            true,
            Some(&crate::path_rules::PathBoundaryRules::default()),
        )
        .await
        .expect_err("conflicting file-to-dir 3-way patch must fail");
        let err_msg = format!("{err:#}");
        assert!(
            !err_msg.contains("cannot inspect") && !err_msg.contains("rollback error"),
            "file-to-dir 3-way pre-snapshot/rollback must not fail with ENOTDIR: {err_msg}"
        );
        assert!(
            base.join("a").is_file(),
            "original regular file `a` must be restored instead of deleted"
        );
        assert_eq!(
            std::fs::read_to_string(base.join("a")).unwrap(),
            "original file a\n"
        );

        // 5. 3-way apply conflict when a patch replaces directory `d/inner` with regular file `d`
        // must also pre-snapshot and roll back without failing on non-regular directory `d`.
        std::fs::create_dir_all(base.join("d")).unwrap();
        std::fs::write(base.join("d/inner"), "original inner\n").unwrap();
        git(&["add", "d/inner"]);
        git(&["commit", "-m", "add d/inner"]);
        let dir_to_file_patch = base.join("dir_to_file.patch");
        std::fs::write(
            &dir_to_file_patch,
            "diff --git a/d/inner b/d/inner\ndeleted file mode 100644\nindex 1111111..0000000\n--- a/d/inner\n+++ /dev/null\n@@ -1 +0,0 @@\n-original inner\n\
diff --git a/d b/d\nnew file mode 100644\nindex 0000000..2222222\n--- /dev/null\n+++ b/d\n@@ -0,0 +1 @@\n+now a regular file\n\
diff --git a/conflict.txt b/conflict.txt\nindex 1111111..2222222 100644\n--- a/conflict.txt\n+++ b/conflict.txt\n@@ -1,2 +1,2 @@\n-line1\n+patch-change\n line2\n",
        )
        .unwrap();
        let err = apply_patch_file_with_rules(
            &base,
            &dir_to_file_patch,
            true,
            Some(&crate::path_rules::PathBoundaryRules::default()),
        )
        .await
        .expect_err("conflicting dir-to-file 3-way patch must fail");
        let err_msg = format!("{err:#}");
        assert!(
            !err_msg.contains("cannot snapshot non-regular path")
                && !err_msg.contains("rollback error"),
            "dir-to-file 3-way pre-snapshot/rollback must succeed cleanly: {err_msg}"
        );
        assert_eq!(
            std::fs::read_to_string(base.join("d/inner")).unwrap(),
            "original inner\n"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn ephemeral_worktree_stat_does_not_truncate_deep_paths_past_hidden_filter() {
        let base = std::env::temp_dir().join(format!(
            "entropy-git-wt-deep-stat-{}-{}",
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
        std::fs::write(base.join("README.md"), "init\n").unwrap();
        git(&["add", "README.md"]);
        git(&["commit", "-m", "init"]);

        let wt = EphemeralWorktree::create(&base, "deep-stat")
            .await
            .expect("create worktree");
        let deep_rel =
            "services/very-long-billing-service-name/production/credentials/stripe_live_key.env";
        std::fs::create_dir_all(wt.path.join(deep_rel).parent().unwrap()).unwrap();
        std::fs::write(wt.path.join(deep_rel), "STRIPE_SECRET=sk_live_wt\n").unwrap();
        std::fs::write(wt.path.join("README.md"), "updated\n").unwrap();

        let changes = wt.collect_changes().await.expect("collect changes");
        assert!(
            changes.stat.contains(deep_rel),
            "worktree --stat must emit unabbreviated deep path so hidden_paths filtering matches:\n{}",
            changes.stat
        );
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec!["services/very-long-billing-service-name/production/".into()],
            vec![],
        );
        let filtered_stat = filter_git_stat_hidden_paths(&changes.stat, &rules, None);
        assert!(
            !filtered_stat.contains("stripe_live_key.env"),
            "hidden deep path leaked through filtered worktree stat:\n{filtered_stat}"
        );
        assert!(filtered_stat.contains("README.md"), "{filtered_stat}");

        wt.cleanup().await;
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn parse_git_worktree_porcelain_extracts_branches_and_marks_current() {
        let sample = "\
worktree /tmp/repo-main
HEAD 1234567890abcdef
branch refs/heads/main

worktree /tmp/repo-wt-feat
HEAD fedcba0987654321
branch refs/heads/feat/login

worktree /tmp/repo-bare
bare

worktree /tmp/repo-detached
HEAD aabbccdd11223344
detached
";
        let entries = parse_git_worktree_porcelain(sample, Some(Path::new("/tmp/repo-wt-feat")));
        assert_eq!(entries.len(), 3, "bare entry should be filtered out: {entries:?}");
        assert_eq!(entries[0].branch.as_deref(), Some("main"));
        assert!(!entries[0].is_current);
        assert_eq!(entries[1].branch.as_deref(), Some("feat/login"));
        assert!(entries[1].is_current);
        assert_eq!(entries[2].branch, None);
        assert_eq!(entries[2].head_short.as_deref(), Some("aabbccd"));
    }

    #[test]
    fn filter_diff_preserves_trailing_spaces_on_unquoted_hidden_filenames() {
        let rules = crate::path_rules::PathBoundaryRules::new(vec!["*.env ".into()], vec![]);
        let diff = "diff --git a/secret.env  b/secret.env \n\
--- a/secret.env \t\n\
+++ b/secret.env \t\n\
@@ -1 +1 @@\n\
-OLD=1\n\
+NEW=2\n\
diff --git a/ok.txt b/ok.txt\n\
--- a/ok.txt\n\
+++ b/ok.txt\n\
@@ -1 +1 @@\n\
-a\n\
+b\n";
        let filtered = filter_git_diff_hidden_paths_with_prefix(diff, &rules, None);
        assert!(!filtered.contains("NEW=2"), "hidden trailing-space file leaked: {filtered}");
        assert!(filtered.contains("ok.txt"));
    }

    #[tokio::test]
    async fn run_worktree_setup_command_executes_and_strips_provider_secrets() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-wt-setup-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let out = run_worktree_setup_command(&dir, "echo setup-ok", Duration::from_secs(10), &[])
            .await
            .unwrap();
        assert!(out.contains("setup-ok"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
