use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, bail};
use tokio::process::Command;

use super::WorktreeChanges;
use super::cmd::{
    MAX_GIT_OUTPUT_BYTES, apply_hardened_git_config, run_cmd, run_cmd_with_limit,
    untracked_files_with_limit,
};

pub(super) static WORKTREE_COUNTER: AtomicU64 = AtomicU64::new(1);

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

    pub(super) async fn collect_changes_with_limit(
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

pub(super) fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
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

pub(super) fn cleanup_worktree_sync(repo_root: &Path, path: &Path, parent_temp_dir: Option<&Path>) {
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
    let wt_canon = strip_windows_verbatim_prefix(
        tokio::fs::canonicalize(wt_root)
            .await
            .unwrap_or_else(|_| wt_root.to_path_buf()),
    );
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
    // Prefer the deepest (longest matching prefix) worktree when a nested worktree (or a
    // subdirectory inside one) matched multiple ancestor entries.
    if canon_current.is_some() && entries.iter().filter(|e| e.is_current).count() > 1 {
        let best_depth = entries
            .iter()
            .filter(|e| e.is_current)
            .map(|e| {
                std::fs::canonicalize(&e.path)
                    .unwrap_or_else(|_| e.path.clone())
                    .components()
                    .count()
            })
            .max()
            .unwrap_or(0);
        for e in &mut entries {
            if e.is_current {
                let depth = std::fs::canonicalize(&e.path)
                    .unwrap_or_else(|_| e.path.clone())
                    .components()
                    .count();
                e.is_current = depth == best_depth;
            }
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
        .env_remove("OSC7577_TOKEN")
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

    struct ProcessGroupKillGuard(Option<u32>);
    impl Drop for ProcessGroupKillGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.0.take() {
                crate::tools::kill_process_group(Some(pid));
            }
        }
    }
    let mut pg_guard = ProcessGroupKillGuard(pid);

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    const MAX_SETUP_OUTPUT: usize = 128 * 1024;

    async fn read_bounded_and_drain<R: tokio::io::AsyncRead + Unpin>(
        mut pipe: Option<R>,
        cap: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        let Some(ref mut r) = pipe else {
            return buf;
        };
        let mut chunk = [0u8; 8192];
        loop {
            match r.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if buf.len() < cap {
                        let take = (cap - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        buf
    }

    struct AbortOnDrop(Option<tokio::task::JoinHandle<Vec<u8>>>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            if let Some(h) = self.0.take() {
                h.abort();
            }
        }
    }

    let mut out_task = AbortOnDrop(Some(tokio::spawn(read_bounded_and_drain(
        stdout_pipe,
        MAX_SETUP_OUTPUT,
    ))));
    let mut err_task = AbortOnDrop(Some(tokio::spawn(read_bounded_and_drain(
        stderr_pipe,
        MAX_SETUP_OUTPUT,
    ))));

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(res) => res.context("waiting for worktree setup command")?,
        Err(_) => {
            pg_guard.0 = None;
            crate::tools::kill_process_group_async(pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            if let Some(h) = out_task.0.take() {
                h.abort();
            }
            if let Some(h) = err_task.0.take() {
                h.abort();
            }
            bail!(
                "worktree_setup_command timed out after {}s",
                timeout.as_secs()
            );
        }
    };

    // Bound post-exit pipe draining so a background grandchild inheriting stdout/stderr cannot
    // hang setup indefinitely after the direct shell exits.
    let drain_grace = Duration::from_millis(250);
    let mut out_handle = out_task.0.take().unwrap();
    let mut err_handle = err_task.0.take().unwrap();
    let (stdout, stderr) = match tokio::time::timeout(drain_grace, async {
        tokio::join!(&mut out_handle, &mut err_handle)
    })
    .await
    {
        Ok((o, e)) => (o.unwrap_or_default(), e.unwrap_or_default()),
        Err(_) => {
            pg_guard.0 = None;
            crate::tools::kill_process_group_async(pid).await;
            // Killing the group closes the inherited pipes, so the readers normally hit EOF
            // right away. Keep what they already read (often the reason setup failed) and only
            // give up on a grandchild that escaped the group and still holds a pipe open.
            let kill_grace = Duration::from_secs(1);
            let out = tokio::time::timeout(kill_grace, &mut out_handle).await;
            let err = tokio::time::timeout(kill_grace, &mut err_handle).await;
            out_handle.abort();
            err_handle.abort();
            (
                out.ok().and_then(Result::ok).unwrap_or_default(),
                err.ok().and_then(Result::ok).unwrap_or_default(),
            )
        }
    };
    pg_guard.0 = None;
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
