use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::checkpoint::CheckpointRecorder;
use super::super::process::BackgroundProcessManager;

pub(crate) struct BgGitSnapshotFlusher {
    pub(super) ws_root: PathBuf,
    pub(super) background_processes: Arc<BackgroundProcessManager>,
    pub(super) bg_git_snapshots: Arc<Mutex<HashMap<String, BgGitSnapshotEntry>>>,
    pub(super) bg_git_flush_lock: Arc<tokio::sync::Mutex<()>>,
}

impl BgGitSnapshotFlusher {
    pub(crate) async fn flush_finished(&self) {
        let _guard = self.bg_git_flush_lock.lock().await;
        let ready: Vec<BgGitSnapshotEntry> = {
            let mut map = self
                .bg_git_snapshots
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let finished_ids: Vec<String> = map
                .keys()
                .filter(|id| self.background_processes.is_finished(id))
                .cloned()
                .collect();
            finished_ids
                .into_iter()
                .filter_map(|id| map.remove(&id))
                .collect()
        };
        for BgGitSnapshotEntry { snap, ckpt, .. } in ready {
            record_git_bash_changes(&self.ws_root, snap, &ckpt).await;
        }
    }
}

pub(super) struct BgGitSnapshotEntry {
    pub(super) seq: u64,
    pub(super) snap: GitBashSnapshot,
    pub(super) ckpt: Arc<CheckpointRecorder>,
}

/// Maximum number of pre-dirty, pre-untracked, or post-changed paths captured per `bash` call.
const MAX_BASH_CHECKPOINT_FILES: usize = 256;

pub(super) struct PreFileSnapshot {
    bytes: Vec<u8>,
    mtime: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

impl PreFileSnapshot {
    fn is_stat_unchanged(
        &self,
        meta: &std::fs::Metadata,
        racy_cutoff: std::time::SystemTime,
    ) -> bool {
        let mtime_ok = self
            .mtime
            .is_some_and(|pre_mt| meta.modified().ok() == Some(pre_mt) && pre_mt < racy_cutoff);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            mtime_ok && (meta.dev(), meta.ino()) == self.dev_ino
        }
        #[cfg(not(unix))]
        {
            mtime_ok
        }
    }
}

/// Pre-bash Git working-tree snapshot used to capture file edits, deletions, and creations made
/// by shell commands into [`CheckpointRecorder`] so `/undo` and `/rewind` revert `bash` changes too.
pub(super) struct GitBashSnapshot {
    pub(super) git_root: PathBuf,
    pub(super) canon_workspace: PathBuf,
    pub(super) snapshot_started_at: std::time::SystemTime,
    pub(super) pre_dirty: HashSet<String>,
    pub(super) pre_untracked: HashSet<String>,
    /// Pre-bash file bytes and stat metadata for already-dirty and pre-existing untracked files.
    /// Kept in memory until `bash` finishes and only committed to [`CheckpointRecorder`]
    /// if the file's on-disk contents actually changed or disappeared.
    pub(super) pre_file_bytes: HashMap<String, PreFileSnapshot>,
    pub(super) total_pre_bytes: usize,
}

impl GitBashSnapshot {
    pub(super) fn total_bytes(&self) -> usize {
        self.total_pre_bytes
    }
}

fn find_enclosing_git_root(start: &Path) -> Option<PathBuf> {
    if crate::checkpoint::is_unsafe_git_snapshot_dir(start) {
        return None;
    }
    let mut cur = crate::fs_util::strip_windows_verbatim_prefix(std::fs::canonicalize(start).ok()?);
    loop {
        if cur.join(".git").exists() {
            if crate::checkpoint::is_unsafe_git_snapshot_dir(&cur) {
                return None;
            }
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

/// Builds a hardened `tokio::process::Command` for host-side `git` checkpointing calls so an
/// untrusted or sandbox-modified `.git/config` (e.g. `core.fsmonitor`, hooks, LFS filters,
/// external diff) can never execute arbitrary commands outside the OS sandbox or inherit
/// provider API keys / terminal tokens, and custom diff prefixes or forced `color.*=always`
/// output never defeat hidden-path filtering of the parsed output.
pub(crate) fn hardened_git_tokio_command(git_root: &Path) -> tokio::process::Command {
    #[cfg(windows)]
    let dev_null = "NUL";
    #[cfg(not(windows))]
    let dev_null = "/dev/null";
    let mut cmd = tokio::process::Command::new("git");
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
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "diff.srcPrefix=a/",
        "-c",
        "diff.dstPrefix=b/",
        "-c",
        "color.ui=false",
        "-c",
        "color.diff=false",
        "-c",
        "color.status=false",
        "-c",
        "color.branch=false",
        "-c",
        "protocol.ext.allow=never",
    ])
    .current_dir(git_root)
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN")
    .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    cmd
}

/// Cap on `git status --porcelain` / `git ls-tree` stdout buffered in memory for bash checkpoints.
const MAX_BASH_GIT_METADATA_BYTES: u64 = 16 * 1024 * 1024;

pub(super) async fn read_bounded_child_stdout(
    mut child: tokio::process::Child,
    max_bytes: u64,
    timeout: Duration,
) -> Option<Vec<u8>> {
    use tokio::io::AsyncReadExt as _;

    enum ChildReadOutcome {
        Ok(Vec<u8>),
        NonZeroReaped,
        Aborted,
    }

    let pid = child.id();
    let stdout = child.stdout.take()?;
    // Keep `child` owned outside the timeout future so on timeout or oversized abort we kill the
    // entire process group BEFORE dropping/reaping `child` (preventing PID-reuse races), and
    // never signal `pid` after `child.wait().await` has already reaped the process.
    let read_fut = async {
        let mut buf = Vec::new();
        let mut limited = stdout.take(max_bytes.saturating_add(1));
        if limited.read_to_end(&mut buf).await.is_err() {
            return None;
        }
        if (buf.len() as u64) > max_bytes {
            return None;
        }
        Some(buf)
    };
    let timed = tokio::time::timeout(timeout, async {
        let Some(buf) = read_fut.await else {
            return ChildReadOutcome::Aborted;
        };
        match child.wait().await {
            Ok(status) if status.success() => ChildReadOutcome::Ok(buf),
            Ok(_) => ChildReadOutcome::NonZeroReaped,
            Err(_) => ChildReadOutcome::Aborted,
        }
    })
    .await;
    match timed {
        Ok(ChildReadOutcome::Ok(buf)) => Some(buf),
        Ok(ChildReadOutcome::NonZeroReaped) => None,
        Ok(ChildReadOutcome::Aborted) | Err(_) => {
            crate::tools::kill_process_group_async(pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            None
        }
    }
}

async fn git_porcelain_paths(
    git_root: &Path,
    canon_workspace: &Path,
) -> Option<(HashSet<String>, HashSet<String>)> {
    let scope_rel = canon_workspace.strip_prefix(git_root).ok()?;
    // Neutralize any custom `filter.<name>.*` drivers configured in `.git/config` before
    // running `git status` on the host (prevents a sandboxed command from escaping via a custom
    // `.git/config` + `.gitattributes` clean/process filter). Fail closed on inspection error.
    let filter_root = git_root.to_path_buf();
    let filter_args = tokio::task::spawn_blocking(move || {
        crate::checkpoint::collect_git_filter_override_args(&filter_root)
    })
    .await
    .ok()?
    .ok()?;
    let mut cmd = hardened_git_tokio_command(git_root);
    if !filter_args.is_empty() {
        cmd.args(&filter_args);
    }
    cmd.args([
        "status",
        "--porcelain=v1",
        "-z",
        "-uall",
        "--ignore-submodules=all",
    ]);
    if !scope_rel.as_os_str().is_empty() {
        cmd.arg("--").arg(scope_rel);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let child = crate::tools::spawn_tokio_command(&mut cmd).ok()?;
    let stdout =
        read_bounded_child_stdout(child, MAX_BASH_GIT_METADATA_BYTES, Duration::from_secs(3))
            .await?;
    let mut dirty = HashSet::new();
    let mut untracked = HashSet::new();
    let mut entries = stdout.split(|&b| b == 0).peekable();
    while let Some(rec) = entries.next() {
        if rec.len() < 4 {
            continue;
        }
        let x = rec[0];
        let y = rec[1];
        let path = String::from_utf8_lossy(&rec[3..]).to_string();
        if path.is_empty() {
            continue;
        }
        let is_rename_or_copy = matches!(x, b'R' | b'C') || matches!(y, b'R' | b'C');
        let orig_path = if is_rename_or_copy {
            entries
                .next()
                .map(|b| String::from_utf8_lossy(b).to_string())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        if crate::fs_util::join_git_rel_path(git_root, &path).starts_with(canon_workspace) {
            if x == b'?' && y == b'?' {
                untracked.insert(path);
            } else {
                dirty.insert(path);
            }
        }
        if let Some(orig) = orig_path
            && crate::fs_util::join_git_rel_path(git_root, &orig).starts_with(canon_workspace)
        {
            dirty.insert(orig);
        }
    }
    Some((dirty, untracked))
}

pub(super) fn is_host_fs_cancelled_err(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("cancelled") || lower.contains("canceled")
}

/// Batched lookup of `HEAD` blob contents for `rel_paths`:
/// 1. Runs a single `git --literal-pathspecs ls-tree -z -l HEAD -- <paths...>` to get
///    `(mode, oid, size, path)` for all queried paths.
///    - On unborn `HEAD` or git error, returns an empty `Vec` (fail safe — never marks files for
///      deletion on `/undo`).
///    - Paths absent from valid `HEAD` map to `None` (newly staged / rename destination -> delete on
///      `/undo`).
///    - Non-regular entries (symlinks `120000`, gitlinks `160000`, trees `040000`) and blobs
///      exceeding `MAX_CHECKPOINT_FILE_BYTES` are skipped.
/// 2. Runs a single `git cat-file --batch` piping `<oid>\n` for all eligible regular-file blobs.
async fn read_git_head_blobs_bounded_batch(
    git_root: &Path,
    rel_paths: &[String],
) -> Vec<(String, Option<Vec<u8>>)> {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _};

    if rel_paths.is_empty() {
        return Vec::new();
    }

    // Chunk `ls-tree` arguments (128 paths per call) to stay safely under Windows' 32 KiB argv
    // limit and bound stdout per invocation.
    let mut ls_entries: HashMap<String, (String, String, String)> =
        HashMap::with_capacity(rel_paths.len());
    for chunk in rel_paths.chunks(128) {
        let mut ls_cmd = hardened_git_tokio_command(git_root);
        ls_cmd
            .args(["--literal-pathspecs", "ls-tree", "-z", "-l", "HEAD", "--"])
            .args(chunk)
            .env("LC_ALL", "C")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let Ok(ls_child) = crate::tools::spawn_tokio_command(&mut ls_cmd) else {
            return Vec::new();
        };
        let Some(ls_stdout_bytes) = read_bounded_child_stdout(
            ls_child,
            MAX_BASH_GIT_METADATA_BYTES,
            Duration::from_secs(5),
        )
        .await
        else {
            // Unborn `HEAD` or git error/timeout: fail safe instead of marking files for deletion.
            return Vec::new();
        };

        // Parse `<mode> <type> <oid> <size>\t<path>\0` entries from `git ls-tree -z -l`.
        let ls_stdout = String::from_utf8_lossy(&ls_stdout_bytes);
        for rec in ls_stdout.split('\0') {
            if rec.is_empty() {
                continue;
            }
            let Some((meta, path)) = rec.split_once('\t') else {
                continue;
            };
            let mut parts = meta.split_whitespace();
            let (Some(mode), Some(_obj_type), Some(oid), Some(size_str)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            ls_entries.insert(
                path.to_string(),
                (mode.to_string(), oid.to_string(), size_str.to_string()),
            );
        }
    }

    let mut results: Vec<(String, Option<Vec<u8>>)> = Vec::with_capacity(rel_paths.len());
    let mut regular_blobs: Vec<(String, String)> = Vec::new();
    let mut planned_bytes: usize = 0;
    for rel in rel_paths {
        match ls_entries.get(rel.as_str()) {
            None => {
                // Valid `HEAD` exists and confirmed `rel` was absent from `HEAD`
                // (newly staged or rename destination).
                results.push((rel.clone(), None));
            }
            Some((mode, oid, size_str)) => {
                if !matches!(mode.as_str(), "100644" | "100755") {
                    // Skip symlinks (`120000`), gitlinks (`160000`), and trees (`040000`).
                    continue;
                }
                let Ok(size) = size_str.parse::<u64>() else {
                    continue;
                };
                if size > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
                    continue;
                }
                let size_usize = size as usize;
                if planned_bytes.saturating_add(size_usize) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    continue;
                }
                planned_bytes = planned_bytes.saturating_add(size_usize);
                regular_blobs.push((rel.clone(), oid.clone()));
            }
        }
    }

    if regular_blobs.is_empty() {
        return results;
    }

    let mut cat_cmd = hardened_git_tokio_command(git_root);
    cat_cmd
        .args(["cat-file", "--batch"])
        .env("LC_ALL", "C")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    let Ok(mut child) = crate::tools::spawn_tokio_command(&mut cat_cmd) else {
        return results;
    };
    let cat_pid = child.id();
    let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return results;
    };

    let mut stdin_payload = String::with_capacity(regular_blobs.len() * 41);
    for (_, oid) in &regular_blobs {
        stdin_payload.push_str(oid);
        stdin_payload.push('\n');
    }

    let batch_fut = async {
        let write_fut = async move {
            let _ = stdin.write_all(stdin_payload.as_bytes()).await;
            let _ = stdin.shutdown().await;
            drop(stdin);
        };
        let read_fut = async {
            let mut reader = tokio::io::BufReader::new(stdout);
            let mut fetched = Vec::with_capacity(regular_blobs.len());
            let mut total_bytes: usize = 0;
            let mut header = String::new();
            for (rel, expected_oid) in &regular_blobs {
                header.clear();
                let Ok(n) = reader.read_line(&mut header).await else {
                    break;
                };
                if n == 0 {
                    break;
                }
                let trimmed = header.trim_end_matches(['\r', '\n']);
                let mut parts = trimmed.split(' ');
                let (Some(oid), Some(obj_type)) = (parts.next(), parts.next()) else {
                    break;
                };
                if obj_type == "missing" {
                    continue;
                }
                if oid != expected_oid.as_str() {
                    break;
                }
                let Some(size_str) = parts.next() else {
                    break;
                };
                let Ok(size) = size_str.parse::<u64>() else {
                    break;
                };
                if size > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
                    break;
                }
                let size_usize = size as usize;
                if total_bytes.saturating_add(size_usize) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    break;
                }
                let mut buf = vec![0u8; size_usize];
                if reader.read_exact(&mut buf).await.is_err() {
                    break;
                }
                let mut lf = [0u8; 1];
                if reader.read_exact(&mut lf).await.is_err() {
                    break;
                }
                total_bytes = total_bytes.saturating_add(size_usize);
                fetched.push((rel.clone(), Some(buf)));
            }
            fetched
        };
        let ((), fetched) = tokio::join!(write_fut, read_fut);
        let _ = child.wait().await;
        fetched
    };

    match tokio::time::timeout(Duration::from_secs(5), batch_fut).await {
        Ok(fetched) => results.extend(fetched),
        Err(_) => {
            crate::tools::kill_process_group_async(cat_pid).await;
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
    results
}

fn read_regular_checkpoint_with_meta(path: &Path) -> Option<(Vec<u8>, std::fs::Metadata)> {
    let (file, meta) = crate::fs_util::open_regular_file_nonblocking_with_meta(path, true).ok()?;
    if meta.len() > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
        return None;
    }
    let max = crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES as usize;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max));
    let mut limited = std::io::Read::take(file, crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES + 1);
    std::io::Read::read_to_end(&mut limited, &mut buf).ok()?;
    if buf.len() as u64 > crate::checkpoint::MAX_CHECKPOINT_FILE_BYTES {
        return None;
    }
    Some((buf, meta))
}

fn read_regular_checkpoint_bytes(path: &Path) -> Option<Vec<u8>> {
    read_regular_checkpoint_with_meta(path).map(|(b, _)| b)
}

/// Aggregate byte cap on pre-existing dirty/untracked files snapshotted in memory per `bash`
/// call so dirty repositories never read gigabytes into RAM before a simple shell command.
const MAX_BASH_CHECKPOINT_TOTAL_BYTES: usize = 32 * 1024 * 1024;

pub(super) async fn capture_git_bash_snapshot(
    root: &Path,
    ckpt: Option<Arc<CheckpointRecorder>>,
) -> Option<GitBashSnapshot> {
    let root_owned = root.to_path_buf();
    let (canon_workspace, git_root) = tokio::task::spawn_blocking(move || {
        let canon =
            crate::fs_util::strip_windows_verbatim_prefix(std::fs::canonicalize(&root_owned).ok()?);
        let git_root = find_enclosing_git_root(&canon)?;
        Some((canon, git_root))
    })
    .await
    .ok()??;
    if ckpt
        .as_ref()
        .is_some_and(|c| c.has_git_baseline_for(&canon_workspace))
    {
        return None;
    }
    let (pre_dirty, pre_untracked) = git_porcelain_paths(&git_root, &canon_workspace).await?;
    // Capture already-dirty and pre-existing untracked files into memory (without mutating
    // `CheckpointRecorder` yet) so read-only `bash` commands never snapshot untouched user files.
    // Skip paths already recorded in `CheckpointRecorder` for the current turn (initial pre-turn
    // state is already captured) and enforce a total memory cap across the snapshot.
    let mut candidates: Vec<String> = Vec::with_capacity(
        pre_dirty.len().min(MAX_BASH_CHECKPOINT_FILES)
            + pre_untracked.len().min(MAX_BASH_CHECKPOINT_FILES),
    );
    candidates.extend(pre_dirty.iter().take(MAX_BASH_CHECKPOINT_FILES).cloned());
    candidates.extend(pre_untracked.iter().take(MAX_BASH_CHECKPOINT_FILES).cloned());
    let snapshot_started_at = std::time::SystemTime::now();
    let git_root_for_read = git_root.clone();
    let (pre_file_bytes, total_pre_bytes) = tokio::task::spawn_blocking(move || {
        let mut map = HashMap::with_capacity(candidates.len());
        let mut total_bytes = 0usize;
        for rel in candidates {
            let full_path = crate::fs_util::join_git_rel_path(&git_root_for_read, &rel);
            if ckpt.as_ref().is_some_and(|c| c.has_recorded(&full_path)) {
                continue;
            }
            if total_bytes >= MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                break;
            }
            if let Some((bytes, meta)) = read_regular_checkpoint_with_meta(&full_path) {
                if total_bytes.saturating_add(bytes.len()) > MAX_BASH_CHECKPOINT_TOTAL_BYTES {
                    continue;
                }
                total_bytes += bytes.len();
                #[cfg(unix)]
                let dev_ino = {
                    use std::os::unix::fs::MetadataExt as _;
                    (meta.dev(), meta.ino())
                };
                map.insert(
                    rel,
                    PreFileSnapshot {
                        bytes,
                        mtime: meta.modified().ok(),
                        #[cfg(unix)]
                        dev_ino,
                    },
                );
            }
        }
        (map, total_bytes)
    })
    .await
    .ok()?;
    Some(GitBashSnapshot {
        git_root,
        canon_workspace,
        snapshot_started_at,
        pre_dirty,
        pre_untracked,
        pre_file_bytes,
        total_pre_bytes,
    })
}

pub(super) async fn record_git_bash_changes(
    _root: &Path,
    snap: GitBashSnapshot,
    ckpt: &CheckpointRecorder,
) {
    let Some((post_dirty, post_untracked)) =
        git_porcelain_paths(&snap.git_root, &snap.canon_workspace).await
    else {
        return;
    };
    let GitBashSnapshot {
        git_root,
        canon_workspace: _,
        snapshot_started_at,
        pre_dirty,
        pre_untracked,
        pre_file_bytes,
        total_pre_bytes: _,
    } = snap;

    let untracked_candidates: Vec<String> = post_untracked
        .difference(&pre_untracked)
        .filter(|&rel| {
            !rel.ends_with('/') && !pre_dirty.contains(rel) && !post_dirty.contains(rel)
        })
        .take(MAX_BASH_CHECKPOINT_FILES)
        .cloned()
        .collect();
    let dirty_candidates: Vec<String> = post_dirty
        .difference(&pre_dirty)
        .filter(|&rel| !rel.ends_with('/') && !pre_untracked.contains(rel))
        .take(MAX_BASH_CHECKPOINT_FILES)
        .cloned()
        .collect();

    // Perform all synchronous filesystem metadata/content checks in one blocking task so
    // Tokio worker threads never block on up to 512+ `symlink_metadata` / read calls, and
    // move `pre_file_bytes` directly without deep-cloning every dirty file's contents.
    let git_root_for_fs = git_root.clone();
    let racy_cutoff = snapshot_started_at
        .checked_sub(std::time::Duration::from_secs(2))
        .unwrap_or(std::time::UNIX_EPOCH);
    let (changed_pre, new_untracked_files, dirty_regular_or_missing) =
        tokio::task::spawn_blocking(move || {
            let mut changed_pre = Vec::new();
            for (rel, before) in pre_file_bytes {
                let path = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                let modified = match std::fs::symlink_metadata(&path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                    Err(_) => false,
                    Ok(meta) if !meta.is_file() => true,
                    Ok(meta) if meta.len() != before.bytes.len() as u64 => true,
                    Ok(meta) => {
                        if before.is_stat_unchanged(&meta, racy_cutoff) {
                            false
                        } else {
                            read_regular_checkpoint_bytes(&path)
                                .is_none_or(|after| after != before.bytes)
                        }
                    }
                };
                if modified {
                    changed_pre.push((path, before.bytes));
                }
            }

            let mut new_untracked_files = Vec::new();
            for rel in untracked_candidates {
                let full = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                if std::fs::symlink_metadata(&full).is_ok_and(|m| m.file_type().is_file()) {
                    new_untracked_files.push(full);
                }
            }

            let mut dirty_regular_or_missing = Vec::new();
            for rel in dirty_candidates {
                let full = crate::fs_util::join_git_rel_path(&git_root_for_fs, &rel);
                // Skip paths that currently exist on disk as a symlink or directory so `/undo`
                // never fails or overwrites a non-regular entry.
                if let Ok(meta) = std::fs::symlink_metadata(&full)
                    && !meta.file_type().is_file()
                {
                    continue;
                }
                dirty_regular_or_missing.push(rel);
            }

            (changed_pre, new_untracked_files, dirty_regular_or_missing)
        })
        .await
        .unwrap_or_default();

    // 1. Commit pre-existing dirty/untracked snapshots FIRST (and ONLY when `bash` actually
    // modified or deleted them) so later difference loops can never record `None` ahead of them.
    for (path, before) in changed_pre {
        ckpt.record_initial_bytes(&path, Some(before));
    }
    // 2. Any newly untracked file created by `bash` gets recorded as `None` (delete on `/undo`).
    for full in new_untracked_files {
        ckpt.record_initial_bytes(&full, None);
    }
    // 3. Any tracked file that was clean at `HEAD` before `bash` and is now modified/deleted gets
    // its exact `HEAD` bytes recorded via batched `git ls-tree` + `git cat-file --batch` so
    // `/undo` restores it cleanly (and newly staged or rename-destination files absent from `HEAD`
    // are recorded as `None` to delete on `/undo`).
    if !dirty_regular_or_missing.is_empty() {
        let head_blobs =
            read_git_head_blobs_bounded_batch(&git_root, &dirty_regular_or_missing).await;
        for (rel, head_bytes) in head_blobs {
            ckpt.record_initial_bytes(
                &crate::fs_util::join_git_rel_path(&git_root, &rel),
                head_bytes,
            );
        }
    }
}
