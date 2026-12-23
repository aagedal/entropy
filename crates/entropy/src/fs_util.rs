//! Shared safe filesystem helpers: non-blocking regular-file opens (preventing FIFO/device hangs
//! and symlink TOCTOU races), bounded reads, and atomic private file writes.

use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Opens `path` for reading without blocking on FIFOs (`O_NONBLOCK` on Unix) and verifies via
/// `fstat` that the opened descriptor is a regular file.
///
/// When `nofollow` is `true`, `O_NOFOLLOW` is also set on Unix so the final path component cannot
/// be swapped for a symlink between validation and open.
pub(crate) fn open_regular_file_nonblocking(
    path: &Path,
    nofollow: bool,
) -> std::io::Result<std::fs::File> {
    open_regular_file_nonblocking_with_meta(path, nofollow).map(|(file, _)| file)
}

/// Opens `path` for reading without blocking on FIFOs (`O_NONBLOCK` on Unix), verifies via
/// `fstat` that the opened descriptor is a regular file, and returns both the file handle and
/// its `Metadata` so callers don't perform a duplicate `fstat`.
///
/// On POSIX systems `O_NONBLOCK` has no effect on regular-file reads, so once `fstat` proves
/// the descriptor is a regular file we avoid two redundant `fcntl(F_GETFL/F_SETFL)` syscalls.
pub(crate) fn open_regular_file_nonblocking_with_meta(
    path: &Path,
    nofollow: bool,
) -> std::io::Result<(std::fs::File, std::fs::Metadata)> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut flags = libc::O_NONBLOCK;
        if nofollow {
            flags |= libc::O_NOFOLLOW;
        }
        opts.custom_flags(flags);
    }
    #[cfg(not(unix))]
    {
        let sym_meta = std::fs::symlink_metadata(path)?;
        if sym_meta.file_type().is_symlink() {
            if nofollow {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "is a symlink",
                ));
            }
            if !std::fs::metadata(path)?.file_type().is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "not a regular file",
                ));
            }
        } else if !sym_meta.file_type().is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok((file, meta))
}

/// Acquires an exclusive advisory lock on `file` with a bounded polling timeout so stalled peers
/// or network filesystems cannot block callers indefinitely.
pub(crate) fn lock_file_exclusive_with_timeout(
    file: &std::fs::File,
    timeout: std::time::Duration,
    poll_interval: std::time::Duration,
) -> std::io::Result<()> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::WouldBlock) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("timed out after {}ms waiting for file lock", timeout.as_millis()),
                    ));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(remaining.min(poll_interval));
            }
            Err(std::fs::TryLockError::Error(err)) => return Err(err),
        }
    }
}

/// Reads at most `max_bytes` from a verified regular file, failing with `InvalidData` if the file
/// exceeds `max_bytes`.
#[allow(dead_code)]
pub(crate) fn read_bounded_bytes(
    path: &Path,
    max_bytes: usize,
    nofollow: bool,
) -> std::io::Result<Vec<u8>> {
    let (file, meta) = open_regular_file_nonblocking_with_meta(path, nofollow)?;
    if meta.len() > max_bytes as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "file exceeds {} byte limit ({} bytes)",
                max_bytes,
                meta.len()
            ),
        ));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("file exceeds {} byte limit", max_bytes),
        ));
    }
    Ok(buf)
}

/// Reads a bounded regular file as UTF-8, rejecting files larger than `max_bytes` or containing
/// invalid UTF-8.
#[allow(dead_code)]
pub(crate) fn read_bounded_utf8(
    path: &Path,
    max_bytes: usize,
    nofollow: bool,
) -> std::io::Result<String> {
    let bytes = read_bounded_bytes(path, max_bytes, nofollow)?;
    String::from_utf8(bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Strips the Windows verbatim `\\?\` / `\\?\UNC\` prefix from canonicalized paths so they can
/// safely be joined with forward-slash relative paths (e.g. from Git) or passed to external tools.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path
    }
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(crate) fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    path
}

/// Joins a Git forward-slash relative path onto `root`, normalizing separators on Windows so
/// paths remain valid even when `root` uses verbatim/backslash form.
#[allow(dead_code)]
pub(crate) fn join_git_rel_path(root: &Path, rel: &str) -> PathBuf {
    #[cfg(windows)]
    {
        root.join(rel.replace('/', "\\"))
    }
    #[cfg(not(windows))]
    {
        root.join(rel)
    }
}

/// Ensures `dir` exists with owner-only (`0o700`) permissions on Unix when newly created.
#[allow(dead_code)]
pub(crate) fn create_private_dir_all(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    let existed = std::fs::symlink_metadata(dir).is_ok();
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    #[cfg(unix)]
    if !existed {
        use std::os::unix::fs::PermissionsExt as _;
        if let Ok(meta) = std::fs::symlink_metadata(dir)
            && !meta.file_type().is_symlink()
        {
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

/// Atomically writes `bytes` to `path` with owner-only (`0o600`) permissions on Unix, using a
/// short collision-safe sibling temp file (`create_new`), `sync_all`, and rename.
#[allow(dead_code)]
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            create_private_dir_all(p)?;
            p
        }
        Some(_) => Path::new("."),
        None => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "path has no parent dir",
            ));
        }
    };

    let pid = std::process::id();
    let mut opened = None;
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".entropy-tmp-{pid}-{seq}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        match opts.open(&tmp) {
            Ok(file) => {
                opened = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let (tmp, mut file) = opened.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temp file",
        )
    })?;

    let write_res: std::io::Result<()> = (|| {
        file.write_all(bytes)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }

    #[cfg(windows)]
    if let Ok(meta) = std::fs::metadata(path) {
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            let _ = std::fs::set_permissions(path, perms);
        }
    }

    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    sync_parent_dir(path);
    Ok(())
}

/// Best-effort fsync of `path`'s parent directory on Unix so atomic renames survive power loss
/// or sudden crashes (matching Pi Durable's `flushDir` guarantee). Filesystems that do not support
/// directory fsync (e.g. `EINVAL`, `EROFS`, `EPERM`) are ignored cleanly.
pub(crate) fn sync_parent_dir(path: &Path) {
    #[cfg(unix)]
    {
        let dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(handle) = std::fs::File::open(dir) {
            let _ = handle.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Resolves `path` by canonicalizing its existing prefix and following symlinks iteratively,
/// including dangling symlinks, so a link inside a workspace cannot point outside it.
/// Returns `None` on symlink loops, invalid non-directory intermediates, or unresolved `..` climbs.
pub fn resolve_real_path(path: &Path) -> Option<PathBuf> {
    const MAX_SYMLINKS: usize = 40;
    let initial = strip_windows_verbatim_prefix(path.to_path_buf());
    if initial.as_os_str().is_empty() {
        return None;
    }
    let anchored = if initial.is_absolute() {
        initial
    } else {
        std::env::current_dir().ok()?.join(initial)
    };
    let mut current: PathBuf = anchored.components().collect();
    if current.as_os_str().is_empty() {
        return None;
    }
    let mut hops = 0usize;
    'resolve: loop {
        // Strip Windows `\\?\` verbatim prefixes before inspecting `components()` so `/` is still
        // treated as a path separator and `..` is normalized as `Component::ParentDir` instead of
        // `Component::Normal("..")` (which would bypass containment checks on non-existent tails).
        current = strip_windows_verbatim_prefix(current);
        if let Ok(resolved) = std::fs::canonicalize(&current) {
            return Some(resolved);
        }
        let comps: Vec<std::path::Component<'_>> = current.components().collect();
        let mut resolved = PathBuf::new();
        let mut in_missing_tail = false;
        for (idx, comp) in comps.iter().enumerate() {
            match comp {
                std::path::Component::Prefix(p) => resolved.push(p.as_os_str()),
                std::path::Component::RootDir => resolved.push(comp.as_os_str()),
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir => {
                    if in_missing_tail || !resolved.pop() {
                        return None;
                    }
                    if let Ok(canon) = std::fs::canonicalize(&resolved) {
                        resolved = canon;
                    }
                }
                std::path::Component::Normal(name) => {
                    if in_missing_tail {
                        resolved.push(name);
                        continue;
                    }
                    let candidate = resolved.join(name);
                    match std::fs::symlink_metadata(&candidate) {
                        Ok(meta) if meta.file_type().is_symlink() => {
                            hops += 1;
                            if hops > MAX_SYMLINKS {
                                return None;
                            }
                            let target = std::fs::read_link(&candidate).ok()?;
                            let mut next = if target.is_absolute() {
                                target
                            } else {
                                resolved.join(target)
                            };
                            for rest in &comps[idx + 1..] {
                                next.push(rest.as_os_str());
                            }
                            current = next;
                            if current.as_os_str().is_empty() {
                                return None;
                            }
                            continue 'resolve;
                        }
                        Ok(meta) => {
                            if idx + 1 < comps.len() && !meta.is_dir() {
                                return None;
                            }
                            resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            if let Ok(canon) = std::fs::canonicalize(&resolved) {
                                resolved = canon;
                            }
                            resolved.push(name);
                            in_missing_tail = true;
                        }
                        Err(_) => return None,
                    }
                }
            }
        }
        return (!resolved.as_os_str().is_empty()).then_some(resolved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_private_persists_and_syncs_parent_dir() {
        let base = std::env::temp_dir().join(format!(
            "entropy-fs-util-sync-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let file = base.join("nested").join("state.json");
        atomic_write_private(&file, b"{\"ok\":true}\n").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"{\"ok\":true}\n");
        // Overwriting existing file also succeeds cleanly with parent-dir fsync.
        atomic_write_private(&file, b"{\"ok\":2}\n").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"{\"ok\":2}\n");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_real_path_anchors_nonexistent_relative_paths() {
        let cwd_canon = std::fs::canonicalize(std::env::current_dir().unwrap()).unwrap();
        let rel = Path::new("./__entropy_nonexistent_rel_probe_12345.txt");
        let resolved = resolve_real_path(rel).expect("relative nonexistent path should resolve");
        assert!(resolved.is_absolute(), "expected absolute path, got {resolved:?}");
        assert!(
            resolved.starts_with(&cwd_canon),
            "expected {resolved:?} to start with {cwd_canon:?}"
        );
        assert_eq!(resolved, cwd_canon.join("__entropy_nonexistent_rel_probe_12345.txt"));
        assert!(resolve_real_path(Path::new("")).is_none());
    }
}
