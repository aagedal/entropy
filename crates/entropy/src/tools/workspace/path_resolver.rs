use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::fs_util::open_regular_file_nonblocking;
use super::MAX_READ_FILE;
use super::super::{PathMapper, WorkspaceFolder, is_offloaded_output_file_for_workspace};

/// Cloneable path-containment and display helper shared with `spawn_blocking` filesystem tasks.
#[derive(Clone)]
pub(super) struct PathResolver {
    /// With symlinks resolved; the first is the main folder.
    pub(super) folders: Vec<WorkspaceFolder>,
    /// Optional virtual-path mapper (e.g. Linux VM `/workspace` → host path).
    pub(super) path_mapper: Option<Arc<dyn PathMapper>>,
    /// Extra canonical file paths explicitly allowed for read-only access outside workspace
    /// folders (e.g. global `SKILL.md` files advertised via progressive disclosure).
    pub(super) allowed_read_files: HashSet<PathBuf>,
    /// Deterministic workspace path boundaries (`hidden_paths`, `write_protected_paths`).
    pub(super) path_rules: crate::path_rules::PathBoundaryRules,
    /// Plan mode: every write must land on a plan file (`.entropy/plans/<name>/<file>.md` under
    /// the main folder), checked on both the lexical and the symlink-resolved path.
    pub(super) plan_files_only: bool,
}

impl PathResolver {
    pub(super) fn main(&self) -> &Path {
        &self.folders[0].path
    }

    /// Returns `true` when raw path argument `raw` names a plan file in the main folder
    /// (lexically, before symlink resolution; [`Self::resolve`] re-checks the real path).
    pub(super) fn is_plan_file_arg(&self, raw: &str) -> bool {
        let raw = raw.trim();
        if raw.is_empty() {
            return false;
        }
        let lexical = crate::path_rules::lexical_normalize(&self.join_unmapped(raw));
        let main_plain = crate::fs_util::strip_windows_verbatim_prefix(self.main().to_path_buf());
        let is_plan = |p: &Path| {
            [self.main(), main_plain.as_path()].iter().any(|root| {
                p.strip_prefix(root)
                    .is_ok_and(|rel| crate::plans::plan_file_parts(rel).is_some())
            })
        };
        // The main folder is stored canonical; an absolute path may spell it differently
        // (macOS `/var` → `/private/var`, Windows 8.3 short names or `\\?\`), so also compare
        // after canonicalizing the deepest existing ancestor. `resolve` re-checks the real path.
        is_plan(&lexical) || canonical_existing_prefix(&lexical).is_some_and(|p| is_plan(&p))
    }

    fn roots(&self) -> Vec<PathBuf> {
        self.folders.iter().map(|f| f.path.clone()).collect()
    }

    pub(super) fn is_hidden(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        if self.folders.len() == 1 {
            return self
                .path_rules
                .is_hidden_for_paths(path, std::slice::from_ref(&self.folders[0].path));
        }
        let roots: Vec<&Path> = self.folders.iter().map(|f| f.path.as_path()).collect();
        self.path_rules.is_hidden_for_paths(path, &roots)
    }

    pub(super) fn is_hidden_dir(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        let roots = self.roots();
        self.path_rules.is_hidden_dir(path, &roots)
    }

    pub(super) fn is_hidden_lsp_path(&self, path: &Path) -> bool {
        if self.path_rules.hidden_paths.is_empty() {
            return false;
        }
        let full = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.main().join(path)
        };
        let lexical = crate::path_rules::lexical_normalize(&full);
        if self.is_hidden(&lexical) {
            return true;
        }
        if !self.folders.is_empty()
            && self
                .folders
                .iter()
                .all(|f| crate::lsp::is_foreign_unc_path(&full, &f.path))
        {
            return false;
        }
        real_path(&full).is_some_and(|real| self.is_hidden(&real))
    }

    /// `path` (relative to the main folder unless absolute) with symlinks resolved, if the
    /// project lets the agent use it so.
    fn relative_path_hint(&self, raw_path: &str, access: Access) -> Option<String> {
        let trimmed = raw_path.trim();
        let has_leading_sep = if cfg!(windows) {
            trimmed.starts_with('/') || (trimmed.starts_with('\\') && !trimmed.starts_with(r"\\"))
        } else {
            trimmed.starts_with('/')
        };
        if !has_leading_sep {
            return None;
        }
        let rel = if cfg!(windows) {
            trimmed.trim_start_matches(['/', '\\'])
        } else {
            trimmed.trim_start_matches('/')
        };
        if rel.is_empty() {
            return None;
        }
        let candidate = self.main().join(rel);
        let candidate_real = real_path(&candidate)?;
        if !candidate_real.exists() {
            return None;
        }
        let folder = self
            .folders
            .iter()
            .filter(|f| candidate_real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())?;
        if access == Access::Write && !folder.writable {
            return None;
        }
        if !candidate_real.starts_with(self.main()) {
            return None;
        }
        if !self.path_rules.is_empty() {
            let roots = self.roots();
            let lexical = crate::path_rules::lexical_normalize(&candidate);
            if self
                .path_rules
                .matching_hidden_rule(&candidate_real, &roots)
                .is_some()
                || self.path_rules.matching_hidden_rule(&lexical, &roots).is_some()
            {
                return None;
            }
            if access == Access::Write
                && (self
                    .path_rules
                    .matching_write_protected_rule(&candidate_real, &roots)
                    .is_some()
                    || self
                        .path_rules
                        .matching_write_protected_rule(&lexical, &roots)
                        .is_some())
            {
                return None;
            }
        }
        Some(self.show(&candidate_real))
    }

    /// Expands `path_mapper` and `~/` and joins relative paths against `self.main()`, matching
    /// [`Self::resolve`] without dereferencing the leaf path.
    fn join_unmapped(&self, raw_path: &str) -> PathBuf {
        let mapped = self
            .path_mapper
            .as_ref()
            .and_then(|m| m.to_host(Path::new(raw_path)));
        let path = match mapped {
            Some(host) => host,
            None => raw_path.strip_prefix("~/").map_or_else(
                || PathBuf::from(raw_path),
                |rest| {
                    directories::BaseDirs::new()
                        .map_or(PathBuf::from(raw_path), |d| d.home_dir().join(rest))
                },
            ),
        };
        if path.is_absolute() {
            path
        } else {
            self.main().join(path)
        }
    }

    /// Rejects a raw path whose leaf resolves to a symlink (after applying `path_mapper`, `~/`,
    /// and workspace joining), preventing patch operations from mutating/deleting through symlinks.
    pub(super) fn reject_leaf_symlink(&self, path: &str) -> Result<(), String> {
        let raw_path = path.trim();
        if raw_path.is_empty() {
            return Ok(());
        }
        let candidate = self.join_unmapped(raw_path);
        if std::fs::symlink_metadata(&candidate).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!(
                "Error: `{path}` is a symlink; refusing to modify or delete through a symlink."
            ));
        }
        Ok(())
    }

    pub(super) fn resolve(&self, path: &str, access: Access) -> Result<PathBuf, String> {
        let raw_path = path.trim();
        if raw_path.is_empty() {
            return Err("no path given".into());
        }
        let joined = self.join_unmapped(raw_path);
        let real =
            real_path(&joined).ok_or_else(|| format!("{}: can't resolve it", joined.display()))?;
        let folder = self
            .folders
            .iter()
            .filter(|f| real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len());
        let Some(folder) = folder else {
            if access == Access::Read
                && (self.allowed_read_files.contains(&real)
                    || is_offloaded_output_file_for_workspace(&real, self.main()))
            {
                if !self.path_rules.is_empty() {
                    let roots = self.roots();
                    let lexical = crate::path_rules::lexical_normalize(&joined);
                    if let Some(rule) = self.path_rules.matching_hidden_rule(&lexical, &roots) {
                        return Err(format!(
                            "{} matches hidden path rule `{rule}` (no read/write)",
                            self.show(&lexical)
                        ));
                    }
                }
                return Ok(real);
            }
            let mut msg = format!("{} is outside the project's folders", real.display());
            if let Some(hint) = self.relative_path_hint(raw_path, access) {
                msg.push_str(&format!(" (did you mean relative path '{hint}'?)"));
            }
            return Err(msg);
        };
        if access == Access::Write
            && self.plan_files_only
            && !(self.is_plan_file_arg(raw_path)
                && real
                    .strip_prefix(self.main())
                    .is_ok_and(|rel| crate::plans::plan_file_parts(rel).is_some()))
        {
            return Err(format!(
                "{} is not a plan file; Plan mode only writes `{}/<name>/<file>.md`",
                self.show(&real),
                crate::plans::PLANS_DIR
            ));
        }
        if access == Access::Write && !folder.writable {
            return Err(format!(
                "{} is in a read-only folder of this project",
                real.display()
            ));
        }
        if access == Access::Write
            && (is_inside_git_metadata(&real, &folder.path)
                || is_inside_git_metadata(&crate::path_rules::lexical_normalize(&joined), &folder.path))
        {
            return Err(format!(
                "{} is inside git metadata (`.git`); file tools can't change it. Use git commands instead.",
                self.show(&real)
            ));
        }
        if !self.path_rules.is_empty() {
            let roots = self.roots();
            let lexical = crate::path_rules::lexical_normalize(&joined);
            let hidden_rule = if access == Access::Read && real.is_dir() {
                let joined_is_symlink = std::fs::symlink_metadata(&joined)
                    .is_ok_and(|m| m.file_type().is_symlink());
                self.path_rules
                    .matching_hidden_dir_rule(&real, &roots)
                    .or_else(|| {
                        if joined_is_symlink {
                            self.path_rules.matching_hidden_rule(&lexical, &roots)
                        } else {
                            self.path_rules.matching_hidden_dir_rule(&lexical, &roots)
                        }
                    })
            } else {
                self.path_rules
                    .matching_hidden_rule(&real, &roots)
                    .or_else(|| self.path_rules.matching_hidden_rule(&lexical, &roots))
            };
            if let Some(rule) = hidden_rule {
                return Err(format!(
                    "{} matches hidden path rule `{rule}` (no read/write)",
                    self.show(&real)
                ));
            }
            if access == Access::Write
                && let Some(rule) = self
                    .path_rules
                    .matching_write_protected_rule(&real, &roots)
                    .or_else(|| self.path_rules.matching_write_protected_rule(&lexical, &roots))
            {
                return Err(format!(
                    "{} matches write-protected path rule `{rule}` (read-only)",
                    self.show(&real)
                ));
            }
        }
        Ok(real)
    }

    pub(super) fn resolve_writable(&self, path: &str) -> Result<(PathBuf, PathBuf, String), String> {
        let real = self.resolve(path, Access::Write)?;
        let folder = self
            .folders
            .iter()
            .filter(|f| f.writable && real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())
            .ok_or_else(|| format!("{} is outside writable project folders", real.display()))?;
        let shown = self.show(&real);
        Ok((folder.path.clone(), real, shown))
    }

    pub(super) fn show(&self, path: &Path) -> String {
        match path.strip_prefix(self.main()) {
            Ok(rest) if rest.as_os_str().is_empty() => ".".into(),
            Ok(rest) => rest.display().to_string().replace('\\', "/"),
            Err(_) => path.display().to_string(),
        }
    }
}

/// Returns `true` when `path` lies in (or is) a `.git` entry below `folder`: a repository's git
/// directory, a submodule's, or a linked worktree's `.git` gitdir file.
///
/// File tools run without approval under the default policy, while `git status`, `git diff`,
/// `git log` and friends are auto-allowed. Repository config is executable (`core.fsmonitor`,
/// `diff.external`, textconv/filter drivers, `gpg.program`, `include.path`, ...), and hooks run
/// on the user's next commit, so letting a file tool write here would turn an unprompted edit
/// into unprompted code execution. Compared case-insensitively for case-insensitive filesystems.
/// Canonicalizes the deepest existing ancestor of `path` and re-appends the rest (which may not
/// exist yet), with any Windows verbatim prefix stripped. `None` when no ancestor resolves.
fn canonical_existing_prefix(path: &Path) -> Option<PathBuf> {
    let mut base = path.to_path_buf();
    let mut tail = Vec::new();
    loop {
        if let Ok(canon) = std::fs::canonicalize(&base) {
            let mut out = crate::fs_util::strip_windows_verbatim_prefix(canon);
            for part in tail.iter().rev() {
                out.push(part);
            }
            return Some(out);
        }
        tail.push(base.file_name()?.to_os_string());
        if !base.pop() {
            return None;
        }
    }
}

fn is_inside_git_metadata(path: &Path, folder: &Path) -> bool {
    path.strip_prefix(folder).is_ok_and(|rel| {
        rel.components().any(|c| {
            matches!(c, std::path::Component::Normal(name)
                if name.to_str().is_some_and(|n| n.eq_ignore_ascii_case(".git")))
        })
    })
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Access {
    Read,
    Write,
}

pub(super) fn read_bounded_from_file(file: std::fs::File, shown: &str) -> Result<Vec<u8>, String> {
    let meta = file.metadata().map_err(|e| format!("{shown}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{shown} is not a regular file"));
    }
    if meta.len() > MAX_READ_FILE {
        return Err(format!(
            "{shown} is too large to read ({} bytes)",
            meta.len()
        ));
    }
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_READ_FILE) as usize);
    use std::io::Read as _;
    file.take(MAX_READ_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{shown}: {e}"))?;
    if (bytes.len() as u64) > MAX_READ_FILE {
        return Err(format!(
            "{shown} is too large to read (>{MAX_READ_FILE} bytes)"
        ));
    }
    Ok(bytes)
}

pub(in super::super) fn read_bounded_file_bytes(path: &Path, shown: &str) -> Result<Vec<u8>, String> {
    let file = open_regular_file_nonblocking(path, true).map_err(|e| {
        if e.kind() == std::io::ErrorKind::InvalidInput {
            format!("{shown} is not a regular file")
        } else {
            format!("{shown}: {e}")
        }
    })?;
    read_bounded_from_file(file, shown)
}

pub(super) fn read_bounded_file_bytes_with_meta_opt(
    path: &Path,
) -> std::io::Result<(Vec<u8>, std::fs::Metadata)> {
    let file = open_regular_file_nonblocking(path, true)?;
    let meta = file.metadata()?;
    if meta.len() > MAX_READ_FILE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file too large",
        ));
    }
    let mut bytes = Vec::with_capacity(meta.len().min(MAX_READ_FILE) as usize);
    use std::io::Read as _;
    file.take(MAX_READ_FILE + 1).read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > MAX_READ_FILE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file too large",
        ));
    }
    Ok((bytes, meta))
}

/// Atomically writes `bytes` to `target` strictly contained within canonical writable `root`.
///
/// On Unix, walks from `root` using `openat(..., O_DIRECTORY | O_NOFOLLOW)` (optionally creating
/// missing subdirectories via `mkdirat`), creates a unique temporary file in the parent dirfd with
/// `O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY`, preserves existing file mode bits, and atomically
/// replaces the target via `renameat` — closing TOCTOU symlink-swap races.
#[cfg(unix)]
pub(super) fn write_file_contained(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    create_parents: bool,
) -> std::io::Result<()> {
    use std::ffi::{CString, OsStr};
    use std::io::Write as _;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Component;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let mut parts: Vec<&OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(name) => parts.push(name),
            Component::CurDir => {}
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "invalid path component",
                ));
            }
        }
    }
    let (&file_name, parent_parts) = parts.split_last().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty target filename")
    })?;

    let root_c = CString::new(root.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in root path"))?;
    // SAFETY: `root_c` is a valid NUL-terminated path string.
    let root_raw = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if root_raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `root_raw >= 0` is a freshly opened owned file descriptor.
    let mut dir_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };

    for part in parent_parts {
        let part_c = CString::new(part.as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path component")
        })?;
        // SAFETY: `dir_fd` is a valid directory fd and `part_c` is a single component name.
        let mut next_raw = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                part_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_raw < 0 {
            let err = std::io::Error::last_os_error();
            if create_parents && err.kind() == std::io::ErrorKind::NotFound {
                // SAFETY: `dir_fd` is a valid directory fd and `part_c` is a single component name.
                let mk_rc = unsafe { libc::mkdirat(dir_fd.as_raw_fd(), part_c.as_ptr(), 0o777) };
                if mk_rc < 0 {
                    let mk_err = std::io::Error::last_os_error();
                    if mk_err.kind() != std::io::ErrorKind::AlreadyExists {
                        return Err(mk_err);
                    }
                }
                // SAFETY: re-opening the newly created directory with `O_DIRECTORY | O_NOFOLLOW`.
                next_raw = unsafe {
                    libc::openat(
                        dir_fd.as_raw_fd(),
                        part_c.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if next_raw < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            } else {
                return Err(err);
            }
        }
        // SAFETY: `next_raw >= 0` is a freshly opened owned directory descriptor.
        dir_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
    }

    let file_c = CString::new(file_name.as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in filename"))?;
    // Inspect existing entry without following symlinks so we reject symlinks/dirs and preserve mode.
    // SAFETY: `libc::stat` is a plain C struct safe to zero-initialize before `fstatat`.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `dir_fd` is a valid directory fd and `file_c` is a valid component name.
    let stat_rc = unsafe {
        libc::fstatat(
            dir_fd.as_raw_fd(),
            file_c.as_ptr(),
            &mut st,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    let existing_mode = if stat_rc == 0 {
        let ftype = st.st_mode & libc::S_IFMT;
        if ftype == libc::S_IFLNK {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "is a symlink",
            ));
        }
        if ftype == libc::S_IFDIR {
            return Err(std::io::Error::from_raw_os_error(libc::EISDIR));
        }
        if ftype != libc::S_IFREG {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        Some(st.st_mode & 0o777)
    } else {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::NotFound {
            return Err(err);
        }
        None
    };

    let pid = std::process::id();
    let (tmp_c, mut tmp_file) = {
        let mut opened = None;
        for _ in 0..16 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".entropy-tmp-{pid}-{seq}");
            let tmp_c = CString::new(tmp_name.as_bytes()).expect("ASCII temp filename");
            #[allow(clippy::unnecessary_cast)]
            let create_mode: libc::c_uint = existing_mode.map_or(0o666, |m| m as libc::c_uint);
            // SAFETY: variadic `openat` receives promoted `c_uint` mode matching C ABI on all Unix targets.
            let raw_fd = unsafe {
                libc::openat(
                    dir_fd.as_raw_fd(),
                    tmp_c.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    create_mode,
                )
            };
            if raw_fd >= 0 {
                // SAFETY: `raw_fd >= 0` is a freshly created owned file descriptor.
                let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
                opened = Some((tmp_c, file));
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(err);
            }
        }
        opened.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate unique temp file",
            )
        })?
    };

    let write_res = tmp_file.write_all(bytes).and_then(|()| {
        if let Some(mode) = existing_mode {
            // SAFETY: `tmp_file` holds a valid open file descriptor.
            let _ = unsafe { libc::fchmod(tmp_file.as_raw_fd(), mode) };
        }
        tmp_file.sync_all()
    });
    if let Err(err) = write_res {
        drop(tmp_file);
        // SAFETY: best-effort cleanup of temp file in `dir_fd`.
        unsafe {
            libc::unlinkat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
        }
        return Err(err);
    }
    drop(tmp_file);

    // SAFETY: `dir_fd` is a valid directory fd; `tmp_c` and `file_c` are single-component names.
    if unsafe { libc::renameat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), dir_fd.as_raw_fd(), file_c.as_ptr()) }
        < 0
    {
        let err = std::io::Error::last_os_error();
        // SAFETY: best-effort cleanup of temp file after failed rename.
        unsafe {
            libc::unlinkat(dir_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
        }
        return Err(err);
    }
    Ok(())
}

/// Removes a regular file strictly contained within canonical writable `root`.
///
/// On Unix, walks from `root` using `openat(..., O_DIRECTORY | O_NOFOLLOW)` and removes the
/// leaf via `unlinkat(dir_fd, name, 0)`, closing TOCTOU symlink-swap races.
#[cfg(unix)]
pub(super) fn remove_file_contained(root: &Path, target: &Path) -> std::io::Result<()> {
    use std::ffi::{CString, OsStr};
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Component;

    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let mut parts: Vec<&OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(name) => parts.push(name),
            Component::CurDir => {}
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "invalid path component",
                ));
            }
        }
    }
    let (&file_name, parent_parts) = parts.split_last().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty target filename")
    })?;

    let root_c = CString::new(root.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in root path"))?;
    // SAFETY: `root_c` is a valid NUL-terminated path string.
    let root_raw = unsafe {
        libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if root_raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `root_raw >= 0` is a freshly opened owned file descriptor.
    let mut dir_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };

    for part in parent_parts {
        let part_c = CString::new(part.as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in path component")
        })?;
        // SAFETY: `dir_fd` is a valid directory fd and `part_c` is a single component name.
        let next_raw = unsafe {
            libc::openat(
                dir_fd.as_raw_fd(),
                part_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_raw < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `next_raw >= 0` is a freshly opened owned directory fd.
        dir_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
    }

    let file_c = CString::new(file_name.as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "NUL in filename")
    })?;
    // SAFETY: `dir_fd` is a valid directory fd and `file_c` is a single component name.
    if unsafe { libc::unlinkat(dir_fd.as_raw_fd(), file_c.as_ptr(), 0) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn remove_file_contained(root: &Path, target: &Path) -> std::io::Result<()> {
    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let Some(file_name) = target.file_name() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing file name",
        ));
    };
    let canon_root = std::fs::canonicalize(root)?;
    let mut canon_parent = canon_root.clone();
    if let Some(rel_parent) = rel.parent() {
        for comp in rel_parent.components() {
            match comp {
                std::path::Component::Normal(name) => {
                    let next = canon_parent.join(name);
                    let meta = std::fs::symlink_metadata(&next)?;
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "refusing to traverse symlink or non-directory parent",
                        ));
                    }
                    let canon_next = std::fs::canonicalize(&next)?;
                    if !canon_next.starts_with(&canon_root) {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "target parent escapes writable root",
                        ));
                    }
                    canon_parent = canon_next;
                }
                std::path::Component::CurDir => {}
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "invalid path component",
                    ));
                }
            }
        }
    }
    std::fs::remove_file(canon_parent.join(file_name))
}

#[cfg(not(unix))]
pub(super) fn write_file_contained(
    root: &Path,
    target: &Path,
    bytes: &[u8],
    create_parents: bool,
) -> std::io::Result<()> {
    use std::io::Write as _;

    let rel = target.strip_prefix(root).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "target escapes writable root",
        )
    })?;
    let Some(file_name) = target.file_name() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing file name",
        ));
    };
    let canon_root = std::fs::canonicalize(root)?;
    let mut canon_parent = canon_root.clone();
    if let Some(rel_parent) = rel.parent() {
        for comp in rel_parent.components() {
            match comp {
                std::path::Component::Normal(name) => {
                    let next = canon_parent.join(name);
                    match std::fs::symlink_metadata(&next) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() || !meta.is_dir() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "refusing to traverse symlink or non-directory parent",
                                ));
                            }
                            let canon_next = std::fs::canonicalize(&next)?;
                            if !canon_next.starts_with(&canon_root) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "target parent escapes writable root",
                                ));
                            }
                            canon_parent = canon_next;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound && create_parents => {
                            match std::fs::create_dir(&next) {
                                Ok(()) => {}
                                Err(ce) if ce.kind() == std::io::ErrorKind::AlreadyExists => {}
                                Err(ce) => return Err(ce),
                            }
                            let meta = std::fs::symlink_metadata(&next)?;
                            if meta.file_type().is_symlink() || !meta.is_dir() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "refusing to traverse symlink or non-directory parent",
                                ));
                            }
                            let canon_next = std::fs::canonicalize(&next)?;
                            if !canon_next.starts_with(&canon_root) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "target parent escapes writable root",
                                ));
                            }
                            canon_parent = canon_next;
                        }
                        Err(e) => return Err(e),
                    }
                }
                std::path::Component::CurDir => {}
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "invalid parent path component",
                    ));
                }
            }
        }
    }
    let final_path = canon_parent.join(file_name);
    // Reject symlink or non-regular targets before writing, and capture existing permissions
    // so read-only Windows files can be atomically replaced without losing attributes.
    let existing_perms = match std::fs::symlink_metadata(&final_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing to overwrite symlink target",
                ));
            }
            if !meta.file_type().is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing to overwrite non-regular file target",
                ));
            }
            Some(meta.permissions())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let mut rand_bytes = [0u8; 8];
    let _ = getrandom::fill(&mut rand_bytes);
    let tmp_name = format!(
        ".entropy-tmp-{}-{}.tmp",
        std::process::id(),
        hex::encode(rand_bytes)
    );
    let tmp_path = canon_parent.join(tmp_name);
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(f);
    #[cfg(windows)]
    #[allow(clippy::permissions_set_readonly_false)]
    if let Some(perms) = existing_perms.as_ref()
        && perms.readonly()
    {
        let mut writable = perms.clone();
        writable.set_readonly(false);
        let _ = std::fs::set_permissions(&final_path, writable);
    }
    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        #[cfg(windows)]
        if let Some(perms) = existing_perms.as_ref()
            && perms.readonly()
        {
            let _ = std::fs::set_permissions(&final_path, perms.clone());
        }
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Some(perms) = existing_perms {
        let _ = std::fs::set_permissions(&final_path, perms);
    }
    Ok(())
}

/// Safely reads an already-contained regular workspace file (from `walk_files_in_workspace` or
/// `resolver.resolve`) into a reusable `scratch` buffer using `O_NOFOLLOW | O_NONBLOCK` +
/// regular-file check (preventing leaf symlink TOCTOU escapes and FIFO hangs), capped at
/// `max_bytes`, without repeating `std::fs::canonicalize` per file.
pub(super) fn read_bounded_contained_file_into(
    path: &Path,
    allowed_roots: &[PathBuf],
    max_bytes: u64,
    scratch: &mut Vec<u8>,
) -> bool {
    use std::io::Read as _;

    scratch.clear();
    if scratch.capacity() > 256 * 1024 {
        scratch.shrink_to(64 * 1024);
    }
    if !allowed_roots.iter().any(|r| path.starts_with(r)) {
        return false;
    }
    let Ok((file, meta)) = crate::fs_util::open_regular_file_nonblocking_with_meta(path, true)
    else {
        return false;
    };
    if meta.len() > max_bytes {
        return false;
    }
    let hint = (meta.len() as usize).min(max_bytes as usize);
    if scratch.capacity() < hint {
        scratch.reserve(hint - scratch.len());
    }
    if file.take(max_bytes + 1).read_to_end(scratch).is_err() {
        scratch.clear();
        return false;
    }
    if (scratch.len() as u64) > max_bytes {
        scratch.clear();
        return false;
    }
    true
}

/// `path` with symlinks resolved: its nearest existing ancestor resolved, the rest added.
/// Dangling symlinks are followed iteratively so a link inside the project cannot point
/// outside it; symlink loops and unresolved `..` climbs return `None`.
fn real_path(path: &Path) -> Option<PathBuf> {
    crate::fs_util::resolve_real_path(path)
}
