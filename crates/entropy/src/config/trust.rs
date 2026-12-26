use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use super::EntropyConfig;

fn default_trust_version() -> u32 {
    1
}

/// Computes the lowercase hex SHA-256 digest of `bytes` (used to pin trusted `.entropy/config.toml` contents).
pub fn config_sha256_hex(bytes: &[u8]) -> String {
    hex::encode(crate::mcp::oauth::sha256(bytes))
}

/// Canonicalizes `workspace_root` into a stable allowlist key for [`WorkspaceTrustStore`].
fn canonical_workspace_key(workspace_root: &Path) -> String {
    std::fs::canonicalize(workspace_root)
        .unwrap_or_else(|_| workspace_root.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// One persisted workspace trust record in `~/.config/entropy/trusted-workspaces.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedWorkspaceEntry {
    /// Lowercase hex SHA-256 digest of `<workspace>/.entropy/config.toml` when approved.
    pub config_sha256: String,
    /// Unix timestamp (seconds) when trust was recorded.
    #[serde(default)]
    pub trusted_at: u64,
}

/// Persisted allowlist of trusted workspace `.entropy/config.toml` files
/// (`~/.config/entropy/trusted-workspaces.json`), keyed by canonical workspace path and pinned
/// to the exact SHA-256 digest of `.entropy/config.toml` so subsequent repo edits automatically
/// require re-approval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceTrustStore {
    #[serde(default = "default_trust_version")]
    pub version: u32,
    #[serde(default)]
    pub workspaces: BTreeMap<String, TrustedWorkspaceEntry>,
}

impl Default for WorkspaceTrustStore {
    fn default() -> Self {
        Self {
            version: default_trust_version(),
            workspaces: BTreeMap::new(),
        }
    }
}

impl WorkspaceTrustStore {
    /// Returns the default allowlist path (`~/.config/entropy/trusted-workspaces.json`).
    pub fn default_path() -> Option<PathBuf> {
        directories::BaseDirs::new().map(|b| {
            b.home_dir()
                .join(".config")
                .join("entropy")
                .join("trusted-workspaces.json")
        })
    }

    /// Loads a trust allowlist from disk, returning an empty store if missing or unreadable.
    pub fn load(path: &Path) -> Self {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to read trusted-workspaces.json; failing closed with empty allowlist"
                );
                return Self::default();
            }
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to parse trusted-workspaces.json; failing closed with empty allowlist"
                );
                Self::default()
            }
        }
    }

    /// Atomically writes the allowlist to `path` with owner-only (`0600`) permissions on Unix
    /// (ensuring the parent directory has `0700` permissions on Unix).
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let content =
            serde_json::to_string_pretty(self).context("serializing trusted-workspaces.json")?;
        crate::fs_util::atomic_write_private(path, content.as_bytes())
            .with_context(|| format!("saving {}", path.display()))
    }

    /// Returns `true` iff `workspace_root` is present and its stored digest matches `config_sha256`.
    pub fn is_trusted(&self, workspace_root: &Path, config_sha256: &str) -> bool {
        let key = canonical_workspace_key(workspace_root);
        self.workspaces
            .get(&key)
            .is_some_and(|entry| entry.config_sha256 == config_sha256)
    }

    /// Returns `true` if `workspace_root` has any stored trust entry (even for a stale hash).
    pub fn has_workspace_entry(&self, workspace_root: &Path) -> bool {
        let key = canonical_workspace_key(workspace_root);
        self.workspaces.contains_key(&key)
    }

    /// Records trust for `workspace_root` pinned to `config_sha256`.
    pub fn trust(&mut self, workspace_root: &Path, config_sha256: impl Into<String>) {
        let key = canonical_workspace_key(workspace_root);
        let trusted_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.workspaces.insert(
            key,
            TrustedWorkspaceEntry {
                config_sha256: config_sha256.into(),
                trusted_at,
            },
        );
    }

    /// Removes trust for `workspace_root`. Returns `true` if an entry was removed.
    pub fn revoke(&mut self, workspace_root: &Path) -> bool {
        let key = canonical_workspace_key(workspace_root);
        self.workspaces.remove(&key).is_some()
    }

    /// Loads `path` strictly, returning `Ok(Self::default())` only when the file does not exist
    /// so a corrupt/unreadable trust store is never silently overwritten on save.
    fn load_strict(path: &Path) -> anyhow::Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str::<Self>(&raw)
                .with_context(|| format!("parsing existing trust store {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading trust store {}", path.display())),
        }
    }

    /// Acquires an exclusive advisory lock on a sibling `.lock` file so concurrent sessions
    /// performing read-modify-write updates do not lose trust entries.
    fn lock_store(path: &Path) -> anyhow::Result<std::fs::File> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            crate::fs_util::create_private_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut lock_os = path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let lock_file = opts
            .open(&lock_path)
            .with_context(|| format!("opening trust store lock {}", lock_path.display()))?;
        crate::fs_util::lock_file_exclusive_with_timeout(
            &lock_file,
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(10),
        )
        .with_context(|| format!("locking trust store {}", lock_path.display()))?;
        Ok(lock_file)
    }

    /// Loads `path`, records trust for `(workspace_root, config_sha256)`, and saves atomically.
    pub fn trust_and_save(
        path: &Path,
        workspace_root: &Path,
        config_sha256: impl Into<String>,
    ) -> anyhow::Result<()> {
        let _lock = Self::lock_store(path)?;
        let mut store = Self::load_strict(path)?;
        store.trust(workspace_root, config_sha256);
        store.save(path)
    }

    /// Loads `path`, revokes trust for `workspace_root`, and saves if an entry was removed.
    pub fn revoke_and_save(path: &Path, workspace_root: &Path) -> anyhow::Result<bool> {
        let _lock = Self::lock_store(path)?;
        let mut store = Self::load_strict(path)?;
        let removed = store.revoke(workspace_root);
        if removed {
            store.save(path)?;
        }
        Ok(removed)
    }
}

const MAX_PROJECT_CONFIG_BYTES: usize = 1024 * 1024;

/// Verifies that `<root>/.entropy/config.toml` exists without traversing symlinks on `.entropy`
/// or `config.toml` and resolves canonically inside `<root>`.
#[cfg(not(unix))]
fn project_config_is_contained(root: &Path, proj_path: &Path) -> bool {
    let entropy_dir = root.join(".entropy");
    let Ok(dir_meta) = std::fs::symlink_metadata(&entropy_dir) else {
        return false;
    };
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return false;
    }
    let Ok(file_meta) = std::fs::symlink_metadata(proj_path) else {
        return false;
    };
    if file_meta.file_type().is_symlink() || !file_meta.is_file() {
        return false;
    }
    let (Ok(root_canon), Ok(proj_canon)) =
        (std::fs::canonicalize(root), std::fs::canonicalize(proj_path))
    else {
        return false;
    };
    proj_canon.starts_with(&root_canon)
}

/// Safely reads an untrusted project `<root>/.entropy/config.toml` without following symlinks on
/// `.entropy` or `config.toml`, without `.entropy` directory-swap TOCTOU (via `open` + `openat`
/// on Unix), without blocking on FIFOs (`O_NONBLOCK` + `fstat` + clearing `O_NONBLOCK`), and
/// capped at 1 MiB. Returns `Ok(None)` when `.entropy` or `config.toml` does not exist.
#[cfg(unix)]
pub(super) fn read_bounded_project_config(root: &Path) -> std::io::Result<Option<Vec<u8>>> {
    use std::ffi::CString;
    use std::io::Read as _;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;

    let entropy_dir = root.join(".entropy");
    let c_dir = CString::new(entropy_dir.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "workspace path contains NUL byte",
        )
    })?;
    // SAFETY: `c_dir` is a valid NUL-terminated path string.
    let dir_fd = unsafe {
        libc::open(
            c_dir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if dir_fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
        return Err(err);
    }
    // SAFETY: `dir_fd` is a valid freshly opened directory file descriptor.
    let dir_fd = unsafe { OwnedFd::from_raw_fd(dir_fd) };

    // SAFETY: `dir_fd` is an open directory descriptor and `"config.toml"` is NUL-terminated.
    let file_fd = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            c"config.toml".as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if file_fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
        return Err(err);
    }
    // SAFETY: `file_fd` is a valid freshly opened file descriptor.
    let file = unsafe { std::fs::File::from_raw_fd(file_fd) };

    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "project config is not a regular file",
        ));
    }

    let raw_fd = file.as_raw_fd();
    // SAFETY: `raw_fd` is a live open descriptor owned by `file`.
    let flags = unsafe { libc::fcntl(raw_fd, libc::F_GETFL) };
    if flags >= 0 && (flags & libc::O_NONBLOCK) != 0 {
        // SAFETY: clearing `O_NONBLOCK` on a verified regular-file descriptor is valid.
        unsafe {
            let _ = libc::fcntl(raw_fd, libc::F_SETFL, flags & !libc::O_NONBLOCK);
        }
    }

    if meta.len() > MAX_PROJECT_CONFIG_BYTES as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "project config exceeds 1 MiB limit",
        ));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_PROJECT_CONFIG_BYTES));
    file.take((MAX_PROJECT_CONFIG_BYTES as u64) + 1)
        .read_to_end(&mut buf)?;
    if buf.len() > MAX_PROJECT_CONFIG_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "project config exceeds 1 MiB limit",
        ));
    }
    Ok(Some(buf))
}

#[cfg(not(unix))]
pub(super) fn read_bounded_project_config(root: &Path) -> std::io::Result<Option<Vec<u8>>> {
    let proj_path = EntropyConfig::project_path(root);
    if !project_config_is_contained(root, &proj_path) {
        return Ok(None);
    }
    match crate::fs_util::read_bounded_utf8(&proj_path, MAX_PROJECT_CONFIG_BYTES, true) {
        Ok(raw) => Ok(Some(raw.into_bytes())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

/// Separation of a project `.entropy/config.toml` into safe display/UX preferences vs.
/// executable or security-sensitive settings requiring explicit workspace trust.
#[derive(Debug, Clone)]
pub struct ProjectConfigSplit {
    /// Subset of project config safe to apply even in untrusted repositories.
    pub safe: EntropyConfig,
    /// Human-readable descriptions of every sensitive/executable field found in the project config.
    pub sensitive_items: Vec<String>,
}

impl ProjectConfigSplit {
    pub fn has_sensitive(&self) -> bool {
        !self.sensitive_items.is_empty()
    }
}

/// Sentinel digest stored in [`WorkspaceTrustStore`] when a user explicitly trusts a workspace
/// that has no sensitive `.entropy/config.toml` fields (enabling `post_edit_check = "auto"`,
/// `.entropy/SYSTEM.md`, project skill overrides, and trusted build/test verification prefixes).
/// If sensitive `.entropy/config.toml` fields are added later, their real SHA-256 will not match
/// this sentinel and will fail closed until explicitly re-approved.
pub const WORKSPACE_GENERAL_TRUST_DIGEST: &str = "workspace-trusted-no-sensitive-config";

/// Result of evaluating workspace trust for `<workspace>/.entropy/config.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceTrustStatus {
    /// No `<workspace>/.entropy/config.toml` exists (or it failed to parse).
    NoProjectConfig,
    /// Project config exists and contains only safe display/UX preferences (no prompt required).
    SafeOnly,
    /// Project config contains sensitive settings and was explicitly trusted (allowlist or CLI flag).
    Trusted {
        config_path: PathBuf,
        config_sha256: String,
    },
    /// Project config contains sensitive settings and is NOT trusted; sensitive fields were withheld.
    Untrusted {
        config_path: PathBuf,
        config_sha256: String,
        sensitive_items: Vec<String>,
        /// True when the workspace was previously trusted, but `.entropy/config.toml` changed.
        changed_since_trusted: bool,
    },
}

impl WorkspaceTrustStatus {
    pub fn is_untrusted(&self) -> bool {
        matches!(self, Self::Untrusted { .. })
    }
}
