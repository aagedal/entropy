//! Optional built-in OS sandbox [`CommandRunner`] for standalone CLI/TUI sessions.
//!
//! Uses native OS primitives with zero extra runtime dependencies:
//! - **macOS**: `/usr/bin/sandbox-exec` (Seatbelt SBPL profile) — restricts file writes strictly
//!   to the workspace and temp space, hides sensitive credential paths (`~/.ssh`, `~/.aws`,
//!   `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.config/gh`), and optionally denies outbound network.
//! - **Linux**: `bwrap` (Bubblewrap) — read-only root bind with writable workspace + tmpfs `/tmp`,
//!   masked credential directories, and optional `--unshare-net` — with an automatic native
//!   **Landlock LSM** fallback (Linux >= 5.13; ABI v4+ / 6.7+ also restricts TCP networking) when
//!   `bwrap` or unprivileged user namespaces are unavailable.
//!
//! Zero prompt/token overhead: only replaces the shell runner behind `bash` and custom tools.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::tools::{CommandOutput, CommandRunner, OutputCallback, run_process_streaming};

/// Built-in OS sandboxing policy for shell execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// Run commands directly on the host shell (default for backwards compatibility).
    #[default]
    Off,
    /// Confine writes to workspace + temp, hide sensitive credential files, block outbound network.
    Workspace,
    /// Confine writes to workspace + temp, hide sensitive credential files, allow outbound network.
    WorkspaceNet,
}

impl SandboxMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "disabled" => Some(Self::Off),
            "workspace" | "on" | "true" | "strict" | "offline" => Some(Self::Workspace),
            "workspace-net" | "net" | "network" => Some(Self::WorkspaceNet),
            _ => None,
        }
    }

    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }

    pub fn allows_network(self) -> bool {
        matches!(self, Self::Off | Self::WorkspaceNet)
    }

    pub fn config_value(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Workspace => "workspace",
            Self::WorkspaceNet => "workspace-net",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Workspace => "sandbox",
            Self::WorkspaceNet => "sandbox:net",
        }
    }
}

/// Sensitive user credential paths hidden from sandboxed shell commands.
const SENSITIVE_HOME_RELPATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".azure",
    ".gnupg",
    ".kube",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".vault-token",
    ".config/entropy",
    ".config/gh",
    ".config/gcloud",
    ".docker",
    ".local/share/keyrings",
    "Library/Keychains",
];

/// Credential files inside otherwise-writable cache directories (denied in Seatbelt without
/// rejecting `~/.cargo` as an `extra_writable` cache root).
const SENSITIVE_CACHE_CREDENTIAL_RELPATHS: &[&str] = &[
    ".cargo/credentials",
    ".cargo/credentials.toml",
];

/// Linux OS sandbox backend selected automatically at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxSandboxBackend {
    /// Bubblewrap (`bwrap`) mount/PID/network namespace sandbox (preferred when usable).
    Bubblewrap,
    /// Native Linux kernel Landlock LSM fallback (requires kernel >= 5.13; ABI v4+ / 6.7+
    /// also enforces TCP network blocking).
    Landlock { abi_version: u32 },
}

/// Filesystem & network allow-list policy enforced by the Linux Landlock fallback sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandlockPolicy {
    /// Paths allowed read + execute (never writable). Excludes sensitive credential targets.
    pub read_only_paths: Vec<PathBuf>,
    /// Directories allowed `LANDLOCK_ACCESS_FS_READ_DIR` only (never file read, execute, or
    /// write). Used for carved non-sensitive workspace ancestor directories when `path_rules`
    /// split the workspace into per-entry rules, so directory enumeration (`ls`, `git status`,
    /// `rg .`, `fd`) still succeeds while hidden files remain unreadable (`EACCES`). Because
    /// Landlock `PATH_BENEATH` rules inherit downward, hidden filenames remain listable via
    /// `readdir` even though `open()` is denied; Bubblewrap (`bwrap`) is preferred on Linux for
    /// full mount-based hiding.
    pub read_dir_only_paths: Vec<PathBuf>,
    /// Paths allowed read + write + execute (workspace, temp dirs, approved caches, `/dev/null`).
    pub read_write_paths: Vec<PathBuf>,
    /// Whether TCP bind/connect should be blocked (enforced on Landlock ABI >= 4).
    pub block_tcp_network: bool,
}

/// RAII guard for a [`SandboxedShellRunner`]'s per-session temporary directory.
///
/// Wrapped in an `Arc` and shared with any backgrounded child processes spawned by the runner
/// (via [`CommandRunner::background_keepalive`]) so `$TMPDIR` is not deleted while background
/// commands are still running after the originating turn drops its runner.
#[cfg(any(target_os = "macos", target_os = "linux"))]
struct SessionTempDirGuard(PathBuf);

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl Drop for SessionTempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// OS-sandboxed shell [`CommandRunner`] (macOS Seatbelt / Linux Bubblewrap + Landlock fallback).
pub struct SandboxedShellRunner {
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    cwd: PathBuf,
    mode: SandboxMode,
    extra_writable_paths: Vec<PathBuf>,
    extra_stripped_env: Vec<String>,
    path_rules: crate::path_rules::PathBoundaryRules,
    home_dir: Option<PathBuf>,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    session_temp_dir: std::sync::Arc<SessionTempDirGuard>,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    cached_sensitive_targets: std::sync::OnceLock<Vec<PathBuf>>,
    #[cfg(target_os = "linux")]
    cached_home_sensitive_ctx: std::sync::OnceLock<Option<HomeSensitiveContext>>,
    #[cfg(target_os = "macos")]
    cached_sbpl_profile: std::sync::OnceLock<(PathBuf, String)>,
    #[cfg(target_os = "linux")]
    cached_landlock: std::sync::OnceLock<(PathBuf, u32, std::sync::Arc<landlock::PreparedLandlock>)>,
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    shell_program: String,
    shell_label: String,
}

impl SandboxedShellRunner {
    pub fn new(cwd: impl Into<PathBuf>, mode: SandboxMode) -> Self {
        let raw_cwd = cwd.into();
        let cwd = std::fs::canonicalize(&raw_cwd).unwrap_or(raw_cwd);

        #[cfg(target_os = "macos")]
        let (shell_program, shell_label) = {
            let prog = if Path::new("/bin/zsh").is_file() {
                "/bin/zsh".to_string()
            } else {
                "/bin/sh".to_string()
            };
            let suffix = if mode.allows_network() {
                "Seatbelt sandbox, net"
            } else {
                "Seatbelt sandbox, offline"
            };
            let base = Path::new(&prog)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("sh")
                .to_string();
            let label = format!("{base} ({suffix})");
            (prog, label)
        };

        #[cfg(target_os = "linux")]
        let (shell_program, shell_label) = {
            let prog = if Path::new("/bin/bash").is_file() {
                "/bin/bash".to_string()
            } else {
                "/bin/sh".to_string()
            };
            let suffix = match detect_linux_backend() {
                Some(LinuxSandboxBackend::Bubblewrap) | None => {
                    if mode.allows_network() {
                        "bwrap sandbox, net".to_string()
                    } else {
                        "bwrap sandbox, offline".to_string()
                    }
                }
                Some(LinuxSandboxBackend::Landlock { abi_version }) => {
                    if mode.allows_network() {
                        format!("Landlock v{abi_version} sandbox, net")
                    } else if abi_version >= 4 {
                        format!("Landlock v{abi_version} sandbox, tcp-blocked")
                    } else {
                        format!("Landlock v{abi_version} sandbox, fs-only")
                    }
                }
            };
            (prog, format!("sh ({suffix})"))
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let (shell_program, shell_label) = ("sh".to_string(), "unsupported sandbox".to_string());

        #[cfg(any(target_os = "macos", target_os = "linux"))]
        let session_temp_dir = std::sync::Arc::new(SessionTempDirGuard({
            let mut rand_bytes = [0u8; 8];
            if getrandom::fill(&mut rand_bytes).is_err() {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0u64, |d| d.as_nanos() as u64);
                rand_bytes = nanos.to_le_bytes();
            }
            std::env::temp_dir().join(format!(
                "entropy-sb-{}-{}",
                std::process::id(),
                hex::encode(rand_bytes)
            ))
        }));

        let home_dir = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());

        Self {
            cwd,
            mode,
            extra_writable_paths: Vec::new(),
            extra_stripped_env: Vec::new(),
            path_rules: crate::path_rules::PathBoundaryRules::default(),
            home_dir,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            session_temp_dir,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            cached_sensitive_targets: std::sync::OnceLock::new(),
            #[cfg(target_os = "linux")]
            cached_home_sensitive_ctx: std::sync::OnceLock::new(),
            #[cfg(target_os = "macos")]
            cached_sbpl_profile: std::sync::OnceLock::new(),
            #[cfg(target_os = "linux")]
            cached_landlock: std::sync::OnceLock::new(),
            shell_program,
            shell_label,
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn sensitive_targets_cached(&self) -> &[PathBuf] {
        self.cached_sensitive_targets
            .get_or_init(|| sensitive_targets(self.home_dir.as_deref(), Some(&self.cwd)))
    }

    #[cfg(target_os = "linux")]
    fn home_sensitive_ctx_cached(&self) -> Option<&HomeSensitiveContext> {
        self.cached_home_sensitive_ctx
            .get_or_init(|| {
                self.home_dir
                    .as_deref()
                    .map(|home| HomeSensitiveContext::new(home, Some(&self.cwd)))
            })
            .as_ref()
    }

    #[cfg(target_os = "linux")]
    fn prepared_landlock_for_temp(
        &self,
        tmpdir: &Path,
        abi_version: u32,
    ) -> Result<std::sync::Arc<landlock::PreparedLandlock>, String> {
        // Only cache the compiled Landlock ruleset when no dynamic path_rules are configured and
        // the workspace root itself is granted blanket RW (not carved per-child). Carved rulesets
        // enumerate currently existing entries, so caching them would block newly created files
        // and fail to carve newly created hidden/write-protected targets.
        let allow_cache = self.path_rules.is_empty();
        if allow_cache
            && let Some((cached_tmp, cached_abi, cached)) = self.cached_landlock.get()
            && cached_tmp == tmpdir
            && *cached_abi == abi_version
        {
            return Ok(std::sync::Arc::clone(cached));
        }
        let policy = build_linux_landlock_policy_with_rules_checked(
            &self.cwd,
            self.home_dir.as_deref(),
            tmpdir,
            self.mode.allows_network(),
            &self.extra_writable_paths,
            &self.path_rules,
        )?;
        let ws_uncarved = policy.read_write_paths.contains(&self.cwd);
        let mut required_paths = vec![tmpdir.to_path_buf()];
        if ws_uncarved {
            required_paths.push(self.cwd.clone());
        }
        let prepared = std::sync::Arc::new(landlock::PreparedLandlock::from_policy_with_required(
            &policy,
            abi_version,
            &required_paths,
        )?);
        if allow_cache && ws_uncarved {
            let _ = self.cached_landlock.set((
                tmpdir.to_path_buf(),
                abi_version,
                std::sync::Arc::clone(&prepared),
            ));
        }
        Ok(prepared)
    }

    #[cfg(target_os = "macos")]
    fn seatbelt_profile_for_temp(
        &self,
        tmpdir: &Path,
    ) -> Result<std::borrow::Cow<'_, str>, String> {
        // When workspace `path_rules` are active, ancestor `file-write-unlink` protections and
        // external symlink denies reflect live workspace entries, so rebuild per command instead
        // of reusing a stale cached SBPL profile.
        if !self.path_rules.is_empty() {
            return build_macos_seatbelt_profile_inner(
                &self.cwd,
                self.home_dir.as_deref(),
                tmpdir,
                self.mode.allows_network(),
                &self.extra_writable_paths,
                self.sensitive_targets_cached(),
                &self.path_rules,
            )
            .map(std::borrow::Cow::Owned);
        }
        let (cached_tmp, cached_profile) = self.cached_sbpl_profile.get_or_init(|| {
            let profile = build_macos_seatbelt_profile_inner(
                &self.cwd,
                self.home_dir.as_deref(),
                tmpdir,
                self.mode.allows_network(),
                &self.extra_writable_paths,
                self.sensitive_targets_cached(),
                &self.path_rules,
            )
            .expect("empty path_rules cannot trigger scan truncation");
            (tmpdir.to_path_buf(), profile)
        });
        if cached_tmp == tmpdir {
            Ok(std::borrow::Cow::Borrowed(cached_profile.as_str()))
        } else {
            build_macos_seatbelt_profile_inner(
                &self.cwd,
                self.home_dir.as_deref(),
                tmpdir,
                self.mode.allows_network(),
                &self.extra_writable_paths,
                self.sensitive_targets_cached(),
                &self.path_rules,
            )
            .map(std::borrow::Cow::Owned)
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn ensure_session_temp_dir(&self) -> Result<PathBuf, String> {
        let dir_path = &self.session_temp_dir.0;
        let validate_existing = |meta: &std::fs::Metadata| -> Result<(), String> {
            if !meta.is_dir() || meta.file_type().is_symlink() {
                return Err(format!(
                    "sandbox temp path `{}` is not a regular directory",
                    dir_path.display()
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                // SAFETY: `geteuid()` has no preconditions and always succeeds.
                let euid = unsafe { libc::geteuid() };
                if meta.uid() != euid {
                    return Err(format!(
                        "sandbox temp path `{}` is not owned by the current user",
                        dir_path.display()
                    ));
                }
            }
            Ok(())
        };
        match std::fs::symlink_metadata(dir_path) {
            Ok(meta) => validate_existing(&meta)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut builder = std::fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt as _;
                    builder.mode(0o700);
                }
                match builder.create(dir_path) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                        let meta = std::fs::symlink_metadata(dir_path)
                            .map_err(|e| format!("failed to inspect sandbox temp dir: {e}"))?;
                        validate_existing(&meta)?;
                    }
                    Err(err) => return Err(format!("failed to create sandbox temp dir: {err}")),
                }
            }
            Err(e) => return Err(format!("failed to inspect sandbox temp dir: {e}")),
        }
        Ok(std::fs::canonicalize(dir_path).unwrap_or_else(|_| dir_path.clone()))
    }

    /// Grants write access to additional cache/build paths (e.g. `~/.cargo`, `~/.npm`) inside
    /// the OS sandbox. Sensitive credential directories (`~/.ssh`, `~/.aws`, etc.) are always rejected.
    pub fn with_extra_writable_paths(mut self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        let home = self.home_dir.as_deref();
        let mut changed = false;
        for raw in paths {
            let canon = std::fs::canonicalize(&raw).unwrap_or(raw);
            if is_sensitive_path(&canon, home) {
                tracing::warn!(
                    path = %canon.display(),
                    "ignoring sensitive path configured in sandbox extra writable paths"
                );
                continue;
            }
            if !self.extra_writable_paths.contains(&canon) {
                self.extra_writable_paths.push(canon);
                changed = true;
            }
        }
        #[cfg(target_os = "macos")]
        if changed {
            self.cached_sbpl_profile = std::sync::OnceLock::new();
        }
        #[cfg(target_os = "linux")]
        if changed {
            self.cached_landlock = std::sync::OnceLock::new();
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let _ = changed;
        self
    }

    /// Configures workspace path boundaries (`hidden_paths` and `write_protected_paths`) enforced
    /// inside the OS sandbox (Seatbelt SBPL on macOS, Bubblewrap and Landlock on Linux).
    pub fn with_path_rules(mut self, rules: crate::path_rules::PathBoundaryRules) -> Self {
        self.path_rules = rules;
        #[cfg(target_os = "macos")]
        {
            self.cached_sbpl_profile = std::sync::OnceLock::new();
        }
        #[cfg(target_os = "linux")]
        {
            self.cached_landlock = std::sync::OnceLock::new();
        }
        self
    }

    /// Configures additional custom environment variable names to strip from sandboxed children.
    pub fn with_stripped_env(mut self, vars: impl IntoIterator<Item = String>) -> Self {
        for var in vars {
            let trimmed = var.trim();
            if !trimmed.is_empty() && !self.extra_stripped_env.iter().any(|v| v == trimmed) {
                self.extra_stripped_env.push(trimmed.to_string());
            }
        }
        self
    }

    /// Checks whether the host OS has a usable sandbox backend available.
    pub fn check_available() -> Result<(), String> {
        Self::check_available_for_mode(SandboxMode::WorkspaceNet)
    }

    /// Checks whether the host OS has a usable sandbox backend for the requested [`SandboxMode`].
    pub fn check_available_for_mode(mode: SandboxMode) -> Result<(), String> {
        if !mode.is_enabled() {
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            if Path::new("/usr/bin/sandbox-exec").is_file() {
                Ok(())
            } else {
                Err("macOS `/usr/bin/sandbox-exec` not found.".into())
            }
        }
        #[cfg(target_os = "linux")]
        {
            match detect_linux_backend() {
                Some(LinuxSandboxBackend::Bubblewrap) => Ok(()),
                Some(LinuxSandboxBackend::Landlock { abi_version }) => {
                    if !mode.allows_network() && abi_version < 4 {
                        Err(format!(
                            "Linux Landlock ABI v{abi_version} (kernel < 6.7) cannot block outbound network for `--sandbox workspace`; install `bubblewrap` (`bwrap`) or use `--sandbox workspace-net`."
                        ))
                    } else {
                        Ok(())
                    }
                }
                None => Err(
                    "Linux OS sandbox requires Bubblewrap (`bwrap` with user namespaces) or kernel Landlock LSM (Linux >= 5.13). Install `bubblewrap` or run with `--sandbox off`."
                        .into(),
                ),
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Err("Built-in OS sandbox is currently supported on macOS (Seatbelt) and Linux (Bubblewrap / Landlock).".into())
        }
    }

    /// Returns the active Linux sandbox backend (`Bubblewrap` or `Landlock`), or `None` on
    /// non-Linux platforms or unsupported kernels.
    pub fn linux_backend() -> Option<LinuxSandboxBackend> {
        #[cfg(target_os = "linux")]
        {
            detect_linux_backend()
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub fn mode(&self) -> SandboxMode {
        self.mode
    }

    pub fn shell_label(&self) -> &str {
        &self.shell_label
    }
}

impl CommandRunner for SandboxedShellRunner {
    fn shell_description(&self) -> &str {
        &self.shell_label
    }

    fn is_sandboxed(&self) -> bool {
        true
    }

    fn background_keepalive(&self) -> Option<Box<dyn Send + 'static>> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            Some(Box::new(std::sync::Arc::clone(&self.session_temp_dir)))
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    fn for_worktree(&self, worktree_root: &Path) -> Option<std::sync::Arc<dyn CommandRunner>> {
        Some(std::sync::Arc::new(
            SandboxedShellRunner::new(worktree_root, self.mode)
                .with_extra_writable_paths(self.extra_writable_paths.clone())
                .with_stripped_env(self.extra_stripped_env.clone())
                .with_path_rules(self.path_rules.clone()),
        ))
    }

    fn writable_temp_dir(&self) -> Option<PathBuf> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            match self.ensure_session_temp_dir() {
                Ok(dir) => Some(dir),
                Err(err) => {
                    tracing::warn!(
                        path = %self.session_temp_dir.0.display(),
                        error = %err,
                        "failed to prepare sandbox session temp directory"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            None
        }
    }

    fn run(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        self.run_streaming(command, timeout, cancel, None)
    }

    fn run_streaming(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        let cmd_res = if tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
        {
            tokio::task::block_in_place(|| self.build_command(command))
        } else {
            self.build_command(command)
        };
        Box::pin(async move {
            let cmd = cmd_res?;
            run_process_streaming(cmd, timeout, cancel, on_output).await
        })
    }

    fn build_command(&self, command: &str) -> Result<std::process::Command, String> {
        Self::check_available_for_mode(self.mode)?;

        #[cfg(target_os = "macos")]
        {
            let tmpdir = self.ensure_session_temp_dir()?;
            let profile = self.seatbelt_profile_for_temp(&tmpdir)?;
            let mut c = std::process::Command::new("/usr/bin/sandbox-exec");
            c.args(["-p", profile.as_ref(), &self.shell_program, "-c", command]);
            c.current_dir(&self.cwd);
            c.env("TMPDIR", &tmpdir);
            scrub_sandbox_ipc_env(&mut c, &self.extra_stripped_env);
            crate::tools::apply_noninteractive_env(&mut c);
            use std::os::unix::process::CommandExt as _;
            // SAFETY: `detach_controlling_tty_in_child` only invokes async-signal-safe raw
            // syscalls (`setsid`, `open`, `ioctl`, `close`) with zero heap allocations.
            unsafe {
                c.pre_exec(|| {
                    detach_controlling_tty_in_child();
                    Ok(())
                });
            }
            Ok(c)
        }

        #[cfg(target_os = "linux")]
        {
            match detect_linux_backend() {
                Some(LinuxSandboxBackend::Bubblewrap) => {
                    let tmpdir = self.ensure_session_temp_dir()?;
                    let args = build_linux_bwrap_args_checked(
                        &self.cwd,
                        self.home_dir.as_deref(),
                        Some(&tmpdir),
                        &self.shell_program,
                        command,
                        self.mode.allows_network(),
                        &self.extra_writable_paths,
                        self.sensitive_targets_cached(),
                        self.home_sensitive_ctx_cached(),
                        &self.path_rules,
                    )?;
                    let bwrap_bin = cached_bwrap_path();
                    let mut c = std::process::Command::new(bwrap_bin);
                    c.args(args);
                    c.env("TMPDIR", &tmpdir);
                    scrub_sandbox_ipc_env(&mut c, &self.extra_stripped_env);
                    crate::tools::apply_noninteractive_env(&mut c);
                    Ok(c)
                }
                Some(LinuxSandboxBackend::Landlock { abi_version }) => {
                    if !self.mode.allows_network() && abi_version < 4 {
                        return Err(format!(
                            "Linux Landlock ABI v{abi_version} (kernel < 6.7) cannot block outbound network for `--sandbox workspace`; install `bubblewrap` (`bwrap`) or use `--sandbox workspace-net`."
                        ));
                    }
                    warn_landlock_limitations_once(
                        self.mode,
                        abi_version,
                        !self.path_rules.is_empty(),
                    );
                    let tmpdir = self.ensure_session_temp_dir()?;
                    let prepared = self.prepared_landlock_for_temp(&tmpdir, abi_version)?;
                    let mut c = std::process::Command::new(&self.shell_program);
                    c.args(["-c", command]);
                    c.current_dir(&self.cwd);
                    c.env("TMPDIR", &tmpdir);
                    scrub_sandbox_ipc_env(&mut c, &self.extra_stripped_env);
                    crate::tools::apply_noninteractive_env(&mut c);
                    use std::os::unix::process::CommandExt as _;
                    // SAFETY: `detach_controlling_tty_in_child` and `apply_in_child` only execute
                    // async-signal-safe raw syscalls (`setsid`, `open`, `ioctl`,
                    // `syscall(landlock_*)`, `close`, `prctl`) on pre-allocated buffers.
                    unsafe {
                        c.pre_exec(move || {
                            detach_controlling_tty_in_child();
                            prepared.apply_in_child()
                        });
                    }
                    Ok(c)
                }
                None => Err(
                    "Linux OS sandbox requires Bubblewrap (`bwrap`) or kernel Landlock LSM (Linux >= 5.13)."
                        .into(),
                ),
            }
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = command;
            Err("OS sandbox is not supported on this platform.".into())
        }
    }
}

/// Escapes a filesystem path for inclusion inside a Seatbelt SBPL string literal.
fn sbpl_escape(path: &Path) -> String {
    let raw = path.display().to_string();
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Formats a POSIX ERE string as a macOS Seatbelt `(regex ...)` operand.
///
/// Prefers Seatbelt's `#"..."` raw regex literal (which passes backslashes directly to the regex
/// engine so `\.` matches a literal dot) whenever the regex contains no `"`. Because macOS
/// `/usr/bin/sandbox-exec` does **not** recognize `\"` inside `#"..."` raw literals, any regex
/// containing `"` falls back to a standard SBPL `"..."` string literal with `\` and `"` escaped.
/// Control characters are always stripped.
fn sbpl_regex_expr(regex: &str) -> String {
    if !regex.contains('"') {
        let mut out = String::with_capacity(regex.len() + 3);
        out.push_str("#\"");
        for ch in regex.chars() {
            if !ch.is_control() {
                out.push(ch);
            }
        }
        out.push('"');
        out
    } else {
        let mut out = String::with_capacity(regex.len() + 8);
        out.push('"');
        for ch in regex.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                c if c.is_control() => {}
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }
}

/// Expands a configured `sandbox_writable_paths` entry (`~/...`, absolute, or workspace-relative).
pub fn expand_sandbox_path(raw: &str, workspace_root: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = if let Some(rest) = trimmed.strip_prefix("~/") {
        directories::BaseDirs::new()?.home_dir().join(rest)
    } else {
        let p = PathBuf::from(trimmed);
        if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        }
    };
    Some(std::fs::canonicalize(&path).unwrap_or(path))
}

fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    let mut has_root = false;
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => {
                has_root = true;
                out.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !has_root {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn resolve_best_effort(path: &Path) -> PathBuf {
    resolve_best_effort_depth(path, 0).unwrap_or_else(|| lexical_normalize(path))
}

/// Detaches the child process from any controlling terminal in `pre_exec` so sandboxed
/// commands cannot inject keystrokes (`TIOCSTI`) or access the host TTY.
///
/// Calls `setsid()` first. If the caller later sets `CommandExt::process_group(0)` (which
/// `std::process::Command` executes as `setpgid(0, 0)` before `pre_exec`), `setsid()` fails
/// with `EPERM` because the child is already a process-group leader; in that case we fall back
/// to `ioctl(TIOCNOTTY)` on `/dev/tty` (ignoring `ENXIO`/`ENOENT`/`EACCES` when no controlling
/// TTY is attached). Uses strictly async-signal-safe syscalls with zero heap allocations.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn detach_controlling_tty_in_child() {
    // SAFETY: `setsid` is async-signal-safe and takes no pointer arguments.
    if unsafe { libc::setsid() } != -1 {
        return;
    }
    const DEV_TTY: &[u8] = b"/dev/tty\0";
    // SAFETY: `DEV_TTY` is a static NUL-terminated C string; `open`, `ioctl`, and `close`
    // are async-signal-safe.
    let fd = unsafe {
        libc::open(
            DEV_TTY.as_ptr().cast::<libc::c_char>(),
            libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC,
        )
    };
    if fd >= 0 {
        // SAFETY: `fd` is an open descriptor on `/dev/tty`; `TIOCNOTTY` takes no extra args.
        unsafe {
            let _ = libc::ioctl(fd, libc::TIOCNOTTY);
            libc::close(fd);
        }
    }
}

#[cfg(target_os = "linux")]
fn warn_landlock_limitations_once(mode: SandboxMode, abi_version: u32, has_path_rules: bool) {
    use std::sync::OnceLock;
    if !mode.allows_network() {
        static WARNED_TCP_ONLY: OnceLock<()> = OnceLock::new();
        WARNED_TCP_ONLY.get_or_init(|| {
            tracing::warn!(
                abi_version,
                "Linux Landlock fallback restricts TCP bind/connect only (UDP/ICMP/raw sockets are not blocked without Bubblewrap `bwrap`)"
            );
        });
    }
    if abi_version < 6 {
        static WARNED_ABI_LT_6: OnceLock<()> = OnceLock::new();
        WARNED_ABI_LT_6.get_or_init(|| {
            tracing::warn!(
                abi_version,
                "Linux Landlock ABI v{abi_version} (< 6) does not scope abstract UNIX sockets or cross-sandbox signals; install Bubblewrap (`bwrap`) or upgrade to Linux >= 6.12 for stronger isolation"
            );
        });
    }
    if has_path_rules {
        static WARNED_PATH_RULES: OnceLock<()> = OnceLock::new();
        WARNED_PATH_RULES.get_or_init(|| {
            tracing::warn!(
                abi_version,
                "Linux Landlock fallback enforces `hidden_paths`/`write_protected_paths` on existing workspace entries via per-entry rules (carved ancestor dirs grant directory listing only: hidden files cannot be opened, but hidden filenames may appear in `readdir` and creating new top-level entries at carved roots is blocked); install Bubblewrap (`bwrap`) for full mount-based path masking"
            );
        });
    }
}

/// IPC, GUI, and terminal-control environment variables unconditionally stripped from
/// sandboxed child processes.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const SANDBOX_IPC_ENV_VARS: &[&str] = &[
    "SSH_AUTH_SOCK",
    "DOCKER_HOST",
    "GPG_AGENT_INFO",
    "DBUS_SESSION_BUS_ADDRESS",
    "TMUX",
    "OSC7577_TOKEN",
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "STY",
    "KITTY_LISTEN_ON",
    "WEZTERM_UNIX_SOCKET",
    "NVIM",
    "NVIM_LISTEN_ADDRESS",
    "SWAYSOCK",
    "I3SOCK",
    "HYPRLAND_INSTANCE_SIGNATURE",
];

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn is_sensitive_sandbox_env_var(key: &str) -> bool {
    const EXACT_EXTRA: &[&str] = &[
        "PGPASSWORD",
        "MYSQL_PWD",
        "DATABASE_URL",
        "REDIS_URL",
        "POSTGRES_URL",
        "MYSQL_URL",
        "AMQP_URL",
        "BROKER_URL",
        "MONGODB_URL",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AZURE_CLIENT_SECRET",
        "AZURE_STORAGE_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "KUBECONFIG",
        "NPM_CONFIG__AUTHTOKEN",
    ];
    const SUFFIXES: &[&str] = &[
        "_API_KEY",
        "_ACCESS_KEY",
        "_SECRET_KEY",
        "_PRIVATE_KEY",
        "_CLIENT_SECRET",
        "_SECRET",
        "_PASSWORD",
        "_PASSWD",
        "_TOKEN",
        "_URI",
        "_DSN",
    ];
    SANDBOX_IPC_ENV_VARS
        .iter()
        .chain(EXACT_EXTRA.iter())
        .any(|&v| key.eq_ignore_ascii_case(v))
        || crate::secrets::is_secret_env_name(key)
        || SUFFIXES
            .iter()
            .any(|&sfx| ends_with_ignore_ascii_case(key, sfx))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn scrub_sandbox_ipc_env(cmd: &mut std::process::Command, extra_stripped_env: &[String]) {
    for &var in SANDBOX_IPC_ENV_VARS {
        cmd.env_remove(var);
    }
    crate::secrets::strip_provider_env(cmd, extra_stripped_env);
    for (k, _) in std::env::vars_os() {
        if let Some(name) = k.to_str()
            && is_sensitive_sandbox_env_var(name)
        {
            cmd.env_remove(&k);
        }
    }
}

/// Top-level system/shared directories blocked by exact path (subdirectories such as
/// `/tmp/entropy-sb-...` or `/var/folders/...` remain permitted for dedicated temp/workspaces).
const SYSTEM_DENYLIST_EXACT: &[&str] = &[
    "/",
    "/tmp",
    "/private/tmp",
    "/var",
    "/private/var",
    "/var/tmp",
    "/private/var/tmp",
    "/private",
    "/Users",
    "/home",
    "/root",
];

/// System directories blocked both at the root and for all descendants.
const SYSTEM_DENYLIST_PREFIXES: &[&str] = &[
    "/etc",
    "/private/etc",
    "/usr",
    "/run",
    "/var/run",
    "/private/var/run",
    "/dev",
    "/proc",
    "/sys",
    "/System",
    "/Library",
    "/boot",
    "/sbin",
    "/bin",
    "/lib",
    "/lib64",
];

fn is_system_denylisted_path(raw: &Path, canon: &Path) -> bool {
    for p in [raw, canon] {
        if p.parent().is_none() {
            return true;
        }
        if SYSTEM_DENYLIST_EXACT
            .iter()
            .any(|exact| path_eq_fs(p, Path::new(exact)))
        {
            return true;
        }
        if SYSTEM_DENYLIST_PREFIXES
            .iter()
            .any(|prefix| path_starts_with_fs(p, Path::new(prefix)))
        {
            return true;
        }
    }
    false
}

fn is_shared_system_temp_dir(path: &Path) -> bool {
    let canon = resolve_best_effort(path);
    matches!(
        path.to_str(),
        Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
    ) || matches!(
        canon.to_str(),
        Some("/tmp" | "/private/tmp" | "/var/tmp" | "/private/var/tmp")
    )
}

fn is_safe_sandbox_temp_dir(temp_dir: &Path, home_dir: Option<&Path>) -> bool {
    let canon = resolve_best_effort(temp_dir);
    !is_system_denylisted_path(temp_dir, &canon) && !is_sensitive_path(temp_dir, home_dir)
}

fn resolve_best_effort_depth(path: &Path, depth: usize) -> Option<PathBuf> {
    if depth >= 8 {
        return None;
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    // Walk components left-to-right resolving symlinks as each existing prefix is encountered,
    // so `/tmp/link/../.ssh` follows `link` BEFORE applying `..` instead of collapsing lexically.
    let mut resolved = PathBuf::new();
    let mut has_root = false;
    let comps: Vec<std::path::Component<'_>> = path.components().collect();
    for (idx, comp) in comps.iter().enumerate() {
        match comp {
            std::path::Component::Prefix(p) => resolved.push(p.as_os_str()),
            std::path::Component::RootDir => {
                has_root = true;
                resolved.push(comp.as_os_str());
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(
                    resolved.components().next_back(),
                    Some(std::path::Component::Normal(_))
                ) {
                    resolved.pop();
                } else if !has_root {
                    resolved.push(comp.as_os_str());
                }
            }
            std::path::Component::Normal(name) => {
                resolved.push(name);
                if let Ok(meta) = std::fs::symlink_metadata(&resolved)
                    && meta.file_type().is_symlink()
                    && let Ok(target) = std::fs::read_link(&resolved)
                {
                    let mut next = if target.is_absolute() {
                        target
                    } else {
                        resolved
                            .parent()
                            .unwrap_or_else(|| Path::new("/"))
                            .join(target)
                    };
                    for rest in &comps[idx + 1..] {
                        next.push(rest.as_os_str());
                    }
                    return resolve_best_effort_depth(&next, depth + 1);
                }
            }
        }
    }
    if let Ok(canon) = std::fs::canonicalize(&resolved) {
        return Some(canon);
    }
    Some(lexical_normalize(&resolved))
}

/// Case-normalized equality helper for macOS/Windows case-insensitive filesystems.
fn path_eq_fs(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if cfg!(any(target_os = "macos", windows)) {
        let a_low = a.to_string_lossy().to_ascii_lowercase();
        let b_low = b.to_string_lossy().to_ascii_lowercase();
        return Path::new(&a_low) == Path::new(&b_low);
    }
    false
}

/// Case-normalized comparison helper for macOS/Windows case-insensitive filesystems so
/// non-existent paths like `~/.SSH` still match `~/.ssh`.
fn path_starts_with_fs(a: &Path, b: &Path) -> bool {
    if a.starts_with(b) {
        return true;
    }
    if cfg!(any(target_os = "macos", windows)) {
        let a_low = a.to_string_lossy().to_ascii_lowercase();
        let b_low = b.to_string_lossy().to_ascii_lowercase();
        return Path::new(&a_low).starts_with(Path::new(&b_low));
    }
    false
}

pub(crate) fn is_sensitive_path(path: &Path, home_dir: Option<&Path>) -> bool {
    // Fail closed if symlink resolution exceeds the depth limit (loop or deep chain).
    let Some(canon_path) = resolve_best_effort_depth(path, 0) else {
        return true;
    };
    // Reject filesystem root (e.g. `/`) and system directories unconditionally.
    if is_system_denylisted_path(path, &canon_path) {
        return true;
    }
    let Some(home) = home_dir else {
        return false;
    };
    let canon_home = resolve_best_effort(home);
    // Reject `$HOME` itself or any ancestor of `$HOME` (e.g. `/Users`, `/home`).
    if path_eq_fs(path, home)
        || path_eq_fs(&canon_path, &canon_home)
        || path_starts_with_fs(&canon_home, &canon_path)
    {
        return true;
    }
    for rel in SENSITIVE_HOME_RELPATHS {
        let target = home.join(rel);
        let canon_target = resolve_best_effort(&target);
        // Reject the sensitive path, anything inside it, AND any ancestor of a nested sensitive
        // path (such as `~/.config` which contains `~/.config/gh` and `~/.config/gcloud`).
        if path_starts_with_fs(path, &target)
            || path_starts_with_fs(&target, path)
            || path_starts_with_fs(&canon_path, &canon_target)
            || path_starts_with_fs(&canon_target, &canon_path)
        {
            return true;
        }
    }
    // Reject exact/subpath matches on cache credential files (e.g. `~/.cargo/credentials.toml`
    // and `$CARGO_HOME/credentials.toml`) without rejecting their parent cache dir (`~/.cargo` /
    // `$CARGO_HOME`), which callers may allow as writable while withholding credential children.
    for rel in SENSITIVE_CACHE_CREDENTIAL_RELPATHS {
        let target = home.join(rel);
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target) || path_starts_with_fs(&canon_path, &canon_target) {
            return true;
        }
    }
    for target in
        custom_cache_credential_targets_with_env(Some(home), None, |k| std::env::var(k).ok())
    {
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target) || path_starts_with_fs(&canon_path, &canon_target) {
            return true;
        }
    }
    // Reject custom credential paths redirected via env vars (`GNUPGHOME`, `XDG_CONFIG_HOME`, etc.).
    for target in custom_env_sensitive_targets_with_env(Some(home), None, |k| std::env::var(k).ok()) {
        let canon_target = resolve_best_effort(&target);
        if path_starts_with_fs(path, &target)
            || path_starts_with_fs(&target, path)
            || path_starts_with_fs(&canon_path, &canon_target)
            || path_starts_with_fs(&canon_target, &canon_path)
        {
            return true;
        }
    }
    false
}

/// Validates that a custom environment-redirected target path is safe to deny/mask (not a system
/// root, not `$HOME` or its ancestor, and not overlapping the workspace).
fn is_safe_custom_sensitive_target(
    raw: &Path,
    canon: &Path,
    home: Option<&Path>,
    canon_home: Option<&Path>,
    ws_pair: Option<(&Path, &Path)>,
) -> bool {
    for p in [raw, canon] {
        if p.parent().is_none() {
            return false;
        }
        if SYSTEM_DENYLIST_EXACT
            .iter()
            .chain(SYSTEM_DENYLIST_PREFIXES.iter())
            .any(|root| path_eq_fs(p, Path::new(root)))
        {
            return false;
        }
    }
    if let Some(h) = home
        && (path_eq_fs(raw, h)
            || canon_home
                .is_some_and(|ch| path_eq_fs(canon, ch) || path_starts_with_fs(ch, canon)))
    {
        return false;
    }
    if let Some((ws, canon_ws)) = ws_pair
        && (path_starts_with_fs(raw, ws)
            || path_starts_with_fs(canon, canon_ws)
            || path_starts_with_fs(ws, raw)
            || path_starts_with_fs(canon_ws, canon))
    {
        return false;
    }
    true
}

/// Collects validated custom cache credential files redirected via `CARGO_HOME`
/// (`$CARGO_HOME/credentials{,.toml}`), kept one-directional so `$CARGO_HOME` itself can still be
/// explicitly configured in `sandbox_writable_paths` while credentials remain withheld.
fn custom_cache_credential_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let canon_home = home.map(resolve_best_effort);
    let canon_ws = workspace_root.map(resolve_best_effort);
    let ws_pair = workspace_root.zip(canon_ws.as_deref());
    if let Some(cargo_home) =
        env_get("CARGO_HOME").and_then(|v| expand_env_override_path(&v, home))
    {
        for sub in ["credentials", "credentials.toml"] {
            let raw = cargo_home.join(sub);
            let canon = resolve_best_effort(&raw);
            if !is_safe_custom_sensitive_target(
                &raw,
                &canon,
                home,
                canon_home.as_deref(),
                ws_pair,
            ) {
                continue;
            }
            if !out.contains(&raw) {
                out.push(raw);
            }
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    }
    out
}

/// Collects validated custom credential paths redirected via environment variables
/// (`XDG_CONFIG_HOME`, `GNUPGHOME`, `DOCKER_CONFIG`, `AWS_*`, `KUBECONFIG`).
fn custom_env_sensitive_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };
    let canon_home = home.map(resolve_best_effort);
    let canon_ws = workspace_root.map(resolve_best_effort);
    let ws_pair = workspace_root.zip(canon_ws.as_deref());

    let mut push_custom = |raw: PathBuf| {
        let canon = resolve_best_effort(&raw);
        if !is_safe_custom_sensitive_target(&raw, &canon, home, canon_home.as_deref(), ws_pair) {
            return;
        }
        push_unique(&mut out, raw);
        push_unique(&mut out, canon);
    };

    if let Some(xdg) = env_get("XDG_CONFIG_HOME").and_then(|v| expand_env_override_path(&v, home)) {
        for sub in ["entropy", "gh", "gcloud"] {
            push_custom(xdg.join(sub));
        }
    }
    for var in [
        "GNUPGHOME",
        "DOCKER_CONFIG",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
    ] {
        if let Some(path) = env_get(var).and_then(|v| expand_env_override_path(&v, home)) {
            push_custom(path);
        }
    }
    if let Some(kubeconfig) = env_get("KUBECONFIG") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for entry in kubeconfig.split(sep) {
            if let Some(path) = expand_env_override_path(entry, home) {
                push_custom(path);
            }
        }
    }

    out
}

fn expand_env_override_path(raw: &str, home: Option<&Path>) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = if let Some(rest) = trimmed.strip_prefix("~/") {
        home?.join(rest)
    } else if trimmed == "~" {
        home?.to_path_buf()
    } else {
        PathBuf::from(trimmed)
    };
    path.is_absolute().then_some(path)
}

fn sensitive_targets(home: Option<&Path>, workspace_root: Option<&Path>) -> Vec<PathBuf> {
    sensitive_targets_with_env(home, workspace_root, |k| std::env::var(k).ok())
}

fn sensitive_targets_with_env(
    home: Option<&Path>,
    workspace_root: Option<&Path>,
    env_get: impl Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };

    let canon_home = home.map(resolve_best_effort);
    if let (Some(home), Some(canon_home)) = (home, canon_home.as_ref()) {
        for rel in SENSITIVE_HOME_RELPATHS
            .iter()
            .chain(SENSITIVE_CACHE_CREDENTIAL_RELPATHS.iter())
        {
            let raw = home.join(rel);
            push_unique(&mut out, raw.clone());
            push_unique(&mut out, canon_home.join(rel));
            let resolved = resolve_best_effort(&raw);
            if !is_system_denylisted_path(&raw, &resolved)
                && !path_eq_fs(&resolved, home)
                && !path_eq_fs(&resolved, canon_home)
                && !path_starts_with_fs(canon_home, &resolved)
            {
                push_unique(&mut out, resolved);
            }
        }
    }

    for custom in custom_env_sensitive_targets_with_env(home, workspace_root, &env_get) {
        push_unique(&mut out, custom);
    }
    for custom in custom_cache_credential_targets_with_env(home, workspace_root, &env_get) {
        push_unique(&mut out, custom);
    }

    out
}

/// Builds a macOS Seatbelt SBPL profile allowing workspace + temp writes only, denying reads of
/// sensitive credential folders, and optionally denying outbound network connections.
pub fn build_macos_seatbelt_profile(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
) -> String {
    build_macos_seatbelt_profile_with_extras(workspace_root, home_dir, temp_dir, allow_network, &[])
}

/// Variant of [`build_macos_seatbelt_profile`] granting additional write subpaths (e.g. `~/.cargo`).
pub fn build_macos_seatbelt_profile_with_extras(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> String {
    let targets = sensitive_targets(home_dir, Some(workspace_root));
    build_macos_seatbelt_profile_inner(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        &targets,
        &crate::path_rules::PathBoundaryRules::default(),
    )
    .expect("empty path_rules cannot trigger scan truncation")
}

fn build_macos_seatbelt_profile_inner(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<String, String> {
    let ws_resolved = resolve_best_effort(workspace_root);
    let ws = sbpl_escape(&ws_resolved);
    let mut writable_roots: Vec<PathBuf> = vec![ws_resolved.clone()];
    let mut tmp_rules = String::new();
    let mut unix_sock_subpaths = format!("  (subpath \"{ws}\")\n");
    if is_safe_sandbox_temp_dir(temp_dir, home_dir) {
        let tmp_raw = sbpl_escape(temp_dir);
        let tmp_canon = resolve_best_effort(temp_dir);
        let tmp_canon_esc = sbpl_escape(&tmp_canon);
        writable_roots.push(temp_dir.to_path_buf());
        if tmp_canon != temp_dir {
            writable_roots.push(tmp_canon.clone());
        }
        tmp_rules.push_str(&format!("  (subpath \"{tmp_raw}\")\n"));
        if tmp_canon_esc != tmp_raw {
            tmp_rules.push_str(&format!("  (subpath \"{tmp_canon_esc}\")\n"));
        }
        if !is_shared_system_temp_dir(temp_dir) {
            unix_sock_subpaths.push_str(&format!("  (subpath \"{tmp_raw}\")\n"));
            if tmp_canon_esc != tmp_raw {
                unix_sock_subpaths.push_str(&format!("  (subpath \"{tmp_canon_esc}\")\n"));
            }
        }
    }

    let mut rules = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process-fork)\n\
         (allow process-exec*)\n\
         (allow process-info* (target same-sandbox))\n\
         (allow signal (target same-sandbox))\n\
         (allow sysctl-read)\n\
         (allow mach-lookup\n\
         \x20 (global-name \"com.apple.system.logger\")\n\
         \x20 (global-name \"com.apple.system.opendirectoryd.libinfo\")\n\
         \x20 (global-name \"com.apple.system.opendirectoryd.membership\")\n\
         \x20 (global-name \"com.apple.system.notification_center\")\n\
         \x20 (global-name \"com.apple.cfprefsd.daemon\")\n\
         \x20 (global-name \"com.apple.cfprefsd.agent\")\n\
         \x20 (global-name \"com.apple.CoreServices.coreservicesd\")\n\
         \x20 (global-name \"com.apple.bsd.dirhelper\")\n\
         \x20 (global-name \"com.apple.FSEvents\"))\n\
         (allow file-read*)\n\
         (allow file-ioctl (literal \"/dev/null\"))\n",
    );

    // Restrict file writes strictly to the workspace, isolated session temp dir, configured caches, and /dev/null.
    let mut extra_rules = String::new();
    for path in extra_writable {
        let resolved = resolve_best_effort(path);
        if !is_sensitive_path(path, home_dir)
            && !is_sensitive_path(&resolved, home_dir)
            && !is_system_denylisted_path(path, &resolved)
            && !has_symlink_pointing_to_sensitive(path, home_dir)
        {
            writable_roots.push(resolved.clone());
            let esc = sbpl_escape(&resolved);
            extra_rules.push_str(&format!("  (subpath \"{esc}\")\n"));
        }
    }
    rules.push_str(&format!(
        "(allow file-write*\n\
         \x20 (subpath \"{ws}\")\n\
         {tmp_rules}\
         {extra_rules}\
         \x20 (literal \"/dev/null\")\n\
         \x20 (literal \"/dev/dtracehelper\"))\n"
    ));

    // Explicitly deny `/dev/tty` reads (preventing host TTY snooping; write and ioctl are already
    // denied by default) and BOTH reading and writing sensitive credential directories/files.
    // Emitted AFTER `(allow file-write* ...)` because Seatbelt uses last-match-wins precedence.
    rules.push_str("(deny file-read* (literal \"/dev/tty\"))\n");
    let mut protected_sensitive_ancestors = std::collections::BTreeSet::new();
    for target in sensitive {
        let esc = sbpl_escape(target);
        let target_posix = target.to_string_lossy().replace('\\', "/");
        let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
        let re_expr = sbpl_regex_expr(&ci_re);
        rules.push_str(&format!(
            "(deny file-read* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n\
             (deny file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
        ));
        // When a writable root (e.g. `$HOME` workspace or an `extra_writable` ancestor of
        // `$CARGO_HOME/credentials.toml`) contains a nested sensitive path, deny `file-write-unlink`
        // on every intermediate ancestor directory so `mv ~/.config ~/.config_moved` cannot move
        // sensitive targets out from under Seatbelt's lexical path rules.
        for wroot in &writable_roots {
            if path_starts_with_fs(target, wroot) && !path_eq_fs(target, wroot) {
                let mut cur = target.parent();
                while let Some(anc) = cur {
                    if !path_starts_with_fs(anc, wroot) || path_eq_fs(anc, wroot) {
                        break;
                    }
                    let s = anc.to_string_lossy().replace('\\', "/");
                    let trimmed = s.trim_end_matches('/').to_string();
                    if !trimmed.is_empty() {
                        protected_sensitive_ancestors.insert(trimmed);
                    }
                    cur = anc.parent();
                }
            }
        }
    }
    for ancestor in protected_sensitive_ancestors {
        let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&ancestor);
        let re_expr = sbpl_regex_expr(&re);
        rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
    }
    if !path_rules.is_empty() {
        let ws_posix = ws_resolved.to_string_lossy().replace('\\', "/");
        let ws_posix = ws_posix.trim_end_matches('/');
        let mut protected_ancestors = std::collections::BTreeSet::new();
        let mut protected_glob_ancestors = std::collections::BTreeSet::new();
        for rule in path_rules
            .hidden_paths
            .iter()
            .chain(path_rules.write_protected_paths.iter())
        {
            let Some(norm) = crate::path_rules::normalize_path_rule(rule) else {
                continue;
            };
            let trimmed = norm.trim_matches('/');
            let mut prefix = String::new();
            let mut has_wild = false;
            let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() > 1 {
                for seg in &segs[..segs.len() - 1] {
                    if *seg == "**" {
                        has_wild = true;
                        if !prefix.is_empty() {
                            prefix.push('/');
                        }
                        prefix.push_str(seg);
                        continue;
                    }
                    if seg.contains('*') || seg.contains('?') {
                        has_wild = true;
                    }
                    if !prefix.is_empty() {
                        prefix.push('/');
                    }
                    prefix.push_str(seg);
                    if has_wild {
                        protected_glob_ancestors.insert(prefix.clone());
                    } else {
                        protected_ancestors.insert(prefix.clone());
                    }
                }
            }
        }
        // Protect existing ancestor directories of matched hidden/write-protected paths from
        // `rename(2)` (closing both single-segment moves into `$TMPDIR`/`extra_writable` and
        // `**`-prefixed directory renames inside the workspace), and deny resolved symlink
        // targets of hidden and write-protected workspace symlinks (both external and in-workspace
        // targets whose canonical paths do not themselves match the lexical rule).
        let (hidden_hits, ro_hits, truncated) =
            collect_bwrap_path_rule_targets_checked(&ws_resolved, home_dir, path_rules, 256);
        if truncated
            && (!path_rules.hidden_paths.is_empty()
                || !path_rules.write_protected_paths.is_empty())
        {
            let active_rule = if !path_rules.hidden_paths.is_empty() {
                "`permissions.hidden_paths`"
            } else {
                "`permissions.write_protected_paths`"
            };
            return Err(format!(
                "macOS Seatbelt sandbox refused to execute: workspace `{}` exceeded path_rules scan cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
                ws_resolved.display()
            ));
        }
        let ws_roots = std::slice::from_ref(&ws_resolved);
        let mut resolved_hidden_targets: Vec<PathBuf> = Vec::new();
        let mut resolved_ro_targets: Vec<PathBuf> = Vec::new();
        for (h_path, _) in &hidden_hits {
            if let Ok(rel) = h_path.strip_prefix(&ws_resolved) {
                let mut cur = rel.parent();
                while let Some(par) = cur {
                    let rel_posix = par.to_string_lossy().replace('\\', "/");
                    let rel_posix = rel_posix.trim_matches('/');
                    if !rel_posix.is_empty() {
                        protected_ancestors.insert(rel_posix.to_string());
                    }
                    cur = par.parent();
                }
                if !path_rules.is_hidden(h_path, ws_roots)
                    && !resolved_hidden_targets.contains(h_path)
                {
                    resolved_hidden_targets.push(h_path.clone());
                }
            } else if !resolved_hidden_targets.contains(h_path) {
                resolved_hidden_targets.push(h_path.clone());
            }
        }
        for ro_path in &ro_hits {
            if let Ok(rel) = ro_path.strip_prefix(&ws_resolved) {
                let mut cur = rel.parent();
                while let Some(par) = cur {
                    let rel_posix = par.to_string_lossy().replace('\\', "/");
                    let rel_posix = rel_posix.trim_matches('/');
                    if !rel_posix.is_empty() {
                        protected_ancestors.insert(rel_posix.to_string());
                    }
                    cur = par.parent();
                }
                if path_rules.matching_write_protected_rule(ro_path, ws_roots).is_none()
                    && !resolved_ro_targets.contains(ro_path)
                {
                    resolved_ro_targets.push(ro_path.clone());
                }
            } else if !resolved_ro_targets.contains(ro_path) {
                resolved_ro_targets.push(ro_path.clone());
            }
        }
        for ancestor in protected_ancestors {
            let re = crate::path_rules::seatbelt_exact_ci_regex(ws_posix, &ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for ancestor in protected_glob_ancestors {
            let re = crate::path_rules::seatbelt_glob_exact_ci_regex(ws_posix, &ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for target in resolved_hidden_targets {
            let esc = sbpl_escape(&target);
            let target_posix = target.to_string_lossy().replace('\\', "/");
            let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
            let re_expr = sbpl_regex_expr(&ci_re);
            rules.push_str(&format!(
                "(deny file-read* file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
            ));
        }
        for target in resolved_ro_targets {
            let esc = sbpl_escape(&target);
            let target_posix = target.to_string_lossy().replace('\\', "/");
            let ci_re = crate::path_rules::seatbelt_abs_subpath_ci_regex(&target_posix);
            let re_expr = sbpl_regex_expr(&ci_re);
            rules.push_str(&format!(
                "(deny file-write* (subpath \"{esc}\") (literal \"{esc}\") (regex {re_expr}))\n"
            ));
        }
        // Also collect other writable roots (`temp_dir` and safe `extra_writable`) so
        // single-segment rules (e.g. `.env`, `secrets/`, `tests/`) remain denied even if a
        // newly created directory is renamed across same-volume writable roots.
        // If any writable root is a strict ancestor of `ws_resolved` (e.g. `~/go` containing
        // workspace `~/go/src/org/repo`), deny `file-write-unlink` on `ws_resolved` and every
        // intermediate ancestor up to that root so a sandboxed command cannot `mv` the workspace
        // out from under Seatbelt's `^<ws_resolved>/...` path-rule regexes.
        let mut extra_rule_roots: Vec<String> = Vec::new();
        let mut protected_ws_ancestors = std::collections::BTreeSet::new();
        let mut record_ws_ancestors_under = |writable_root: &Path| {
            if path_starts_with_fs(&ws_resolved, writable_root)
                && !path_eq_fs(&ws_resolved, writable_root)
            {
                let mut cur = ws_resolved.as_path();
                while path_starts_with_fs(cur, writable_root) && !path_eq_fs(cur, writable_root) {
                    let s = cur.to_string_lossy().replace('\\', "/");
                    let trimmed = s.trim_end_matches('/').to_string();
                    if !trimmed.is_empty() {
                        protected_ws_ancestors.insert(trimmed);
                    }
                    let Some(par) = cur.parent() else {
                        break;
                    };
                    cur = par;
                }
            }
        };
        if is_safe_sandbox_temp_dir(temp_dir, home_dir) {
            let tmp_canon = resolve_best_effort(temp_dir);
            record_ws_ancestors_under(temp_dir);
            record_ws_ancestors_under(&tmp_canon);
            for p in [temp_dir, tmp_canon.as_path()] {
                let s = p.to_string_lossy().replace('\\', "/");
                let trimmed = s.trim_end_matches('/').to_string();
                if !trimmed.is_empty() && trimmed != ws_posix && !extra_rule_roots.contains(&trimmed) {
                    extra_rule_roots.push(trimmed);
                }
            }
        }
        for path in extra_writable {
            let resolved = resolve_best_effort(path);
            if !is_sensitive_path(path, home_dir)
                && !is_sensitive_path(&resolved, home_dir)
                && !is_system_denylisted_path(path, &resolved)
                && !has_symlink_pointing_to_sensitive(path, home_dir)
            {
                record_ws_ancestors_under(&resolved);
                let s = resolved.to_string_lossy().replace('\\', "/");
                let trimmed = s.trim_end_matches('/').to_string();
                if !trimmed.is_empty() && trimmed != ws_posix && !extra_rule_roots.contains(&trimmed) {
                    extra_rule_roots.push(trimmed);
                }
            }
        }
        for ancestor in protected_ws_ancestors {
            let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&ancestor);
            let re_expr = sbpl_regex_expr(&re);
            rules.push_str(&format!("(deny file-write-unlink (regex {re_expr}))\n"));
        }
        for rule in &path_rules.hidden_paths {
            if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(ws_posix, rule) {
                let re_expr = sbpl_regex_expr(&re);
                rules.push_str(&format!(
                    "(deny file-read* file-write* (regex {re_expr}))\n"
                ));
            }
            if let Some(norm) = crate::path_rules::normalize_path_rule(rule)
                && !norm.trim_end_matches('/').contains('/')
            {
                for extra_root in &extra_rule_roots {
                    if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(extra_root, rule) {
                        let re_expr = sbpl_regex_expr(&re);
                        rules.push_str(&format!(
                            "(deny file-read* file-write* (regex {re_expr}))\n"
                        ));
                    }
                }
            }
        }
        for rule in &path_rules.write_protected_paths {
            if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(ws_posix, rule) {
                let re_expr = sbpl_regex_expr(&re);
                rules.push_str(&format!("(deny file-write* (regex {re_expr}))\n"));
            }
            if let Some(norm) = crate::path_rules::normalize_path_rule(rule)
                && !norm.trim_end_matches('/').contains('/')
            {
                for extra_root in &extra_rule_roots {
                    if let Some(re) = crate::path_rules::seatbelt_regex_for_rule(extra_root, rule) {
                        let re_expr = sbpl_regex_expr(&re);
                        rules.push_str(&format!("(deny file-write* (regex {re_expr}))\n"));
                    }
                }
            }
        }
    }

    if allow_network {
        rules.push_str(
            "(allow mach-lookup\n\
             \x20 (global-name \"com.apple.SystemConfiguration.configd\")\n\
             \x20 (global-name \"com.apple.SystemConfiguration.DNSConfiguration\")\n\
             \x20 (global-name \"com.apple.networkd\")\n\
             \x20 (global-name \"com.apple.dnssd.service\")\n\
             \x20 (global-name \"com.apple.mDNSResponder\")\n\
             \x20 (global-name \"com.apple.trustd.agent\"))\n\
             (allow network-outbound (remote ip))\n\
             (allow network-inbound (local ip))\n\
             (allow network-bind (local ip))\n",
        );
    }
    // Confine local UNIX domain sockets to workspace & dedicated temp directories in BOTH
    // offline and network-enabled modes so sandboxed commands cannot connect to host
    // SSH/GPG/Docker/tmux sockets. `(remote|local unix-socket ...)` accepts only a single
    // filter expression in Apple Seatbelt SBPL, so wrap the subpaths in `(require-any ...)`.
    let mut outbound_unix_sock_filters = unix_sock_subpaths.clone();
    if allow_network {
        // macOS `getaddrinfo` / `libsystem_dnssd` resolves DNS over `/private/var/run/mDNSResponder`.
        outbound_unix_sock_filters
            .push_str("  (path-literal \"/private/var/run/mDNSResponder\")\n");
    }
    rules.push_str(&format!(
        "(allow network-outbound (remote unix-socket (require-any\n{outbound_unix_sock_filters})))\n\
         (allow network-inbound (local unix-socket (require-any\n{unix_sock_subpaths})))\n\
         (allow network-bind (local unix-socket (require-any\n{unix_sock_subpaths})))\n"
    ));

    Ok(rules)
}

/// If `resolv_path` resolves to a regular file under `run_prefix` (outside `/run/systemd/resolve`),
/// returns its canonical path so Linux `workspace-net` sandboxes can mount/allow just that single
/// DNS file (e.g. `/run/NetworkManager/resolv.conf`, `/run/resolvconf/resolv.conf`) without
/// exposing `/run` sockets.
fn resolved_resolv_conf_under(resolv_path: &Path, run_prefix: &Path) -> Option<PathBuf> {
    let canon = std::fs::canonicalize(resolv_path).ok()?;
    let meta = std::fs::metadata(&canon).ok()?;
    if !meta.is_file() {
        return None;
    }
    let systemd_resolve = run_prefix.join("systemd").join("resolve");
    if canon.starts_with(run_prefix) && !canon.starts_with(&systemd_resolve) {
        Some(canon)
    } else {
        None
    }
}

/// Builds the argument list for Linux Bubblewrap (`bwrap`) confining writes to `workspace_root`.
pub fn build_linux_bwrap_args(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
) -> Vec<String> {
    build_linux_bwrap_args_with_extras(workspace_root, home_dir, shell_program, command, allow_network, &[])
}

/// Variant of [`build_linux_bwrap_args`] bind-mounting additional writable cache directories.
pub fn build_linux_bwrap_args_with_extras(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> Vec<String> {
    build_linux_bwrap_args_with_temp(
        workspace_root,
        home_dir,
        None,
        shell_program,
        command,
        allow_network,
        extra_writable,
    )
}

fn build_linux_bwrap_args_with_temp(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> Vec<String> {
    let targets = sensitive_targets(home_dir, Some(workspace_root));
    build_linux_bwrap_args_inner(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        &targets,
        None,
        &crate::path_rules::PathBoundaryRules::default(),
    )
}

#[cfg(any(target_os = "linux", test))]
#[allow(clippy::too_many_arguments)]
fn build_linux_bwrap_args_checked(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<Vec<String>, String> {
    build_linux_bwrap_args_impl(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        sensitive,
        home_ctx,
        path_rules,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_linux_bwrap_args_inner(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Vec<String> {
    build_linux_bwrap_args_impl(
        workspace_root,
        home_dir,
        session_temp_dir,
        shell_program,
        command,
        allow_network,
        extra_writable,
        sensitive,
        home_ctx,
        path_rules,
        false,
    )
    .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn build_linux_bwrap_args_impl(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    session_temp_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
    extra_writable: &[PathBuf],
    sensitive: &[PathBuf],
    home_ctx: Option<&HomeSensitiveContext>,
    path_rules: &crate::path_rules::PathBoundaryRules,
    fail_closed_on_hidden_truncation: bool,
) -> Result<Vec<String>, String> {
    let ws = resolve_best_effort(workspace_root).display().to_string();
    let mut args: Vec<String> = vec![
        "--die-with-parent".into(),
        "--unshare-pid".into(),
        "--unshare-ipc".into(),
        "--unshare-uts".into(),
        "--cap-drop".into(),
        "ALL".into(),
        "--new-session".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/tmp".into(),
        // Mask host `/var/tmp` so UNIX sockets in host `/var/tmp` aren't exposed through `--ro-bind / /`.
        "--tmpfs".into(),
        "/var/tmp".into(),
        // Mask host `/run` so sandboxed commands cannot reach D-Bus user bus, Docker, or SSH sockets.
        "--tmpfs".into(),
        "/run".into(),
    ];

    if let Some(tmpdir) = session_temp_dir
        && tmpdir.exists()
        && is_safe_sandbox_temp_dir(tmpdir, home_dir)
        && !is_shared_system_temp_dir(tmpdir)
    {
        let s = resolve_best_effort(tmpdir).display().to_string();
        args.push("--bind".into());
        args.push(s.clone());
        args.push(s);
    }

    if allow_network {
        args.push("--ro-bind-try".into());
        args.push("/run/systemd/resolve".into());
        args.push("/run/systemd/resolve".into());
        if let Some(resolv_target) =
            resolved_resolv_conf_under(Path::new("/etc/resolv.conf"), Path::new("/run"))
        {
            let target_str = resolv_target.display().to_string();
            args.push("--ro-bind-try".into());
            args.push(target_str.clone());
            args.push(target_str);
        }
    }

    // Bind-mount any configured extra writable cache dirs (when existing, non-sensitive, and not
    // traversing an intermediate symlink into a sensitive/system location).
    for path in extra_writable {
        if !path.exists() {
            continue;
        }
        let Some(canon) = resolve_best_effort_depth(path, 0) else {
            continue;
        };
        let sensitive_hit = match home_ctx {
            Some(ctx) => ctx.is_sensitive(path, &canon) || ctx.is_cache_credential(path, &canon),
            None => is_sensitive_path(path, home_dir) || is_sensitive_path(&canon, home_dir),
        };
        if !sensitive_hit
            && !is_system_denylisted_path(path, &canon)
            && !has_symlink_pointing_to_sensitive(path, home_dir)
        {
            let s = canon.display().to_string();
            args.push("--bind".into());
            args.push(s.clone());
            args.push(s);
        }
    }

    // Bind-mount the workspace read-write and chdir into it BEFORE masking sensitive paths, so
    // even if `workspace_root` is `$HOME` or an ancestor, credential masks applied below win.
    args.push("--bind".into());
    args.push(ws.clone());
    args.push(ws.clone());
    args.push("--chdir".into());
    args.push(ws);

    // Enforce workspace `path_rules` inside Bubblewrap (applied AFTER `--bind ws ws` and
    // BEFORE `sensitive` credential masks so a `write_protected_paths` `--ro-bind` — which may
    // come from an untrusted `.entropy/config.toml` — can never unmask sensitive directories):
    // - `write_protected_paths` existing under workspace are re-bound read-only (`--ro-bind`)
    // - `hidden_paths` existing under workspace are masked (`--tmpfs` for dirs, `/dev/null` for files)
    if !path_rules.is_empty() {
        let ws_root = resolve_best_effort(workspace_root);
        let (hidden_hits, ro_hits, truncated) =
            collect_bwrap_path_rule_targets_checked(&ws_root, home_dir, path_rules, 256);
        if fail_closed_on_hidden_truncation
            && truncated
            && (!path_rules.hidden_paths.is_empty()
                || !path_rules.write_protected_paths.is_empty())
        {
            let active_rule = if !path_rules.hidden_paths.is_empty() {
                "`permissions.hidden_paths`"
            } else {
                "`permissions.write_protected_paths`"
            };
            return Err(format!(
                "Bubblewrap sandbox refused to execute: workspace `{}` exceeded path_rules scan/mount cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
                ws_root.display()
            ));
        }
        for ro_path in ro_hits {
            if is_sensitive_path(&ro_path, home_dir)
                || has_symlink_pointing_to_sensitive(&ro_path, home_dir)
            {
                continue;
            }
            let s = ro_path.display().to_string();
            args.push("--ro-bind".into());
            args.push(s.clone());
            args.push(s);
        }
        for (h_path, is_dir) in hidden_hits {
            let s = h_path.display().to_string();
            if is_dir {
                args.push("--tmpfs".into());
                args.push(s);
            } else {
                args.push("--ro-bind".into());
                args.push("/dev/null".into());
                args.push(s);
            }
        }
    }

    // Mask sensitive credential directories with empty tmpfs mounts and files with `/dev/null`.
    // Applied LAST so no prior `--bind` or `write_protected_paths` `--ro-bind` can unmask them.
    // Skip symlink paths (their canonical target is also in `sensitive` and gets masked directly
    // without breaking `bwrap`).
    for p in sensitive {
        let Ok(meta) = std::fs::symlink_metadata(p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            args.push("--tmpfs".into());
            args.push(p.display().to_string());
        } else if meta.is_file() {
            args.push("--ro-bind".into());
            args.push("/dev/null".into());
            args.push(p.display().to_string());
        }
    }

    if !allow_network {
        args.push("--unshare-net".into());
    }

    args.push("--".into());
    args.push(shell_program.to_string());
    args.push("-c".into());
    args.push(command.to_string());
    Ok(args)
}

/// Checks every ancestor prefix of `path` to ensure no intermediate symlink resolves into a
/// sensitive credential directory (ignoring standard OS symlinks like macOS `/var` -> `/private/var`).
fn has_symlink_pointing_to_sensitive(path: &Path, home_dir: Option<&Path>) -> bool {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            let target = resolve_best_effort(&cur);
            // Ignore macOS's standard root-level `/var -> /private/var` and `/tmp -> /private/tmp`
            // symlinks which are ancestors of every temp/user path on macOS.
            if (cur == Path::new("/var") && target == Path::new("/private/var"))
                || (cur == Path::new("/tmp") && target == Path::new("/private/tmp"))
            {
                continue;
            }
            if is_sensitive_path(&target, home_dir) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `rules` explicitly mentions `dir_name` (e.g. `.git`, `target`,
/// `node_modules`) or matches it via a specific (non-wildcard-only) glob segment so directory-skip
/// optimizations never hide a rule that targets it.
fn path_rules_mention_dir(rules: &crate::path_rules::PathBoundaryRules, dir_name: &str) -> bool {
    rules
        .hidden_paths
        .iter()
        .chain(rules.write_protected_paths.iter())
        .any(|r| {
            r.split(['/', '\\']).any(|seg| {
                if seg.is_empty() {
                    return false;
                }
                if seg.eq_ignore_ascii_case(dir_name) {
                    return true;
                }
                // Match targeted globs like `build*` or `*cache*` without letting pure
                // wildcards (`*` / `**`) defeat skip-dir pruning for `node_modules`/`target`.
                let has_literal = seg.chars().any(|c| !matches!(c, '*' | '?'));
                has_literal && crate::path_rules::glob_match_ci(seg, dir_name)
            })
        })
}

type PathRuleTargets = (Vec<(PathBuf, bool)>, Vec<PathBuf>);

/// Bounded BFS walk of `ws_root` returning existing `(hidden_files_and_dirs, write_protected_paths)`
/// matching `rules` for OS sandbox mount/policy enforcement. Also includes validated external
/// targets of hidden workspace symlinks so symlinks pointing outside `ws_root` cannot bypass
/// `hidden_paths`.
const SANDBOX_WALK_SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "vendor",
    "build",
    "dist",
    ".build",
    "DerivedData",
    ".next",
    ".nuxt",
    ".cache",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
];

fn collect_bwrap_path_rule_targets(
    ws_root: &Path,
    home_dir: Option<&Path>,
    rules: &crate::path_rules::PathBoundaryRules,
    limit: usize,
) -> PathRuleTargets {
    let (hidden, ro, _truncated) =
        collect_bwrap_path_rule_targets_checked(ws_root, home_dir, rules, limit);
    (hidden, ro)
}

fn collect_bwrap_path_rule_targets_checked(
    ws_root: &Path,
    home_dir: Option<&Path>,
    rules: &crate::path_rules::PathBoundaryRules,
    limit: usize,
) -> (Vec<(PathBuf, bool)>, Vec<PathBuf>, bool) {
    let mut hidden: Vec<(PathBuf, bool)> = Vec::new();
    let mut hidden_seen = std::collections::HashSet::new();
    let mut ro: Vec<PathBuf> = Vec::new();
    let mut ro_seen = std::collections::HashSet::new();
    let roots = [ws_root.to_path_buf()];
    let canon_home = home_dir.map(resolve_best_effort);
    let skip_dirs: Vec<&'static str> = SANDBOX_WALK_SKIP_DIRS
        .iter()
        .copied()
        .filter(|dir| !path_rules_mention_dir(rules, dir))
        .collect();

    let max_depth = 12usize;
    let max_visited = limit.saturating_mul(64).max(4096);
    let mut queue: std::collections::VecDeque<(PathBuf, usize, bool)> =
        std::collections::VecDeque::from([(ws_root.to_path_buf(), 0, false)]);
    let mut visited = 0usize;
    let mut truncated = false;

    while let Some((dir, depth, in_write_protected)) = queue.pop_front() {
        if depth > max_depth {
            truncated = true;
            continue;
        }
        if visited >= max_visited {
            truncated = true;
            break;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            visited += 1;
            if visited > max_visited {
                truncated = true;
                break;
            }
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if p.strip_prefix(ws_root).is_err() {
                continue;
            }
            let is_skipped_dir = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| skip_dirs.contains(&name));
            if meta.file_type().is_symlink() {
                if rules.is_hidden(&p, &roots) {
                    if let Ok(canon) = std::fs::canonicalize(&p)
                        && let Ok(target_meta) = std::fs::metadata(&canon)
                    {
                        let allow_target = canon.starts_with(ws_root)
                            || is_safe_custom_sensitive_target(
                                &canon,
                                &canon,
                                home_dir,
                                canon_home.as_deref(),
                                Some((ws_root, ws_root)),
                            );
                        if allow_target {
                            if hidden.len() < limit && hidden_seen.insert(canon.clone()) {
                                hidden.push((canon, target_meta.is_dir()));
                            } else if hidden.len() >= limit {
                                truncated = true;
                            }
                        }
                    }
                } else if !in_write_protected
                    && rules.matching_write_protected_rule(&p, &roots).is_some()
                    && let Ok(canon) = std::fs::canonicalize(&p)
                    && canon.starts_with(ws_root)
                {
                    if ro.len() < limit && ro_seen.insert(canon.clone()) {
                        ro.push(canon);
                    } else if ro.len() >= limit {
                        truncated = true;
                    }
                }
                continue;
            }
            let is_dir = meta.is_dir();
            if rules.is_hidden(&p, &roots) {
                if hidden.len() < limit {
                    if hidden_seen.insert(p.clone()) {
                        hidden.push((p, is_dir));
                    }
                } else {
                    truncated = true;
                }
                continue;
            }
            let mut next_in_wp = in_write_protected;
            if !in_write_protected && rules.matching_write_protected_rule(&p, &roots).is_some() {
                if ro.len() < limit {
                    if ro_seen.insert(p.clone()) {
                        ro.push(p.clone());
                    }
                } else {
                    truncated = true;
                }
                next_in_wp = true;
            }
            // Still recurse into write-protected directories when `hidden_paths` are configured
            // so nested hidden files (e.g. `tests/.env`) are masked on top of `--ro-bind`, while
            // tracking `next_in_wp = true` so children never consume redundant `--ro-bind` slots.
            if is_dir && !is_skipped_dir && (!next_in_wp || !rules.hidden_paths.is_empty()) {
                if depth < max_depth {
                    queue.push_back((p, depth + 1, next_in_wp));
                } else {
                    truncated = true;
                }
            }
        }
    }
    if truncated {
        tracing::warn!(
            workspace = %ws_root.display(),
            hidden_count = hidden.len(),
            ro_count = ro.len(),
            visited,
            "Bubblewrap path_rules walk hit scan/mount cap; some deeply nested entries may not be mounted individually"
        );
    }
    (hidden, ro, truncated)
}

/// Returns `true` when command output indicates an OS sandbox denial (macOS Seatbelt,
/// Linux Bubblewrap, or Landlock), so callers can offer an explicit one-shot unsandboxed retry
/// without inheriting session-prefix auto-allows.
pub fn is_sandbox_denial_output(output: &str) -> bool {
    if output.is_empty() {
        return false;
    }
    let lower = output.to_ascii_lowercase();
    lower.contains("operation not permitted")
        || lower.contains("read-only file system")
        || lower.contains("sandbox: deny")
        || (lower.contains("permission denied") && lower.contains("exit code"))
}

/// Builds a Linux Landlock allow-list policy confining writes to `workspace_root`, temp space,
/// and approved `extra_writable` paths while withholding read & write access from sensitive
/// credential paths (`~/.ssh`, `~/.aws`, `~/.config/gh`, etc.).
pub fn build_linux_landlock_policy(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
) -> LandlockPolicy {
    build_linux_landlock_policy_with_rules(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        &crate::path_rules::PathBoundaryRules::default(),
    )
}

/// Variant of [`build_linux_landlock_policy`] that also enforces workspace
/// [`crate::path_rules::PathBoundaryRules`] (`hidden_paths` and `write_protected_paths`) by carving
/// out existing matching entries under `workspace_root` (omitting `hidden_paths` and granting only
/// read-only access to `write_protected_paths`).
/// Carves all `excluded` paths (e.g. the workspace root and any external `hidden_paths` symlink
/// targets) out of a read-only system ancestor (e.g. `/opt`, `/var/lib`, `/nix`, `/etc`) so
/// additive Landlock `PATH_BENEATH` rules on that ancestor cannot leak hidden files.
fn carve_paths_from_readonly_ancestor(
    ancestor: &Path,
    excluded: &[&Path],
    read_only_paths: &mut Vec<PathBuf>,
    read_dir_only_paths: &mut Vec<PathBuf>,
) {
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };
    let mut stack = vec![ancestor.to_path_buf()];
    let mut visited = std::collections::HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        push_unique(read_dir_only_paths, cur.clone());
        let Ok(rd) = std::fs::read_dir(&cur) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for entry in entries {
            let resolved = resolve_best_effort(&entry);
            let mut is_excluded_or_inside = false;
            let mut is_strict_ancestor = false;
            for &ex in excluded {
                if path_starts_with_fs(&entry, ex) || path_starts_with_fs(&resolved, ex) {
                    is_excluded_or_inside = true;
                    break;
                }
                if path_starts_with_fs(ex, &entry) || path_starts_with_fs(ex, &resolved) {
                    is_strict_ancestor = true;
                }
            }
            if is_excluded_or_inside {
                continue;
            }
            if is_strict_ancestor {
                if entry.is_dir() && !entry.is_symlink() {
                    stack.push(entry);
                }
            } else {
                push_unique(read_only_paths, entry);
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn build_linux_landlock_policy_with_rules_checked(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> Result<LandlockPolicy, String> {
    build_linux_landlock_policy_with_rules_impl(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        path_rules,
        true,
    )
}

pub fn build_linux_landlock_policy_with_rules(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> LandlockPolicy {
    build_linux_landlock_policy_with_rules_impl(
        workspace_root,
        home_dir,
        temp_dir,
        allow_network,
        extra_writable,
        path_rules,
        false,
    )
    .unwrap_or_else(|_| LandlockPolicy {
        read_only_paths: Vec::new(),
        read_dir_only_paths: Vec::new(),
        read_write_paths: Vec::new(),
        block_tcp_network: !allow_network,
    })
}

fn build_linux_landlock_policy_with_rules_impl(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
    extra_writable: &[PathBuf],
    path_rules: &crate::path_rules::PathBoundaryRules,
    fail_closed_on_hidden_truncation: bool,
) -> Result<LandlockPolicy, String> {
    let mut read_only_paths: Vec<PathBuf> = Vec::new();
    let mut read_dir_only_paths: Vec<PathBuf> = Vec::new();
    let mut read_write_paths: Vec<PathBuf> = Vec::new();

    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };

    let ws = resolve_best_effort(workspace_root);
    let precollected_checked = (!path_rules.is_empty())
        .then(|| collect_bwrap_path_rule_targets_checked(&ws, home_dir, path_rules, 256));
    if fail_closed_on_hidden_truncation
        && (!path_rules.hidden_paths.is_empty() || !path_rules.write_protected_paths.is_empty())
        && precollected_checked
            .as_ref()
            .is_some_and(|(_, _, truncated)| *truncated)
    {
        let active_rule = if !path_rules.hidden_paths.is_empty() {
            "`permissions.hidden_paths`"
        } else {
            "`permissions.write_protected_paths`"
        };
        return Err(format!(
            "Linux Landlock sandbox refused to execute: workspace `{}` exceeded path_rules scan/mount cap while {active_rule} is active; narrow path rules or run unsandboxed with explicit approval.",
            ws.display()
        ));
    }
    let precollected_targets = precollected_checked.map(|(h, r, _)| (h, r));

    // Standard system prefixes needed for shells, compilers, shared libraries, and DNS/certs.
    // Omit blanket `/run` (D-Bus/Docker/SSH sockets) and blanket `/proc` (which exposes
    // `/proc/$PPID/environ` and other host processes' environments when running without a PID
    // namespace), granting only read-only system info procfs files and the shell's `/proc/self`.
    // Note: Landlock `PATH_BENEATH` rules bind to the resolved inode at `open()` time, so
    // `/proc/self` covers only the direct shell PID (not grandchildren); Bubblewrap (`bwrap`)
    // with `--unshare-pid` is preferred on Linux for full per-process `/proc` support.
    for sys_dir in [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc",
        "/proc/self",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/stat",
        "/proc/uptime",
        "/proc/loadavg",
        "/proc/version",
        "/proc/filesystems",
        "/proc/sys/kernel",
        "/sys",
        // Real `devtmpfs` read-only pseudo-devices only (omit blanket `/dev` so `/dev/pts` and
        // `/dev/shm` stay withheld, and omit `/dev/stdin`/`/dev/stdout`/`/dev/stderr`/`/dev/fd`
        // symlinks into `/proc/self/fd/*` which resolve to `pipefs`/`sockfs` FDs and fail
        // `landlock_add_rule` with `EBADFD`; `/proc/self` above already covers them).
        "/dev/urandom",
        "/dev/random",
        "/opt",
        "/nix",
        "/var/lib",
        "/var/cache",
    ] {
        let target = if sys_dir == "/proc/self" {
            PathBuf::from(sys_dir)
        } else {
            resolve_best_effort(Path::new(sys_dir))
        };
        if !path_rules.is_empty() {
            let mut excluded: Vec<&Path> = Vec::new();
            if path_starts_with_fs(&ws, &target) {
                excluded.push(ws.as_path());
            }
            if let Some((hidden_hits, _)) = precollected_targets.as_ref() {
                for (h_path, _) in hidden_hits {
                    if !h_path.starts_with(&ws) && path_starts_with_fs(h_path, &target) {
                        excluded.push(h_path.as_path());
                    }
                }
            }
            if !excluded.is_empty() {
                if !excluded.contains(&target.as_path()) {
                    carve_paths_from_readonly_ancestor(
                        &target,
                        &excluded,
                        &mut read_only_paths,
                        &mut read_dir_only_paths,
                    );
                }
                continue;
            }
        }
        push_unique(&mut read_only_paths, target);
    }
    if allow_network {
        push_unique(&mut read_only_paths, PathBuf::from("/run/systemd/resolve"));
        if let Some(resolv_target) =
            resolved_resolv_conf_under(Path::new("/etc/resolv.conf"), Path::new("/run"))
        {
            push_unique(&mut read_only_paths, resolv_target);
        }
    }

    // Precompute canonical home & sensitive targets once so `$HOME` enumeration is O(entries)
    // instead of repeating O(entries * relpaths) `resolve_best_effort` syscalls.
    let mut home_ctx = home_dir.map(|h| HomeSensitiveContext::new(h, Some(workspace_root)));
    if let (Some(ctx), Some((hidden_hits, _))) = (home_ctx.as_mut(), precollected_targets.as_ref()) {
        for (h_path, _) in hidden_hits {
            if !h_path.starts_with(&ws) {
                ctx.add_extra_sensitive(h_path.clone());
            }
        }
    }

    // Enumerate non-sensitive top-level entries inside `$HOME` (descending through nested
    // sensitive containers like `~/.config` so `~/.config/git` remains readable while
    // `~/.config/gh`, `~/.config/gcloud`, and `~/.config/entropy` stay completely withheld).
    // When `path_rules` are active, carve out the workspace root from the `$HOME` read-only pass
    // (descending through strict ancestors like `~/projects`) so a read-only `$HOME` ancestor rule
    // cannot leak workspace `hidden_paths` under additive Landlock semantics.
    let carve_ws = (!path_rules.is_empty()).then_some(ws.as_path());
    if let (Some(home), Some(ctx)) = (home_dir, home_ctx.as_ref()) {
        collect_nonsensitive_home_entries(home, ctx, &mut read_only_paths, true, carve_ws);
    }

    // Workspace root gets read-write access. If the user launched directly inside `$HOME` or an
    // ancestor of sensitive credential dirs, only grant write on its non-sensitive children so
    // credential dirs can never be opened.
    if ws.parent().is_none() {
        // Never grant writable access to filesystem root `/`.
    } else if home_ctx.as_ref().map_or_else(
        || is_system_denylisted_path(&ws, &ws),
        |ctx| ctx.is_sensitive(&ws, &ws) || ctx.has_existing_cache_credentials_under(&ws, &ws),
    ) {
        if let Some(ctx) = home_ctx.as_ref() {
            if path_rules.is_empty() {
                let mut ws_entries = Vec::new();
                collect_nonsensitive_home_entries(&ws, ctx, &mut ws_entries, false, None);
                for entry in ws_entries {
                    push_unique(&mut read_write_paths, entry);
                }
            } else {
                collect_workspace_entries_with_path_rules(
                    &ws,
                    path_rules,
                    Some(ctx),
                    precollected_targets.as_ref(),
                    &mut read_only_paths,
                    &mut read_dir_only_paths,
                    &mut read_write_paths,
                );
            }
        }
    } else if !path_rules.is_empty() {
        collect_workspace_entries_with_path_rules(
            &ws,
            path_rules,
            None,
            precollected_targets.as_ref(),
            &mut read_only_paths,
            &mut read_dir_only_paths,
            &mut read_write_paths,
        );
    } else {
        push_unique(&mut read_write_paths, ws.clone());
    }

    // Dedicated per-session temp directory and writable pseudo-devices.
    // Omit blanket `/tmp`, `/var/tmp`, `/dev/pts`, `/dev/shm`, and `/dev/tty` so sandboxed
    // processes cannot reach host UNIX sockets, host controlling TTY, other user PTYs, or host
    // shared memory.
    if is_safe_sandbox_temp_dir(temp_dir, home_dir) && !is_shared_system_temp_dir(temp_dir) {
        push_unique(&mut read_write_paths, resolve_best_effort(temp_dir));
    }
    for rw in [
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/zero"),
        PathBuf::from("/dev/full"),
    ] {
        push_unique(&mut read_write_paths, rw);
    }

    // Approved extra writable cache directories (rejecting sensitive targets & symlinks to them).
    // If an extra writable cache dir (e.g. `~/.cargo`) currently contains sensitive cache
    // credential files (`~/.cargo/credentials*`), allow only its non-credential children.
    for path in extra_writable {
        let Some(resolved) = resolve_best_effort_depth(path, 0) else {
            continue;
        };
        if !path_rules.is_empty()
            && (resolved == ws
                || path_starts_with_fs(&ws, &resolved)
                || path_starts_with_fs(&resolved, &ws))
        {
            continue;
        }
        let is_sensitive = home_ctx.as_ref().map_or_else(
            || is_system_denylisted_path(path, &resolved),
            |ctx| ctx.is_sensitive(path, &resolved) || ctx.is_cache_credential(path, &resolved),
        );
        if !is_sensitive {
            if let Some(ctx) = home_ctx.as_ref()
                && ctx.has_existing_cache_credentials_under(&resolved, &resolved)
            {
                collect_nonsensitive_home_entries(
                    &resolved,
                    ctx,
                    &mut read_write_paths,
                    false,
                    carve_ws,
                );
            } else {
                push_unique(&mut read_write_paths, resolved);
            }
        }
    }

    Ok(LandlockPolicy {
        read_only_paths,
        read_dir_only_paths,
        read_write_paths,
        block_tcp_network: !allow_network,
    })
}

/// Carves `ws` into per-entry Landlock `read_only_paths`, `read_dir_only_paths`, and
/// `read_write_paths` so existing `hidden_paths` are completely omitted from file-read/write rules,
/// `write_protected_paths` are granted read-only access (descending into write-protected
/// directories that contain nested hidden entries), and carved non-sensitive ancestor directories
/// receive `FS_READ_DIR` only so tools like `ls`, `git status`, `rg .`, and `fd` can enumerate
/// workspace directories without gaining `open()` access to hidden files.
fn collect_workspace_entries_with_path_rules(
    ws: &Path,
    path_rules: &crate::path_rules::PathBoundaryRules,
    home_ctx: Option<&HomeSensitiveContext>,
    precollected: Option<&PathRuleTargets>,
    read_only_paths: &mut Vec<PathBuf>,
    read_dir_only_paths: &mut Vec<PathBuf>,
    read_write_paths: &mut Vec<PathBuf>,
) {
    let owned_targets;
    let (hidden_hits, ro_hits) = match precollected {
        Some(pair) => (&pair.0, &pair.1),
        None => {
            owned_targets = collect_bwrap_path_rule_targets(ws, None, path_rules, 256);
            (&owned_targets.0, &owned_targets.1)
        }
    };
    if hidden_hits.is_empty() && ro_hits.is_empty() && home_ctx.is_none() {
        if !read_write_paths.contains(&ws.to_path_buf()) {
            read_write_paths.push(ws.to_path_buf());
        }
        return;
    }

    let mut hidden_set: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ro_set: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ancestors_of_any: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut ancestors_of_hidden: std::collections::HashSet<PathBuf> =
        std::collections::HashSet::new();

    for (h, _) in hidden_hits {
        if !h.starts_with(ws) {
            continue;
        }
        let mut cur = h.parent();
        while let Some(par) = cur {
            ancestors_of_any.insert(par.to_path_buf());
            ancestors_of_hidden.insert(par.to_path_buf());
            if par == ws {
                break;
            }
            cur = par.parent();
        }
        hidden_set.insert(h.clone());
    }
    for r in ro_hits {
        let mut cur = r.parent();
        while let Some(par) = cur {
            ancestors_of_any.insert(par.to_path_buf());
            if par == ws {
                break;
            }
            cur = par.parent();
        }
        ro_set.insert(r.clone());
    }

    let roots = [ws.to_path_buf()];
    let mut ro_seen: std::collections::HashSet<PathBuf> = read_only_paths.iter().cloned().collect();
    let mut rw_seen: std::collections::HashSet<PathBuf> =
        read_write_paths.iter().cloned().collect();
    let mut queue: std::collections::VecDeque<(PathBuf, bool)> =
        std::collections::VecDeque::from([(ws.to_path_buf(), false)]);

    while let Some((dir, in_ro)) = queue.pop_front() {
        // Grant `FS_READ_DIR` only on non-sensitive carved ancestor directories so directory
        // enumeration (`ls`, `git status`, `rg .`, `fd`) works without allowing `open()` on
        // hidden files. Skip sensitive ancestors (e.g. `$HOME` containing `~/.ssh`) and skip
        // subdirectories already covered by an ancestor in `read_dir_only_paths`.
        let is_sensitive_dir = home_ctx.is_some_and(|ctx| {
            ctx.is_sensitive(&dir, &dir)
                || ctx.is_sensitive_parent_dir(&dir, &dir)
                || ctx.has_existing_cache_credentials_under(&dir, &dir)
        });
        if !is_sensitive_dir
            && !read_dir_only_paths
                .iter()
                .any(|existing| path_starts_with_fs(&dir, existing))
        {
            read_dir_only_paths.push(dir.clone());
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            // Never pass symlinks to Landlock `PATH_BENEATH` (`open(..., O_PATH)` follows symlinks
            // and would grant access to external, hidden, or write-protected targets).
            if meta.file_type().is_symlink() {
                continue;
            }
            let is_dir = meta.is_dir();
            let is_sensitive_ancestor = is_dir
                && home_ctx.is_some_and(|ctx| {
                    ctx.is_sensitive_parent_dir(&p, &p)
                        || ctx.has_existing_cache_credentials_under(&p, &p)
                });
            if let Some(ctx) = home_ctx
                && (ctx.is_cache_credential(&p, &p)
                    || (ctx.is_sensitive(&p, &p) && !is_sensitive_ancestor))
            {
                continue;
            }
            if hidden_set.contains(&p) || path_rules.is_hidden(&p, &roots) {
                continue;
            }
            let is_wp = in_ro
                || ro_set.contains(&p)
                || path_rules.matching_write_protected_rule(&p, &roots).is_some();
            if is_wp {
                if is_dir && (ancestors_of_hidden.contains(&p) || is_sensitive_ancestor) {
                    queue.push_back((p, true));
                } else if ro_seen.insert(p.clone()) {
                    read_only_paths.push(p);
                }
            } else if is_dir && (ancestors_of_any.contains(&p) || is_sensitive_ancestor) {
                queue.push_back((p, false));
            } else if rw_seen.insert(p.clone()) {
                read_write_paths.push(p);
            }
        }
    }
}

/// Precomputed canonical `$HOME` and sensitive credential path table used during Landlock
/// policy enumeration to avoid O(entries * relpaths) filesystem canonicalization loops.
struct HomeSensitiveContext {
    home: PathBuf,
    canon_home: PathBuf,
    /// `(raw_target, canon_target, via_canon_home)` for each `SENSITIVE_HOME_RELPATHS`.
    sensitive_home_targets: Vec<(PathBuf, PathBuf, PathBuf)>,
    /// `(raw_target, canon_target, via_canon_home, exists)` for each `SENSITIVE_CACHE_CREDENTIAL_RELPATHS`.
    cache_cred_targets: Vec<(PathBuf, PathBuf, PathBuf, bool)>,
}

impl HomeSensitiveContext {
    fn new(home: &Path, workspace_root: Option<&Path>) -> Self {
        let canon_home = resolve_best_effort(home);
        let mut sensitive_home_targets: Vec<(PathBuf, PathBuf, PathBuf)> = SENSITIVE_HOME_RELPATHS
            .iter()
            .map(|rel| {
                let raw = home.join(rel);
                let canon = resolve_best_effort(&raw);
                let via_canon = canon_home.join(rel);
                (raw, canon, via_canon)
            })
            .collect();
        for custom in custom_env_sensitive_targets_with_env(Some(home), workspace_root, |k| {
            std::env::var(k).ok()
        }) {
            let canon = resolve_best_effort(&custom);
            sensitive_home_targets.push((custom.clone(), canon.clone(), canon));
        }
        let mut cache_cred_targets: Vec<(PathBuf, PathBuf, PathBuf, bool)> =
            SENSITIVE_CACHE_CREDENTIAL_RELPATHS
                .iter()
                .map(|rel| {
                    let raw = home.join(rel);
                    let via_canon = canon_home.join(rel);
                    let exists = std::fs::symlink_metadata(&raw).is_ok()
                        || std::fs::symlink_metadata(&via_canon).is_ok();
                    let canon = resolve_best_effort(&raw);
                    (raw, canon, via_canon, exists)
                })
                .collect();
        for custom in
            custom_cache_credential_targets_with_env(Some(home), workspace_root, |k| {
                std::env::var(k).ok()
            })
        {
            let canon = resolve_best_effort(&custom);
            let exists = std::fs::symlink_metadata(&custom).is_ok()
                || std::fs::symlink_metadata(&canon).is_ok();
            cache_cred_targets.push((custom, canon.clone(), canon, exists));
        }
        Self {
            home: home.to_path_buf(),
            canon_home,
            sensitive_home_targets,
            cache_cred_targets,
        }
    }

    fn add_extra_sensitive(&mut self, target: PathBuf) {
        let canon = resolve_best_effort(&target);
        self.sensitive_home_targets
            .push((target, canon.clone(), canon));
    }

    fn is_sensitive(&self, path: &Path, canon_path: &Path) -> bool {
        if is_system_denylisted_path(path, canon_path) {
            return true;
        }
        if path_eq_fs(path, &self.home)
            || path_eq_fs(canon_path, &self.canon_home)
            || path_starts_with_fs(&self.canon_home, canon_path)
        {
            return true;
        }
        for (target, canon_target, via_canon) in &self.sensitive_home_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(target, path)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_target, canon_path)
                || path_starts_with_fs(canon_path, via_canon)
                || path_starts_with_fs(via_canon, canon_path)
            {
                return true;
            }
        }
        false
    }

    fn is_cache_credential(&self, path: &Path, canon_path: &Path) -> bool {
        for (target, canon_target, via_canon, _) in &self.cache_cred_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_path, via_canon)
            {
                return true;
            }
        }
        false
    }

    fn has_existing_cache_credentials_under(&self, dir: &Path, canon_dir: &Path) -> bool {
        for (target, canon_target, via_canon, exists) in &self.cache_cred_targets {
            if *exists
                && (path_starts_with_fs(target, dir)
                    || path_starts_with_fs(via_canon, canon_dir)
                    || path_starts_with_fs(canon_target, canon_dir))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` when `path` is a strict ancestor of at least one sensitive target inside
    /// `home` (e.g. `~/.config` for `~/.config/gh`, or `~/.cargo` when `~/.cargo/credentials*`
    /// exists), while not itself being a sensitive target or inside one.
    fn is_sensitive_parent_dir(&self, path: &Path, canon_path: &Path) -> bool {
        let mut is_strict_ancestor = false;
        for (target, canon_target, via_canon) in &self.sensitive_home_targets {
            if path_starts_with_fs(path, target)
                || path_starts_with_fs(canon_path, canon_target)
                || path_starts_with_fs(canon_path, via_canon)
            {
                return false;
            }
            if path_starts_with_fs(target, path)
                || path_starts_with_fs(canon_target, canon_path)
                || path_starts_with_fs(via_canon, canon_path)
            {
                is_strict_ancestor = true;
            }
        }
        if is_strict_ancestor {
            return true;
        }
        self.has_existing_cache_credentials_under(path, canon_path)
    }
}

fn is_disallowed_external_symlink_target(resolved: &Path) -> bool {
    const DISALLOWED_PREFIXES: &[&str] = &[
        "/dev",
        "/proc",
        "/run",
        "/tmp",
        "/var/tmp",
        "/private/tmp",
        "/private/var/tmp",
    ];
    DISALLOWED_PREFIXES
        .iter()
        .any(|prefix| path_starts_with_fs(resolved, Path::new(prefix)))
}

fn collect_nonsensitive_home_entries(
    dir: &Path,
    ctx: &HomeSensitiveContext,
    out: &mut Vec<PathBuf>,
    allow_external_symlinks: bool,
    carve_workspace: Option<&Path>,
) {
    let root_canon = resolve_best_effort(dir);
    let mut visited = std::collections::HashSet::new();
    let mut seen_out: std::collections::HashSet<PathBuf> = out.iter().cloned().collect();
    collect_nonsensitive_home_entries_inner(
        dir,
        &root_canon,
        &root_canon,
        ctx,
        out,
        &mut seen_out,
        &mut visited,
        0,
        allow_external_symlinks,
        carve_workspace,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_nonsensitive_home_entries_inner(
    dir: &Path,
    dir_canon: &Path,
    root_dir: &Path,
    ctx: &HomeSensitiveContext,
    out: &mut Vec<PathBuf>,
    seen_out: &mut std::collections::HashSet<PathBuf>,
    visited: &mut std::collections::HashSet<PathBuf>,
    depth: usize,
    allow_external_symlinks: bool,
    carve_workspace: Option<&Path>,
) {
    if depth > 8 || !visited.insert(dir_canon.to_path_buf()) {
        return;
    }
    if let Some(ws) = carve_workspace
        && (dir_canon == ws || path_starts_with_fs(dir_canon, ws))
    {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for child in children {
        let Ok(meta) = std::fs::symlink_metadata(&child) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            // Never recurse through symlinks (prevents symlink loops/escapes out of `$HOME`);
            // reject targets escaping `root_dir` when populating read-write paths, and reject
            // any target that is sensitive, a sensitive parent dir, or holds cache credentials.
            let Some(resolved) = resolve_best_effort_depth(&child, 0) else {
                continue;
            };
            if let Some(ws) = carve_workspace
                && (resolved == ws
                    || path_starts_with_fs(&resolved, ws)
                    || path_starts_with_fs(ws, &resolved))
            {
                continue;
            }
            if !allow_external_symlinks && !path_starts_with_fs(&resolved, root_dir) {
                continue;
            }
            if !ctx.is_sensitive(&child, &resolved)
                && !ctx.is_sensitive(&resolved, &resolved)
                && !is_disallowed_external_symlink_target(&resolved)
                && !ctx.is_cache_credential(&child, &resolved)
                && !ctx.is_cache_credential(&resolved, &resolved)
                && !ctx.is_sensitive_parent_dir(&resolved, &resolved)
                && !ctx.has_existing_cache_credentials_under(&resolved, &resolved)
                && seen_out.insert(resolved.clone())
            {
                out.push(resolved);
            }
            continue;
        }
        // `child` is a direct non-symlink entry inside `dir_canon`, so joining its file name onto
        // `dir_canon` gives its canonical path without an extra `canonicalize` syscall.
        let child_canon = child
            .file_name()
            .map_or_else(|| resolve_best_effort(&child), |name| dir_canon.join(name));
        if let Some(ws) = carve_workspace {
            if child_canon == ws || path_starts_with_fs(&child_canon, ws) {
                continue;
            }
            if meta.file_type().is_dir() && path_starts_with_fs(ws, &child_canon) {
                collect_nonsensitive_home_entries_inner(
                    &child,
                    &child_canon,
                    root_dir,
                    ctx,
                    out,
                    seen_out,
                    visited,
                    depth + 1,
                    allow_external_symlinks,
                    carve_workspace,
                );
                continue;
            }
        }
        if meta.file_type().is_dir() && ctx.is_sensitive_parent_dir(&child, &child_canon) {
            collect_nonsensitive_home_entries_inner(
                &child,
                &child_canon,
                root_dir,
                ctx,
                out,
                seen_out,
                visited,
                depth + 1,
                allow_external_symlinks,
                carve_workspace,
            );
        } else if !ctx.is_sensitive(&child, &child_canon)
            && !ctx.is_cache_credential(&child, &child_canon)
            && seen_out.insert(child_canon.clone())
        {
            out.push(child_canon);
        }
    }
}

#[cfg(target_os = "linux")]
fn cached_bwrap_path() -> PathBuf {
    static BWRAP: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BWRAP
        .get_or_init(|| find_in_path("bwrap").unwrap_or_else(|| PathBuf::from("bwrap")))
        .clone()
}

#[cfg(target_os = "linux")]
fn find_in_path(bin: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        // Ignore relative PATH entries (e.g. `.`) to prevent hijacking the sandbox binary in untrusted dirs.
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(bin);
        if let Ok(meta) = std::fs::metadata(&candidate)
            && meta.is_file()
            && (meta.permissions().mode() & 0o111) != 0
        {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn probe_bwrap_usable() -> bool {
    use std::sync::OnceLock;
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| {
        let Some(bwrap_bin) = find_in_path("bwrap") else {
            return false;
        };
        std::process::Command::new(bwrap_bin)
            .args([
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--unshare-net",
                "--cap-drop",
                "ALL",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--",
                "/bin/sh",
                "-c",
                "true",
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

#[cfg(target_os = "linux")]
fn detect_linux_backend() -> Option<LinuxSandboxBackend> {
    if probe_bwrap_usable() {
        return Some(LinuxSandboxBackend::Bubblewrap);
    }
    landlock::probe_abi_version().map(|abi_version| LinuxSandboxBackend::Landlock { abi_version })
}

#[cfg(target_os = "linux")]
mod landlock {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::sync::OnceLock;

    use super::LandlockPolicy;

    // Landlock syscall numbers are architecture-independent across modern Linux (x86_64, aarch64, etc.).
    const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const FS_EXECUTE: u64 = 1 << 0;
    const FS_WRITE_FILE: u64 = 1 << 1;
    const FS_READ_FILE: u64 = 1 << 2;
    const FS_READ_DIR: u64 = 1 << 3;
    const FS_REMOVE_DIR: u64 = 1 << 4;
    const FS_REMOVE_FILE: u64 = 1 << 5;
    const FS_MAKE_CHAR: u64 = 1 << 6;
    const FS_MAKE_DIR: u64 = 1 << 7;
    const FS_MAKE_REG: u64 = 1 << 8;
    const FS_MAKE_SOCK: u64 = 1 << 9;
    const FS_MAKE_FIFO: u64 = 1 << 10;
    const FS_MAKE_BLOCK: u64 = 1 << 11;
    const FS_MAKE_SYM: u64 = 1 << 12;
    const FS_REFER: u64 = 1 << 13; // ABI v2 (Linux 5.19)
    const FS_TRUNCATE: u64 = 1 << 14; // ABI v3 (Linux 6.2)
    const FS_IOCTL_DEV: u64 = 1 << 15; // ABI v5 (Linux 6.10)

    const NET_BIND_TCP: u64 = 1 << 0; // ABI v4 (Linux 6.7)
    const NET_CONNECT_TCP: u64 = 1 << 1; // ABI v4 (Linux 6.7)
    const SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0; // ABI v6 (Linux 6.12)
    const SCOPE_SIGNAL: u64 = 1 << 1; // ABI v6 (Linux 6.12)

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
        scoped: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: libc::c_int,
    }

    pub(super) struct PreparedRule {
        path: CString,
        allowed_access: u64,
        required: bool,
        allow_symlink: bool,
    }

    /// Pre-validated Landlock ruleset ready for async-signal-safe application inside `pre_exec`.
    pub(super) struct PreparedLandlock {
        abi_version: u32,
        handled_access_fs: u64,
        handled_access_net: u64,
        rules: Vec<PreparedRule>,
    }

    pub(super) fn probe_abi_version() -> Option<u32> {
        static ABI: OnceLock<Option<u32>> = OnceLock::new();
        *ABI.get_or_init(|| {
            // SAFETY: querying the supported Landlock ABI version with NULL attr and size 0.
            let res = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    std::ptr::null::<libc::c_void>(),
                    0usize,
                    LANDLOCK_CREATE_RULESET_VERSION as libc::c_ulong,
                )
            };
            if res >= 1 { Some(res as u32) } else { None }
        })
    }

    fn handled_fs_for_abi(abi: u32) -> u64 {
        let mut mask = FS_EXECUTE
            | FS_WRITE_FILE
            | FS_READ_FILE
            | FS_READ_DIR
            | FS_REMOVE_DIR
            | FS_REMOVE_FILE
            | FS_MAKE_CHAR
            | FS_MAKE_DIR
            | FS_MAKE_REG
            | FS_MAKE_SOCK
            | FS_MAKE_FIFO
            | FS_MAKE_BLOCK
            | FS_MAKE_SYM;
        if abi >= 2 {
            mask |= FS_REFER;
        }
        if abi >= 3 {
            mask |= FS_TRUNCATE;
        }
        if abi >= 5 {
            mask |= FS_IOCTL_DEV;
        }
        mask
    }

    fn ro_access(is_dir: bool, _abi: u32) -> u64 {
        let mut mask = FS_EXECUTE | FS_READ_FILE;
        if is_dir {
            mask |= FS_READ_DIR;
        }
        mask
    }

    fn rw_access(is_dir: bool, abi: u32) -> u64 {
        if is_dir {
            handled_fs_for_abi(abi)
        } else {
            let mut mask = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE;
            if abi >= 3 {
                mask |= FS_TRUNCATE;
            }
            if abi >= 5 {
                mask |= FS_IOCTL_DEV;
            }
            mask
        }
    }

    impl PreparedLandlock {
        #[cfg(test)]
        pub(super) fn from_policy(policy: &LandlockPolicy, abi_version: u32) -> Self {
            Self::from_policy_with_required(policy, abi_version, &[])
                .expect("empty required paths cannot fail preparation")
        }

        #[cfg(test)]
        pub(super) fn rule_count(&self) -> usize {
            self.rules.len()
        }

        pub(super) fn from_policy_with_required(
            policy: &LandlockPolicy,
            abi_version: u32,
            required_paths: &[std::path::PathBuf],
        ) -> Result<Self, String> {
            let handled_access_fs = handled_fs_for_abi(abi_version);
            let handled_access_net = if policy.block_tcp_network && abi_version >= 4 {
                NET_BIND_TCP | NET_CONNECT_TCP
            } else {
                0
            };

            let mut rules = Vec::with_capacity(
                policy.read_only_paths.len()
                    + policy.read_dir_only_paths.len()
                    + policy.read_write_paths.len(),
            );

            for p in &policy.read_only_paths {
                let allow_symlink = p == std::path::Path::new("/proc/self");
                let meta_res = if allow_symlink {
                    std::fs::metadata(p)
                } else {
                    std::fs::symlink_metadata(p)
                };
                if let Ok(meta) = meta_res
                    && (allow_symlink || !meta.file_type().is_symlink())
                    && let Ok(cpath) = CString::new(p.as_os_str().as_bytes())
                {
                    rules.push(PreparedRule {
                        path: cpath,
                        allowed_access: ro_access(meta.is_dir(), abi_version),
                        required: false,
                        allow_symlink,
                    });
                }
            }
            for p in &policy.read_dir_only_paths {
                if let Ok(meta) = std::fs::symlink_metadata(p)
                    && !meta.file_type().is_symlink()
                    && meta.is_dir()
                    && let Ok(cpath) = CString::new(p.as_os_str().as_bytes())
                {
                    rules.push(PreparedRule {
                        path: cpath,
                        allowed_access: FS_READ_DIR,
                        required: false,
                        allow_symlink: false,
                    });
                }
            }
            for p in &policy.read_write_paths {
                let required = required_paths.iter().any(|req| req == p);
                match std::fs::symlink_metadata(p) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        if required {
                            return Err(format!(
                                "required Landlock path `{}` is a symlink",
                                p.display()
                            ));
                        }
                    }
                    Ok(meta) => match CString::new(p.as_os_str().as_bytes()) {
                        Ok(cpath) => {
                            rules.push(PreparedRule {
                                path: cpath,
                                allowed_access: rw_access(meta.is_dir(), abi_version),
                                required,
                                allow_symlink: false,
                            });
                        }
                        Err(err) if required => {
                            return Err(format!(
                                "required Landlock path `{}` contains interior NUL byte: {err}",
                                p.display()
                            ));
                        }
                        Err(_) => {}
                    },
                    Err(err) if required => {
                        return Err(format!(
                            "required Landlock path `{}` is inaccessible: {err}",
                            p.display()
                        ));
                    }
                    Err(_) => {}
                }
            }

            for req in required_paths {
                if !policy.read_write_paths.iter().any(|p| p == req) {
                    return Err(format!(
                        "required Landlock path `{}` was excluded from the read-write policy",
                        req.display()
                    ));
                }
            }

            Ok(Self {
                abi_version,
                handled_access_fs,
                handled_access_net,
                rules,
            })
        }

        /// Applies the Landlock ruleset in the forked child process right before `exec`.
        /// Uses strictly async-signal-safe raw syscalls with zero heap allocations.
        pub(super) fn apply_in_child(&self) -> std::io::Result<()> {
            let scoped = if self.abi_version >= 6 {
                SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL
            } else {
                0
            };
            let attr = LandlockRulesetAttr {
                handled_access_fs: self.handled_access_fs,
                handled_access_net: self.handled_access_net,
                scoped,
            };
            let attr_size: usize = if self.abi_version >= 6 {
                std::mem::size_of::<LandlockRulesetAttr>()
            } else if self.abi_version >= 4 {
                std::mem::size_of::<u64>() * 2
            } else {
                std::mem::size_of::<u64>()
            };

            // SAFETY: valid pointer to repr(C) `LandlockRulesetAttr` sized for the kernel ABI.
            let ruleset_fd = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_CREATE_RULESET,
                    &attr as *const LandlockRulesetAttr,
                    attr_size,
                    0 as libc::c_ulong,
                )
            };
            if ruleset_fd < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let ruleset_fd = ruleset_fd as libc::c_int;

            for rule in &self.rules {
                // SAFETY: `rule.path` is a NUL-terminated CString prepared prior to `fork`.
                // Use `O_NOFOLLOW` on every path except `/proc/self` so a symlink swapped in by a
                // sandboxed process can never grant Landlock rules to an arbitrary host target.
                let open_flags = if rule.allow_symlink {
                    libc::O_PATH | libc::O_CLOEXEC
                } else {
                    libc::O_PATH | libc::O_CLOEXEC | libc::O_NOFOLLOW
                };
                let fd = unsafe { libc::open(rule.path.as_ptr(), open_flags) };
                if fd < 0 {
                    if rule.required {
                        let err = std::io::Error::last_os_error();
                        unsafe {
                            libc::close(ruleset_fd);
                        }
                        return Err(err);
                    }
                    continue;
                }
                // `open(..., O_PATH | O_NOFOLLOW)` returns an `O_PATH` fd to the symlink inode
                // itself rather than failing with `ELOOP`; verify with `fstat` and reject symlinks.
                if !rule.allow_symlink {
                    let mut st: libc::stat = unsafe { std::mem::zeroed() };
                    let fstat_rc = unsafe { libc::fstat(fd, &mut st) };
                    if fstat_rc < 0 || (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                        unsafe {
                            libc::close(fd);
                        }
                        if rule.required {
                            let err = if fstat_rc < 0 {
                                std::io::Error::last_os_error()
                            } else {
                                std::io::Error::from_raw_os_error(libc::ELOOP)
                            };
                            unsafe {
                                libc::close(ruleset_fd);
                            }
                            return Err(err);
                        }
                        continue;
                    }
                }
                let path_beneath = LandlockPathBeneathAttr {
                    allowed_access: rule.allowed_access,
                    parent_fd: fd,
                };
                // SAFETY: valid packed `LandlockPathBeneathAttr` referencing open `O_PATH` fd.
                let rc = unsafe {
                    libc::syscall(
                        SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd as libc::c_long,
                        LANDLOCK_RULE_PATH_BENEATH as libc::c_ulong,
                        &path_beneath as *const LandlockPathBeneathAttr,
                        0 as libc::c_ulong,
                    )
                };
                let add_err = if rc < 0 && rule.required {
                    Some(std::io::Error::last_os_error())
                } else {
                    None
                };
                // SAFETY: closing the temporary `O_PATH` descriptor.
                unsafe {
                    libc::close(fd);
                }
                if let Some(err) = add_err {
                    unsafe {
                        libc::close(ruleset_fd);
                    }
                    return Err(err);
                }
                if rc < 0 {
                    continue;
                }
            }

            // Landlock requires `PR_SET_NO_NEW_PRIVS` before `landlock_restrict_self`.
            // SAFETY: standard `prctl` call with pointer-width integer arguments.
            if unsafe {
                libc::prctl(
                    libc::PR_SET_NO_NEW_PRIVS,
                    1 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                )
            } != 0
            {
                let err = std::io::Error::last_os_error();
                unsafe {
                    libc::close(ruleset_fd);
                }
                return Err(err);
            }

            // SAFETY: enforces the finalized ruleset on the current child process.
            let restrict_rc = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_RESTRICT_SELF,
                    ruleset_fd as libc::c_long,
                    0 as libc::c_ulong,
                )
            };
            let restrict_err = if restrict_rc < 0 {
                Some(std::io::Error::last_os_error())
            } else {
                None
            };
            unsafe {
                libc::close(ruleset_fd);
            }
            if let Some(err) = restrict_err {
                return Err(err);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sandbox_modes() {
        assert_eq!(SandboxMode::parse("off"), Some(SandboxMode::Off));
        assert_eq!(SandboxMode::parse("workspace"), Some(SandboxMode::Workspace));
        assert_eq!(SandboxMode::parse("workspace-net"), Some(SandboxMode::WorkspaceNet));
        assert!(SandboxMode::Workspace.is_enabled());
        assert!(!SandboxMode::Workspace.allows_network());
        assert!(SandboxMode::WorkspaceNet.allows_network());
    }

    #[cfg(unix)]
    #[test]
    fn builds_seatbelt_profile_confining_writes_and_hiding_credentials() {
        let ws = Path::new("/Users/dev/project");
        let home = Path::new("/Users/dev");
        let tmp = Path::new("/var/folders/tmp");

        let offline = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
        assert!(offline.contains("(deny default)"));
        assert!(offline.contains("(subpath \"/Users/dev/project\")"));
        assert!(offline.contains("(deny file-read* (subpath \"/Users/dev/.ssh\")"));
        assert!(offline.contains("(deny file-read* (subpath \"/Users/dev/.aws\")"));
        assert!(!offline.contains("(allow network*)"));

        let online = build_macos_seatbelt_profile(ws, Some(home), tmp, true);
        assert!(!online.contains("(allow network*)"), "WorkspaceNet must not emit blanket network*:\n{online}");
        assert!(online.contains("(allow network-outbound (remote ip))"), "{online}");
        assert!(online.contains("(allow network-inbound (local ip))"), "{online}");
        assert!(online.contains("(allow network-bind (local ip))"), "{online}");
        assert!(online.contains("(allow network-outbound (remote unix-socket"), "{online}");
    }

    #[test]
    fn builds_bwrap_args_with_ro_root_rw_workspace_and_network_toggle() {
        let ws = Path::new("/home/dev/project");
        let offline = build_linux_bwrap_args(ws, None, "/bin/sh", "cargo test", false);
        assert!(offline.contains(&"--ro-bind".to_string()));
        assert!(offline.contains(&"--bind".to_string()));
        assert!(offline.contains(&"--unshare-net".to_string()));
        assert_eq!(offline.last().map(String::as_str), Some("cargo test"));

        let online = build_linux_bwrap_args(ws, None, "/bin/sh", "cargo test", true);
        assert!(!online.contains(&"--unshare-net".to_string()));
    }

    #[test]
    fn bwrap_masks_both_credential_dirs_and_files() {
        let dir = std::env::temp_dir().join(format!("entropy-bwrap-mask-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ssh = dir.join(".ssh");
        let netrc = dir.join(".netrc");
        let git_creds = dir.join(".git-credentials");
        std::fs::create_dir_all(&ssh).unwrap();
        std::fs::write(&netrc, "machine example.com password secret\n").unwrap();
        std::fs::write(&git_creds, "https://user:token@github.com\n").unwrap();

        let ws = dir.join("project");
        let args = build_linux_bwrap_args(&ws, Some(&dir), "/bin/sh", "ls", false);

        // Directory `.ssh` is masked with `--tmpfs`.
        let ssh_pos = args.iter().position(|a| a == &ssh.display().to_string()).unwrap();
        assert_eq!(args[ssh_pos - 1], "--tmpfs");

        // Regular files `.netrc` and `.git-credentials` are masked with `--ro-bind /dev/null <path>`.
        for file in [&netrc, &git_creds] {
            let pos = args.iter().position(|a| a == &file.display().to_string()).unwrap();
            assert_eq!(args[pos - 1], "/dev/null");
            assert_eq!(args[pos - 2], "--ro-bind");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn extra_writable_paths_allow_caches_but_reject_sensitive_credential_dirs() {
        let dir = std::env::temp_dir().join(format!("entropy-sb-extras-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cargo_cache = dir.join(".cargo");
        let ssh_dir = dir.join(".ssh");
        let ws = dir.join("project");
        std::fs::create_dir_all(&cargo_cache).unwrap();
        std::fs::create_dir_all(&ssh_dir).unwrap();
        std::fs::create_dir_all(&ws).unwrap();

        let extras = vec![cargo_cache.clone(), ssh_dir.clone(), PathBuf::from("/"), dir.join(".config")];

        let sbpl = build_macos_seatbelt_profile_with_extras(&ws, Some(&dir), &dir, false, &extras);
        let canon_cargo = std::fs::canonicalize(&cargo_cache).unwrap();
        assert!(sbpl.contains(&format!("(subpath \"{}\")", canon_cargo.display())), "{sbpl}");
        // `.ssh`, `/`, and `.config` (ancestor of `.config/gh`) must never appear in `(allow file-write* ...)`.
        let allow_write_block = sbpl
            .split("(allow file-write*")
            .nth(1)
            .unwrap()
            .split("(deny file-read*")
            .next()
            .unwrap();
        assert!(!allow_write_block.contains(".ssh"), "sensitive dir leaked into write rules:\n{allow_write_block}");
        assert!(!allow_write_block.contains(".config"), "sensitive ancestor leaked into write rules:\n{allow_write_block}");
        assert!(!allow_write_block.contains("(subpath \"/\")"), "root leaked into write rules:\n{allow_write_block}");
        // Seatbelt must also emit `(deny file-write* ...)` AFTER `(allow file-write* ...)`.
        assert!(sbpl.contains("(deny file-write* (subpath \"") && sbpl.contains(".ssh"), "{sbpl}");

        #[cfg(unix)]
        {
            let link_to_ssh = dir.join("cache-link");
            std::os::unix::fs::symlink(&ssh_dir, &link_to_ssh).unwrap();
            let sbpl_link = build_macos_seatbelt_profile_with_extras(
                &ws,
                Some(&dir),
                &dir,
                false,
                std::slice::from_ref(&link_to_ssh),
            );
            let write_sec_link = sbpl_link
                .split("(allow file-write*")
                .nth(1)
                .unwrap()
                .split("(deny file-read*")
                .next()
                .unwrap();
            assert!(!write_sec_link.contains("cache-link"), "symlink to .ssh leaked into write rules:\n{write_sec_link}");
        }

        let bwrap = build_linux_bwrap_args_with_extras(&ws, Some(&dir), "/bin/sh", "cargo test", false, &extras);
        assert!(bwrap.contains(&"--unshare-pid".to_string()));
        assert!(bwrap.contains(&"--unshare-ipc".to_string()));
        assert!(bwrap.contains(&"--unshare-uts".to_string()));
        assert!(bwrap.contains(&"--new-session".to_string()));
        let cargo_str = canon_cargo.display().to_string();
        assert!(bwrap.windows(3).any(|w| w == ["--bind", cargo_str.as_str(), cargo_str.as_str()]), "{bwrap:?}");
        let ssh_str = ssh_dir.display().to_string();
        assert!(!bwrap.windows(3).any(|w| w == ["--bind", ssh_str.as_str(), ssh_str.as_str()]), "{bwrap:?}");
        // Credential masks must appear AFTER workspace `--bind` so even `ws == home` cannot unmask them.
        let canon_ws = std::fs::canonicalize(&ws).unwrap().display().to_string();
        let ws_bind_pos = bwrap.iter().position(|a| a == &canon_ws).unwrap();
        let ssh_mask_pos = bwrap.iter().rposition(|a| a == &ssh_str).unwrap();
        assert!(ssh_mask_pos > ws_bind_pos, "bwrap credential mask must follow workspace bind: {bwrap:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn landlock_policy_allows_workspace_and_caches_while_excluding_sensitive_credentials() {
        let dir = std::env::temp_dir().join(format!("entropy-landlock-pol-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ws = dir.join("project");
        let cargo_cache = dir.join(".cargo");
        let ssh_dir = dir.join(".ssh");
        let aws_dir = dir.join(".aws");
        let gh_dir = dir.join(".config/gh");
        let git_cfg_dir = dir.join(".config/git");
        let tmp = dir.join("tmp");
        for d in [&ws, &cargo_cache, &ssh_dir, &aws_dir, &gh_dir, &git_cfg_dir, &tmp] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(dir.join(".netrc"), "secret").unwrap();
        std::fs::write(dir.join(".bashrc"), "export PATH=$PATH").unwrap();

        let extras = vec![cargo_cache.clone(), ssh_dir.clone(), PathBuf::from("/"), dir.join(".config")];
        let pol = build_linux_landlock_policy(&ws, Some(&dir), &tmp, false, &extras);

        assert!(pol.block_tcp_network);
        let canon_ws = std::fs::canonicalize(&ws).unwrap();
        let canon_cargo = std::fs::canonicalize(&cargo_cache).unwrap();
        let canon_git_cfg = std::fs::canonicalize(&git_cfg_dir).unwrap();
        let canon_bashrc = std::fs::canonicalize(dir.join(".bashrc")).unwrap();

        assert!(pol.read_write_paths.contains(&canon_ws), "{pol:?}");
        assert!(pol.read_write_paths.contains(&canon_cargo), "{pol:?}");
        assert!(pol.read_only_paths.contains(&canon_git_cfg), "non-sensitive ~/.config/git should stay readable: {pol:?}");
        assert!(pol.read_only_paths.contains(&canon_bashrc), "non-sensitive ~/.bashrc should stay readable: {pol:?}");

        // Neither `/` nor `$HOME` nor any sensitive credential dir/file may appear in ANY allow-list.
        let canon_home = std::fs::canonicalize(&dir).unwrap();
        let canon_config = std::fs::canonicalize(dir.join(".config")).unwrap();
        for p in pol.read_only_paths.iter().chain(pol.read_write_paths.iter()) {
            let s = p.display().to_string();
            assert_ne!(p, &PathBuf::from("/"), "root `/` must never be allowed in Landlock");
            assert_ne!(p, &canon_home, "$HOME must never be allowed wholesale in Landlock");
            assert_ne!(p, &canon_config, "~/.config must never be allowed wholesale in Landlock");
            assert!(!s.contains(".ssh"), "sensitive .ssh leaked into Landlock policy: {s}");
            assert!(!s.contains(".aws"), "sensitive .aws leaked into Landlock policy: {s}");
            assert!(!s.contains(".netrc"), "sensitive .netrc leaked into Landlock policy: {s}");
            assert!(!s.ends_with("/gh") && !s.contains("/.config/gh"), "sensitive .config/gh leaked: {s}");
        }

        // Even if the user opens `$HOME` directly as the workspace, sensitive dirs stay excluded.
        let home_ws_pol = build_linux_landlock_policy(&dir, Some(&dir), &tmp, true, &[]);
        assert!(!home_ws_pol.block_tcp_network);
        assert!(!home_ws_pol.read_write_paths.contains(&canon_home));
        assert!(home_ws_pol.read_write_paths.iter().all(|p| !p.display().to_string().contains(".ssh")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_landlock_enforces_workspace_write_and_credential_isolation() {
        let Some(abi) = landlock::probe_abi_version() else {
            // Skip gracefully on pre-5.13 kernels where Landlock is disabled.
            return;
        };
        // Place the synthetic `$HOME` outside `/tmp` (which Landlock always allows read-write)
        // so writes to `outside/` and reads of `.ssh/` are genuinely restricted by the ruleset.
        let base_dir = std::env::current_dir()
            .map(|d| d.join("target"))
            .unwrap_or_else(|_| std::env::temp_dir());
        let dir = base_dir.join(format!("entropy-ll-exec-{}", std::process::id()));
        let resolved_dir = resolve_best_effort(&dir);
        if resolved_dir.starts_with("/tmp") || resolved_dir.starts_with("/var/tmp") {
            return;
        }
        struct CleanupGuard(PathBuf);
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _cleanup = CleanupGuard(dir.clone());

        let ws = dir.join("workspace");
        let outside = dir.join("outside");
        let ssh = dir.join(".ssh");
        let tmp = std::env::temp_dir();
        for d in [&ws, &outside, &ssh] {
            std::fs::create_dir_all(d).unwrap();
        }
        let secret_file = ssh.join("id_test");
        std::fs::write(&secret_file, "TOP_SECRET_KEY").unwrap();

        let policy = build_linux_landlock_policy(&ws, Some(&dir), &tmp, true, &[]);
        let run_under_landlock = |shell_cmd: &str| {
            let prepared = landlock::PreparedLandlock::from_policy(&policy, abi);
            let mut cmd = std::process::Command::new("/bin/sh");
            cmd.args(["-c", shell_cmd]).current_dir(&ws);
            use std::os::unix::process::CommandExt as _;
            unsafe {
                cmd.pre_exec(move || prepared.apply_in_child());
            }
            cmd.output().expect("spawn landlock child")
        };

        // 1. Writing inside workspace succeeds.
        let ok_ws = run_under_landlock("echo hello > ok.txt && cat ok.txt");
        assert!(ok_ws.status.success(), "workspace write failed: {}", String::from_utf8_lossy(&ok_ws.stderr));
        assert_eq!(String::from_utf8_lossy(&ok_ws.stdout).trim(), "hello");

        // 2. Writing outside workspace (into read-only sibling dir) is blocked.
        let denied_write = run_under_landlock(&format!("echo bad > {}/escape.txt", outside.display()));
        assert!(!denied_write.status.success(), "write outside workspace should be denied by Landlock");
        assert!(!outside.join("escape.txt").exists());

        // 3. Reading sensitive ~/.ssh/id_test is blocked.
        let denied_read = run_under_landlock(&format!("cat {}", secret_file.display()));
        assert!(!denied_read.status.success(), "reading ~/.ssh should be denied by Landlock");
        assert!(!String::from_utf8_lossy(&denied_read.stdout).contains("TOP_SECRET_KEY"));

        // 4. Reading parent process environment via `/proc/$PPID/environ` is blocked.
        let denied_ppid = run_under_landlock(&format!("cat /proc/{}/environ", std::process::id()));
        assert!(
            !denied_ppid.status.success(),
            "reading /proc/$PPID/environ should be denied by Landlock"
        );
    }

    #[cfg(unix)]
    #[test]
    fn landlock_home_enumeration_ignores_self_symlink_loops() {
        let dir = std::env::temp_dir().join(format!("entropy-ll-loop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".config/gh")).unwrap();
        std::fs::create_dir_all(dir.join("notes")).unwrap();
        // Self-referential symlink inside `$HOME` must not recurse infinitely or leak `$HOME`.
        std::os::unix::fs::symlink(&dir, dir.join("loop_home")).unwrap();

        let ws = dir.join("notes");
        let tmp = std::env::temp_dir();
        let policy = build_linux_landlock_policy(&ws, Some(&dir), &tmp, true, &[]);
        let canon_dir = resolve_best_effort(&dir);
        assert!(
            !policy.read_only_paths.contains(&canon_dir),
            "symlink to $HOME must not leak $HOME into read_only_paths"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn sandbox_hides_entropy_config_rejects_unsafe_tmpdir_and_masks_run() {
        let dir = std::env::temp_dir().join(format!("entropy-sb-hardening-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ws = dir.join("project");
        let entropy_cfg = dir.join(".config/entropy");
        let cargo_dir = dir.join(".cargo");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&entropy_cfg).unwrap();
        std::fs::create_dir_all(&cargo_dir).unwrap();
        std::fs::write(entropy_cfg.join("config.toml"), "api_key = \"sk-secret\"\n").unwrap();
        std::fs::write(cargo_dir.join("credentials.toml"), "token = \"crates-secret\"\n").unwrap();
        std::fs::create_dir_all(cargo_dir.join("registry")).unwrap();

        // Seatbelt: hides `.config/entropy`, rejects unsafe `TMPDIR=/` or `$HOME`, no blanket mach-lookup.
        let sbpl = build_macos_seatbelt_profile(&ws, Some(&dir), Path::new("/"), false);
        assert!(sbpl.contains(".config/entropy"), "{sbpl}");
        assert!(!sbpl.contains("(allow mach-lookup)\n"), "blanket mach-lookup must be replaced");
        assert!(!sbpl.contains("(allow network-outbound (local unix))"), "blanket unix sockets must be scoped");
        let write_block = sbpl.split("(allow file-write*").nth(1).unwrap().split("(deny file-read*").next().unwrap();
        assert!(!write_block.contains("(subpath \"/\")"), "unsafe TMPDIR=/ leaked into write rules");

        // Bubblewrap: masks `/run` and isolates IPC/UTS/caps.
        let bwrap = build_linux_bwrap_args(&ws, Some(&dir), "/bin/sh", "ls", false);
        assert!(bwrap.windows(2).any(|w| w == ["--tmpfs", "/run"]));
        assert!(bwrap.contains(&"--unshare-ipc".to_string()));
        assert!(bwrap.windows(2).any(|w| w == ["--cap-drop", "ALL"]));

        // Landlock: excludes `.config/entropy`, `/run`, `/proc`, unsafe `TMPDIR=$HOME`, and `.cargo/credentials.toml`.
        let ll = build_linux_landlock_policy(&ws, Some(&dir), &dir, false, std::slice::from_ref(&cargo_dir));
        let canon_home = resolve_best_effort(&dir);
        for p in ll.read_only_paths.iter().chain(ll.read_write_paths.iter()) {
            let s = p.display().to_string();
            assert_ne!(p, &PathBuf::from("/run"));
            assert_ne!(p, &PathBuf::from("/proc"));
            assert_ne!(p, &canon_home);
            assert!(!s.contains(".config/entropy"), "leaked .config/entropy: {s}");
            assert!(!s.contains("credentials.toml"), "leaked .cargo/credentials.toml: {s}");
        }
        assert!(is_sensitive_sandbox_env_var("ANTHROPIC_API_KEY"));
        assert!(is_sensitive_sandbox_env_var("AWS_SECRET_ACCESS_KEY"));
        assert!(is_sensitive_sandbox_env_var("GH_TOKEN"));
        assert!(is_sensitive_sandbox_env_var("CARGO_REGISTRY_TOKEN"));
        assert!(!is_sensitive_sandbox_env_var("PATH"));
        assert!(!is_sensitive_sandbox_env_var("CARGO_HOME"));
        assert!(!is_sensitive_sandbox_env_var("HOME"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn seatbelt_scopes_unix_sockets_and_scrubs_tmux() {
        let ws = Path::new("/Users/dev/project");
        let home = Path::new("/Users/dev");
        let dedicated_tmp = Path::new("/var/folders/entropy-sb-dedicated");

        for allow_net in [false, true] {
            let sbpl = build_macos_seatbelt_profile(ws, Some(home), dedicated_tmp, allow_net);
            assert!(!sbpl.contains("(allow network*)"), "{sbpl}");
            assert!(
                sbpl.contains("(allow network-outbound (remote unix-socket (require-any"),
                "remote unix-socket must wrap subpaths in require-any:\n{sbpl}"
            );
            assert!(
                sbpl.contains("(allow network-inbound (local unix-socket (require-any"),
                "local unix-socket inbound must wrap subpaths in require-any:\n{sbpl}"
            );
            assert!(
                sbpl.contains("(allow network-bind (local unix-socket (require-any"),
                "local unix-socket bind must wrap subpaths in require-any:\n{sbpl}"
            );
            let sock_section = sbpl
                .split("(allow network-outbound (remote unix-socket")
                .nth(1)
                .expect("expected scoped unix-socket section");
            assert!(
                !sock_section.contains("(subpath \"/tmp\")"),
                "blanket /tmp leaked into unix_sock_subpaths:\n{sock_section}"
            );
            assert!(
                !sock_section.contains("(subpath \"/private/tmp\")"),
                "blanket /private/tmp leaked into unix_sock_subpaths:\n{sock_section}"
            );
            assert!(
                sock_section.contains("(subpath \"/var/folders/entropy-sb-dedicated\")"),
                "dedicated temp_dir missing from unix_sock_subpaths:\n{sock_section}"
            );

            // Passing `/tmp` or `/private/tmp` directly must also NOT expose it in unix_sock_subpaths.
            let sbpl_shared_tmp = build_macos_seatbelt_profile(ws, Some(home), Path::new("/private/tmp"), allow_net);
            let sock_shared = sbpl_shared_tmp
                .split("(allow network-outbound (remote unix-socket")
                .nth(1)
                .expect("expected scoped unix-socket section");
            assert!(
                !sock_shared.contains("(subpath \"/private/tmp\")"),
                "shared /private/tmp must not appear in unix_sock_subpaths:\n{sock_shared}"
            );
        }

        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let mut cmd = std::process::Command::new("/bin/sh");
            scrub_sandbox_ipc_env(&mut cmd, &[]);
            let removed: Vec<&std::ffi::OsStr> = cmd
                .get_envs()
                .filter_map(|(k, v)| v.is_none().then_some(k))
                .collect();
            assert!(removed.contains(&std::ffi::OsStr::new("TMUX")), "{removed:?}");
            assert!(removed.contains(&std::ffi::OsStr::new("SSH_AUTH_SOCK")), "{removed:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn landlock_rejects_external_rw_symlinks_and_cache_credential_dir_symlinks() {
        let dir = std::env::temp_dir().join(format!("entropy-ll-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cargo_dir = dir.join(".cargo");
        let dedicated_tmp = dir.join("sb-tmp");
        std::fs::create_dir_all(&cargo_dir).unwrap();
        std::fs::create_dir_all(&dedicated_tmp).unwrap();
        std::fs::write(cargo_dir.join("credentials.toml"), "token = \"secret\"\n").unwrap();

        // Symlink inside `$HOME` pointing outside to `/etc` and symlink pointing to `~/.cargo`.
        let link_etc = dir.join("etc_link");
        let link_cargo = dir.join("cargo_link");
        std::os::unix::fs::symlink("/etc", &link_etc).unwrap();
        std::os::unix::fs::symlink(&cargo_dir, &link_cargo).unwrap();

        // Opening `$HOME` as workspace populates `read_write_paths` via `collect_nonsensitive_home_entries`.
        let policy = build_linux_landlock_policy(&dir, Some(&dir), &dedicated_tmp, false, &[]);
        let canon_etc = resolve_best_effort(Path::new("/etc"));
        let canon_cargo = resolve_best_effort(&cargo_dir);
        let canon_tmp = resolve_best_effort(&dedicated_tmp);

        assert!(
            !policy.read_write_paths.contains(&canon_etc)
                && !policy.read_write_paths.contains(&PathBuf::from("/etc")),
            "external symlink ~/etc_link -> /etc must not elevate /etc into read_write_paths: {:?}",
            policy.read_write_paths
        );
        assert!(
            !policy.read_only_paths.contains(&canon_cargo)
                && !policy.read_write_paths.contains(&canon_cargo),
            "symlink ~/cargo_link -> ~/.cargo (with credentials.toml) must not leak ~/.cargo: {policy:?}"
        );
        assert!(
            policy.read_write_paths.contains(&canon_tmp),
            "dedicated temp dir should be writable: {:?}",
            policy.read_write_paths
        );
        assert!(
            !policy.read_write_paths.contains(&PathBuf::from("/tmp"))
                && !policy.read_write_paths.contains(&PathBuf::from("/var/tmp")),
            "blanket /tmp and /var/tmp should not be exposed in Landlock read_write_paths: {:?}",
            policy.read_write_paths
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn macos_seatbelt_scopes_process_info_to_same_sandbox() {
        let profile = build_macos_seatbelt_profile(
            Path::new("/tmp/entropy-sb-proc-test"),
            Some(Path::new("/Users/tester")),
            Path::new("/tmp/entropy-sb-proc-tmp"),
            false,
        );
        assert!(
            !profile.contains("(allow process*)"),
            "seatbelt profile must not emit blanket `(allow process*)`: {profile}"
        );
        assert!(profile.contains("(allow process-fork)"));
        assert!(profile.contains("(allow process-exec*)"));
        assert!(profile.contains("(allow process-info* (target same-sandbox))"));
    }

    #[cfg(unix)]
    #[test]
    fn landlock_policy_omits_blanket_dev_and_blocks_external_system_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "entropy-sb-landlock-dev-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let home = base.join("home");
        let ws = base.join("ws");
        let tmp = base.join("tmp");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        let _ = std::os::unix::fs::symlink("/proc", home.join("proc_link"));
        let _ = std::os::unix::fs::symlink("/run", home.join("run_link"));
        let _ = std::os::unix::fs::symlink("/tmp", home.join("tmp_link"));
        let _ = std::os::unix::fs::symlink("/dev", home.join("dev_link"));

        let policy = build_linux_landlock_policy(&ws, Some(&home), &tmp, false, &[]);
        assert!(
            !policy.read_only_paths.contains(&PathBuf::from("/dev")),
            "blanket /dev must not be in Landlock read_only_paths: {:?}",
            policy.read_only_paths
        );
        assert!(
            !policy.read_only_paths.contains(&PathBuf::from("/dev/pts"))
                && !policy.read_only_paths.contains(&PathBuf::from("/dev/shm")),
            "/dev/pts and /dev/shm must not be exposed: {:?}",
            policy.read_only_paths
        );
        for forbidden in ["/proc", "/run", "/tmp", "/private/tmp", "/dev"] {
            assert!(
                !policy.read_only_paths.contains(&PathBuf::from(forbidden)),
                "external symlink target {forbidden} must be excluded: {:?}",
                policy.read_only_paths
            );
        }
        assert!(policy.read_only_paths.contains(&PathBuf::from("/dev/urandom")));
        assert!(policy.read_only_paths.contains(&PathBuf::from("/dev/random")));
        for fd_link in ["/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/fd"] {
            assert!(
                !policy.read_only_paths.contains(&PathBuf::from(fd_link)),
                "fd symlink {fd_link} must not be added as a Landlock path_beneath rule"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn macos_seatbelt_allows_mdnsresponder_socket_only_when_network_enabled() {
        let ws = Path::new("/Users/dev/project");
        let home = Path::new("/Users/dev");
        let tmp = Path::new("/var/folders/entropy-sb-dns");

        let offline = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
        assert!(
            !offline.contains("/private/var/run/mDNSResponder"),
            "offline seatbelt profile must not allow mDNSResponder:\n{offline}"
        );

        let online = build_macos_seatbelt_profile(ws, Some(home), tmp, true);
        let outbound_section = online
            .split("(allow network-outbound (remote unix-socket")
            .nth(1)
            .and_then(|s| s.split("(allow network-inbound").next())
            .expect("expected outbound unix-socket section");
        assert!(
            outbound_section.contains("(path-literal \"/private/var/run/mDNSResponder\")"),
            "online seatbelt profile must allow outbound mDNSResponder socket:\n{outbound_section}"
        );
        let inbound_section = online
            .split("(allow network-inbound (local unix-socket")
            .nth(1)
            .expect("expected inbound unix-socket section");
        assert!(
            !inbound_section.contains("/private/var/run/mDNSResponder"),
            "mDNSResponder must not be allowed for inbound/bind:\n{inbound_section}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolved_resolv_conf_under_exposes_non_systemd_run_symlink_file_only() {
        let base = std::env::temp_dir().join(format!(
            "entropy-sb-resolv-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let run_dir = base.join("run");
        let nm_dir = run_dir.join("NetworkManager");
        let systemd_dir = run_dir.join("systemd").join("resolve");
        let etc_dir = base.join("etc");
        std::fs::create_dir_all(&nm_dir).unwrap();
        std::fs::create_dir_all(&systemd_dir).unwrap();
        std::fs::create_dir_all(&etc_dir).unwrap();

        let nm_resolv = nm_dir.join("resolv.conf");
        std::fs::write(&nm_resolv, "nameserver 1.1.1.1\n").unwrap();
        let etc_nm = etc_dir.join("resolv-nm.conf");
        std::os::unix::fs::symlink(&nm_resolv, &etc_nm).unwrap();

        let canon_run = std::fs::canonicalize(&run_dir).unwrap();
        let resolved = resolved_resolv_conf_under(&etc_nm, &canon_run);
        assert_eq!(resolved, Some(std::fs::canonicalize(&nm_resolv).unwrap()));

        // Symlink into systemd/resolve is already covered by the systemd bind and returns None.
        let sd_resolv = systemd_dir.join("stub-resolv.conf");
        std::fs::write(&sd_resolv, "nameserver 127.0.0.53\n").unwrap();
        let etc_sd = etc_dir.join("resolv-sd.conf");
        std::os::unix::fs::symlink(&sd_resolv, &etc_sd).unwrap();
        assert_eq!(resolved_resolv_conf_under(&etc_sd, &canon_run), None);

        // Symlink to a directory must NOT be returned.
        let etc_dir_link = etc_dir.join("resolv-dir.conf");
        std::os::unix::fs::symlink(&nm_dir, &etc_dir_link).unwrap();
        assert_eq!(resolved_resolv_conf_under(&etc_dir_link, &canon_run), None);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn seatbelt_and_landlock_block_dev_tty_access() {
        let ws = Path::new("/Users/dev/project");
        let home = Path::new("/Users/dev");
        let tmp = Path::new("/var/folders/entropy-sb-tty");

        let sbpl = build_macos_seatbelt_profile(ws, Some(home), tmp, false);
        let ioctl_line = sbpl
            .lines()
            .find(|l| l.contains("file-ioctl"))
            .expect("expected file-ioctl rule");
        assert!(
            !ioctl_line.contains("/dev/tty"),
            "Seatbelt file-ioctl must not allow /dev/tty: {ioctl_line}"
        );
        let allow_write_block = sbpl
            .split("(allow file-write*")
            .nth(1)
            .unwrap()
            .split("(deny file-read*")
            .next()
            .unwrap();
        assert!(
            !allow_write_block.contains("/dev/tty"),
            "Seatbelt file-write* must not allow /dev/tty:\n{allow_write_block}"
        );
        assert!(
            sbpl.contains("(deny file-read* (literal \"/dev/tty\"))"),
            "Seatbelt must deny /dev/tty reads:\n{sbpl}"
        );

        let ll = build_linux_landlock_policy(ws, Some(home), tmp, false, &[]);
        assert!(
            !ll.read_write_paths.contains(&PathBuf::from("/dev/tty")),
            "Landlock read_write_paths must not allow /dev/tty: {:?}",
            ll.read_write_paths
        );
        assert!(
            !ll.read_only_paths.contains(&PathBuf::from("/dev/tty")),
            "Landlock read_only_paths must not allow /dev/tty: {:?}",
            ll.read_only_paths
        );
    }

    #[test]
    fn bwrap_masks_var_tmp_with_tmpfs() {
        let ws = Path::new("/home/dev/project");
        let args = build_linux_bwrap_args(ws, None, "/bin/sh", "true", false);
        assert!(
            args.windows(2).any(|w| w == ["--tmpfs", "/var/tmp"]),
            "bwrap must mask /var/tmp with --tmpfs: {args:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn is_sensitive_path_rejects_system_directories_but_allows_dedicated_temp_subdirs() {
        let home = Path::new("/Users/dev");
        for blocked in [
            "/",
            "/etc",
            "/etc/passwd",
            "/usr",
            "/usr/bin",
            "/var",
            "/run",
            "/run/docker.sock",
            "/tmp",
            "/var/tmp",
            "/private/tmp",
            "/private/var/tmp",
            "/dev",
            "/dev/tty",
            "/proc",
            "/proc/1/environ",
            "/sys",
            "/System",
            "/System/Library",
            "/Library",
            "/Library/Preferences",
            "/boot",
            "/sbin",
            "/bin",
            "/lib",
            "/lib64",
        ] {
            assert!(
                is_sensitive_path(Path::new(blocked), Some(home)),
                "expected system path `{blocked}` to be rejected as sensitive"
            );
            assert!(
                is_sensitive_path(Path::new(blocked), None),
                "expected system path `{blocked}` to be rejected even when home_dir is None"
            );
        }

        // Dedicated subdirectories under `/tmp` and `/var/folders` remain valid for session temp / test workspaces.
        for allowed in [
            "/tmp/entropy-sb-test-workspace",
            "/var/folders/ab/cd/T/entropy-sb-1234",
            "/Users/dev/project",
            "/Users/dev/.cargo",
        ] {
            assert!(
                !is_sensitive_path(Path::new(allowed), Some(home)),
                "expected legitimate subpath `{allowed}` to be allowed"
            );
        }
    }

    #[test]
    fn scrubs_ipc_gui_all_tokens_and_credential_uris() {
        for sensitive in [
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XAUTHORITY",
            "XDG_RUNTIME_DIR",
            "STY",
            "KITTY_LISTEN_ON",
            "WEZTERM_UNIX_SOCKET",
            "NVIM",
            "NVIM_LISTEN_ADDRESS",
            "SWAYSOCK",
            "I3SOCK",
            "HYPRLAND_INSTANCE_SIGNATURE",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "CUSTOM_APP_TOKEN",
            "LINEAR_TOKEN",
            "MONGODB_URI",
            "AMQP_URI",
            "SENTRY_DSN",
            "DATABASE_URL",
            "REDIS_URL",
            "POSTGRES_URL",
            "MYSQL_URL",
            "AMQP_URL",
            "BROKER_URL",
            "MONGODB_URL",
        ] {
            assert!(
                is_sensitive_sandbox_env_var(sensitive),
                "expected `{sensitive}` to be classified as sensitive"
            );
        }

        for benign in ["PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME", "USER", "TERM", "LANG"] {
            assert!(
                !is_sensitive_sandbox_env_var(benign),
                "expected `{benign}` to remain allowed"
            );
        }

        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let mut cmd = std::process::Command::new("/bin/sh");
            scrub_sandbox_ipc_env(&mut cmd, &[]);
            let removed: Vec<&std::ffi::OsStr> = cmd
                .get_envs()
                .filter_map(|(k, v)| v.is_none().then_some(k))
                .collect();
            for var in [
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "XAUTHORITY",
                "XDG_RUNTIME_DIR",
                "STY",
                "KITTY_LISTEN_ON",
                "WEZTERM_UNIX_SOCKET",
                "NVIM",
                "NVIM_LISTEN_ADDRESS",
                "SWAYSOCK",
                "I3SOCK",
                "HYPRLAND_INSTANCE_SIGNATURE",
            ] {
                assert!(
                    removed.contains(&std::ffi::OsStr::new(var)),
                    "expected `{var}` to be explicitly removed in scrub_sandbox_ipc_env: {removed:?}"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn sensitive_targets_resolves_custom_credential_env_overrides_outside_workspace() {
        let home = Path::new("/Users/dev");
        let ws = Path::new("/Users/dev/project");

        let env_map = std::collections::HashMap::from([
            ("XDG_CONFIG_HOME", "/opt/xdg-cfg"),
            ("CARGO_HOME", "/opt/custom-cargo"),
            ("GNUPGHOME", "/opt/custom-gnupg"),
            ("DOCKER_CONFIG", "/opt/custom-docker"),
            ("AWS_SHARED_CREDENTIALS_FILE", "/opt/secrets/aws-creds"),
            ("AWS_CONFIG_FILE", "/opt/secrets/aws-config"),
            (
                "KUBECONFIG",
                "/opt/k8s/prod.yaml:/opt/k8s/staging.yaml:/Users/dev/project/in-ws-kube.yaml",
            ),
        ]);

        let targets = sensitive_targets_with_env(Some(home), Some(ws), |k| {
            env_map.get(k).map(|v| (*v).to_string())
        });

        for expected in [
            "/opt/xdg-cfg/entropy",
            "/opt/xdg-cfg/gh",
            "/opt/xdg-cfg/gcloud",
            "/opt/custom-cargo/credentials",
            "/opt/custom-cargo/credentials.toml",
            "/opt/custom-gnupg",
            "/opt/custom-docker",
            "/opt/secrets/aws-creds",
            "/opt/secrets/aws-config",
            "/opt/k8s/prod.yaml",
            "/opt/k8s/staging.yaml",
        ] {
            assert!(
                targets.contains(&PathBuf::from(expected)),
                "expected custom credential override `{expected}` in sensitive_targets: {targets:?}"
            );
        }

        // Paths pointing inside the workspace must NOT be masked.
        assert!(
            !targets.contains(&PathBuf::from("/Users/dev/project/in-ws-kube.yaml")),
            "workspace-local KUBECONFIG entry should not be masked: {targets:?}"
        );

        // `$CARGO_HOME/credentials*` must be split into cache-credential targets (not general
        // bidirectional sensitive targets) so `$CARGO_HOME` itself can be granted as writable.
        let general = custom_env_sensitive_targets_with_env(Some(home), Some(ws), |k| {
            env_map.get(k).map(|v| (*v).to_string())
        });
        assert!(!general.contains(&PathBuf::from("/opt/custom-cargo/credentials")));
        assert!(!general.contains(&PathBuf::from("/opt/custom-cargo/credentials.toml")));
        let cache_creds = custom_cache_credential_targets_with_env(Some(home), Some(ws), |k| {
            env_map.get(k).map(|v| (*v).to_string())
        });
        assert!(cache_creds.contains(&PathBuf::from("/opt/custom-cargo/credentials")));
        assert!(cache_creds.contains(&PathBuf::from("/opt/custom-cargo/credentials.toml")));

        // Misconfigured env vars pointing at system roots or `$HOME` must not brick the sandbox.
        let bad_env = std::collections::HashMap::from([
            ("GNUPGHOME", "/etc"),
            ("DOCKER_CONFIG", "/"),
            ("AWS_CONFIG_FILE", "/Users/dev"),
        ]);
        let bad_targets = sensitive_targets_with_env(Some(home), Some(ws), |k| {
            bad_env.get(k).map(|v| (*v).to_string())
        });
        assert!(!bad_targets.contains(&PathBuf::from("/etc")));
        assert!(!bad_targets.contains(&PathBuf::from("/")));
        assert!(!bad_targets.contains(&PathBuf::from("/Users/dev")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_seatbelt_runner_detaches_tty_with_process_group_and_caches_profile() {
        let base = std::env::temp_dir().join(format!(
            "entropy-sb-macos-live-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        let extra = base.join("extra-cache");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&extra).unwrap();

        // 1. Verify `detach_controlling_tty_in_child()` does not fail spawn when combined with
        //    `CommandExt::process_group(0)` (matching `process.rs`), and leaves the child without
        //    a controlling TTY.
        {
            use std::os::unix::process::CommandExt as _;
            let mut sh = std::process::Command::new("/bin/sh");
            sh.args([
                "-c",
                "echo detached_ok; (exec 3<>/dev/tty) 2>/dev/null && echo TTY_OPEN || echo TTY_BLOCKED",
            ]);
            sh.process_group(0);
            // SAFETY: `detach_controlling_tty_in_child` only calls async-signal-safe syscalls.
            unsafe {
                sh.pre_exec(|| {
                    detach_controlling_tty_in_child();
                    Ok(())
                });
            }
            let out = sh.output().expect("child with process_group(0) + pre_exec should spawn");
            assert!(
                out.status.success(),
                "detached child failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.contains("detached_ok"), "unexpected stdout: {stdout}");
            assert!(stdout.contains("TTY_BLOCKED"), "expected /dev/tty detached: {stdout}");
        }

        // 2. Verify `SandboxedShellRunner::build_command` builds cleanly and caches the SBPL
        //    profile, invalidating the cache when `with_extra_writable_paths` adds a path.
        let runner = SandboxedShellRunner::new(&ws, SandboxMode::Workspace);
        let mut cmd = runner
            .build_command("echo sandbox_ok; (exec 3<>/dev/tty) 2>/dev/null && echo TTY_OPEN || echo TTY_BLOCKED")
            .expect("build_command should succeed");
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let output = cmd.output().expect("sandboxed child should spawn cleanly");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.contains("sandbox_apply: Operation not permitted") {
            // When not already nested inside an outer macOS Seatbelt sandbox, verify live execution.
            assert!(output.status.success(), "sandboxed command failed: {stderr}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("sandbox_ok"), "unexpected stdout: {stdout}");
            assert!(stdout.contains("TTY_BLOCKED"), "expected /dev/tty to be blocked: {stdout}");
        }

        let tmpdir = runner.ensure_session_temp_dir().unwrap();
        let p1 = runner.seatbelt_profile_for_temp(&tmpdir).unwrap();
        assert!(matches!(p1, std::borrow::Cow::Borrowed(_)));
        let canon_extra = std::fs::canonicalize(&extra).unwrap();
        assert!(!p1.contains(&canon_extra.display().to_string()));

        let runner = runner.with_extra_writable_paths([extra.clone()]);
        let tmpdir2 = runner.ensure_session_temp_dir().unwrap();
        let p2 = runner.seatbelt_profile_for_temp(&tmpdir2).unwrap();
        assert!(
            p2.contains(&canon_extra.display().to_string()),
            "expected invalidated SBPL profile to include newly added extra writable path"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn bwrap_path_rule_collector_masks_hidden_files_inside_write_protected_dirs() {
        let base = std::env::temp_dir().join(format!(
            "entropy-bwrap-nested-hidden-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(base.join("tests/secrets")).unwrap();
        std::fs::write(base.join("tests/unit.rs"), "fn t() {}\n").unwrap();
        std::fs::write(base.join("tests/.env"), "API_KEY=secret\n").unwrap();
        std::fs::write(base.join("tests/secrets/key.pem"), "PEM\n").unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), "secrets/".into()],
            vec!["tests/".into()],
        );
        let (hidden, ro) = collect_bwrap_path_rule_targets(&base, None, &rules, 64);
        assert!(
            ro.contains(&base.join("tests")),
            "expected tests/ to be read-only bound: {ro:?}"
        );
        assert!(
            hidden.iter().any(|(p, is_dir)| p == &base.join("tests/.env") && !*is_dir),
            "expected hidden file inside write-protected dir to be masked: {hidden:?}"
        );
        assert!(
            hidden
                .iter()
                .any(|(p, is_dir)| p == &base.join("tests/secrets") && *is_dir),
            "expected hidden dir inside write-protected dir to be masked: {hidden:?}"
        );
        // Children inside write-protected `tests/` should NOT consume extra `--ro-bind` slots.
        assert_eq!(
            ro,
            vec![base.join("tests")],
            "expected only top-level write-protected dir in ro mounts: {ro:?}"
        );

        // Landlock policy must carve workspace entries so hidden paths are omitted and
        // write-protected paths are read-only only.
        std::fs::create_dir_all(base.join("src")).unwrap();
        std::fs::write(base.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        let tmp = base.join("tmp");
        std::fs::create_dir_all(&tmp).unwrap();
        let ll = build_linux_landlock_policy_with_rules(&base, None, &tmp, false, &[], &rules);
        let canon_base = resolve_best_effort(&base);
        assert!(
            !ll.read_write_paths.contains(&canon_base)
                && !ll.read_only_paths.contains(&canon_base),
            "expected carved workspace root not to be granted blanket RO/RW under Landlock: {:?}",
            ll
        );
        assert!(
            ll.read_dir_only_paths.contains(&canon_base),
            "expected carved workspace root to get READ_DIR-only rule so ls/git status work: {:?}",
            ll.read_dir_only_paths
        );
        assert!(
            ll.read_write_paths.contains(&canon_base.join("src")),
            "expected non-protected src/ to remain RW: {:?}",
            ll.read_write_paths
        );
        assert!(
            ll.read_only_paths.contains(&canon_base.join("tests/unit.rs")),
            "expected non-hidden file in write-protected dir to be RO: {:?}",
            ll.read_only_paths
        );
        assert!(
            !ll.read_only_paths.contains(&canon_base.join("tests/.env"))
                && !ll.read_write_paths.contains(&canon_base.join("tests/.env")),
            "expected hidden file to be completely excluded from Landlock policy"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn landlock_carves_home_ancestors_and_skips_workspace_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ll-home-carve-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let home = base.join("home");
        let sibling = home.join("projects/other");
        let ws = home.join("projects/app");
        let outside = base.join("outside");
        let tmp = base.join("tmp");
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::create_dir_all(ws.join("tests")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(ws.join(".env"), "SECRET=1\n").unwrap();
        std::fs::write(ws.join("tests/.env"), "SECRET=2\n").unwrap();
        std::fs::write(ws.join("tests/unit.rs"), "fn t() {}\n").unwrap();
        std::fs::write(ws.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(outside.join("ext.txt"), "external\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, ws.join("link_outside")).unwrap();
            std::os::unix::fs::symlink(ws.join(".env"), ws.join("link_env")).unwrap();
            std::os::unix::fs::symlink(ws.join("tests/unit.rs"), ws.join("link_wp")).unwrap();
            std::os::unix::fs::symlink(outside.join("ext.txt"), ws.join("ext.env")).unwrap();
        }

        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), "ext.env".into()],
            vec!["tests/".into()],
        );
        let ll = build_linux_landlock_policy_with_rules(
            &ws,
            Some(&home),
            &tmp,
            false,
            std::slice::from_ref(&home),
            &rules,
        );
        let canon_ws = resolve_best_effort(&ws);
        let canon_sibling = resolve_best_effort(&sibling);
        let env_path = canon_ws.join(".env");
        let nested_env = canon_ws.join("tests/.env");

        assert!(
            ll.read_only_paths.contains(&canon_sibling),
            "sibling project under $HOME/projects should stay RO: {:?}",
            ll.read_only_paths
        );
        for p in ll.read_only_paths.iter().chain(ll.read_write_paths.iter()) {
            assert!(
                !path_starts_with_fs(&env_path, p),
                "Landlock rule {p:?} leaks hidden workspace .env"
            );
            assert!(
                !path_starts_with_fs(&nested_env, p),
                "Landlock rule {p:?} leaks nested hidden tests/.env"
            );
            #[cfg(unix)]
            {
                assert!(
                    p != &canon_ws.join("link_outside")
                        && p != &canon_ws.join("link_env")
                        && p != &canon_ws.join("link_wp"),
                    "workspace symlinks must never be added to Landlock rules: {p:?}"
                );
            }
        }

        assert!(
            ll.read_dir_only_paths.contains(&canon_ws),
            "carved workspace root should receive READ_DIR-only access: {:?}",
            ll.read_dir_only_paths
        );
        // Also test ws == $HOME carving nested hidden files inside subdirectories.
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::write(home.join(".ssh/id_rsa"), "KEY\n").unwrap();
        let ll_home =
            build_linux_landlock_policy_with_rules(&home, Some(&home), &tmp, false, &[], &rules);
        let canon_home = resolve_best_effort(&home);
        assert!(
            !ll_home.read_dir_only_paths.contains(&canon_home),
            "sensitive $HOME root must not receive READ_DIR-only access: {:?}",
            ll_home.read_dir_only_paths
        );
        for p in ll_home
            .read_only_paths
            .iter()
            .chain(ll_home.read_write_paths.iter())
        {
            assert!(
                !path_starts_with_fs(&env_path, p),
                "ws==$HOME Landlock rule {p:?} leaks nested .env"
            );
            assert!(
                !path_starts_with_fs(&resolve_best_effort(&home).join(".ssh/id_rsa"), p),
                "ws==$HOME Landlock rule {p:?} leaks .ssh"
            );
        }

        // External hidden symlinks must not be emitted as raw symlink bwrap mount destinations.
        #[cfg(unix)]
        {
            let (hidden, _) = collect_bwrap_path_rule_targets(&ws, None, &rules, 64);
            assert!(
                !hidden.iter().any(|(p, _)| p == &ws.join("ext.env")),
                "external hidden symlink path should not be a raw bwrap mount target: {hidden:?}"
            );
        }

        // Seatbelt ancestor unlink deny should use case-insensitive regex.
        let sbpl = build_macos_seatbelt_profile_inner(
            &ws,
            Some(&home),
            &tmp,
            false,
            &[],
            &[],
            &crate::path_rules::PathBoundaryRules::new(
                vec![],
                vec![".github/workflows/".into()],
            ),
        )
        .unwrap();
        assert!(
            sbpl.contains("(deny file-write-unlink (regex #\"")
                && sbpl.contains("\\.[gG][iI][tT][hH][uU][bB]$"),
            "expected case-insensitive regex unlink deny for .github ancestor: {sbpl}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_landlock_carved_workspace_allows_readdir_while_denying_hidden_and_wp_writes() {
        let Some(abi) = landlock::probe_abi_version() else {
            return;
        };
        let base_dir = std::env::current_dir()
            .map(|d| d.join("target"))
            .unwrap_or_else(|_| std::env::temp_dir());
        let dir = base_dir.join(format!("entropy-ll-carved-{}", std::process::id()));
        let resolved_dir = resolve_best_effort(&dir);
        if resolved_dir.starts_with("/tmp") || resolved_dir.starts_with("/var/tmp") {
            return;
        }
        struct CleanupGuard(PathBuf);
        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _cleanup = CleanupGuard(dir.clone());

        let home = dir.join("home");
        let ws = home.join("projects/app");
        let tmp = dir.join("tmp");
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::create_dir_all(ws.join("tests")).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(home.join(".ssh/id_test"), "SSH_KEY").unwrap();
        std::fs::write(ws.join(".env"), "TOP_SECRET_ENV=1\n").unwrap();
        std::fs::write(ws.join("tests/.env"), "NESTED_SECRET=2\n").unwrap();
        std::fs::write(ws.join("tests/unit.rs"), "fn ok() {}\n").unwrap();
        std::fs::write(ws.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();

        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into()],
            vec!["tests/".into()],
        );
        let policy = build_linux_landlock_policy_with_rules(&ws, Some(&home), &tmp, true, &[], &rules);
        let run_under_landlock = |shell_cmd: &str| {
            let prepared = landlock::PreparedLandlock::from_policy(&policy, abi);
            let mut cmd = std::process::Command::new("/bin/sh");
            cmd.args(["-c", shell_cmd]).current_dir(&ws);
            use std::os::unix::process::CommandExt as _;
            unsafe {
                cmd.pre_exec(move || prepared.apply_in_child());
            }
            cmd.output().expect("spawn landlock child")
        };

        // 1. Directory listing on carved workspace root and carved write-protected subdir works.
        let ls_root = run_under_landlock("ls -a .");
        assert!(
            ls_root.status.success(),
            "ls on carved workspace root failed: {}",
            String::from_utf8_lossy(&ls_root.stderr)
        );
        let ls_tests = run_under_landlock("ls tests");
        assert!(
            ls_tests.status.success(),
            "ls on carved tests/ subdir failed: {}",
            String::from_utf8_lossy(&ls_tests.stderr)
        );

        // 2. Hidden files cannot be opened for reading despite READ_DIR on their parent dir.
        let read_env = run_under_landlock("cat .env");
        assert!(
            !read_env.status.success(),
            "reading hidden .env must be denied by Landlock"
        );
        assert!(!String::from_utf8_lossy(&read_env.stdout).contains("TOP_SECRET_ENV"));

        let read_nested_env = run_under_landlock("cat tests/.env");
        assert!(
            !read_nested_env.status.success(),
            "reading nested hidden tests/.env must be denied by Landlock"
        );
        assert!(!String::from_utf8_lossy(&read_nested_env.stdout).contains("NESTED_SECRET"));

        // 3. Write-protected files are readable but not writable.
        let read_wp = run_under_landlock("cat tests/unit.rs");
        assert!(
            read_wp.status.success(),
            "reading write-protected tests/unit.rs failed: {}",
            String::from_utf8_lossy(&read_wp.stderr)
        );
        let write_wp = run_under_landlock("echo bad > tests/unit.rs");
        assert!(
            !write_wp.status.success(),
            "writing to write-protected tests/unit.rs must be denied by Landlock"
        );

        // 4. Non-protected workspace subdirectories remain writable.
        let write_src = run_under_landlock("echo ok > src/new.rs && cat src/new.rs");
        assert!(
            write_src.status.success(),
            "writing inside src/ failed: {}",
            String::from_utf8_lossy(&write_src.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&write_src.stdout).trim(), "ok");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prepared_landlock_rejects_symlink_rule_targets() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ll-symlink-reject-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let real_dir = base.join("real");
        let link_dir = base.join("link");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

        let policy_required = LandlockPolicy {
            read_only_paths: vec![],
            read_dir_only_paths: vec![],
            read_write_paths: vec![link_dir.clone()],
            block_tcp_network: true,
        };
        let err = landlock::PreparedLandlock::from_policy_with_required(
            &policy_required,
            1,
            std::slice::from_ref(&link_dir),
        );
        assert!(
            err.is_err(),
            "required symlink path must be rejected during Landlock preparation"
        );

        let policy_optional = LandlockPolicy {
            read_only_paths: vec![link_dir.clone()],
            read_dir_only_paths: vec![link_dir.clone()],
            read_write_paths: vec![link_dir.clone()],
            block_tcp_network: true,
        };
        let prepared = landlock::PreparedLandlock::from_policy(&policy_optional, 1);
        assert_eq!(
            prepared.rule_count(),
            0,
            "optional symlink paths must not produce Landlock rules"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn bwrap_write_protected_paths_cannot_unmask_sensitive_dirs() {
        let base = std::env::temp_dir().join(format!(
            "entropy-bwrap-wp-sensitive-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let fake_home = base.join("home");
        let ssh_dir = fake_home.join(".ssh");
        let entropy_cfg_dir = fake_home.join(".config").join("entropy");
        let custom_parent = fake_home.join("custom_secrets_parent");
        let custom_secret_dir = custom_parent.join("vault");
        let docs_dir = fake_home.join("docs");
        std::fs::create_dir_all(&ssh_dir).unwrap();
        std::fs::create_dir_all(&entropy_cfg_dir).unwrap();
        std::fs::create_dir_all(&custom_secret_dir).unwrap();
        std::fs::create_dir_all(&docs_dir).unwrap();

        let canon_home = resolve_best_effort(&fake_home);
        let canon_ssh = resolve_best_effort(&ssh_dir);
        let canon_config = resolve_best_effort(&fake_home.join(".config"));
        let canon_entropy_cfg = resolve_best_effort(&entropy_cfg_dir);
        let canon_custom_parent = resolve_best_effort(&custom_parent);
        let canon_custom_secret = resolve_best_effort(&custom_secret_dir);
        let canon_docs = resolve_best_effort(&docs_dir);

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![],
            write_protected_paths: vec![
                ".ssh/".into(),
                ".config/".into(),
                "custom_secrets_parent/".into(),
                "docs/".into(),
            ],
        };
        let sensitive = vec![
            canon_ssh.clone(),
            canon_entropy_cfg.clone(),
            canon_custom_secret.clone(),
        ];
        let args = build_linux_bwrap_args_inner(
            &canon_home,
            Some(&canon_home),
            None,
            "/bin/sh",
            "true",
            false,
            &[],
            &sensitive,
            None,
            &rules,
        );

        let find_pair = |flag: &str, target: &Path| -> Option<usize> {
            let t = target.display().to_string();
            args.windows(2).position(|w| w[0] == flag && w[1] == t)
        };
        let find_ro_bind = |target: &Path| -> Option<usize> {
            let t = target.display().to_string();
            args.windows(3)
                .position(|w| w[0] == "--ro-bind" && w[1] == t && w[2] == t)
        };

        // Direct sensitive dir `.ssh` and standard sensitive ancestor `.config` must never be
        // `--ro-bind` mounted at all, and their sensitive targets must be `--tmpfs` masked.
        assert!(
            find_ro_bind(&canon_ssh).is_none(),
            "sensitive dir `.ssh` must not be --ro-bind mounted: {args:?}"
        );
        assert!(
            find_ro_bind(&canon_config).is_none(),
            "sensitive ancestor `.config` must not be --ro-bind mounted: {args:?}"
        );
        assert!(
            find_pair("--tmpfs", &canon_ssh).is_some(),
            "sensitive dir `.ssh` must be --tmpfs masked: {args:?}"
        );
        assert!(
            find_pair("--tmpfs", &canon_entropy_cfg).is_some(),
            "sensitive `.config/entropy` must be --tmpfs masked: {args:?}"
        );

        // Non-sensitive write-protected `docs` remains `--ro-bind` mounted.
        assert!(
            find_ro_bind(&canon_docs).is_some(),
            "non-sensitive write_protected `docs` should remain --ro-bind: {args:?}"
        );

        // For any custom/env-derived sensitive dir whose ancestor IS `--ro-bind` mounted via
        // `write_protected_paths`, the sensitive `--tmpfs` mount MUST come strictly AFTER the
        // ancestor `--ro-bind` so it masks credentials instead of being unmasked by it.
        let custom_parent_ro_idx = find_ro_bind(&canon_custom_parent)
            .expect("ancestor `custom_secrets_parent` should be --ro-bind for write_protected_paths");
        let custom_secret_tmpfs_idx = find_pair("--tmpfs", &canon_custom_secret)
            .expect("custom sensitive dir must be --tmpfs masked");
        assert!(
            custom_secret_tmpfs_idx > custom_parent_ro_idx,
            "sensitive `--tmpfs` ({custom_secret_tmpfs_idx}) must appear AFTER ancestor `--ro-bind` ({custom_parent_ro_idx}): {args:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn seatbelt_path_rule_regexes_preserve_single_backslashes_and_ci_root() {
        let ws = PathBuf::from("/Users/first.last/MyRepo");
        let tmp = PathBuf::from("/tmp");
        let rules = crate::path_rules::PathBoundaryRules::new(
            vec![".env".into(), ".env.*".into()],
            vec![".github/workflows/".into(), "Cargo.lock".into()],
        );
        let sbpl = build_macos_seatbelt_profile_inner(
            &ws,
            None,
            &tmp,
            false,
            &[],
            &[],
            &rules,
        )
        .unwrap();
        // Raw SBPL regex literals (`#"..."`) must contain single `\.` escapes (never `\\.`),
        // and the workspace root prefix must match case-insensitively on APFS. Check only regex
        // lines because non-regex `subpath`/`literal` rules on Windows legitimately escape `\` as
        // `\\` (e.g. `C:\\Users\\...\\.ssh`).
        let regex_lines: Vec<&str> = sbpl
            .lines()
            .filter(|line| line.contains("(regex #\""))
            .collect();
        assert!(
            !regex_lines.is_empty(),
            "expected SBPL regex deny rules in:\n{sbpl}"
        );
        for line in &regex_lines {
            assert!(
                !line.contains("\\\\."),
                "raw SBPL regex literal double-escaped dots:\n{line}"
            );
        }
        assert!(
            sbpl.contains("[fF][iI][rR][sS][tT]\\.[lL][aA][sS][tT]/[mM][yY][rR][eE][pP][oO]"),
            "expected case-insensitive dotted workspace root in SBPL:\n{sbpl}"
        );
        assert!(
            sbpl.contains("(deny file-read* file-write* (regex #\"^/")
                && sbpl.contains("\\.[eE][nN][vV]$\"))"),
            "expected `.env` raw regex deny rule in SBPL:\n{sbpl}"
        );
        assert!(
            sbpl.contains("(deny file-write-unlink (regex #\"^/")
                && sbpl.contains("\\.[gG][iI][tT][hH][uU][bB]$\"))"),
            "expected `.github` ancestor unlink guard in SBPL:\n{sbpl}"
        );

        // Wildcard ancestor rules (e.g. `crates/*/secrets/`) must also guard intermediate
        // directories (`crates/[^/]*`) against rename, and sensitive targets must emit
        // APFS-safe case-insensitive regex rules.
        let wild_rules = crate::path_rules::PathBoundaryRules::new(
            vec!["crates/*/secrets/".into()],
            vec![],
        );
        let home = PathBuf::from("/Users/alice");
        let sensitive = vec![home.join(".cargo/credentials.toml")];
        let wild_sbpl = build_macos_seatbelt_profile_inner(
            &ws,
            Some(&home),
            &tmp,
            false,
            &[],
            &sensitive,
            &wild_rules,
        )
        .unwrap();
        assert!(
            wild_sbpl.contains("[cC][rR][aA][tT][eE][sS]/[^/]*$\"))"),
            "expected wildcard ancestor unlink guard in SBPL:\n{wild_sbpl}"
        );
        assert!(
            wild_sbpl.contains("[cC][rR][eE][dD][eE][nN][tT][iI][aA][lL][sS]\\.[tT][oO][mM][lL]"),
            "expected case-insensitive sensitive cache credential regex in SBPL:\n{wild_sbpl}"
        );

        // Rules with `**` before a concrete directory must still emit `file-write-unlink`
        // protection for that descendant directory (preventing directory-rename bypasses).
        let deep_rules = crate::path_rules::PathBoundaryRules::new(
            vec!["**/secrets/key.pem".into()],
            vec![],
        );
        let deep_sbpl = build_macos_seatbelt_profile_inner(
            &ws,
            None,
            &tmp,
            false,
            &[],
            &[],
            &deep_rules,
        )
        .unwrap();
        assert!(
            deep_sbpl.contains("(deny file-write-unlink (regex #\"^/")
                && deep_sbpl.contains("(.*/)?[sS][eE][cC][rR][eE][tT][sS]$\"))"),
            "expected `**/secrets` ancestor unlink guard in SBPL:\n{deep_sbpl}"
        );

        // Paths or rules containing `"` must fall back from `#"..."` raw regex literals to
        // standard escaped SBPL string literals `"..."` because macOS `sandbox-exec` does not
        // unescape `\"` inside `#"..."`.
        let quoted_ws = PathBuf::from("/tmp/ws\"quoted");
        let quoted_sbpl = build_macos_seatbelt_profile_inner(
            &quoted_ws,
            None,
            &tmp,
            false,
            &[],
            &[],
            &rules,
        )
        .unwrap();
        assert!(
            !quoted_sbpl.contains("#\"^/"),
            "regex containing `\"` must not use raw `#\"...\"` literal:\n{quoted_sbpl}"
        );
        assert!(
            quoted_sbpl.contains("(regex \"^/")
                && quoted_sbpl.contains("\\\"[qQ][uU][oO][tT][eE][dD]"),
            "expected escaped standard SBPL regex literal for quoted workspace:\n{quoted_sbpl}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn sensitive_targets_resolve_nonexistent_credentials_under_symlinked_cargo_dir() {
        let base = std::env::temp_dir().join(format!(
            "entropy-sandbox-symlink-cargo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let fake_home = base.join("home");
        let real_cargo = base.join("real-cargo");
        std::fs::create_dir_all(&fake_home).unwrap();
        std::fs::create_dir_all(&real_cargo).unwrap();
        std::os::unix::fs::symlink(&real_cargo, fake_home.join(".cargo")).unwrap();

        let targets = sensitive_targets_with_env(Some(&fake_home), None, |_| None);
        let expected = resolve_best_effort(&real_cargo).join("credentials.toml");
        assert!(
            targets.contains(&expected),
            "expected non-existent credentials.toml under symlinked ~/.cargo to resolve to {} in {targets:?}",
            expected.display()
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn seatbelt_and_bwrap_protect_ancestors_and_external_hidden_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "entropy-sandbox-ancestors-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let fake_home = base.join("home");
        let ws = fake_home.join("repo");
        let tmp = base.join("sb-tmp");
        let vault = fake_home.join("vault");
        std::fs::create_dir_all(ws.join("apps/web")).unwrap();
        std::fs::create_dir_all(ws.join("crates/foo")).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::write(ws.join("apps/web/.env"), "SECRET=1\n").unwrap();
        std::fs::write(ws.join("crates/foo/secret.env"), "SECRET=2\n").unwrap();
        std::fs::write(vault.join("prod.env"), "EXT=1\n").unwrap();
        std::os::unix::fs::symlink(vault.join("prod.env"), ws.join(".env")).unwrap();

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into(), "crates/**/secret.env".into()],
            write_protected_paths: Vec::new(),
        };

        // 1. Seatbelt must deny `file-write-unlink` on existing ancestors (`apps`, `apps/web`,
        //    `crates`, `crates/foo`), deny `.env` under `tmp`, and deny the external symlink target.
        let sbpl = build_macos_seatbelt_profile_inner(
            &ws,
            Some(&fake_home),
            &tmp,
            false,
            &[],
            &[],
            &rules,
        )
        .unwrap();
        let ws_canon = resolve_best_effort(&ws);
        let ws_posix = ws_canon.to_string_lossy().replace('\\', "/");
        for ancestor in ["apps", "apps/web", "crates", "crates/foo"] {
            let expected_re = crate::path_rules::seatbelt_exact_ci_regex(&ws_posix, ancestor);
            assert!(
                sbpl.contains(&expected_re),
                "expected Seatbelt file-write-unlink protection for ancestor `{ancestor}`:\n{sbpl}"
            );
        }
        let ext_canon = resolve_best_effort(&vault.join("prod.env"));
        assert!(
            sbpl.contains(&ext_canon.display().to_string()),
            "expected Seatbelt deny for external hidden symlink target {}:\n{sbpl}",
            ext_canon.display()
        );
        let tmp_canon = resolve_best_effort(&tmp);
        let tmp_env_re = crate::path_rules::seatbelt_regex_for_rule(
            &tmp_canon.to_string_lossy().replace('\\', "/"),
            ".env",
        )
        .unwrap();
        assert!(
            sbpl.contains(&tmp_env_re),
            "expected Seatbelt single-segment `.env` deny under temp_dir:\n{sbpl}"
        );

        // 2. Bubblewrap target collection must include the external target of the hidden symlink,
        //    and Landlock must carve `vault/prod.env` out of `$HOME` read-only paths.
        let (hidden_hits, _) =
            collect_bwrap_path_rule_targets(&ws_canon, Some(&fake_home), &rules, 64);
        assert!(
            hidden_hits.iter().any(|(p, is_dir)| p == &ext_canon && !*is_dir),
            "expected bwrap targets to mask external hidden symlink target {} in {hidden_hits:?}",
            ext_canon.display()
        );

        let ll = build_linux_landlock_policy_with_rules(
            &ws,
            Some(&fake_home),
            &tmp,
            false,
            &[],
            &rules,
        );
        let vault_canon = resolve_best_effort(&vault);
        assert!(
            !ll.read_only_paths.contains(&vault_canon)
                && !ll.read_only_paths.contains(&ext_canon),
            "Landlock must not grant blanket read-only access to vault/prod.env: {:?}",
            ll.read_only_paths
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn sensitive_sandbox_env_var_covers_bare_and_secret_suffixes() {
        for secret in [
            "API_KEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "PRIVATE_KEY",
            "GITHUB_PAT",
            "STRIPE_KEY",
            "SENTRY_AUTH",
            "SERVICE_BEARER",
            "MY_CREDENTIAL",
        ] {
            assert!(
                is_sensitive_sandbox_env_var(secret),
                "expected `{secret}` to be scrubbed from sandbox env"
            );
        }
        assert!(!is_sensitive_sandbox_env_var("SSH_PUBLIC_KEY"));
        assert!(!is_sensitive_sandbox_env_var("RUST_LOG"));
    }

    #[test]
    fn landlock_carves_workspace_out_of_readonly_system_ancestor() {
        let base = std::env::temp_dir().join(format!(
            "entropy-ll-carve-ancestor-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let fake_opt = base.join("opt");
        let sibling = fake_opt.join("other-tool");
        let ws = fake_opt.join("app");
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join(".env"), "SECRET=1").unwrap();

        let company_dir = fake_opt.join("company");
        std::fs::create_dir_all(&company_dir).unwrap();
        let prod_env = company_dir.join("prod.env");
        let public_cfg = company_dir.join("public.toml");
        std::fs::write(&prod_env, "PROD_SECRET=1").unwrap();
        std::fs::write(&public_cfg, "ok = true").unwrap();

        let fake_opt_canon = resolve_best_effort(&fake_opt);
        let ws_canon = resolve_best_effort(&ws);
        let sibling_canon = resolve_best_effort(&sibling);
        let company_canon = resolve_best_effort(&company_dir);
        let prod_env_canon = resolve_best_effort(&prod_env);
        let public_cfg_canon = resolve_best_effort(&public_cfg);
        let mut ro = Vec::new();
        let mut rdo = Vec::new();
        carve_paths_from_readonly_ancestor(
            &fake_opt_canon,
            &[ws_canon.as_path(), prod_env_canon.as_path()],
            &mut ro,
            &mut rdo,
        );

        assert!(rdo.contains(&fake_opt_canon));
        assert!(rdo.contains(&company_canon));
        assert!(ro.contains(&sibling_canon));
        assert!(ro.contains(&public_cfg_canon));
        assert!(!ro.contains(&fake_opt_canon));
        assert!(!ro.contains(&company_canon));
        assert!(!ro.contains(&ws_canon));
        assert!(!ro.contains(&prod_env_canon));

        // Checked Linux builders succeed cleanly when scan limits are not exceeded.
        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into()],
            write_protected_paths: Vec::new(),
        };
        let bwrap_res = build_linux_bwrap_args_checked(
            &ws,
            None,
            None,
            "/bin/sh",
            "true",
            false,
            &[],
            &[],
            None,
            &rules,
        );
        assert!(bwrap_res.is_ok());
        let ll_res =
            build_linux_landlock_policy_with_rules_checked(&ws, None, &base, false, &[], &rules);
        assert!(ll_res.is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn bwrap_path_rules_glob_matches_skipped_dirs_and_children() {
        let base = std::env::temp_dir().join(format!(
            "entropy-bwrap-skipdir-glob-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let cache_dir = base.join(".cache");
        let build_dir = base.join("build");
        let nm_dir = base.join("node_modules");
        std::fs::create_dir_all(&cache_dir).unwrap();
        std::fs::create_dir_all(&build_dir).unwrap();
        std::fs::create_dir_all(&nm_dir).unwrap();
        std::fs::write(build_dir.join("secret.txt"), "topsecret").unwrap();
        std::fs::write(nm_dir.join("pkg.js"), "ok").unwrap();

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".*".into(), "build*/secret.txt".into()],
            write_protected_paths: vec!["build*/".into()],
        };
        let (hidden, ro, truncated) =
            collect_bwrap_path_rule_targets_checked(&base, None, &rules, 64);
        assert!(!truncated);
        assert!(
            hidden.iter().any(|(p, is_dir)| p == &cache_dir && *is_dir),
            "expected `.cache` to be hidden by `.*` glob, got: {hidden:?}"
        );
        assert!(
            hidden
                .iter()
                .any(|(p, is_dir)| p == &build_dir.join("secret.txt") && !*is_dir),
            "expected `build/secret.txt` to be hidden by `build*/secret.txt`, got: {hidden:?}"
        );
        assert!(
            ro.contains(&build_dir),
            "expected `build` to be write-protected by `build*/`, got: {ro:?}"
        );
        // Pure wildcard segments like `**` must not defeat `node_modules` skip-dir pruning.
        let star_rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec!["**/secret.key".into()],
            write_protected_paths: Vec::new(),
        };
        assert!(!path_rules_mention_dir(&star_rules, "node_modules"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn macos_seatbelt_protects_workspace_ancestors_under_extra_writable() {
        let go_root = PathBuf::from("/Users/entropy-test-dev/go");
        let repo = go_root.join("src").join("org").join("repo");
        let tmp = PathBuf::from("/tmp/entropy-seatbelt-ancestor-tmp");

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".github/workflows/".into()],
            write_protected_paths: Vec::new(),
        };
        let profile = build_macos_seatbelt_profile_inner(
            &repo,
            None,
            &tmp,
            false,
            std::slice::from_ref(&go_root),
            &[],
            &rules,
        )
        .unwrap();
        let repo_res = resolve_best_effort(&repo);
        for ancestor in [
            repo_res.as_path(),
            repo_res.parent().unwrap(),
            repo_res.parent().unwrap().parent().unwrap(),
        ] {
            let anc_posix = ancestor.to_string_lossy().replace('\\', "/");
            let expected_re = crate::path_rules::seatbelt_abs_exact_ci_regex(&anc_posix);
            let expected_rule =
                format!("(deny file-write-unlink (regex {}))", sbpl_regex_expr(&expected_re));
            assert!(
                profile.contains(&expected_rule),
                "expected ancestor rename protection {expected_rule} in profile"
            );
        }
    }

    #[test]
    fn landlock_workspace_path_rules_descends_sensitive_parent_dir() {
        let base = std::env::temp_dir().join(format!(
            "entropy-landlock-sensitive-parent-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let home = base.join("home");
        let cfg_gh = home.join(".config").join("gh");
        let cfg_git = home.join(".config").join("git");
        std::fs::create_dir_all(&cfg_gh).unwrap();
        std::fs::create_dir_all(&cfg_git).unwrap();
        std::fs::write(cfg_gh.join("hosts.yml"), "token").unwrap();
        std::fs::write(cfg_git.join("config"), "[user]\n").unwrap();
        std::fs::write(home.join(".env"), "SECRET=1\n").unwrap();

        let home_canon = resolve_best_effort(&home);
        let home_ctx = HomeSensitiveContext::new(&home_canon, Some(&home_canon));
        let path_rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into()],
            write_protected_paths: Vec::new(),
        };
        let mut ro = Vec::new();
        let mut rdir = Vec::new();
        let mut rw = Vec::new();
        collect_workspace_entries_with_path_rules(
            &home_canon,
            &path_rules,
            Some(&home_ctx),
            None,
            &mut ro,
            &mut rdir,
            &mut rw,
        );
        let git_canon = home_canon.join(".config").join("git");
        let gh_canon = home_canon.join(".config").join("gh");
        let cfg_canon = home_canon.join(".config");
        let env_canon = home_canon.join(".env");
        assert!(
            rw.contains(&git_canon),
            "non-sensitive ~/.config/git should remain accessible under home workspace: rw={rw:?}"
        );
        assert!(!rw.contains(&cfg_canon) && !ro.contains(&cfg_canon));
        assert!(!rw.contains(&gh_canon) && !ro.contains(&gh_canon));
        assert!(!rw.contains(&env_canon) && !ro.contains(&env_canon));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn macos_seatbelt_denies_in_workspace_symlink_targets_for_path_rules() {
        let base = std::env::temp_dir().join(format!(
            "entropy-seatbelt-inws-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join("config")).unwrap();
        std::fs::create_dir_all(ws.join("locks")).unwrap();
        let secret_target = ws.join("config/dev_secrets.txt");
        let lock_target = ws.join("locks/main.lock");
        std::fs::write(&secret_target, "SECRET=1\n").unwrap();
        std::fs::write(&lock_target, "lockdata\n").unwrap();
        std::os::unix::fs::symlink(&secret_target, ws.join(".env")).unwrap();
        std::os::unix::fs::symlink(&lock_target, ws.join("Cargo.lock")).unwrap();

        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec![".env".into()],
            write_protected_paths: vec!["Cargo.lock".into()],
        };
        let profile = build_macos_seatbelt_profile_inner(
            &ws,
            None,
            &base.join("tmp"),
            false,
            &[],
            &[],
            &rules,
        )
        .unwrap();
        let secret_canon = resolve_best_effort(&secret_target);
        let lock_canon = resolve_best_effort(&lock_target);
        let secret_esc = sbpl_escape(&secret_canon);
        let lock_esc = sbpl_escape(&lock_canon);
        assert!(
            profile.contains(&format!("(deny file-read* file-write* (subpath \"{secret_esc}\")")),
            "expected Seatbelt deny for in-workspace hidden symlink target {secret_esc}:\n{profile}"
        );
        assert!(
            profile.contains(&format!("(deny file-write* (subpath \"{lock_esc}\")")),
            "expected Seatbelt write-deny for in-workspace write-protected symlink target {lock_esc}:\n{profile}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn macos_seatbelt_protects_sensitive_ancestors_inside_writable_roots() {
        let home = PathBuf::from("/Users/entropy-test-home");
        let tmp = PathBuf::from("/tmp/entropy-seatbelt-sens-anc-tmp");
        let sensitive = vec![
            home.join(".config").join("gh"),
            home.join(".config").join("entropy"),
            home.join(".local").join("share").join("keyrings"),
            home.join(".cargo").join("credentials.toml"),
        ];
        // Workspace rooted at `$HOME` must protect intermediate ancestors (`.config`, `.local`,
        // `.local/share`, `.cargo`) from `file-write-unlink` (`mv`).
        let profile = build_macos_seatbelt_profile_inner(
            &home,
            Some(&home),
            &tmp,
            false,
            &[],
            &sensitive,
            &crate::path_rules::PathBoundaryRules::default(),
        )
        .unwrap();
        for anc in [
            home.join(".config"),
            home.join(".local"),
            home.join(".local").join("share"),
            home.join(".cargo"),
        ] {
            let anc_posix = anc.to_string_lossy().replace('\\', "/");
            let re = crate::path_rules::seatbelt_abs_exact_ci_regex(&anc_posix);
            let expected = format!("(deny file-write-unlink (regex {}))", sbpl_regex_expr(&re));
            assert!(
                profile.contains(&expected),
                "expected sensitive ancestor unlink protection {expected} in profile:\n{profile}"
            );
        }
    }

    #[test]
    fn macos_seatbelt_fails_closed_when_path_rules_scan_truncates() {
        let base = std::env::temp_dir().join(format!(
            "entropy-seatbelt-trunc-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        // Exceed the 256 matched-path cap.
        for i in 0..260 {
            std::fs::write(ws.join(format!("secret_{i}.env")), "K=V\n").unwrap();
        }
        let rules = crate::path_rules::PathBoundaryRules {
            hidden_paths: vec!["*.env".into()],
            write_protected_paths: vec![],
        };
        let err = build_macos_seatbelt_profile_inner(
            &ws,
            None,
            &base.join("tmp"),
            false,
            &[],
            &[],
            &rules,
        )
        .expect_err("expected macOS Seatbelt profile build to fail closed on scan truncation");
        assert!(
            err.contains("exceeded path_rules scan cap"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn lexical_normalize_and_resolve_best_effort_preserve_consecutive_parent_dirs() {
        assert_eq!(
            lexical_normalize(Path::new("../../.ssh")),
            PathBuf::from("../../.ssh")
        );
        assert_eq!(
            lexical_normalize(Path::new("../../../.ssh")),
            PathBuf::from("../../../.ssh")
        );
        assert_eq!(
            lexical_normalize(Path::new("a/../../.ssh")),
            PathBuf::from("../.ssh")
        );
        assert_eq!(
            resolve_best_effort(Path::new("../../nonexistent-entropy-probe-xyz/.ssh")),
            PathBuf::from("../../nonexistent-entropy-probe-xyz/.ssh")
        );
        assert_eq!(
            resolve_best_effort(Path::new("../../../nonexistent-entropy-probe-xyz/.ssh")),
            PathBuf::from("../../../nonexistent-entropy-probe-xyz/.ssh")
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn background_keepalive_preserves_session_temp_dir_until_released() {
        let ws = std::env::temp_dir().join(format!(
            "entropy-sb-keepalive-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&ws);
        let runner = SandboxedShellRunner::new(&ws, SandboxMode::Workspace);
        let tmpdir = runner.ensure_session_temp_dir().unwrap();
        assert!(tmpdir.is_dir());

        let keepalive = runner
            .background_keepalive()
            .expect("sandbox runner must return keepalive guard");
        drop(runner);
        assert!(
            tmpdir.is_dir(),
            "session_temp_dir must remain alive while background keepalive is held"
        );

        drop(keepalive);
        assert!(
            !tmpdir.exists(),
            "session_temp_dir must be removed once the last keepalive drops"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }
}
