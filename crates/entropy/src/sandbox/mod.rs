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

mod linux;
mod macos;
mod paths;
#[cfg(test)]
mod tests;

pub use linux::{
    build_linux_bwrap_args, build_linux_bwrap_args_with_extras, build_linux_landlock_policy,
    build_linux_landlock_policy_with_rules,
};
pub use macos::{build_macos_seatbelt_profile, build_macos_seatbelt_profile_with_extras};
pub use paths::expand_sandbox_path;
pub(crate) use paths::is_sensitive_path;
#[cfg(any(unix, test))]
pub(crate) use paths::is_sensitive_sandbox_env_var;

#[cfg(target_os = "linux")]
use linux::{cached_bwrap_path, detect_linux_backend, landlock};
#[cfg(any(target_os = "linux", test))]
use linux::{build_linux_bwrap_args_checked, build_linux_landlock_policy_with_rules_checked};
#[cfg(any(target_os = "macos", test))]
use macos::build_macos_seatbelt_profile_inner;
#[cfg(any(target_os = "linux", test))]
use paths::HomeSensitiveContext;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use paths::scrub_sandbox_ipc_env;
#[cfg(any(target_os = "macos", target_os = "linux", all(test, unix)))]
use paths::sensitive_targets;

#[cfg(all(test, unix))]
use linux::resolved_resolv_conf_under;
#[cfg(test)]
use linux::{
    build_linux_bwrap_args_inner, carve_paths_from_readonly_ancestor,
    collect_bwrap_path_rule_targets, collect_bwrap_path_rule_targets_checked,
    collect_workspace_entries_with_path_rules, path_rules_mention_dir,
};
#[cfg(all(test, unix))]
use macos::sbpl_escape;
#[cfg(test)]
use macos::sbpl_regex_expr;
#[cfg(all(test, unix))]
use paths::{
    custom_cache_credential_targets_with_env, custom_env_sensitive_targets_with_env,
    sensitive_targets_with_env,
};
#[cfg(test)]
use paths::{lexical_normalize, path_starts_with_fs, resolve_best_effort};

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
