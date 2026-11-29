//! Optional built-in OS sandbox [`CommandRunner`] for standalone CLI/TUI sessions.
//!
//! Uses native OS primitives with zero extra runtime dependencies:
//! - **macOS**: `/usr/bin/sandbox-exec` (Seatbelt SBPL profile) — restricts file writes strictly
//!   to the workspace and temp space, hides sensitive credential paths (`~/.ssh`, `~/.aws`,
//!   `~/.gnupg`, `~/.kube`, `~/.netrc`, `~/.config/gh`), and optionally denies outbound network.
//! - **Linux**: `bwrap` (Bubblewrap) — read-only root bind with writable workspace + tmpfs `/tmp`,
//!   masked credential directories, and optional `--unshare-net`.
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
    ".gnupg",
    ".kube",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    ".config/gh",
    ".config/gcloud",
    ".docker",
];

/// OS-sandboxed shell [`CommandRunner`] (macOS Seatbelt / Linux Bubblewrap).
pub struct SandboxedShellRunner {
    cwd: PathBuf,
    mode: SandboxMode,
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
            let suffix = if mode.allows_network() {
                "bwrap sandbox, net"
            } else {
                "bwrap sandbox, offline"
            };
            (prog, format!("sh ({suffix})"))
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let (shell_program, shell_label) = ("sh".to_string(), "unsupported sandbox".to_string());

        Self {
            cwd,
            mode,
            shell_program,
            shell_label,
        }
    }

    /// Checks whether the host OS has the required sandbox binary available.
    pub fn check_available() -> Result<(), String> {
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
            if find_in_path("bwrap").is_some() {
                Ok(())
            } else {
                Err("Linux OS sandbox requires Bubblewrap (`bwrap`). Install `bubblewrap` or run with `--sandbox off`.".into())
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Err("Built-in OS sandbox is currently supported on macOS (Seatbelt) and Linux (Bubblewrap).".into())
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
        let command = command.to_string();
        let cwd = self.cwd.clone();
        let mode = self.mode;
        let shell_program = self.shell_program.clone();

        Box::pin(async move {
            Self::check_available()?;

            #[cfg(target_os = "macos")]
            let cmd = {
                let home = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
                let tmpdir = std::env::temp_dir();
                let profile = build_macos_seatbelt_profile(
                    &cwd,
                    home.as_deref(),
                    &tmpdir,
                    mode.allows_network(),
                );
                let mut c = std::process::Command::new("/usr/bin/sandbox-exec");
                c.args(["-p", &profile, &shell_program, "-c", &command]);
                c.current_dir(&cwd);
                c
            };

            #[cfg(target_os = "linux")]
            let cmd = {
                let home = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf());
                let args = build_linux_bwrap_args(
                    &cwd,
                    home.as_deref(),
                    &shell_program,
                    &command,
                    mode.allows_network(),
                );
                let mut c = std::process::Command::new("bwrap");
                c.args(args);
                c
            };

            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            let cmd = {
                let _ = (&cwd, mode, &shell_program, &command);
                return Err("OS sandbox is not supported on this platform.".into());
            };

            run_process_streaming(cmd, timeout, cancel, on_output).await
        })
    }
}

/// Escapes a filesystem path for inclusion inside a Seatbelt SBPL string literal.
fn sbpl_escape(path: &Path) -> String {
    path.display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

/// Builds a macOS Seatbelt SBPL profile allowing workspace + temp writes only, denying reads of
/// sensitive credential folders, and optionally denying outbound network connections.
pub fn build_macos_seatbelt_profile(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    temp_dir: &Path,
    allow_network: bool,
) -> String {
    let ws = sbpl_escape(workspace_root);
    let tmp = sbpl_escape(temp_dir);

    let mut rules = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process*)\n\
         (allow signal (target self))\n\
         (allow sysctl-read)\n\
         (allow mach-lookup)\n\
         (allow ipc-posix-shm*)\n\
         (allow file-read*)\n\
         (allow file-ioctl (literal \"/dev/tty\") (literal \"/dev/null\"))\n",
    );

    // Explicitly deny reading sensitive credential directories/files inside $HOME.
    if let Some(home) = home_dir {
        for rel in SENSITIVE_HOME_RELPATHS {
            let target = home.join(rel);
            let esc = sbpl_escape(&target);
            rules.push_str(&format!(
                "(deny file-read* (subpath \"{esc}\") (literal \"{esc}\"))\n"
            ));
        }
    }

    // Restrict file writes strictly to the workspace, temp space, and null/tty devices.
    rules.push_str(&format!(
        "(allow file-write*\n\
         \x20 (subpath \"{ws}\")\n\
         \x20 (subpath \"{tmp}\")\n\
         \x20 (subpath \"/tmp\")\n\
         \x20 (subpath \"/private/tmp\")\n\
         \x20 (subpath \"/private/var/folders\")\n\
         \x20 (literal \"/dev/null\")\n\
         \x20 (literal \"/dev/tty\")\n\
         \x20 (literal \"/dev/dtracehelper\"))\n"
    ));

    if allow_network {
        rules.push_str("(allow network*)\n");
    } else {
        // Allow local UNIX domain sockets (used by compilers/git/tools) while blocking outbound IP network.
        rules.push_str("(allow network-outbound (local unix))\n");
        rules.push_str("(allow network-inbound (local unix))\n");
        rules.push_str("(allow network-bind (local unix))\n");
    }

    rules
}

/// Builds the argument list for Linux Bubblewrap (`bwrap`) confining writes to `workspace_root`.
pub fn build_linux_bwrap_args(
    workspace_root: &Path,
    home_dir: Option<&Path>,
    shell_program: &str,
    command: &str,
    allow_network: bool,
) -> Vec<String> {
    let ws = workspace_root.display().to_string();
    let mut args: Vec<String> = vec![
        "--die-with-parent".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        "--proc".into(),
        "/proc".into(),
        "--tmpfs".into(),
        "/tmp".into(),
    ];

    // Mask sensitive credential directories with empty tmpfs mounts and files with `/dev/null`.
    if let Some(home) = home_dir {
        for rel in SENSITIVE_HOME_RELPATHS {
            let p = home.join(rel);
            if p.is_dir() {
                args.push("--tmpfs".into());
                args.push(p.display().to_string());
            } else if p.is_file() {
                args.push("--ro-bind".into());
                args.push("/dev/null".into());
                args.push(p.display().to_string());
            }
        }
    }

    // Bind-mount the workspace read-write and chdir into it.
    args.push("--bind".into());
    args.push(ws.clone());
    args.push(ws.clone());
    args.push("--chdir".into());
    args.push(ws);

    if !allow_network {
        args.push("--unshare-net".into());
    }

    args.push("--".into());
    args.push(shell_program.to_string());
    args.push("-c".into());
    args.push(command.to_string());
    args
}

#[cfg(target_os = "linux")]
fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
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
        assert!(online.contains("(allow network*)"));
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
}
