//! Remote SSH execution target (`--ssh user@host:/path`, inspired by Hermes v1.1.2).
//!
//! Proxies [`CommandRunner`] shell execution and [`HostFileSystem`] text reads/writes over
//! non-interactive `ssh -o BatchMode=yes` so users can keep their local Entropy TUI, themes,
//! and local/cloud model profiles while working inside a remote repository or GPU host.
//!
//! Strictly validates host/user/port/path tokens (forbidding leading `-` flags, control chars,
//! and whitespace in destinations) and always passes `--` before the SSH destination so remote
//! targets can never inject OpenSSH client options such as `-oProxyCommand=...`.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::watch;

use crate::tools::{CommandOutput, CommandRunner, HostFileSystem};

const SSH_CONNECT_TIMEOUT_SECS: &str = "10";
const MAX_SSH_FILE_BYTES: usize = 8 * 1024 * 1024;

/// Parsed and validated remote SSH target (`[user@]host[:port]:/remote/path`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshTarget {
    pub destination: String,
    pub port: Option<u16>,
    pub remote_path: String,
}

impl SshTarget {
    /// Parses `[user@]host:/remote/path` or `[user@]host:port:/remote/path`.
    /// Rejects leading `-`, whitespace, control characters, and empty host or path.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("SSH target cannot be empty (expected `[user@]host:/path`).".into());
        }
        if trimmed.chars().any(|c| c.is_control() || c == '\0') {
            return Err("SSH target contains invalid control characters.".into());
        }
        let Some((dest_part, remote_path)) = trimmed.rsplit_once(':') else {
            return Err(format!(
                "SSH target `{trimmed}` must include a remote path (`[user@]host:/path`)."
            ));
        };
        let remote_path = remote_path.trim();
        if remote_path.is_empty() {
            return Err("SSH target remote path cannot be empty.".into());
        }
        // Support optional `:port` between destination and remote path (`user@host:2222:/repo`).
        let (destination, port) = if let Some((h, p_str)) = dest_part.rsplit_once(':') {
            if let Ok(port_num) = p_str.parse::<u16>() {
                if port_num == 0 {
                    return Err("SSH port must be in 1..=65535.".into());
                }
                (h.trim(), Some(port_num))
            } else {
                (dest_part.trim(), None)
            }
        } else {
            (dest_part.trim(), None)
        };

        if destination.is_empty() {
            return Err("SSH host destination cannot be empty.".into());
        }
        if destination.starts_with('-') {
            return Err(format!(
                "SSH destination `{destination}` cannot start with `-`."
            ));
        }
        if destination
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, ';' | '|' | '&' | '$' | '`' | '\'' | '"'))
        {
            return Err(format!(
                "SSH destination `{destination}` contains disallowed characters."
            ));
        }
        Ok(Self {
            destination: destination.to_string(),
            port,
            remote_path: remote_path.to_string(),
        })
    }

    /// Short header badge label (e.g. `SSH · dev@gpu:/srv/repo`).
    pub fn badge(&self) -> String {
        format!("SSH · {}:{}", self.destination, self.remote_path)
    }

    /// Builds base `ssh` arguments with `BatchMode=yes`, `ConnectTimeout=10`, optional `-p`,
    /// and `--` option terminator.
    pub fn base_ssh_args(&self) -> Vec<String> {
        let mut args = vec![
            "-o".into(),
            "BatchMode=yes".into(),
            "-o".into(),
            format!("ConnectTimeout={SSH_CONNECT_TIMEOUT_SECS}"),
        ];
        if let Some(port) = self.port {
            args.push("-p".into());
            args.push(port.to_string());
        }
        args.push("--".into());
        args.push(self.destination.clone());
        args
    }
}

/// POSIX single-quote escaping safe for remote shell arguments.
pub fn posix_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Remote [`CommandRunner`] executing shell commands inside `target.remote_path` via `ssh`.
#[derive(Debug, Clone)]
pub struct SshCommandRunner {
    target: SshTarget,
    description: String,
}

impl SshCommandRunner {
    pub fn new(target: SshTarget) -> Self {
        let description = format!("ssh shell on {}:{}", target.destination, target.remote_path);
        Self {
            target,
            description,
        }
    }

    pub fn target(&self) -> &SshTarget {
        &self.target
    }
}

impl CommandRunner for SshCommandRunner {
    fn shell_description(&self) -> &str {
        &self.description
    }

    fn is_sandboxed(&self) -> bool {
        false
    }

    fn run(
        &self,
        command: &str,
        timeout: Duration,
        mut cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        let remote_cmd = format!(
            "cd -- {} && {}",
            posix_single_quote(&self.target.remote_path),
            command
        );
        let args = self.target.base_ssh_args();
        Box::pin(async move {
            if *cancel.borrow() {
                return Err("cancelled".into());
            }
            let mut cmd = Command::new("ssh");
            cmd.args(&args)
                .arg(remote_cmd)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);
            let child = cmd
                .spawn()
                .map_err(|e| format!("failed to spawn `ssh`: {e}"))?;

            let output = tokio::select! {
                biased;
                _ = cancel.wait_for(|v| *v) => {
                    return Err("command cancelled".into());
                }
                res = tokio::time::timeout(timeout, child.wait_with_output()) => {
                    match res {
                        Ok(Ok(out)) => out,
                        Ok(Err(e)) => return Err(format!("ssh execution failed: {e}")),
                        Err(_) => return Err(format!("ssh command timed out after {}s", timeout.as_secs())),
                    }
                }
            };

            let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&stderr);
            }
            let exit_summary = match output.status.code() {
                Some(0) => "exit 0".into(),
                Some(code) => format!("exit {code}"),
                None => "terminated by signal".into(),
            };
            Ok(CommandOutput {
                output: combined,
                exit_summary,
            })
        })
    }
}

/// Remote [`HostFileSystem`] reading and writing UTF-8 text files over `ssh` relative to
/// `local_workspace_root` -> `target.remote_path`.
#[derive(Debug, Clone)]
pub struct SshHostFileSystem {
    target: SshTarget,
    local_root: PathBuf,
}

impl SshHostFileSystem {
    pub fn new(target: SshTarget, local_root: PathBuf) -> Self {
        Self { target, local_root }
    }

    fn map_to_remote_path(&self, local_path: &Path) -> Result<String, String> {
        let rel = local_path
            .strip_prefix(&self.local_root)
            .or_else(|_| {
                let canon_root = std::fs::canonicalize(&self.local_root)
                    .unwrap_or_else(|_| self.local_root.clone());
                local_path.strip_prefix(&canon_root)
            })
            .map_err(|_| format!("path `{}` is outside workspace root", local_path.display()))?;
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if rel_str.is_empty() || rel_str == "." {
            return Ok(self.target.remote_path.clone());
        }
        let base = self.target.remote_path.trim_end_matches('/');
        Ok(format!("{base}/{rel_str}"))
    }
}

impl HostFileSystem for SshHostFileSystem {
    fn read_text_file(
        &self,
        path: &Path,
    ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
        let remote_res = self.map_to_remote_path(path);
        let args = self.target.base_ssh_args();
        Box::pin(async move {
            let remote_path = remote_res?;
            let remote_cmd = format!("cat -- {}", posix_single_quote(&remote_path));
            let output = tokio::time::timeout(
                Duration::from_secs(20),
                Command::new("ssh")
                    .args(&args)
                    .arg(remote_cmd)
                    .stdin(std::process::Stdio::null())
                    .output(),
            )
            .await
            .map_err(|_| "ssh read timed out".to_string())?
            .map_err(|e| format!("ssh read failed: {e}"))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("remote read failed: {}", stderr.trim()));
            }
            if output.stdout.len() > MAX_SSH_FILE_BYTES {
                return Err(format!(
                    "remote file exceeds {} MiB limit",
                    MAX_SSH_FILE_BYTES / (1024 * 1024)
                ));
            }
            String::from_utf8(output.stdout)
                .map(Some)
                .map_err(|_| "remote file is not valid UTF-8 text".into())
        })
    }

    fn write_text_file(
        &self,
        path: &Path,
        content: &str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        let remote_res = self.map_to_remote_path(path);
        let args = self.target.base_ssh_args();
        let bytes = content.as_bytes().to_vec();
        Box::pin(async move {
            if bytes.len() > MAX_SSH_FILE_BYTES {
                return Err(format!(
                    "content exceeds {} MiB remote write limit",
                    MAX_SSH_FILE_BYTES / (1024 * 1024)
                ));
            }
            let remote_path = remote_res?;
            let parent_dir = Path::new(&remote_path)
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| ".".into());
            let remote_cmd = format!(
                "mkdir -p -- {} && cat > {}",
                posix_single_quote(&parent_dir),
                posix_single_quote(&remote_path)
            );
            let mut child = Command::new("ssh")
                .args(&args)
                .arg(remote_cmd)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| format!("ssh write spawn failed: {e}"))?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin
                    .write_all(&bytes)
                    .await
                    .map_err(|e| format!("ssh write stdin failed: {e}"))?;
                stdin
                    .shutdown()
                    .await
                    .map_err(|e| format!("ssh write flush failed: {e}"))?;
            }
            let output = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
                .await
                .map_err(|_| "ssh write timed out".to_string())?
                .map_err(|e| format!("ssh write wait failed: {e}"))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("remote write failed: {}", stderr.trim()));
            }
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ssh_targets_and_rejects_option_injection() {
        let t1 = SshTarget::parse("dev@gpu-box:/srv/entropy").unwrap();
        assert_eq!(t1.destination, "dev@gpu-box");
        assert_eq!(t1.port, None);
        assert_eq!(t1.remote_path, "/srv/entropy");
        assert_eq!(t1.badge(), "SSH · dev@gpu-box:/srv/entropy");

        let t2 = SshTarget::parse("alice@10.0.0.5:2222:/home/alice/repo").unwrap();
        assert_eq!(t2.destination, "alice@10.0.0.5");
        assert_eq!(t2.port, Some(2222));
        assert_eq!(t2.remote_path, "/home/alice/repo");
        let args = t2.base_ssh_args();
        assert!(args.windows(2).any(|w| w == ["-p", "2222"]));
        assert!(args.windows(2).any(|w| w == ["--", "alice@10.0.0.5"]));

        // Reject option injection & shell metacharacters.
        assert!(SshTarget::parse("-oProxyCommand=id:/tmp").is_err());
        assert!(SshTarget::parse("host;rm -rf /:/tmp").is_err());
        assert!(SshTarget::parse("host_without_path").is_err());
        assert!(SshTarget::parse("host:").is_err());

        // Single-quoting handles embedded single quotes safely.
        assert_eq!(posix_single_quote("it's ok"), "'it'\\''s ok'");
    }
}
