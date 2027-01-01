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
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::watch;

use crate::tools::{CommandOutput, CommandRunner, HostFileSystem};

const SSH_CONNECT_TIMEOUT_SECS: &str = "10";
const MAX_SSH_FILE_BYTES: usize = 8 * 1024 * 1024;
const MAX_SSH_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_SSH_STDERR_BYTES: usize = 64 * 1024;
const SSH_NOT_FOUND_EXIT_CODE: i32 = 44;

fn new_sanitized_ssh_command(args: &[String], remote_cmd: &str) -> Command {
    let mut cmd = Command::new("ssh");
    crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    cmd.env_remove("OSC7577_TOKEN");
    cmd.args(args).arg(remote_cmd);
    cmd
}

async fn read_bounded_stream<R: tokio::io::AsyncRead + Unpin>(
    stream: R,
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, bool)> {
    read_bounded_stream_inner(stream, max_bytes, false).await
}

/// Like [`read_bounded_stream`], but keeps draining (and discarding) bytes past the cap until
/// EOF. Dropping the pipe early makes the local `ssh` die with SIGPIPE on its next write, which
/// would replace the remote command's real exit code with "killed by a signal". Callers must
/// bound this with a timeout, since a remote command may write forever.
async fn read_bounded_stream_draining<R: tokio::io::AsyncRead + Unpin>(
    stream: R,
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, bool)> {
    read_bounded_stream_inner(stream, max_bytes, true).await
}

async fn read_bounded_stream_inner<R: tokio::io::AsyncRead + Unpin>(
    mut stream: R,
    max_bytes: usize,
    drain_rest: bool,
) -> std::io::Result<(Vec<u8>, bool)> {
    let mut buf = Vec::new();
    let limit = (max_bytes as u64).saturating_add(1);
    (&mut stream).take(limit).read_to_end(&mut buf).await?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
        if drain_rest {
            tokio::io::copy(&mut stream, &mut tokio::io::sink()).await?;
        }
    }
    Ok((buf, truncated))
}

/// Parsed and validated remote SSH target (`[user@]host[:port]:/remote/path`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshTarget {
    pub destination: String,
    pub port: Option<u16>,
    pub remote_path: String,
}

impl SshTarget {
    /// Parses `[user@]host[:port]:/remote/path` (including bracketed IPv6 hosts like
    /// `user@[::1]:2222:/srv/repo` and remote paths containing colons).
    /// Rejects leading `-` on user or host, whitespace, control characters, and empty host or path.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("SSH target cannot be empty (expected `[user@]host:/path`).".into());
        }
        if trimmed.chars().any(|c| c.is_control() || c == '\0') {
            return Err("SSH target contains invalid control characters.".into());
        }

        // Split destination from `:port:/remote/path` or `:/remote/path` from the left so
        // colons inside `remote_path` are preserved intact. Only enter the bracketed IPv6
        // branch when the host portion itself starts with `[` (either `[ipv6]:...` or
        // `user@[ipv6]:...`), so `]` characters inside `remote_path` (e.g. `host:/repo[1]`)
        // are not misparsed as IPv6 host brackets.
        let before_first_colon = trimmed.split(':').next().unwrap_or("");
        let has_bracketed_ipv6_host =
            trimmed.starts_with('[') || before_first_colon.contains("@[");
        let (destination, rest) = if has_bracketed_ipv6_host {
            let bracket_start = trimmed.find('[').unwrap_or(0);
            let Some(rel_end) = trimmed[bracket_start..].find(']') else {
                return Err(format!(
                    "SSH target `{trimmed}` has an unclosed IPv6 `[` bracket (`[user@][ipv6]:/path`)."
                ));
            };
            let bracket_end = bracket_start + rel_end;
            let after_bracket = &trimmed[bracket_end + 1..];
            let Some(rest) = after_bracket.strip_prefix(':') else {
                return Err(format!(
                    "SSH target `{trimmed}` must include a remote path (`[user@][ipv6]:/path`)."
                ));
            };
            (&trimmed[..=bracket_end], rest)
        } else {
            let Some((dest, rest)) = trimmed.split_once(':') else {
                return Err(format!(
                    "SSH target `{trimmed}` must include a remote path (`[user@]host:/path`)."
                ));
            };
            (dest, rest)
        };

        let destination = destination.trim();
        // Support optional `:port` between destination and remote path (`user@host:2222:/repo`).
        let (port, remote_path) = if let Some((maybe_port, after_port)) = rest.split_once(':')
            && !maybe_port.is_empty()
            && maybe_port.bytes().all(|b| b.is_ascii_digit())
        {
            let port_num = maybe_port
                .parse::<u16>()
                .map_err(|_| format!("Invalid SSH port `{maybe_port}` (must be 1..=65535)."))?;
            if port_num == 0 {
                return Err("SSH port must be in 1..=65535.".into());
            }
            (Some(port_num), after_port.trim())
        } else {
            (None, rest.trim())
        };

        if remote_path.is_empty() {
            return Err("SSH target remote path cannot be empty.".into());
        }
        if remote_path == "~" || remote_path.starts_with("~/") {
            return Err(format!(
                "SSH remote path `{remote_path}` cannot start with `~`; use an explicit path such as `/home/user/repo`."
            ));
        }

        if destination.is_empty() {
            return Err("SSH host destination cannot be empty.".into());
        }
        let (user_opt, host_part) = if let Some((u, h)) = destination.split_once('@') {
            if h.contains('@') {
                return Err(format!(
                    "SSH destination `{destination}` contains multiple `@` characters."
                ));
            }
            if u.is_empty() || h.is_empty() {
                return Err(format!(
                    "SSH destination `{destination}` must have non-empty user and host around `@`."
                ));
            }
            (Some(u), h)
        } else {
            (None, destination)
        };

        if let Some(u) = user_opt {
            if u.starts_with('-') {
                return Err(format!("SSH username `{u}` cannot start with `-`."));
            }
            if !u
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
            {
                return Err(format!("SSH username `{u}` contains disallowed characters."));
            }
        }
        if host_part.starts_with('-') {
            return Err(format!("SSH host `{host_part}` cannot start with `-`."));
        }
        let host_valid = if let Some(inner) = host_part
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
        {
            !inner.is_empty()
                && inner
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() || matches!(c, ':' | '.' | '%'))
        } else {
            !host_part.is_empty()
                && host_part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        };
        if !host_valid {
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

    /// Builds base `ssh` arguments with `-T` (no PTY), `BatchMode=yes`, `ConnectTimeout=10`,
    /// optional `-p`, and `--` option terminator.
    pub fn base_ssh_args(&self) -> Vec<String> {
        let mut args = vec![
            "-T".into(),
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
        // OpenSSH only accepts brackets around IPv6 literals in `ssh://` URIs, not in bare
        // `[user@]hostname` operands (`dev@[::1]` tries to resolve literal hostname `[::1]`).
        let cli_destination = if let Some((user, host)) = self.destination.split_once('@')
            && let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        {
            format!("{user}@{inner}")
        } else if let Some(inner) = self
            .destination
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
        {
            inner.to_string()
        } else {
            self.destination.clone()
        };
        args.push(cli_destination);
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
        // Use `cd -- <path> || exit 1\n<command>` rather than `cd && <command>` so a failed
        // `cd` immediately aborts instead of executing subsequent `;`, `\n`, or `||` segments
        // inside the remote user's `$HOME`.
        let remote_cmd = format!(
            "cd -- {} || exit 1\n{}",
            posix_single_quote(&self.target.remote_path),
            command
        );
        let args = self.target.base_ssh_args();
        Box::pin(async move {
            if *cancel.borrow() {
                return Err("cancelled".into());
            }
            let mut cmd = new_sanitized_ssh_command(&args, &remote_cmd);
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("failed to spawn `ssh`: {e}"))?;
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();

            let io_and_wait = async move {
                let out_fut = async {
                    match stdout {
                        Some(s) => read_bounded_stream_draining(s, MAX_SSH_OUTPUT_BYTES).await,
                        None => Ok((Vec::new(), false)),
                    }
                };
                let err_fut = async {
                    match stderr {
                        Some(s) => read_bounded_stream_draining(s, MAX_SSH_OUTPUT_BYTES).await,
                        None => Ok((Vec::new(), false)),
                    }
                };
                let (out_res, err_res, status_res) = tokio::join!(out_fut, err_fut, child.wait());
                let (out_bytes, out_trunc) =
                    out_res.map_err(|e| format!("ssh stdout read failed: {e}"))?;
                let (err_bytes, err_trunc) =
                    err_res.map_err(|e| format!("ssh stderr read failed: {e}"))?;
                let status = status_res.map_err(|e| format!("ssh execution failed: {e}"))?;
                Ok::<_, String>((out_bytes, out_trunc, err_bytes, err_trunc, status))
            };

            let (out_bytes, out_trunc, err_bytes, err_trunc, status) = tokio::select! {
                biased;
                _ = cancel.wait_for(|v| *v) => {
                    return Err("command cancelled".into());
                }
                res = tokio::time::timeout(timeout, io_and_wait) => {
                    match res {
                        Ok(Ok(data)) => data,
                        Ok(Err(e)) => return Err(e),
                        Err(_) => return Err(format!("ssh command timed out after {}s", timeout.as_secs())),
                    }
                }
            };

            let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
            if out_trunc {
                combined.push_str("\n[ssh stdout truncated at 8 MiB]");
            }
            let stderr = String::from_utf8_lossy(&err_bytes);
            if !stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&stderr);
                if err_trunc {
                    combined.push_str("\n[ssh stderr truncated at 8 MiB]");
                }
            }
            let exit_summary = match status.code() {
                Some(0) => "exit code 0".into(),
                Some(code) => format!("exit code {code}"),
                None => "killed by a signal".into(),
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
        let mut clean_parts: Vec<String> = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => clean_parts.push(seg.to_string_lossy().into_owned()),
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!(
                        "path `{}` escapes remote workspace root",
                        local_path.display()
                    ));
                }
            }
        }
        if clean_parts.is_empty() {
            return Ok(self.target.remote_path.clone());
        }
        let base = self.target.remote_path.trim_end_matches('/');
        Ok(format!("{base}/{}", clean_parts.join("/")))
    }
}

impl HostFileSystem for SshHostFileSystem {
    fn is_remote(&self) -> bool {
        true
    }

    fn read_text_file(
        &self,
        path: &Path,
    ) -> Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send + '_>> {
        let remote_res = self.map_to_remote_path(path);
        let args = self.target.base_ssh_args();
        Box::pin(async move {
            let remote_path = remote_res?;
            let q = posix_single_quote(&remote_path);
            let remote_cmd = format!(
                "if [ ! -e {q} ]; then exit {SSH_NOT_FOUND_EXIT_CODE}; fi\ncat -- {q}"
            );
            let mut cmd = new_sanitized_ssh_command(&args, &remote_cmd);
            cmd.stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("ssh read spawn failed: {e}"))?;
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();

            let io_and_wait = async move {
                let out_fut = async {
                    match stdout {
                        Some(s) => read_bounded_stream(s, MAX_SSH_FILE_BYTES).await,
                        None => Ok((Vec::new(), false)),
                    }
                };
                let err_fut = async {
                    match stderr {
                        Some(s) => read_bounded_stream(s, MAX_SSH_STDERR_BYTES).await,
                        None => Ok((Vec::new(), false)),
                    }
                };
                let (out_res, err_res, status_res) = tokio::join!(out_fut, err_fut, child.wait());
                let (out_bytes, out_trunc) =
                    out_res.map_err(|e| format!("ssh read stdout failed: {e}"))?;
                let (err_bytes, _) =
                    err_res.map_err(|e| format!("ssh read stderr failed: {e}"))?;
                let status = status_res.map_err(|e| format!("ssh read failed: {e}"))?;
                Ok::<_, String>((out_bytes, out_trunc, err_bytes, status))
            };

            let (out_bytes, out_trunc, err_bytes, status) =
                tokio::time::timeout(Duration::from_secs(20), io_and_wait)
                    .await
                    .map_err(|_| "ssh read timed out".to_string())??;

            // Check truncation before the exit status: we stop reading at the cap, so the local
            // `ssh` usually dies with SIGPIPE and the status alone would hide the real reason.
            if out_trunc {
                return Err(format!(
                    "remote file exceeds {} MiB limit",
                    MAX_SSH_FILE_BYTES / (1024 * 1024)
                ));
            }
            if status.code() == Some(SSH_NOT_FOUND_EXIT_CODE) {
                return Ok(None);
            }
            if !status.success() {
                let stderr = String::from_utf8_lossy(&err_bytes);
                return Err(format!("remote read failed: {}", stderr.trim()));
            }
            String::from_utf8(out_bytes)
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
            let parent_dir = remote_path
                .rsplit_once('/')
                .map(|(dir, _)| if dir.is_empty() { "/" } else { dir })
                .unwrap_or(".");
            let q_parent = posix_single_quote(parent_dir);
            let q_path = posix_single_quote(&remote_path);
            let tmp_template = posix_single_quote(&format!(
                "{}/.entropy.XXXXXX",
                parent_dir.trim_end_matches('/')
            ));
            let remote_cmd = format!(
                "mkdir -p -- {q_parent} || exit 1\n\
                 tmp=$(mktemp {tmp_template} 2>/dev/null || printf '%s/.entropy-tmp-%s' {q_parent} \"$$\")\n\
                 trap 'rm -f -- \"$tmp\"' EXIT\n\
                 cat > \"$tmp\" && mv -f -- \"$tmp\" {q_path}"
            );
            let mut cmd = new_sanitized_ssh_command(&args, &remote_cmd);
            cmd.stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("ssh write spawn failed: {e}"))?;
            let mut stdin = child.stdin.take();
            let stderr = child.stderr.take();

            let write_and_wait = async move {
                if let Some(ref mut s) = stdin {
                    s.write_all(&bytes)
                        .await
                        .map_err(|e| format!("ssh write stdin failed: {e}"))?;
                    s.shutdown()
                        .await
                        .map_err(|e| format!("ssh write flush failed: {e}"))?;
                }
                drop(stdin);
                let err_fut = async {
                    match stderr {
                        Some(s) => read_bounded_stream(s, MAX_SSH_STDERR_BYTES).await,
                        None => Ok((Vec::new(), false)),
                    }
                };
                let (err_res, status_res) = tokio::join!(err_fut, child.wait());
                let (err_bytes, _) =
                    err_res.map_err(|e| format!("ssh write stderr failed: {e}"))?;
                let status = status_res.map_err(|e| format!("ssh write wait failed: {e}"))?;
                Ok::<_, String>((err_bytes, status))
            };

            let (err_bytes, status) =
                tokio::time::timeout(Duration::from_secs(20), write_and_wait)
                    .await
                    .map_err(|_| "ssh write timed out".to_string())??;
            if !status.success() {
                let stderr = String::from_utf8_lossy(&err_bytes);
                return Err(format!("remote write failed: {}", stderr.trim()));
            }
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bounded_reads_truncate_and_draining_reads_consume_the_rest() {
        let data = vec![b'a'; 100];

        let mut plain: &[u8] = &data;
        let (buf, truncated) = read_bounded_stream(&mut plain, 10).await.unwrap();
        assert_eq!((buf.len(), truncated), (10, true));
        assert!(!plain.is_empty(), "plain reads stop at the cap");

        let mut draining: &[u8] = &data;
        let (buf, truncated) = read_bounded_stream_draining(&mut draining, 10).await.unwrap();
        assert_eq!((buf.len(), truncated), (10, true));
        assert!(draining.is_empty(), "draining reads consume the stream to EOF");

        let mut short: &[u8] = b"abc";
        let (buf, truncated) = read_bounded_stream_draining(&mut short, 10).await.unwrap();
        assert_eq!((buf.as_slice(), truncated), (&b"abc"[..], false));
    }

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
        assert!(args.iter().any(|a| a == "-T"));
        assert!(args.windows(2).any(|w| w == ["-p", "2222"]));
        assert!(args.windows(2).any(|w| w == ["--", "alice@10.0.0.5"]));

        // Colons in remote paths and bracketed IPv6 hosts parse cleanly.
        let t3 = SshTarget::parse("dev@host:/srv/a:b:c").unwrap();
        assert_eq!(t3.destination, "dev@host");
        assert_eq!(t3.port, None);
        assert_eq!(t3.remote_path, "/srv/a:b:c");

        let t4 = SshTarget::parse("dev@[::1]:2222:/srv/repo").unwrap();
        assert_eq!(t4.destination, "dev@[::1]");
        assert_eq!(t4.port, Some(2222));
        assert_eq!(t4.remote_path, "/srv/repo");
        // OpenSSH requires unbracketed IPv6 host in `[user@]hostname` operands.
        assert!(
            t4.base_ssh_args()
                .windows(2)
                .any(|w| w == ["--", "dev@::1"]),
            "expected unbracketed IPv6 destination in ssh args: {:?}",
            t4.base_ssh_args()
        );

        let t5 = SshTarget::parse("[::1]:/srv/repo").unwrap();
        assert_eq!(t5.destination, "[::1]");
        assert!(t5.base_ssh_args().windows(2).any(|w| w == ["--", "::1"]));

        // Remote paths containing `]` must not trigger the bracketed IPv6 branch.
        let t6 = SshTarget::parse("dev@gpu:/srv/repo[1]").unwrap();
        assert_eq!(t6.destination, "dev@gpu");
        assert_eq!(t6.remote_path, "/srv/repo[1]");

        let t7 = SshTarget::parse("dev@gpu:/tmp/work[v2]:sub").unwrap();
        assert_eq!(t7.destination, "dev@gpu");
        assert_eq!(t7.remote_path, "/tmp/work[v2]:sub");

        // Reject option injection, malformed user@host, tilde paths, and shell metacharacters.
        assert!(SshTarget::parse("-oProxyCommand=id:/tmp").is_err());
        assert!(SshTarget::parse("alice@-oProxyCommand=id:/tmp").is_err());
        assert!(SshTarget::parse("@host:/tmp").is_err());
        assert!(SshTarget::parse("user@:/tmp").is_err());
        assert!(SshTarget::parse("a@b@c:/tmp").is_err());
        assert!(SshTarget::parse("user@host:~/repo").is_err());
        assert!(SshTarget::parse("host;rm -rf /:/tmp").is_err());
        assert!(SshTarget::parse("host_without_path").is_err());
        assert!(SshTarget::parse("host:").is_err());

        // map_to_remote_path rejects `..` components.
        let fs = SshHostFileSystem::new(t1, PathBuf::from("/local/ws"));
        assert_eq!(
            fs.map_to_remote_path(Path::new("/local/ws/src/main.rs")).unwrap(),
            "/srv/entropy/src/main.rs"
        );
        assert!(fs.map_to_remote_path(Path::new("/local/ws/../etc/passwd")).is_err());

        // Single-quoting handles embedded single quotes safely.
        assert_eq!(posix_single_quote("it's ok"), "'it'\\''s ok'");
    }
}
