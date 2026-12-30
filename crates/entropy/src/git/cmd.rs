use std::path::Path;
use std::time::Duration;

use anyhow::{Context, bail};
use tokio::process::Command;

use super::GitSummary;

pub(super) const MAX_GIT_OUTPUT_BYTES: usize = 32 * 1024 * 1024;

pub(super) struct GitCmdOutput {
    pub(super) output: std::process::Output,
    pub(super) stdout_truncated: bool,
}

/// Lists all untracked files recursively (unquoted, NUL-delimited) via `git status --porcelain -uall -z`.
pub(super) async fn untracked_files(dir: &Path) -> anyhow::Result<Vec<String>> {
    untracked_files_with_limit(dir, MAX_GIT_OUTPUT_BYTES).await
}

pub(super) async fn untracked_files_with_limit(
    dir: &Path,
    max_stdout_bytes: usize,
) -> anyhow::Result<Vec<String>> {
    let res = run_cmd_with_limit(
        "git",
        &["status", "--porcelain", "-uall", "-z"],
        dir,
        Duration::from_secs(5),
        max_stdout_bytes,
    )
    .await?;
    if res.stdout_truncated {
        bail!(
            "git status output exceeded {max_stdout_bytes} bytes; refusing truncated untracked file list"
        );
    }
    let out = res.output;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git status failed: {stderr}");
    }
    let mut files = Vec::new();
    let mut iter = out.stdout.split(|&b| b == 0);
    while let Some(entry) = iter.next() {
        if entry.len() < 4 {
            continue;
        }
        let status = &entry[..2];
        // Rename/copy entries consume a second NUL-terminated path token.
        if status[0] == b'R' || status[0] == b'C' || status[1] == b'R' || status[1] == b'C' {
            let _ = iter.next();
            continue;
        }
        if status == b"??" && entry[2] == b' ' {
            files.push(String::from_utf8_lossy(&entry[3..]).into_owned());
        }
    }
    Ok(files)
}

pub(super) async fn run_cmd(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin(program, args, cwd, timeout, MAX_GIT_OUTPUT_BYTES, None)
        .await
        .map(|res| res.output)
}

pub(super) async fn run_cmd_with_stdin(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    stdin_bytes: &[u8],
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin(
        program,
        args,
        cwd,
        timeout,
        MAX_GIT_OUTPUT_BYTES,
        Some(stdin_bytes),
    )
    .await
    .map(|res| res.output)
}

pub(super) async fn run_cmd_with_limit(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
) -> anyhow::Result<GitCmdOutput> {
    run_cmd_with_limit_and_stdin(program, args, cwd, timeout, max_stdout_bytes, None).await
}

/// Hardens an automated host-side `git` invocation against untrusted or sandbox-modified
/// `.git/config`, hooks, LFS filters, external diff helpers, custom diff prefix settings
/// (`diff.noprefix` / `diff.mnemonicPrefix` / `diff.srcPrefix` / `diff.dstPrefix`), forced
/// `color.*=always` output (which would defeat hidden-path filtering of parsed output), and
/// provider/terminal secret leakage.
pub(crate) fn apply_hardened_git_config(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    const DEV_NULL: &str = "NUL";
    #[cfg(not(windows))]
    const DEV_NULL: &str = "/dev/null";

    cmd.args([
        "-c",
        "core.fsmonitor=false",
        "-c",
        &format!("core.hooksPath={DEV_NULL}"),
        "-c",
        &format!("core.attributesFile={DEV_NULL}"),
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
    .env("GIT_TERMINAL_PROMPT", "0")
    .env("GIT_CONFIG_NOSYSTEM", "1")
    .env("GIT_ATTR_NOSYSTEM", "1")
    .env_remove("OSC7577_TOKEN");
    crate::tools::apply_noninteractive_git_ssh_env(cmd);
    crate::secrets::strip_provider_env(cmd, &[]);
}

/// Applies secret-hygiene and minimum safety flags for explicit user-initiated `git` actions
/// (`commit`, `push`) without disabling user-configured hooks, LFS filters, or system config.
pub(super) fn apply_user_git_env(cmd: &mut std::process::Command) {
    cmd.args(["-c", "core.fsmonitor=false", "-c", "protocol.ext.allow=never"])
        .env("GIT_TERMINAL_PROMPT", "0")
        .env_remove("OSC7577_TOKEN");
    crate::tools::apply_noninteractive_git_ssh_env(cmd);
    crate::secrets::strip_provider_env(cmd, &[]);
}

pub(super) async fn run_user_git_cmd(
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
) -> anyhow::Result<std::process::Output> {
    run_cmd_with_limit_and_stdin_inner("git", args, cwd, timeout, MAX_GIT_OUTPUT_BYTES, None, false)
        .await
        .map(|o| o.output)
}

async fn run_cmd_with_limit_and_stdin(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
    stdin_bytes: Option<&[u8]>,
) -> anyhow::Result<GitCmdOutput> {
    run_cmd_with_limit_and_stdin_inner(
        program,
        args,
        cwd,
        timeout,
        max_stdout_bytes,
        stdin_bytes,
        true,
    )
    .await
}

/// Returns `true` when the `git` subcommand in `args` can invoke clean/smudge filters or custom
/// merge drivers (so `collect_git_filter_override_args` must be collected). Pure read-only ODB /
/// ref plumbing commands (`rev-parse`, `log`, `ls-files`, `branch`, `symbolic-ref`, `show-ref`,
/// `merge-base`, `for-each-ref`, `cat-file`, `check-ignore`, `worktree list/prune/remove`, etc.)
/// never invoke filter/merge drivers and skip the extra `git config --get-regexp` subprocess.
fn git_subcommand_needs_filter_overrides(args: &[&str]) -> bool {
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i];
        if arg == "-c" || arg == "-C" || arg == "--git-dir" || arg == "--work-tree" {
            i += 2;
            continue;
        }
        if arg.starts_with('-') {
            i += 1;
            continue;
        }
        return match arg {
            "rev-parse" | "log" | "ls-files" | "branch" | "symbolic-ref" | "show-ref"
            | "merge-base" | "for-each-ref" | "cat-file" | "check-ignore" | "remote" | "config" => {
                false
            }
            "worktree" => {
                let sub = args.get(i + 1).copied().unwrap_or("");
                !matches!(sub, "list" | "prune" | "remove")
            }
            "apply" => {
                let is_stat_only = args[i + 1..].iter().any(|a| *a == "--numstat" || *a == "--stat")
                    && !args[i + 1..]
                        .iter()
                        .any(|a| *a == "--3way" || *a == "-3" || *a == "--check");
                !is_stat_only
            }
            _ => true,
        };
    }
    true
}

async fn run_cmd_with_limit_and_stdin_inner(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    max_stdout_bytes: usize,
    stdin_bytes: Option<&[u8]>,
    harden_git: bool,
) -> anyhow::Result<GitCmdOutput> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let mut cmd = Command::new(program);
    if program == "git" {
        if harden_git {
            apply_hardened_git_config(cmd.as_std_mut());
            if git_subcommand_needs_filter_overrides(args) {
                let cwd_buf = cwd.to_path_buf();
                let filter_args = tokio::task::spawn_blocking(move || {
                    crate::checkpoint::collect_git_filter_override_args(&cwd_buf)
                })
                .await
                .context("git filter/merge config inspection task failed")??;
                if !filter_args.is_empty() {
                    cmd.args(&filter_args);
                }
            }
        } else {
            apply_user_git_env(cmd.as_std_mut());
        }
    } else {
        cmd.env("GIT_TERMINAL_PROMPT", "0")
            .env_remove("OSC7577_TOKEN");
        crate::secrets::strip_provider_env(cmd.as_std_mut(), &[]);
    }
    cmd.args(args)
        .current_dir(cwd)
        .stdin(if stdin_bytes.is_some() {
            std::process::Stdio::piped()
        } else {
            std::process::Stdio::null()
        })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = crate::tools::spawn_tokio_command(&mut cmd)
        .with_context(|| format!("starting `{program}`"))?;

    struct ProcessGroupKillGuard(Option<u32>);
    impl Drop for ProcessGroupKillGuard {
        fn drop(&mut self) {
            if let Some(pid) = self.0.take() {
                crate::tools::kill_process_group(Some(pid));
            }
        }
    }
    let mut pg_guard = ProcessGroupKillGuard(child.id());

    let stdin_pipe = child.stdin.take();
    let stdout = child.stdout.take().expect("piped");
    let stderr = child.stderr.take().expect("piped");

    let run = async {
        let write_in = async move {
            if let (Some(mut pipe), Some(data)) = (stdin_pipe, stdin_bytes) {
                let _ = pipe.write_all(data).await;
                let _ = pipe.shutdown().await;
                drop(pipe);
            }
        };
        let read_bounded = |mut pipe: tokio::process::ChildStdout| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 8192];
            let mut truncated = false;
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = max_stdout_bytes.saturating_sub(buf.len());
                if rem > 0 {
                    let take = n.min(rem);
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Ok::<(Vec<u8>, bool), std::io::Error>((buf, truncated))
        };
        let read_err = |mut pipe: tokio::process::ChildStderr| async move {
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = pipe.read(&mut chunk).await?;
                if n == 0 {
                    break;
                }
                let rem = (2 * 1024 * 1024usize).saturating_sub(buf.len());
                if rem > 0 {
                    buf.extend_from_slice(&chunk[..n.min(rem)]);
                }
            }
            Ok::<Vec<u8>, std::io::Error>(buf)
        };
        // Feed stdin and drain stdout/stderr pipes to EOF *before* calling `child.wait()` so the
        // child PID is never reaped (and eligible for OS PID recycling) while `pg_guard` is armed.
        // Borrow `&mut child` rather than moving it into `run` so `pg_guard` (declared after
        // `child`) always drops before `child` on timeout or cancellation.
        let child_ref = &mut child;
        let pg_guard_ref = &mut pg_guard;
        let ((), out_res, err_res) = tokio::join!(write_in, read_bounded(stdout), read_err(stderr));
        let status = child_ref
            .wait()
            .await
            .with_context(|| format!("waiting for `{program}`"))?;
        pg_guard_ref.0 = None;
        let (stdout_bytes, stdout_truncated) = out_res.unwrap_or_default();
        let stderr_bytes = err_res.unwrap_or_default();
        Ok::<GitCmdOutput, anyhow::Error>(GitCmdOutput {
            output: std::process::Output {
                status,
                stdout: stdout_bytes,
                stderr: stderr_bytes,
            },
            stdout_truncated,
        })
    };

    match tokio::time::timeout(timeout, run).await {
        Ok(res) => res,
        Err(_) => {
            crate::tools::kill_process_group_async(pg_guard.0.take()).await;
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            anyhow::bail!("`{program} {}` timed out", args.join(" "));
        }
    }
}

/// Fast synchronous Git summary + short changed-file list probe (handy from blocking background
/// threads), bounded to 5s wall-clock and 8 MiB stdout so a stalled repo cannot hang callers.
pub fn probe_summary_with_files(dir: &Path) -> Option<(GitSummary, Vec<String>)> {
    use std::io::Read as _;
    const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
    const MAX_PROBE_STDOUT_BYTES: u64 = 8 * 1024 * 1024;

    let filter_args = crate::checkpoint::collect_git_filter_override_args(dir).ok()?;
    let mut cmd = std::process::Command::new("git");
    apply_hardened_git_config(&mut cmd);
    if !filter_args.is_empty() {
        cmd.args(&filter_args);
    }
    cmd.args(["status", "--porcelain=v2", "--branch"])
        .current_dir(dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take();
    let reader = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(s) = stdout {
            let _ = s.take(MAX_PROBE_STDOUT_BYTES).read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + PROBE_TIMEOUT;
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
    let stdout_bytes = reader.join().ok()?;
    if !status.is_some_and(|st| st.success()) {
        return None;
    }
    parse_porcelain_v2_with_files(&String::from_utf8_lossy(&stdout_bytes))
}

/// Fast synchronous Git summary probe (handy from blocking background threads).
pub fn probe_summary(dir: &Path) -> Option<GitSummary> {
    probe_summary_with_files(dir).map(|(summary, _)| summary)
}

/// Async Git status summary + short changed-file list.
pub async fn status_summary_with_files(dir: &Path) -> Option<(GitSummary, Vec<String>)> {
    let out = run_cmd(
        "git",
        &["status", "--porcelain=v2", "--branch"],
        dir,
        Duration::from_secs(10),
    )
    .await
    .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_porcelain_v2_with_files(&String::from_utf8_lossy(&out.stdout))
}

/// Async Git status summary.
pub async fn status_summary(dir: &Path) -> Option<GitSummary> {
    status_summary_with_files(dir).await.map(|(summary, _)| summary)
}

/// Returns repo-root-relative `git status --short` lines (empty when working tree is clean).
pub async fn status_short(dir: &Path) -> anyhow::Result<Vec<String>> {
    let out = run_cmd(
        "git",
        &["-c", "status.relativePaths=false", "status", "--short"],
        dir,
        Duration::from_secs(5),
    )
    .await?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git status failed: {stderr}");
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect())
}

fn porcelain_v2_short_entry(line: &str) -> Option<String> {
    if let Some(rest) = line.strip_prefix("? ") {
        return Some(format!("?? {}", rest.trim_end()));
    }
    let (prefix, skip_spaces) = if line.starts_with("1 ") {
        ("1", 8usize)
    } else if line.starts_with("2 ") {
        ("2", 9usize)
    } else if line.starts_with("u ") {
        ("u", 10usize)
    } else {
        return None;
    };
    let mut spaces = 0usize;
    let mut path_start = None;
    for (idx, b) in line.bytes().enumerate() {
        if b == b' ' {
            spaces += 1;
            if spaces == skip_spaces {
                path_start = Some(idx + 1);
                break;
            }
        }
    }
    let raw_path = line.get(path_start?..)?;
    let path = if prefix == "2" {
        raw_path.split('\t').next().unwrap_or(raw_path)
    } else {
        raw_path
    };
    let xy_raw = line.get(2..4).unwrap_or("??");
    let mut xy = String::with_capacity(2);
    for ch in xy_raw.chars() {
        xy.push(if ch == '.' { ' ' } else { ch });
    }
    Some(format!("{xy} {}", path.trim_end()))
}

pub fn parse_porcelain_v2_with_files(raw: &str) -> Option<(GitSummary, Vec<String>)> {
    const MAX_SHORT_FILES: usize = 40;
    let mut branch = String::new();
    let mut oid = String::new();
    let mut upstream = None;
    let mut dirty = 0usize;
    let mut ahead = 0usize;
    let mut behind = 0usize;
    let mut changed_files = Vec::new();

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("# branch.head ") {
            branch = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.oid ") {
            oid = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("# branch.upstream ") {
            let up = rest.trim();
            if !up.is_empty() {
                upstream = Some(up.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("# branch.ab ") {
            for tok in rest.split_whitespace() {
                if let Some(n) = tok.strip_prefix('+') {
                    ahead = n.parse().unwrap_or(0);
                } else if let Some(n) = tok.strip_prefix('-') {
                    behind = n.parse().unwrap_or(0);
                }
            }
        } else if !line.starts_with('#') && !line.trim().is_empty() {
            dirty += 1;
            if changed_files.len() < MAX_SHORT_FILES
                && let Some(entry) = porcelain_v2_short_entry(line)
            {
                changed_files.push(entry);
            }
        }
    }

    if branch.is_empty() {
        return None;
    }
    let detached = branch == "(detached)";
    if detached {
        let short: String = oid.chars().take(7).collect();
        branch = if short.is_empty() {
            "detached".into()
        } else {
            format!("@{short}")
        };
    }

    Some((
        GitSummary {
            branch,
            detached,
            upstream,
            dirty,
            ahead,
            behind,
        },
        changed_files,
    ))
}

pub fn parse_porcelain_v2(raw: &str) -> Option<GitSummary> {
    parse_porcelain_v2_with_files(raw).map(|(summary, _)| summary)
}
