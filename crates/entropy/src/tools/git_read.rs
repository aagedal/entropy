//! Read-only, shell-free Git inspection tool (`git_read`).
//!
//! Designed primarily for `Read-Only` and `All Tools` presets so code-review and audit agents can
//! inspect `status`, `diff`, `log`, `show`, and `blame` without enabling arbitrary shell execution.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::watch;

use crate::path_rules::PathBoundaryRules;
use super::{OutputCallback, ReplayPolicy, ToolProvider, clip};

const GIT_READ_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_GIT_READ_MAX_CHARS: usize = 16_000;
const MAX_GIT_READ_STDOUT_BYTES: u64 = 2 * 1024 * 1024;
const MAX_GIT_READ_STDERR_BYTES: u64 = 64 * 1024;
const MAX_GIT_LOG_LIMIT: usize = 50;
const DEFAULT_GIT_LOG_LIMIT: usize = 15;

/// Strictly read-only Git inspection [`ToolProvider`] (`status`, `diff`, `log`, `show`, `blame`).
#[derive(Clone)]
pub struct GitReadProvider {
    workspace_root: PathBuf,
    path_rules: PathBoundaryRules,
    max_output_chars: usize,
}

impl GitReadProvider {
    pub fn new(workspace_root: PathBuf, path_rules: PathBoundaryRules) -> Self {
        Self {
            workspace_root,
            path_rules,
            max_output_chars: DEFAULT_GIT_READ_MAX_CHARS,
        }
    }

    pub fn with_max_output_chars(mut self, max_chars: usize) -> Self {
        self.max_output_chars = max_chars.clamp(2_000, 32_000);
        self
    }

    fn validate_workspace_path(
        workspace_root: &Path,
        path_rules: &PathBoundaryRules,
        raw_path: &str,
    ) -> Result<String, String> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err("Error: `path` cannot be empty.".into());
        }
        if trimmed.starts_with('-') {
            return Err("Error: `path` cannot start with `-`.".into());
        }
        let canon_root = std::fs::canonicalize(workspace_root)
            .unwrap_or_else(|_| workspace_root.to_path_buf());
        let candidate = Path::new(trimmed);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            canon_root.join(candidate)
        };
        let Some(resolved) = crate::fs_util::resolve_real_path(&joined) else {
            return Err("Error: path escapes or cannot be resolved inside the workspace folder.".into());
        };
        if !resolved.starts_with(&canon_root) {
            return Err("Error: path is outside the workspace folder.".into());
        }
        let roots = [canon_root.clone(), workspace_root.to_path_buf()];
        let lexical = crate::path_rules::lexical_normalize(&joined);
        if path_rules.is_hidden(&resolved, &roots)
            || path_rules.is_hidden(&joined, &roots)
            || path_rules.is_hidden(&lexical, &roots)
        {
            return Err(format!(
                "Error: `{trimmed}` is blocked by a configured hidden path rule."
            ));
        }
        let rel = resolved
            .strip_prefix(&canon_root)
            .unwrap_or(&resolved)
            .to_string_lossy()
            .replace('\\', "/");
        if rel.is_empty() {
            Ok(".".to_string())
        } else {
            Ok(rel)
        }
    }

    /// Verifies that every revision endpoint in `target_rev` (single ref or `a..b` / `a...b`
    /// range) resolves to a real Git commit (`^{commit}`), rejecting raw tree and blob OIDs that
    /// can bypass `hidden_paths` by stripping parent directory prefixes from diff/show headers.
    async fn verify_commit_revisions(
        workspace_root: &Path,
        op: &str,
        target_rev: &str,
    ) -> Result<(), String> {
        let endpoints: Vec<&str> = if let Some((a, b)) = target_rev.split_once("...") {
            [a, b].into_iter().filter(|s| !s.is_empty()).collect()
        } else if let Some((a, b)) = target_rev.split_once("..") {
            [a, b].into_iter().filter(|s| !s.is_empty()).collect()
        } else {
            vec![target_rev]
        };
        if endpoints.is_empty() {
            return Err(format!("Error: unsafe or invalid git ref `{target_rev}`."));
        }
        for ep in endpoints {
            let commit_spec = format!("{ep}^{{commit}}");
            let mut verify_cmd =
                super::workspace::git_snapshot::hardened_git_tokio_command(workspace_root);
            verify_cmd
                .args(["rev-parse", "--verify", "--quiet", &commit_spec])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            super::apply_noninteractive_git_ssh_env(verify_cmd.as_std_mut());
            let verified = tokio::time::timeout(Duration::from_secs(10), verify_cmd.status())
                .await
                .ok()
                .and_then(Result::ok)
                .is_some_and(|st| st.success());
            if !verified {
                return Err(format!(
                    "Error: `git_read(op=\"{op}\")` requires a valid commit revision or commit range (`{target_rev}` does not resolve to a commit; raw blob and tree objects are not allowed)."
                ));
            }
        }
        Ok(())
    }

    fn is_safe_git_rev_or_range(raw: &str) -> bool {
        let raw = raw.trim();
        if raw.is_empty() || raw.starts_with('-') {
            return false;
        }
        if let Some((lhs, rhs)) = raw.split_once("...").or_else(|| raw.split_once("..")) {
            if (lhs.is_empty() && rhs.is_empty()) || lhs.ends_with('.') || rhs.starts_with('.') {
                return false;
            }
            let side_ok = |s: &str| s.is_empty() || crate::mentions::is_safe_git_ref(s);
            return side_ok(lhs) && side_ok(rhs);
        }
        crate::mentions::is_safe_git_ref(raw)
    }

    fn extract_git_status_paths(line: &str) -> Vec<String> {
        if line.starts_with("## ") || line.len() < 4 {
            return Vec::new();
        }
        let path_part = line.get(3..).unwrap_or("");
        if path_part.is_empty() {
            return Vec::new();
        }
        let bytes = path_part.as_bytes();
        let mut in_quotes = false;
        let mut escaped = false;
        let mut arrow_pos = None;
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if escaped {
                escaped = false;
                i += 1;
                continue;
            }
            if in_quotes && b == b'\\' {
                escaped = true;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_quotes = !in_quotes;
                i += 1;
                continue;
            }
            if !in_quotes && bytes[i..].starts_with(b" -> ") {
                arrow_pos = Some(i);
                break;
            }
            i += 1;
        }
        if let Some(pos) = arrow_pos {
            let left = crate::subagent::unescape_git_diff_path(&path_part[..pos]);
            let right = crate::subagent::unescape_git_diff_path(&path_part[pos + 4..]);
            vec![left, right]
        } else {
            vec![crate::subagent::unescape_git_diff_path(path_part)]
        }
    }

    fn filter_hidden_lines(
        workspace_root: &Path,
        path_rules: &PathBoundaryRules,
        op: &str,
        ws_prefix: Option<&str>,
        text: String,
    ) -> String {
        if path_rules.hidden_paths.is_empty() {
            return text;
        }
        let canon_root = std::fs::canonicalize(workspace_root)
            .unwrap_or_else(|_| workspace_root.to_path_buf());
        let roots = [canon_root.clone(), workspace_root.to_path_buf()];
        match op {
            "status" => text
                .lines()
                .filter(|line| {
                    let paths = Self::extract_git_status_paths(line);
                    !paths
                        .iter()
                        .any(|p| !p.is_empty() && path_rules.is_hidden(&canon_root.join(p), &roots))
                })
                .collect::<Vec<_>>()
                .join("\n"),
            "diff" | "show" => {
                crate::git::filter_git_diff_hidden_paths_with_prefix(&text, path_rules, ws_prefix)
            }
            _ => text,
        }
    }
}

impl ToolProvider for GitReadProvider {
    fn definitions(&self) -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "git_read",
                "description": "Read-only Git inspection (no shell required): status, diff, log, show, or blame.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["status", "diff", "log", "show", "blame"] },
                        "path": { "type": "string", "description": "Optional file/dir" },
                        "rev": { "type": "string", "description": "Commit, ref, or range" },
                        "staged": { "type": "boolean", "description": "For diff (--staged)" },
                        "limit": { "type": "integer", "description": "Max entries (1..50)" }
                    },
                    "required": ["op"]
                }
            }
        })]
    }

    fn handles(&self, name: &str) -> bool {
        name == "git_read"
    }

    fn needs_approval(&self, _name: &str, _policy: crate::engine::ApprovalPolicy) -> bool {
        false
    }

    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Safe
    }

    fn run(
        &self,
        _name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let raw_args = arguments.to_string();
        let defs = self.definitions();
        Box::pin(async move {
            let schema = crate::wire::find_tool_parameters_schema(&defs, "git_read");
            let repaired = crate::wire::repair_tool_arguments_with_schema(
                if raw_args.trim().is_empty() { "{}" } else { &raw_args },
                schema,
            );
            let args: Value = match serde_json::from_str(&repaired) {
                Ok(Value::Object(map)) => Value::Object(map),
                _ => return "Error: `git_read` expects a JSON object with `op`.".into(),
            };
            let op = match args.get("op").and_then(Value::as_str) {
                Some(s) => s.trim().to_ascii_lowercase(),
                None => return "Error: `git_read` requires `op` (`status|diff|log|show|blame`).".into(),
            };
            let rel_path = match args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(p) => {
                    let ws_root = self.workspace_root.clone();
                    let rules = self.path_rules.clone();
                    let raw_p = p.to_string();
                    match tokio::task::spawn_blocking(move || {
                        Self::validate_workspace_path(&ws_root, &rules, &raw_p)
                    })
                    .await
                    {
                        Ok(Ok(rel)) => Some(rel),
                        Ok(Err(e)) => return e,
                        Err(e) => return format!("Error: failed to validate path: {e}"),
                    }
                }
                None => None,
            };
            let rev = match args
                .get("rev")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(r) => {
                    if !Self::is_safe_git_rev_or_range(r) {
                        return format!("Error: unsafe or invalid git ref `{r}`.");
                    }
                    Some(r.to_string())
                }
                None => None,
            };
            let staged = args
                .get("staged")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| (n as usize).clamp(1, MAX_GIT_LOG_LIMIT))
                .unwrap_or(DEFAULT_GIT_LOG_LIMIT);

            let mut git_args: Vec<String> = vec!["--no-pager".into(), "--literal-pathspecs".into()];
            match op.as_str() {
                "status" => {
                    git_args.extend([
                        "-c".into(),
                        "status.relativePaths=true".into(),
                        "status".into(),
                        "--short".into(),
                        "--branch".into(),
                        "--".into(),
                        rel_path.unwrap_or_else(|| ".".into()),
                    ]);
                }
                "diff" => {
                    if let Some(ref r) = rev
                        && let Err(msg) =
                            Self::verify_commit_revisions(&self.workspace_root, "diff", r).await
                    {
                        return msg;
                    }
                    git_args.extend([
                        "diff".into(),
                        "--no-ext-diff".into(),
                        "--no-textconv".into(),
                        "--no-color".into(),
                    ]);
                    if staged {
                        git_args.push("--staged".into());
                    }
                    if let Some(r) = rev {
                        git_args.push(r);
                    }
                    git_args.push("--".into());
                    git_args.push(rel_path.unwrap_or_else(|| ".".into()));
                }
                "log" => {
                    if let Some(ref r) = rev
                        && let Err(msg) =
                            Self::verify_commit_revisions(&self.workspace_root, "log", r).await
                    {
                        return msg;
                    }
                    git_args.extend([
                        "log".into(),
                        format!("-n{limit}"),
                        "--oneline".into(),
                        "--decorate".into(),
                    ]);
                    if let Some(r) = rev {
                        git_args.push(r);
                    }
                    git_args.push("--".into());
                    git_args.push(rel_path.unwrap_or_else(|| ".".into()));
                }
                "show" => {
                    let target_rev = rev.unwrap_or_else(|| "HEAD".into());
                    if let Err(msg) =
                        Self::verify_commit_revisions(&self.workspace_root, "show", &target_rev)
                            .await
                    {
                        return msg;
                    }
                    git_args.extend([
                        "show".into(),
                        "--no-ext-diff".into(),
                        "--no-textconv".into(),
                        "--no-color".into(),
                        "--stat=10000,10000".into(),
                        "--patch".into(),
                    ]);
                    git_args.push(target_rev);
                    git_args.push("--".into());
                    git_args.push(rel_path.unwrap_or_else(|| ".".into()));
                }
                "blame" => {
                    let Some(p) = rel_path else {
                        return "Error: `git_read(op=\"blame\")` requires `path`.".into();
                    };
                    if let Some(ref r) = rev
                        && let Err(msg) =
                            Self::verify_commit_revisions(&self.workspace_root, "blame", r).await
                    {
                        return msg;
                    }
                    git_args.extend(["blame".into(), "--date=short".into()]);
                    if let Some(r) = rev {
                        git_args.push(r);
                    }
                    git_args.push("--".into());
                    git_args.push(p);
                }
                other => {
                    return format!(
                        "Error: unsupported `git_read` op `{other}` (use status, diff, log, show, or blame)."
                    );
                }
            }

            // Neutralize any custom `filter.<name>.*` drivers in `.git/config` before running
            // host-side `git`, and compute repo-relative prefix for hidden-path diff filtering.
            let prep_root = self.workspace_root.clone();
            let need_filter_override = matches!(op.as_str(), "status" | "diff" | "show" | "blame");
            let filter_args = if need_filter_override {
                match tokio::task::spawn_blocking(move || {
                    crate::checkpoint::collect_git_filter_override_args(&prep_root)
                })
                .await
                {
                    Ok(Ok(args)) => args,
                    Ok(Err(e)) => {
                        return format!("Error: failed to inspect git config safely: {e}");
                    }
                    Err(e) => return format!("Error: failed to prepare git inspection: {e}"),
                }
            } else {
                Vec::new()
            };
            let ws_prefix = if !self.path_rules.hidden_paths.is_empty()
                && matches!(op.as_str(), "diff" | "show")
            {
                crate::git::repo_root_for(&self.workspace_root)
                    .await
                    .and_then(|repo| {
                        crate::git::workspace_repo_rel_prefix(&self.workspace_root, &repo)
                    })
            } else {
                None
            };

            let mut cmd =
                super::workspace::git_snapshot::hardened_git_tokio_command(&self.workspace_root);
            if !filter_args.is_empty() {
                cmd.args(&filter_args);
            }
            cmd.args(&git_args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            super::apply_noninteractive_git_ssh_env(cmd.as_std_mut());

            let mut child = match super::spawn_tokio_command(&mut cmd) {
                Ok(c) => c,
                Err(e) => return format!("Error: failed to spawn `git`: {e}"),
            };
            let pid = child.id();
            let mut stdout_pipe = child.stdout.take();
            let mut stderr_pipe = child.stderr.take();
            let out_task = tokio::spawn(async move {
                use tokio::io::AsyncReadExt as _;
                let mut buf = Vec::new();
                let mut truncated = false;
                if let Some(ref mut pipe) = stdout_pipe {
                    let _ = pipe
                        .take(MAX_GIT_READ_STDOUT_BYTES.saturating_add(1))
                        .read_to_end(&mut buf)
                        .await;
                    if (buf.len() as u64) > MAX_GIT_READ_STDOUT_BYTES {
                        buf.truncate(MAX_GIT_READ_STDOUT_BYTES as usize);
                        truncated = true;
                    }
                }
                (buf, truncated)
            });
            let err_task = tokio::spawn(async move {
                use tokio::io::AsyncReadExt as _;
                let mut buf = Vec::new();
                if let Some(ref mut pipe) = stderr_pipe {
                    let _ = pipe
                        .take(MAX_GIT_READ_STDERR_BYTES)
                        .read_to_end(&mut buf)
                        .await;
                }
                buf
            });

            let mut cancel_rx = cancel;
            let status = tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut cancel_rx) => {
                    super::kill_process_group_async(pid).await;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    out_task.abort();
                    err_task.abort();
                    return "Stopped by user.".into();
                }
                res = tokio::time::timeout(GIT_READ_TIMEOUT, child.wait()) => {
                    match res {
                        Ok(Ok(st)) => st,
                        Ok(Err(e)) => {
                            super::kill_process_group_async(pid).await;
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            out_task.abort();
                            err_task.abort();
                            return format!("Error: `git` failed: {e}");
                        }
                        Err(_) => {
                            super::kill_process_group_async(pid).await;
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            out_task.abort();
                            err_task.abort();
                            return "Error: `git_read` timed out after 15s.".into();
                        }
                    }
                }
            };
            let (stdout_bytes, stdout_truncated) = out_task.await.unwrap_or_default();
            let stderr_bytes = err_task.await.unwrap_or_default();
            let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
            let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
            if !status.success() && !stdout_truncated {
                let err_msg = stderr.trim();
                return format!(
                    "Error: git {} failed: {}",
                    op,
                    if err_msg.is_empty() { "non-zero exit" } else { err_msg }
                );
            }
            let ws_root = self.workspace_root.clone();
            let rules = self.path_rules.clone();
            let op_clone = op.clone();
            let filtered = tokio::task::spawn_blocking(move || {
                Self::filter_hidden_lines(&ws_root, &rules, &op_clone, ws_prefix.as_deref(), stdout)
            })
            .await
            .unwrap_or_default();
            let trimmed = filtered.trim();
            if trimmed.is_empty() {
                format!("(no git {op} output)")
            } else {
                clip(trimmed, self.max_output_chars)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn git_read_inspects_status_log_diff_and_blocks_unsafe_refs_and_hidden_paths() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-git-read-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let run_git = |args: &[&str]| {
            let st = std::process::Command::new("git")
                .current_dir(&dir)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        std::fs::write(dir.join("hello.txt"), "one\ntwo\n").unwrap();
        std::fs::write(dir.join(".env"), "SECRET=1\n").unwrap();
        run_git(&["add", "hello.txt"]);
        run_git(&["commit", "-q", "-m", "initial commit"]);
        std::fs::write(dir.join("hello.txt"), "one\nchanged\n").unwrap();

        let rules = PathBoundaryRules::new(vec![".env".into()], vec![]);
        let provider = GitReadProvider::new(dir.clone(), rules);
        let (_tx, rx) = watch::channel(false);

        let log_out = provider
            .run("git_read", r#"{"op":"log","limit":5}"#, rx.clone(), None)
            .await;
        assert!(log_out.contains("initial commit"), "{log_out}");

        let diff_out = provider
            .run("git_read", r#"{"op":"diff"}"#, rx.clone(), None)
            .await;
        assert!(diff_out.contains("+changed"), "{diff_out}");

        let status_out = provider
            .run("git_read", r#"{"op":"status"}"#, rx.clone(), None)
            .await;
        assert!(status_out.contains("hello.txt"), "{status_out}");
        assert!(!status_out.contains(".env"), "hidden .env must be filtered: {status_out}");

        let hidden_err = provider
            .run("git_read", r#"{"op":"blame","path":".env"}"#, rx.clone(), None)
            .await;
        assert!(hidden_err.contains("hidden path rule"), "{hidden_err}");

        let bad_ref = provider
            .run("git_read", r#"{"op":"log","rev":"--exec=echo"}"#, rx.clone(), None)
            .await;
        assert!(bad_ref.contains("unsafe or invalid git ref"), "{bad_ref}");

        // `git show` must filter hidden paths from BOTH `--stat` and `--patch`, and
        // `diff.external` configured in `.git/config` must be neutralized.
        run_git(&["add", "-f", ".env"]);
        run_git(&["commit", "-q", "-m", "add secret"]);
        run_git(&["config", "diff.external", "false"]);
        let show_out = provider
            .run("git_read", r#"{"op":"show","rev":"HEAD"}"#, rx.clone(), None)
            .await;
        assert!(!show_out.contains("SECRET=1"), "hidden diff leaked: {show_out}");
        assert!(
            !show_out.lines().any(|l| l.contains(".env") && l.contains('|')),
            "hidden --stat line leaked: {show_out}"
        );

        // Revision ranges (`HEAD~1..HEAD`) must be accepted.
        let range_log = provider
            .run("git_read", r#"{"op":"log","rev":"HEAD~1..HEAD"}"#, rx.clone(), None)
            .await;
        assert!(range_log.contains("add secret"), "{range_log}");
        assert!(!range_log.contains("initial commit"), "{range_log}");

        // Status rename filter must block lines whose SOURCE is hidden (`R  .env -> visible.txt`).
        let status_filtered = GitReadProvider::filter_hidden_lines(
            &dir,
            &PathBoundaryRules::new(vec![".env".into()], vec![]),
            "status",
            None,
            "## main\nR  .env -> visible.txt\n M hello.txt\n".into(),
        );
        assert!(!status_filtered.contains("visible.txt"), "{status_filtered}");
        assert!(status_filtered.contains("hello.txt"), "{status_filtered}");

        // Subdirectory workspace must not leak sibling directory diffs or status entries.
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(dir.join("sibling")).unwrap();
        std::fs::write(dir.join("sub/in.txt"), "inside\n").unwrap();
        std::fs::write(dir.join("sibling/out.txt"), "outside\n").unwrap();
        run_git(&["add", "sub/in.txt", "sibling/out.txt"]);
        run_git(&["commit", "-q", "-m", "add sub and sibling"]);
        std::fs::write(dir.join("sub/in.txt"), "inside_changed\n").unwrap();
        std::fs::write(dir.join("sibling/out.txt"), "OUTSIDE_LEAK\n").unwrap();
        let sub_provider = GitReadProvider::new(dir.join("sub"), PathBoundaryRules::default());
        let sub_status = sub_provider
            .run("git_read", r#"{"op":"status"}"#, rx.clone(), None)
            .await;
        assert!(sub_status.contains("in.txt"), "{sub_status}");
        assert!(
            !sub_status.contains("sibling") && !sub_status.contains("out.txt"),
            "sibling leaked in subdirectory git_read status: {sub_status}"
        );
        let sub_diff = sub_provider
            .run("git_read", r#"{"op":"diff"}"#, rx, None)
            .await;
        assert!(sub_diff.contains("+inside_changed"), "{sub_diff}");
        assert!(
            !sub_diff.contains("OUTSIDE_LEAK"),
            "sibling leaked in subdirectory git_read diff: {sub_diff}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_git_status_paths_handles_unquoted_non_ascii_without_panic() {
        assert_eq!(
            GitReadProvider::extract_git_status_paths(" M café.rs"),
            vec!["café.rs".to_string()]
        );
        assert_eq!(
            GitReadProvider::extract_git_status_paths("R  café.rs -> 日本語.rs"),
            vec!["café.rs".to_string(), "日本語.rs".to_string()]
        );
    }

    #[tokio::test]
    async fn git_read_blocks_pathspec_magic_mnemonic_prefix_and_lexical_symlink_hidden() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-git-read-hardening-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub/config")).unwrap();
        std::fs::create_dir_all(dir.join("sibling")).unwrap();

        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(&dir)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .expect("git should run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        std::fs::write(dir.join("sub/in.txt"), "inside\n").unwrap();
        std::fs::write(dir.join("sub/config/secret.toml"), "secret=1\n").unwrap();
        std::fs::write(dir.join("sibling/out.txt"), "outside\n").unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        // Enable mnemonicPrefix in repo config to verify `hardened_git_tokio_command` overrides it.
        run_git(&["config", "diff.mnemonicPrefix", "true"]);
        std::fs::write(dir.join("sub/in.txt"), "inside_v2\n").unwrap();
        std::fs::write(dir.join("sub/config/secret.toml"), "secret=LEAKED_VALUE\n").unwrap();
        std::fs::write(dir.join("sibling/out.txt"), "SIBLING_LEAK\n").unwrap();

        let rules = PathBoundaryRules {
            hidden_paths: vec!["config/secret.toml".into(), "config/secret_link".into()],
            write_protected_paths: vec![],
        };
        let provider = GitReadProvider::new(dir.join("sub"), rules.clone());
        let (_tx, rx) = tokio::sync::watch::channel(false);

        // 1. Pathspec magic `:(top)` / `:/...` must NOT escape subdirectory workspace.
        let top_diff = provider
            .run("git_read", r#"{"op":"diff","path":":(top)"}"#, rx.clone(), None)
            .await;
        assert!(
            !top_diff.contains("SIBLING_LEAK"),
            "pathspec magic :(top) leaked sibling diff: {top_diff}"
        );
        let slash_status = provider
            .run(
                "git_read",
                r#"{"op":"status","path":":/sibling/out.txt"}"#,
                rx.clone(),
                None,
            )
            .await;
        assert!(
            !slash_status.contains("sibling/out.txt"),
            "pathspec magic :/ leaked sibling status: {slash_status}"
        );

        // 2. diff.mnemonicPrefix=true must not bypass hidden_paths filtering.
        let diff_out = provider
            .run("git_read", r#"{"op":"diff"}"#, rx.clone(), None)
            .await;
        assert!(diff_out.contains("inside_v2"), "{diff_out}");
        assert!(
            !diff_out.contains("LEAKED_VALUE"),
            "diff.mnemonicPrefix=true bypassed hidden_paths filter: {diff_out}"
        );

        // 2b. Custom diff.srcPrefix/dstPrefix and forced color output must not bypass the filter.
        run_git(&["config", "diff.srcPrefix", "x/"]);
        run_git(&["config", "diff.dstPrefix", "y/"]);
        run_git(&["config", "color.ui", "always"]);
        let diff_out = provider
            .run("git_read", r#"{"op":"diff"}"#, rx.clone(), None)
            .await;
        assert!(diff_out.contains("inside_v2"), "{diff_out}");
        assert!(
            !diff_out.contains("LEAKED_VALUE") && !diff_out.contains('\x1b'),
            "diff.srcPrefix/color.ui bypassed hidden_paths filter: {diff_out}"
        );
        let status_out = provider
            .run("git_read", r#"{"op":"status"}"#, rx.clone(), None)
            .await;
        assert!(status_out.contains("in.txt"), "{status_out}");
        assert!(
            !status_out.contains("secret.toml") && !status_out.contains('\x1b'),
            "color.ui=always bypassed hidden_paths status filter: {status_out}"
        );
        for key in ["diff.srcPrefix", "diff.dstPrefix", "color.ui"] {
            run_git(&["config", "--unset", key]);
        }

        // 3. Lexical traversal through `sub/../config/secret_link` and `/../<ws>/config/secret_link`
        // symlink to visible file must both be blocked.
        #[cfg(unix)]
        {
            std::fs::create_dir_all(dir.join("sub/nested")).unwrap();
            std::os::unix::fs::symlink(
                dir.join("sub/in.txt"),
                dir.join("sub/config/secret_link"),
            )
            .unwrap();
            let err = GitReadProvider::validate_workspace_path(
                &dir.join("sub"),
                &rules,
                "nested/../config/secret_link",
            )
            .expect_err("unnormalized path referencing hidden symlink must be blocked");
            assert!(err.contains("hidden path"), "{err}");

            let root_parent_escape = format!("/..{}/sub/config/secret_link", dir.display());
            let err2 = GitReadProvider::validate_workspace_path(
                &dir.join("sub"),
                &rules,
                &root_parent_escape,
            )
            .expect_err("root-parent `/../<ws>/...` path referencing hidden symlink must be blocked");
            assert!(err2.contains("hidden path"), "{err2}");
        }

        // 4. `show` and `diff` must reject raw blob/tree OIDs that ignore `-- <path>` or strip
        // parent directory prefixes to bypass hidden_paths.
        let blob_out = std::process::Command::new("git")
            .current_dir(&dir)
            .args(["rev-parse", "--verify", "HEAD:sub/config/secret.toml"])
            .output()
            .unwrap();
        assert!(blob_out.status.success(), "rev-parse blob failed");
        let blob_oid = String::from_utf8(blob_out.stdout).unwrap().trim().to_string();
        assert_eq!(blob_oid.len(), 40, "expected 40-hex blob OID, got `{blob_oid}`");
        let show_blob = provider
            .run(
                "git_read",
                &serde_json::json!({ "op": "show", "rev": blob_oid }).to_string(),
                rx.clone(),
                None,
            )
            .await;
        assert!(
            show_blob.contains("does not resolve to a commit") && !show_blob.contains("secret=1"),
            "git_read(show) must reject blob OIDs: {show_blob}"
        );

        let subtree_out = std::process::Command::new("git")
            .current_dir(&dir)
            .args(["rev-parse", "--verify", "HEAD:sub/config"])
            .output()
            .unwrap();
        assert!(subtree_out.status.success(), "rev-parse subtree failed");
        let subtree_oid = String::from_utf8(subtree_out.stdout).unwrap().trim().to_string();
        assert_eq!(subtree_oid.len(), 40, "expected 40-hex tree OID, got `{subtree_oid}`");
        let diff_tree_range = provider
            .run(
                "git_read",
                &serde_json::json!({
                    "op": "diff",
                    "rev": format!("4b825dc642cb6eb9a060e54bf8d69288fbee4904..{subtree_oid}")
                })
                .to_string(),
                rx.clone(),
                None,
            )
            .await;
        assert!(
            diff_tree_range.contains("does not resolve to a commit")
                && !diff_tree_range.contains("secret=1"),
            "git_read(diff) must reject raw tree OID ranges: {diff_tree_range}"
        );

        let tree_oid = String::from_utf8(
            std::process::Command::new("git")
                .current_dir(&dir)
                .args(["rev-parse", "HEAD^{tree}"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_string();
        let show_tree = provider
            .run(
                "git_read",
                &serde_json::json!({ "op": "show", "rev": tree_oid }).to_string(),
                rx.clone(),
                None,
            )
            .await;
        assert!(
            show_tree.contains("Error:") && !show_tree.contains("sibling"),
            "git_read(show) must reject tree OIDs: {show_tree}"
        );

        // 5. `log` without explicit `path` must stay scoped to the workspace subdirectory.
        std::fs::write(dir.join("sibling/out.txt"), "sibling_only_commit\n").unwrap();
        let _ = std::process::Command::new("git")
            .current_dir(&dir)
            .args(["add", "sibling/out.txt"])
            .status()
            .unwrap();
        let _ = std::process::Command::new("git")
            .current_dir(&dir)
            .args(["commit", "-m", "SIBLING_ONLY_COMMIT_MSG"])
            .status()
            .unwrap();
        let log_out = provider
            .run("git_read", r#"{"op":"log"}"#, rx, None)
            .await;
        assert!(
            !log_out.contains("SIBLING_ONLY_COMMIT_MSG"),
            "git_read(log) must not include commits outside subdirectory workspace: {log_out}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
