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

    fn validate_workspace_path(&self, raw_path: &str) -> Result<String, String> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err("Error: `path` cannot be empty.".into());
        }
        if trimmed.starts_with('-') {
            return Err("Error: `path` cannot start with `-`.".into());
        }
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());
        let candidate = Path::new(trimmed);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            canon_root.join(candidate)
        };
        // Reject `..` components that escape workspace root.
        let mut normalized = PathBuf::new();
        for comp in joined.components() {
            match comp {
                std::path::Component::ParentDir => {
                    if !normalized.pop() {
                        return Err("Error: path escapes the workspace folder.".into());
                    }
                }
                std::path::Component::CurDir => {}
                other => normalized.push(other.as_os_str()),
            }
        }
        let resolved = std::fs::canonicalize(&normalized).unwrap_or(normalized);
        if !resolved.starts_with(&canon_root) {
            return Err("Error: path is outside the workspace folder.".into());
        }
        let roots = [canon_root.clone()];
        if self.path_rules.is_hidden(&resolved, &roots) {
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

    fn filter_hidden_lines(&self, op: &str, text: String) -> String {
        if self.path_rules.hidden_paths.is_empty() {
            return text;
        }
        let canon_root = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());
        let roots = [canon_root.clone()];
        match op {
            "status" => text
                .lines()
                .filter(|line| {
                    let path_part = line.get(3..).unwrap_or("").trim();
                    let target = path_part
                        .split(" -> ")
                        .last()
                        .unwrap_or(path_part)
                        .trim_matches('"');
                    if target.is_empty() {
                        return true;
                    }
                    !self.path_rules.is_hidden(&canon_root.join(target), &roots)
                })
                .collect::<Vec<_>>()
                .join("\n"),
            "diff" | "show" => {
                let mut out = String::with_capacity(text.len());
                let mut skipping = false;
                for line in text.lines() {
                    if let Some(rest) = line.strip_prefix("diff --git ") {
                        skipping = rest.split_whitespace().any(|tok| {
                            let rel = tok
                                .trim_matches('"')
                                .strip_prefix("a/")
                                .or_else(|| tok.trim_matches('"').strip_prefix("b/"))
                                .unwrap_or(tok.trim_matches('"'));
                            self.path_rules.is_hidden(&canon_root.join(rel), &roots)
                        });
                        if skipping {
                            out.push_str("[hidden path diff omitted]\n");
                            continue;
                        }
                    }
                    if !skipping {
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                out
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
                Some(p) => match self.validate_workspace_path(p) {
                    Ok(rel) => Some(rel),
                    Err(e) => return e,
                },
                None => None,
            };
            let rev = match args
                .get("rev")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(r) => {
                    if !crate::mentions::is_safe_git_ref(r) {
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

            let mut git_args: Vec<String> = vec!["--no-pager".into()];
            match op.as_str() {
                "status" => {
                    git_args.extend(["status".into(), "--short".into(), "--branch".into()]);
                    if let Some(p) = rel_path {
                        git_args.push("--".into());
                        git_args.push(p);
                    }
                }
                "diff" => {
                    git_args.push("diff".into());
                    if staged {
                        git_args.push("--staged".into());
                    }
                    if let Some(r) = rev {
                        git_args.push(r);
                    }
                    if let Some(p) = rel_path {
                        git_args.push("--".into());
                        git_args.push(p);
                    }
                }
                "log" => {
                    git_args.extend([
                        "log".into(),
                        format!("-n{limit}"),
                        "--oneline".into(),
                        "--decorate".into(),
                    ]);
                    if let Some(r) = rev {
                        git_args.push(r);
                    }
                    if let Some(p) = rel_path {
                        git_args.push("--".into());
                        git_args.push(p);
                    }
                }
                "show" => {
                    git_args.extend(["show".into(), "--stat".into(), "--patch".into()]);
                    git_args.push(rev.unwrap_or_else(|| "HEAD".into()));
                    if let Some(p) = rel_path {
                        git_args.push("--".into());
                        git_args.push(p);
                    }
                }
                "blame" => {
                    let Some(p) = rel_path else {
                        return "Error: `git_read(op=\"blame\")` requires `path`.".into();
                    };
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

            let mut std_cmd = std::process::Command::new("git");
            std_cmd
                .current_dir(&self.workspace_root)
                .args(&git_args)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            super::apply_noninteractive_git_ssh_env(&mut std_cmd);
            let mut cmd = tokio::process::Command::from(std_cmd);
            cmd.kill_on_drop(true);

            let child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => return format!("Error: failed to spawn `git`: {e}"),
            };
            let mut cancel_rx = cancel;
            let output = tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut cancel_rx) => {
                    return "Stopped by user.".into();
                }
                res = tokio::time::timeout(GIT_READ_TIMEOUT, child.wait_with_output()) => {
                    match res {
                        Ok(Ok(out)) => out,
                        Ok(Err(e)) => return format!("Error: `git` failed: {e}"),
                        Err(_) => return "Error: `git_read` timed out after 15s.".into(),
                    }
                }
            };
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            if !output.status.success() {
                let err_msg = stderr.trim();
                return format!(
                    "Error: git {} failed: {}",
                    op,
                    if err_msg.is_empty() { "non-zero exit" } else { err_msg }
                );
            }
            let filtered = self.filter_hidden_lines(&op, stdout);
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
            .run("git_read", r#"{"op":"log","rev":"--exec=echo"}"#, rx, None)
            .await;
        assert!(bad_ref.contains("unsafe or invalid git ref"), "{bad_ref}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
