//! Lifecycle hooks (`[[hooks]]` in `config.toml`) and auto-detected post-edit checkers.
//!
//! Hooks run strictly in the harness execution layer — adding **zero tokens** to the base prompt
//! or tool schemas — and execute through the workspace's [`CommandRunner`] (so OS sandboxing
//! applies automatically).
//!
//! Supported events:
//! - `pre-tool`: runs before a tool executes; a non-zero exit **blocks** the tool call and feeds
//!   the hook's output back to the model as the reason.
//! - `post-edit`: runs after `edit`/`write` (batched at the end of a contiguous edit batch when
//!   run through `engine::run_turn`); ideal for auto-formatters (`rustfmt {{path}}`) or fast
//!   checkers. Non-zero exit appends a concise diagnostic tail to the tool result.
//! - `post-tool`: runs after any matching tool finishes; non-zero exit appends a concise diagnostic tail.
//! - `stop`: runs before an agent turn finishes with no tool calls; a non-zero exit **blocks**
//!   completion (up to a bounded retry cap) and feeds the diagnostic tail back into the loop so
//!   the agent can fix failing checks before handing off.
//! - `post-turn`: runs once when an agent turn completes (e.g. desktop notifications or final sweeps).

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::tools::CommandRunner;

const DEFAULT_HOOK_TIMEOUT_SECS: u64 = 15;
const MAX_HOOK_TIMEOUT_SECS: u64 = 120;
const HOOK_DIAG_LINES: usize = 30;
const HOOK_DIAG_CHARS: usize = 2_000;

/// Lifecycle event that triggers a [`HookConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HookEvent {
    PreTool,
    PostEdit,
    PostTool,
    Stop,
    PostTurn,
}

impl HookEvent {
    pub fn label(self) -> &'static str {
        match self {
            Self::PreTool => "pre-tool",
            Self::PostEdit => "post-edit",
            Self::PostTool => "post-tool",
            Self::Stop => "stop",
            Self::PostTurn => "post-turn",
        }
    }
}

/// One user- or project-configured lifecycle hook (`[[hooks]]` in `config.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookConfig {
    pub event: HookEvent,
    /// Shell command executed via the workspace [`CommandRunner`].
    /// Supports `{{tool}}` and `{{path}}` (safely single-quoted) interpolation.
    pub command: String,
    /// Optional tool-name filter (e.g. `["edit", "write"]` or `["bash"]`). Empty matches all tools
    /// relevant to `event`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,
    /// Optional timeout in seconds (defaults to 15s, capped at 120s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

impl HookConfig {
    pub fn matches(&self, event: HookEvent, tool_name: Option<&str>) -> bool {
        if !self.enabled || self.event != event || self.command.trim().is_empty() {
            return false;
        }
        if self.tools.is_empty() {
            return true;
        }
        let Some(name) = tool_name else {
            return false;
        };
        self.tools.iter().any(|t| t == name || t == "*")
    }

    pub fn timeout(&self) -> Duration {
        let secs = self
            .timeout_secs
            .unwrap_or(DEFAULT_HOOK_TIMEOUT_SECS)
            .clamp(1, MAX_HOOK_TIMEOUT_SECS);
        Duration::from_secs(secs)
    }
}

/// Result of running `pre-tool` hooks before a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreToolHookOutcome {
    Allow,
    Block { reason: String },
}

/// Result of running `stop` hooks before an agent turn finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopHookOutcome {
    Allow,
    Block { reason: String },
}

/// Executes configured [`HookConfig`] entries via a [`CommandRunner`].
#[derive(Clone)]
pub struct HookRunner {
    hooks: Vec<HookConfig>,
    runner: Arc<dyn CommandRunner>,
}

impl HookRunner {
    pub fn new(hooks: Vec<HookConfig>, runner: Arc<dyn CommandRunner>) -> Self {
        let stateless = runner.stateless_inner().unwrap_or(runner);
        Self { hooks, runner: stateless }
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.iter().all(|h| !h.enabled || h.command.trim().is_empty())
    }

    pub fn has_event(&self, event: HookEvent) -> bool {
        self.hooks
            .iter()
            .any(|h| h.enabled && h.event == event && !h.command.trim().is_empty())
    }

    /// Returns `true` when at least one enabled hook for `event` matches `tool_name`.
    pub fn has_event_for_tool(&self, event: HookEvent, tool_name: &str) -> bool {
        self.hooks.iter().any(|h| h.matches(event, Some(tool_name)))
    }

    /// Runs all matching `pre-tool` hooks. The first failing hook blocks the tool call.
    pub async fn run_pre_tool(
        &self,
        tool_name: &str,
        path: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> PreToolHookOutcome {
        self.run_pre_tool_with_args(tool_name, path, None, cancel)
            .await
    }

    /// Like [`Self::run_pre_tool`], also exposing raw tool JSON arguments via `ENTROPY_TOOL_ARGS`
    /// and `{{args}}` so hooks can inspect shell commands or edit parameters.
    pub async fn run_pre_tool_with_args(
        &self,
        tool_name: &str,
        path: Option<&str>,
        raw_args: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> PreToolHookOutcome {
        for hook in &self.hooks {
            if !hook.matches(HookEvent::PreTool, Some(tool_name)) {
                continue;
            }
            match self
                .run_hook(hook, Some(tool_name), path, raw_args, cancel.clone())
                .await
            {
                Ok(out) if out.exit_summary == "exit code 0" => {}
                Ok(out) => {
                    let tail = hook_tail(&out.output);
                    let reason = if tail.is_empty() {
                        format!("pre-tool hook failed ({})", out.exit_summary)
                    } else {
                        format!("pre-tool hook failed ({}): {tail}", out.exit_summary)
                    };
                    return PreToolHookOutcome::Block { reason };
                }
                Err(err) => {
                    return PreToolHookOutcome::Block {
                        reason: format!("pre-tool hook error: {err}"),
                    };
                }
            }
        }
        PreToolHookOutcome::Allow
    }

    /// Runs all matching `post-edit` hooks for `paths`.
    ///
    /// Hooks referencing `{{path}}` run once per unique path; project-wide hooks (no `{{path}}`
    /// placeholder, e.g. `cargo check`) run **once** for the entire batch.
    /// Returns concatenated failure diagnostics (or `None` if all succeeded).
    pub async fn run_post_edit(
        &self,
        tool_name: &str,
        paths: &[String],
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let mut notes = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                break;
            }
            if !hook.matches(HookEvent::PostEdit, Some(tool_name)) {
                continue;
            }
            let per_file = hook.command.contains("{{path}}")
                || hook.command.contains("ENTROPY_TOOL_PATH");
            if per_file {
                let mut seen = std::collections::HashSet::new();
                for p in paths {
                    if *cancel.borrow() {
                        break;
                    }
                    let trimmed = p.trim();
                    if trimmed.is_empty() || !seen.insert(trimmed) {
                        continue;
                    }
                    if let Some(diag) = self
                        .exec_diagnostic_hook(hook, Some(tool_name), Some(trimmed), None, cancel.clone())
                        .await
                    {
                        notes.push(diag);
                    }
                }
            } else {
                let first = paths
                    .iter()
                    .map(|p| p.trim())
                    .find(|p| !p.is_empty());
                if let Some(diag) = self
                    .exec_diagnostic_hook(hook, Some(tool_name), first, None, cancel.clone())
                    .await
                {
                    notes.push(diag);
                }
            }
        }
        if notes.is_empty() {
            None
        } else {
            Some(notes.join("\n"))
        }
    }

    /// Runs all matching `post-tool` hooks after a tool call finishes.
    pub async fn run_post_tool(
        &self,
        tool_name: &str,
        path: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        self.run_post_tool_with_args(tool_name, path, None, cancel)
            .await
    }

    /// Like [`Self::run_post_tool`], also exposing raw tool JSON arguments via `ENTROPY_TOOL_ARGS`
    /// and `{{args}}`.
    pub async fn run_post_tool_with_args(
        &self,
        tool_name: &str,
        path: Option<&str>,
        raw_args: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let mut notes = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                break;
            }
            if !hook.matches(HookEvent::PostTool, Some(tool_name)) {
                continue;
            }
            if let Some(diag) = self
                .exec_diagnostic_hook(hook, Some(tool_name), path, raw_args, cancel.clone())
                .await
            {
                notes.push(diag);
            }
        }
        if notes.is_empty() {
            None
        } else {
            Some(notes.join("\n"))
        }
    }

    /// Runs all matching `stop` hooks right before an agent turn finishes.
    ///
    /// The first failing hook blocks completion and returns a concise diagnostic reason so the
    /// turn engine can feed it back to the model (up to a bounded retry cap).
    pub async fn run_stop(&self, cancel: watch::Receiver<bool>) -> StopHookOutcome {
        for hook in &self.hooks {
            if *cancel.borrow() {
                return StopHookOutcome::Allow;
            }
            if !hook.matches(HookEvent::Stop, None) {
                continue;
            }
            match self.run_hook(hook, None, None, None, cancel.clone()).await {
                Ok(out) if out.exit_summary == "exit code 0" => {}
                Ok(out) => {
                    if *cancel.borrow() {
                        return StopHookOutcome::Allow;
                    }
                    let tail = hook_tail(&out.output);
                    let reason = if tail.is_empty() {
                        format!("stop hook failed ({})", out.exit_summary)
                    } else {
                        format!("stop hook failed ({}):\n{tail}", out.exit_summary)
                    };
                    return StopHookOutcome::Block { reason };
                }
                Err(err) => {
                    if *cancel.borrow() {
                        return StopHookOutcome::Allow;
                    }
                    return StopHookOutcome::Block {
                        reason: format!("stop hook error: {err}"),
                    };
                }
            }
        }
        StopHookOutcome::Allow
    }

    /// Runs all matching `post-turn` hooks when an agent turn completes.
    /// Returns any failure notes for surfacing as UI notices.
    pub async fn run_post_turn(&self, cancel: watch::Receiver<bool>) -> Vec<String> {
        let mut notes = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                break;
            }
            if !hook.matches(HookEvent::PostTurn, None) {
                continue;
            }
            if let Some(diag) = self
                .exec_diagnostic_hook(hook, None, None, None, cancel.clone())
                .await
            {
                notes.push(diag);
            }
        }
        notes
    }

    async fn run_hook(
        &self,
        hook: &HookConfig,
        tool_name: Option<&str>,
        path: Option<&str>,
        raw_args: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> Result<crate::tools::CommandOutput, String> {
        #[cfg(unix)]
        {
            let cmd = render_hook_command(hook, tool_name, path, raw_args);
            self.runner.run(&cmd, hook.timeout(), cancel).await
        }
        #[cfg(not(unix))]
        {
            let tool = tool_name.unwrap_or("");
            let path_str = path.unwrap_or("");
            let args_owned = truncate_hook_args(raw_args);
            let body = interpolate_hook_template(&hook.command, tool, path_str, &args_owned);
            match self.runner.build_command(&body) {
                Ok(mut cmd) => {
                    cmd.env("ENTROPY_HOOK_EVENT", hook.event.label());
                    cmd.env("ENTROPY_TOOL_NAME", tool);
                    cmd.env("ENTROPY_TOOL_PATH", path_str);
                    cmd.env("ENTROPY_TOOL_ARGS", &args_owned);
                    crate::tools::run_process(cmd, hook.timeout(), cancel).await
                }
                Err(_) => {
                    let rendered = render_hook_command(hook, tool_name, path, raw_args);
                    self.runner.run(&rendered, hook.timeout(), cancel).await
                }
            }
        }
    }

    async fn exec_diagnostic_hook(
        &self,
        hook: &HookConfig,
        tool_name: Option<&str>,
        path: Option<&str>,
        raw_args: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        match self.run_hook(hook, tool_name, path, raw_args, cancel).await {
            Ok(out) if out.exit_summary == "exit code 0" => None,
            Ok(out) => {
                let tail = hook_tail(&out.output);
                if tail.is_empty() {
                    Some(format!(
                        "\n\n[Hook `{}` failed ({})]",
                        hook.event.label(),
                        out.exit_summary
                    ))
                } else {
                    Some(format!(
                        "\n\n[Hook `{}` failed ({})]:\n{tail}",
                        hook.event.label(),
                        out.exit_summary
                    ))
                }
            }
            Err(err) => Some(format!(
                "\n\n[Hook `{}` error: {err}]",
                hook.event.label()
            )),
        }
    }
}

/// Auto-detects a fast, project-appropriate `post_edit_check` command from workspace marker files.
///
/// Used when `post_edit_check = "auto"` in `config.toml` or `/check auto` in the TUI.
pub fn detect_post_edit_check(workspace_root: &Path) -> Option<String> {
    if workspace_root.join("Cargo.toml").is_file() {
        return Some("cargo check --message-format=short".to_string());
    }
    if workspace_root.join("tsconfig.json").is_file() {
        return Some("npx --no-install tsc --noEmit".to_string());
    }
    if workspace_root.join("go.mod").is_file() {
        return Some("go vet ./...".to_string());
    }
    if workspace_root.join("ruff.toml").is_file() || workspace_root.join(".ruff.toml").is_file() {
        return Some("ruff check".to_string());
    }
    if workspace_root.join("pyproject.toml").is_file()
        && read_bounded_marker_text(&workspace_root.join("pyproject.toml"))
            .is_some_and(|s| s.contains("[tool.ruff]"))
    {
        return Some("ruff check".to_string());
    }
    if workspace_root.join("package.json").is_file()
        && read_bounded_marker_text(&workspace_root.join("package.json"))
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|v| v["scripts"]["typecheck"].as_str().map(str::to_string))
            .is_some()
    {
        return Some("npm run typecheck".to_string());
    }
    None
}

fn read_bounded_marker_text(path: &Path) -> Option<String> {
    use std::io::Read as _;
    const MAX_MARKER_BYTES: u64 = 256 * 1024;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NONBLOCK);
    }
    let file = opts.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd as _;
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is owned by `file`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags >= 0 && (flags & libc::O_NONBLOCK) != 0 {
            // SAFETY: clearing `O_NONBLOCK` after confirming `file` is a regular file.
            unsafe {
                let _ = libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK);
            }
        }
    }
    let mut buf = Vec::new();
    file.take(MAX_MARKER_BYTES).read_to_end(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

/// Returns `true` when `post_edit_check` is explicitly set to `"lsp"` (lightweight LSP diagnostics).
pub fn is_lsp_post_edit_mode(configured: Option<&str>) -> bool {
    configured.is_some_and(|raw| raw.trim().eq_ignore_ascii_case("lsp"))
}

/// Resolves a configured `post_edit_check` shell command, expanding `"auto"` via
/// [`detect_post_edit_check`] and returning `None` for `"off"`, `"none"`, `"false"`, or `"lsp"`.
pub fn resolve_post_edit_check(configured: Option<&str>, workspace_root: &Path) -> Option<String> {
    resolve_post_edit_check_with_trust(configured, workspace_root, true)
}

/// Trust-aware variant of [`resolve_post_edit_check`]: refuses to auto-detect and execute
/// repo-controlled build/typecheck scripts (`package.json`, `Cargo.toml`, `node_modules/.bin/tsc`)
/// when `workspace_trusted` is `false`.
pub fn resolve_post_edit_check_with_trust(
    configured: Option<&str>,
    workspace_root: &Path,
    workspace_trusted: bool,
) -> Option<String> {
    let raw = configured?.trim();
    if raw.is_empty()
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("none")
        || raw.eq_ignore_ascii_case("false")
        || raw.eq_ignore_ascii_case("lsp")
    {
        return None;
    }
    if raw.eq_ignore_ascii_case("auto") {
        if !workspace_trusted {
            return None;
        }
        return detect_post_edit_check(workspace_root);
    }
    Some(raw.to_string())
}

fn truncate_hook_args(raw_args: Option<&str>) -> String {
    const MAX_HOOK_ARGS_BYTES: usize = 8 * 1024;
    raw_args
        .map(|s| {
            if s.len() <= MAX_HOOK_ARGS_BYTES {
                s.to_string()
            } else {
                let mut end = MAX_HOOK_ARGS_BYTES;
                while end > 0 && !s.is_char_boundary(end) {
                    end -= 1;
                }
                s[..end].to_string()
            }
        })
        .unwrap_or_default()
}

fn render_hook_command(
    hook: &HookConfig,
    tool_name: Option<&str>,
    path: Option<&str>,
    raw_args: Option<&str>,
) -> String {
    let tool = tool_name.unwrap_or("");
    let path_str = path.unwrap_or("");
    let args_owned = truncate_hook_args(raw_args);
    let body = interpolate_hook_template(&hook.command, tool, path_str, &args_owned);
    #[cfg(unix)]
    {
        format!(
            "export ENTROPY_HOOK_EVENT={} ENTROPY_TOOL_NAME={} ENTROPY_TOOL_PATH={} ENTROPY_TOOL_ARGS={}; {}",
            crate::tools::shell_single_quote(hook.event.label()),
            crate::tools::shell_single_quote(tool),
            crate::tools::shell_single_quote(path_str),
            crate::tools::shell_single_quote(&args_owned),
            body
        )
    }
    #[cfg(not(unix))]
    {
        let sanitize_cmd_env = |val: &str| -> String {
            val.chars()
                .map(|c| match c {
                    '\r' | '\n' | '\0' => ' ',
                    '"' | '%' | '!' | '&' | '|' | '<' | '>' | '^' => '_',
                    other => other,
                })
                .collect()
        };
        format!(
            "set \"ENTROPY_HOOK_EVENT={}\" & set \"ENTROPY_TOOL_NAME={}\" & set \"ENTROPY_TOOL_PATH={}\" & set \"ENTROPY_TOOL_ARGS={}\" & ({})",
            sanitize_cmd_env(hook.event.label()),
            sanitize_cmd_env(tool),
            sanitize_cmd_env(path_str),
            sanitize_cmd_env(&args_owned),
            body
        )
    }
}

/// Single-pass shell-quote-aware `{{tool}}` / `{{path}}` / `{{args}}` substitution.
fn interpolate_hook_template(template: &str, tool: &str, path: &str, args: &str) -> String {
    crate::tools::interpolate_shell_template(template, |key| match key {
        "tool" => Some(tool.to_string()),
        "path" => Some(path.to_string()),
        "args" => Some(args.to_string()),
        _ => None,
    })
}

fn hook_tail(output: &str) -> String {
    let cleaned = crate::clean_ansi_and_cr(output);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(HOOK_DIAG_LINES);
    let joined = lines[start..].join("\n");
    if joined.chars().count() <= HOOK_DIAG_CHARS {
        joined
    } else {
        let count = joined.chars().count();
        let tail: String = joined.chars().skip(count.saturating_sub(HOOK_DIAG_CHARS)).collect();
        format!("…{tail}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::LocalShellRunner;

    #[test]
    fn detects_project_post_edit_checkers() {
        let root = std::env::temp_dir().join(format!("entropy-detect-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let rust_dir = root.join("rust");
        std::fs::create_dir_all(&rust_dir).unwrap();
        std::fs::write(rust_dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        assert_eq!(
            resolve_post_edit_check(Some("auto"), &rust_dir).as_deref(),
            Some("cargo check --message-format=short")
        );

        let ts_dir = root.join("ts");
        std::fs::create_dir_all(&ts_dir).unwrap();
        std::fs::write(ts_dir.join("tsconfig.json"), "{}").unwrap();
        assert_eq!(
            detect_post_edit_check(&ts_dir).as_deref(),
            Some("npx --no-install tsc --noEmit")
        );

        let go_dir = root.join("go");
        std::fs::create_dir_all(&go_dir).unwrap();
        std::fs::write(go_dir.join("go.mod"), "module example.com/demo\n").unwrap();
        assert_eq!(detect_post_edit_check(&go_dir).as_deref(), Some("go vet ./..."));

        let empty_dir = root.join("empty");
        std::fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(detect_post_edit_check(&empty_dir), None);
        assert!(is_lsp_post_edit_mode(Some("lsp")));
        assert!(is_lsp_post_edit_mode(Some(" LSP ")));
        assert!(!is_lsp_post_edit_mode(Some("auto")));
        assert_eq!(resolve_post_edit_check(Some("lsp"), &rust_dir), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn pre_tool_blocks_and_post_edit_batches_project_hooks() {
        let dir = std::env::temp_dir().join(format!("entropy-hooks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let counter_file = dir.join("runs.txt");

        let runner = Arc::new(LocalShellRunner::new(&dir));
        let hooks = vec![
            HookConfig {
                event: HookEvent::PreTool,
                command: "echo policy denied && exit 1".into(),
                tools: vec!["bash".into()],
                timeout_secs: Some(5),
                enabled: true,
            },
            HookConfig {
                event: HookEvent::PostEdit,
                command: format!("echo run >> \"{}\"", counter_file.display()),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            },
        ];
        let hr = HookRunner::new(hooks, runner);
        let (_tx, rx) = watch::channel(false);

        // `pre-tool` blocks `bash`, allows `edit`.
        assert!(matches!(
            hr.run_pre_tool("bash", None, rx.clone()).await,
            PreToolHookOutcome::Block { ref reason } if reason.contains("policy denied")
        ));
        assert_eq!(hr.run_pre_tool("edit", Some("a.rs"), rx.clone()).await, PreToolHookOutcome::Allow);

        // Project-wide `post-edit` hook (no `{{path}}`) runs ONCE for a 3-file batch!
        let paths = vec!["a.rs".into(), "b.rs".into(), "c.rs".into()];
        assert!(hr.run_post_edit("edit", &paths, rx).await.is_none());
        let lines = std::fs::read_to_string(&counter_file).unwrap();
        assert_eq!(lines.lines().count(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stop_hook_blocks_until_passing_and_respects_cancel() {
        let dir = std::env::temp_dir().join(format!("entropy-stop-hook-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("deliverable.txt");

        let parsed: HookConfig = toml::from_str(
            "event = \"stop\"\ncommand = \"test -f deliverable.txt || (echo missing deliverable && exit 1)\"\n",
        )
        .unwrap();
        assert_eq!(parsed.event, HookEvent::Stop);
        assert_eq!(parsed.event.label(), "stop");

        let runner = Arc::new(LocalShellRunner::new(&dir));
        let hr = HookRunner::new(vec![parsed], runner);
        let (tx, rx) = watch::channel(false);

        assert!(matches!(
            hr.run_stop(rx.clone()).await,
            StopHookOutcome::Block { ref reason } if reason.contains("missing deliverable")
        ));

        // Once the condition is satisfied, `stop` allows completion.
        std::fs::write(&marker, "ready").unwrap();
        assert_eq!(hr.run_stop(rx.clone()).await, StopHookOutcome::Allow);

        // If cancelled before execution, `stop` never blocks.
        std::fs::remove_file(&marker).unwrap();
        let _ = tx.send(true);
        assert_eq!(hr.run_stop(rx).await, StopHookOutcome::Allow);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn interpolates_shell_templates_safely_across_quote_contexts() {
        #[cfg(not(windows))]
        let evil = "a'$(id)`id`\"b";
        #[cfg(not(windows))]
        {
            assert_eq!(
                interpolate_hook_template("eslint \"{{path}}\"", "edit", evil, ""),
                "eslint 'a'\\''$(id)`id`\"b'"
            );
            assert_eq!(
                interpolate_hook_template("echo \"Edited {{path}}\"", "edit", evil, ""),
                "echo \"Edited \"'a'\\''$(id)`id`\"b'\"\""
            );
            assert_eq!(
                interpolate_hook_template("notify-send 'Changed {{path}}'", "edit", evil, ""),
                "notify-send 'Changed a'\\''$(id)`id`\"b'"
            );
            assert_eq!(
                interpolate_hook_template("tool \"--file={{path}}\"", "edit", evil, ""),
                "tool \"--file=\"'a'\\''$(id)`id`\"b'\"\""
            );
            // Second-order substitution must not re-scan substituted values for `{{tool}}`.
            assert_eq!(
                interpolate_hook_template("echo {{path}}", "edit", "{{tool}}", ""),
                "echo '{{tool}}'"
            );
        }

        // Verify actual POSIX `/bin/sh` execution outputs the literal payload without running `id`.
        #[cfg(unix)]
        {
            for (tmpl, expected) in [
                ("printf '%s' \"{{path}}\"", evil.to_string()),
                ("printf '%s' \"Edited {{path}}\"", format!("Edited {evil}")),
                ("printf '%s' 'Changed {{path}}'", format!("Changed {evil}")),
                ("printf '%s' \"--file={{path}}\"", format!("--file={evil}")),
            ] {
                let cmd = interpolate_hook_template(tmpl, "edit", evil, "");
                let out = std::process::Command::new("/bin/sh")
                    .args(["-c", &cmd])
                    .output()
                    .expect("run /bin/sh");
                assert!(out.status.success(), "cmd failed: {cmd}");
                assert_eq!(
                    String::from_utf8_lossy(&out.stdout),
                    expected,
                    "unexpected shell expansion for template `{tmpl}` -> `{cmd}`"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_bounded_marker_text_skips_fifo_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt as _;

        let dir = std::env::temp_dir().join(format!("entropy-hooks-fifo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let fifo = dir.join("pyproject.toml");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        // Must return `None` immediately without blocking on a FIFO with no writer.
        assert_eq!(read_bounded_marker_text(&fifo), None);
        assert_eq!(detect_post_edit_check(&dir), None);

        // Regular marker file still reads normally.
        let regular = dir.join("package.json");
        std::fs::write(&regular, r#"{"scripts":{"typecheck":"tsc --noEmit"}}"#).unwrap();
        assert!(read_bounded_marker_text(&regular).is_some_and(|s| s.contains("typecheck")));
        assert_eq!(
            detect_post_edit_check(&dir).as_deref(),
            Some("npm run typecheck")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
