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
const POST_EDIT_BATCH_TIMEOUT_SECS: u64 = MAX_HOOK_TIMEOUT_SECS;
const HOOK_DIAG_LINES: usize = 30;
const HOOK_DIAG_CHARS: usize = 2_000;

/// Lifecycle event that triggers a [`HookConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HookEvent {
    SessionStart,
    UserPrompt,
    PreTool,
    PostEdit,
    PostTool,
    PreCompact,
    Stop,
    PostTurn,
}

impl HookEvent {
    pub fn label(self) -> &'static str {
        match self {
            Self::SessionStart => "session-start",
            Self::UserPrompt => "user-prompt",
            Self::PreTool => "pre-tool",
            Self::PostEdit => "post-edit",
            Self::PostTool => "post-tool",
            Self::PreCompact => "pre-compact",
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
    /// The turn was cancelled before or while a `pre-tool` hook ran; callers must fail closed
    /// (skip tool execution without emitting a hook-block error).
    Cancelled,
}

/// Result of running `stop` hooks before an agent turn finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopHookOutcome {
    Allow,
    Block { reason: String },
}

/// Result of running `user-prompt` hooks before a user prompt starts a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserPromptHookOutcome {
    /// Proceed with the turn, optionally attaching concise hook stdout context.
    Allow { extra_context: Option<String> },
    /// Block the turn before calling the model.
    Block { reason: String },
    /// Turn was cancelled while the hook ran.
    Cancelled,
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
            if *cancel.borrow() {
                return PreToolHookOutcome::Cancelled;
            }
            if !hook.matches(HookEvent::PreTool, Some(tool_name)) {
                continue;
            }
            match self
                .run_hook(hook, Some(tool_name), path, raw_args, cancel.clone())
                .await
            {
                Ok(out) if out.exit_summary == "exit code 0" => {}
                Ok(out) => {
                    if *cancel.borrow() {
                        return PreToolHookOutcome::Cancelled;
                    }
                    let tail = hook_tail(&out.output);
                    let reason = if tail.is_empty() {
                        format!("pre-tool hook failed ({})", out.exit_summary)
                    } else {
                        format!("pre-tool hook failed ({}): {tail}", out.exit_summary)
                    };
                    return PreToolHookOutcome::Block { reason };
                }
                Err(err) => {
                    if *cancel.borrow() {
                        return PreToolHookOutcome::Cancelled;
                    }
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
    /// Enforces an aggregate batch deadline (120s) across all edited files in the batch and checks
    /// cancellation between files.
    /// Returns concatenated failure diagnostics (or `None` if all succeeded).
    pub async fn run_post_edit(
        &self,
        tool_name: &str,
        paths: &[String],
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        self.run_post_edit_with_budget(
            tool_name,
            paths,
            Duration::from_secs(POST_EDIT_BATCH_TIMEOUT_SECS),
            cancel,
        )
        .await
    }

    async fn run_post_edit_with_budget(
        &self,
        tool_name: &str,
        paths: &[String],
        batch_budget: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let deadline = tokio::time::Instant::now() + batch_budget;
        let budget_label = if batch_budget.subsec_nanos() == 0 {
            format!("{}s", batch_budget.as_secs())
        } else {
            format!("{}ms", batch_budget.as_millis())
        };
        let mut notes = Vec::new();
        'hooks: for hook in &self.hooks {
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
                        break 'hooks;
                    }
                    let trimmed = p.trim();
                    if trimmed.is_empty() || !seen.insert(trimmed) {
                        continue;
                    }
                    let remaining = deadline
                        .checked_duration_since(tokio::time::Instant::now())
                        .unwrap_or(Duration::ZERO);
                    if remaining.is_zero() {
                        notes.push(format!(
                            "\n\n[Hook `{}` skipped remaining files: batch timeout ({budget_label}) exceeded]",
                            hook.event.label()
                        ));
                        break 'hooks;
                    }
                    let timeout = hook.timeout().min(remaining);
                    if let Some(diag) = self
                        .exec_diagnostic_hook_with_timeout(
                            hook,
                            Some(tool_name),
                            Some(trimmed),
                            None,
                            timeout,
                            cancel.clone(),
                        )
                        .await
                    {
                        notes.push(diag);
                    }
                }
            } else {
                let remaining = deadline
                    .checked_duration_since(tokio::time::Instant::now())
                    .unwrap_or(Duration::ZERO);
                if remaining.is_zero() {
                    notes.push(format!(
                        "\n\n[Hook `{}` skipped: batch timeout ({budget_label}) exceeded]",
                        hook.event.label()
                    ));
                    break 'hooks;
                }
                let timeout = hook.timeout().min(remaining);
                let first = paths
                    .iter()
                    .map(|p| p.trim())
                    .find(|p| !p.is_empty());
                if let Some(diag) = self
                    .exec_diagnostic_hook_with_timeout(
                        hook,
                        Some(tool_name),
                        first,
                        None,
                        timeout,
                        cancel.clone(),
                    )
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
        self.run_stop_for_tools(None, cancel).await
    }

    /// Runs matching `stop` hooks for a turn that executed `executed_tools`.
    ///
    /// - `Stop` hooks with an empty `tools` list always run.
    /// - `Stop` hooks with a non-empty `tools` list (such as built-in `done_check`) run only
    ///   when at least one listed tool was executed during the turn, so pure read-only Q&A turns
    ///   are not blocked by pre-existing workspace check failures.
    pub async fn run_stop_for_tools(
        &self,
        executed_tools: Option<&std::collections::HashSet<String>>,
        cancel: watch::Receiver<bool>,
    ) -> StopHookOutcome {
        self.run_stop_for_tool_sets(executed_tools, executed_tools, cancel)
            .await
    }

    /// Runs matching `stop` hooks for a turn with separate mutating and explicitly named tool sets.
    ///
    /// - `Stop` hooks with an empty `tools` list always run.
    /// - `Stop` hooks containing `"*"` run only when `mutating_tools` is non-empty (so pure
    ///   read-only turns do not trigger wildcard verification hooks).
    /// - `Stop` hooks naming specific tools (such as built-in `done_check` or user hooks targeting
    ///   custom `[[tools]]` / `mcp__*` tools) run when any listed tool appears in either
    ///   `mutating_tools` or `explicit_tools`.
    pub async fn run_stop_for_tool_sets(
        &self,
        mutating_tools: Option<&std::collections::HashSet<String>>,
        explicit_tools: Option<&std::collections::HashSet<String>>,
        cancel: watch::Receiver<bool>,
    ) -> StopHookOutcome {
        for hook in &self.hooks {
            if *cancel.borrow() {
                return StopHookOutcome::Allow;
            }
            if !hook.enabled || hook.event != HookEvent::Stop || hook.command.trim().is_empty() {
                continue;
            }
            if !hook.tools.is_empty() {
                let matched = hook.tools.iter().any(|t| {
                    if t == "*" {
                        mutating_tools.is_some_and(|s| !s.is_empty())
                    } else {
                        mutating_tools.is_some_and(|s| s.contains(t.as_str()))
                            || explicit_tools.is_some_and(|s| s.contains(t.as_str()))
                    }
                });
                if !matched {
                    continue;
                }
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

    /// Runs all matching `session-start` hooks on the opening turn of a fresh session.
    /// Returns any failure notes (or concise non-empty stdout notes) for surfacing as notices.
    pub async fn run_session_start(&self, cancel: watch::Receiver<bool>) -> Vec<String> {
        let mut notes = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                break;
            }
            if !hook.matches(HookEvent::SessionStart, None) {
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

    /// Runs all matching `user-prompt` hooks before dispatching a turn to the LLM.
    /// The user prompt text is exposed via `ENTROPY_TOOL_ARGS` / `{{args}}` (and `{{prompt}}`).
    /// A non-zero exit blocks the turn with a concise reason; exit 0 with stdout appends optional
    /// context notes to the turn.
    pub async fn run_user_prompt(
        &self,
        prompt: &str,
        cancel: watch::Receiver<bool>,
    ) -> UserPromptHookOutcome {
        let mut extra = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                return UserPromptHookOutcome::Cancelled;
            }
            if !hook.matches(HookEvent::UserPrompt, None) {
                continue;
            }
            match self
                .run_hook(hook, None, None, Some(prompt), cancel.clone())
                .await
            {
                Ok(out) if out.exit_summary == "exit code 0" => {
                    let tail = hook_tail(&out.output);
                    if !tail.is_empty() {
                        extra.push(tail);
                    }
                }
                Ok(out) => {
                    if *cancel.borrow() {
                        return UserPromptHookOutcome::Cancelled;
                    }
                    let tail = hook_tail(&out.output);
                    let reason = if tail.is_empty() {
                        format!("user-prompt hook failed ({})", out.exit_summary)
                    } else {
                        format!("user-prompt hook failed ({}): {tail}", out.exit_summary)
                    };
                    return UserPromptHookOutcome::Block { reason };
                }
                Err(err) => {
                    if *cancel.borrow() {
                        return UserPromptHookOutcome::Cancelled;
                    }
                    return UserPromptHookOutcome::Block {
                        reason: format!("user-prompt hook error: {err}"),
                    };
                }
            }
        }
        let extra_context = if extra.is_empty() {
            None
        } else {
            Some(extra.join("\n"))
        };
        UserPromptHookOutcome::Allow { extra_context }
    }

    /// Runs all matching `pre-compact` hooks right before Stage 2 conversation compaction.
    /// Stdout from exit-0 hooks is returned as additional preservation/focus guidance for the
    /// compaction prompt; non-zero exits are ignored gracefully so compaction never fails.
    pub async fn run_pre_compact(
        &self,
        focus: Option<&str>,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let mut guidance = Vec::new();
        for hook in &self.hooks {
            if *cancel.borrow() {
                break;
            }
            if !hook.matches(HookEvent::PreCompact, None) {
                continue;
            }
            if let Ok(out) = self.run_hook(hook, None, None, focus, cancel.clone()).await
                && out.exit_summary == "exit code 0"
            {
                let tail = hook_tail(&out.output);
                if !tail.is_empty() {
                    guidance.push(tail);
                }
            }
        }
        if guidance.is_empty() {
            None
        } else {
            Some(guidance.join("\n"))
        }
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
        self.run_hook_with_timeout(hook, tool_name, path, raw_args, hook.timeout(), cancel)
            .await
    }

    async fn run_hook_with_timeout(
        &self,
        hook: &HookConfig,
        tool_name: Option<&str>,
        path: Option<&str>,
        raw_args: Option<&str>,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Result<crate::tools::CommandOutput, String> {
        // Prefer passing `ENTROPY_*` via child environment variables (`Command::env`) so tool
        // args, prompts, and edits never appear in OS process listings (`ps` / `/proc/<pid>/cmdline`).
        // Fall back to `render_hook_command` only for custom `CommandRunner`s without `build_command`.
        let tool = strip_nul(tool_name.unwrap_or(""));
        let path_str = strip_nul(path.unwrap_or(""));
        let args_owned = truncate_hook_args(raw_args);
        let body = interpolate_hook_template(&hook.command, &tool, &path_str, &args_owned);
        match crate::tools::build_command_blocking(self.runner.as_ref(), &body) {
            Ok(mut cmd) => {
                cmd.env("ENTROPY_HOOK_EVENT", hook.event.label());
                cmd.env("ENTROPY_TOOL_NAME", tool.as_ref());
                cmd.env("ENTROPY_TOOL_PATH", path_str.as_ref());
                cmd.env("ENTROPY_TOOL_ARGS", &args_owned);
                crate::tools::run_process(cmd, timeout, cancel).await
            }
            Err(_) => {
                let rendered = render_hook_command(hook, tool_name, path, raw_args);
                self.runner.run(&rendered, timeout, cancel).await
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
        self.exec_diagnostic_hook_with_timeout(
            hook,
            tool_name,
            path,
            raw_args,
            hook.timeout(),
            cancel,
        )
        .await
    }

    async fn exec_diagnostic_hook_with_timeout(
        &self,
        hook: &HookConfig,
        tool_name: Option<&str>,
        path: Option<&str>,
        raw_args: Option<&str>,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let result = self
            .run_hook_with_timeout(hook, tool_name, path, raw_args, timeout, cancel.clone())
            .await;
        if *cancel.borrow() {
            return None;
        }
        match result {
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
    if read_bounded_marker_text(&workspace_root.join("pyproject.toml"))
        .is_some_and(|s| s.contains("[tool.ruff]") || s.contains("[tool.ruff."))
    {
        return Some("ruff check".to_string());
    }
    if read_bounded_marker_text(&workspace_root.join("package.json"))
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|v| v["scripts"]["typecheck"].as_str().map(str::to_string))
        .is_some()
    {
        return Some("npm run typecheck".to_string());
    }
    None
}

fn read_bounded_marker_text(path: &Path) -> Option<String> {
    const MAX_MARKER_BYTES: usize = 256 * 1024;
    crate::fs_util::read_bounded_utf8(path, MAX_MARKER_BYTES, true).ok()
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

fn strip_nul(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains('\0') {
        std::borrow::Cow::Owned(s.replace('\0', ""))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

fn truncate_hook_args(raw_args: Option<&str>) -> String {
    const MAX_HOOK_ARGS_BYTES: usize = 8 * 1024;
    raw_args
        .map(|s| {
            let slice = if s.len() <= MAX_HOOK_ARGS_BYTES {
                s
            } else {
                let mut end = MAX_HOOK_ARGS_BYTES;
                while end > 0 && !s.is_char_boundary(end) {
                    end -= 1;
                }
                &s[..end]
            };
            strip_nul(slice).into_owned()
        })
        .unwrap_or_default()
}

fn render_hook_command(
    hook: &HookConfig,
    tool_name: Option<&str>,
    path: Option<&str>,
    raw_args: Option<&str>,
) -> String {
    let tool = strip_nul(tool_name.unwrap_or(""));
    let path_str = strip_nul(path.unwrap_or(""));
    let args_owned = truncate_hook_args(raw_args);
    let body = interpolate_hook_template(&hook.command, &tool, &path_str, &args_owned);
    #[cfg(unix)]
    {
        format!(
            "export ENTROPY_HOOK_EVENT={} ENTROPY_TOOL_NAME={} ENTROPY_TOOL_PATH={} ENTROPY_TOOL_ARGS={}; {}",
            crate::tools::shell_single_quote(hook.event.label()),
            crate::tools::shell_single_quote(&tool),
            crate::tools::shell_single_quote(&path_str),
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
            sanitize_cmd_env(&tool),
            sanitize_cmd_env(&path_str),
            sanitize_cmd_env(&args_owned),
            body
        )
    }
}

/// Single-pass shell-quote-aware `{{tool}}` / `{{path}}` / `{{args}}` / `{{prompt}}` substitution.
fn interpolate_hook_template(template: &str, tool: &str, path: &str, args: &str) -> String {
    crate::tools::interpolate_shell_template(template, |key| match key {
        "tool" => Some(tool.to_string()),
        "path" => Some(path.to_string()),
        "args" | "prompt" => Some(args.to_string()),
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

    #[cfg(unix)]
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

        // Oversized (>256 KiB) marker file is rejected cleanly.
        let oversized = dir.join("oversized.toml");
        std::fs::write(&oversized, vec![b'a'; 300 * 1024]).unwrap();
        assert_eq!(read_bounded_marker_text(&oversized), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_tool_respects_cancel_before_and_during_execution() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-pre-tool-cancel-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let touched = dir.join("ran.txt");

        let runner = Arc::new(LocalShellRunner::new(&dir));
        let hooks = vec![HookConfig {
            event: HookEvent::PreTool,
            command: format!("echo ran > \"{}\" && exit 1", touched.display()),
            tools: vec!["bash".into()],
            timeout_secs: Some(5),
            enabled: true,
        }];
        let hr = HookRunner::new(hooks, Arc::clone(&runner) as Arc<dyn CommandRunner>);

        // 1. Pre-cancelled turn must not spawn the hook and must fail closed as Cancelled.
        let (tx_pre, rx_pre) = watch::channel(true);
        let _ = tx_pre;
        assert_eq!(
            hr.run_pre_tool_with_args("bash", None, Some("{}"), rx_pre).await,
            PreToolHookOutcome::Cancelled
        );
        assert!(!touched.exists(), "cancelled pre-tool hook must not spawn");

        // 2. Cancelling while a pre-tool hook is running returns Cancelled (not Allow/Block) promptly.
        let slow_hooks = vec![HookConfig {
            event: HookEvent::PreTool,
            command: "sleep 5 && exit 1".into(),
            tools: vec!["bash".into()],
            timeout_secs: Some(10),
            enabled: true,
        }];
        let slow_hr = HookRunner::new(slow_hooks, runner);
        let (tx, rx) = watch::channel(false);
        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            let _ = tx.send(true);
        });
        let started = tokio::time::Instant::now();
        let outcome = slow_hr
            .run_pre_tool_with_args("bash", None, Some("{}"), rx)
            .await;
        cancel_task.await.unwrap();
        assert_eq!(outcome, PreToolHookOutcome::Cancelled);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "expected prompt cancellation, elapsed {:?}",
            started.elapsed()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn hook_command_strips_nul_bytes_so_spawn_never_fails() {
        assert_eq!(
            truncate_hook_args(Some("{\"cmd\":\"a\0b\"}")),
            "{\"cmd\":\"ab\"}"
        );
        let command = if cfg!(windows) {
            "echo {{tool}} {{path}} {{args}} >nul".to_string()
        } else {
            "printf '%s:%s:%s' {{tool}} {{path}} {{args}} >/dev/null".to_string()
        };
        let hook = HookConfig {
            event: HookEvent::PreTool,
            command,
            tools: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        };
        let rendered = render_hook_command(
            &hook,
            Some("ed\0it"),
            Some("src/a\0b.rs"),
            Some("{\"content\":\"hello\0world\"}"),
        );
        assert!(!rendered.contains('\0'), "NUL leaked into command: {rendered:?}");

        let dir = std::env::temp_dir().join(format!("entropy-hooks-nul-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let runner = Arc::new(LocalShellRunner::new(&dir));
        let hr = HookRunner::new(vec![hook], runner);
        let (_tx, rx) = watch::channel(false);
        assert_eq!(
            hr.run_pre_tool_with_args(
                "edit",
                Some("src/a\0b.rs"),
                Some("{\"content\":\"hello\0world\"}"),
                rx,
            )
            .await,
            PreToolHookOutcome::Allow
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn post_edit_enforces_aggregate_batch_timeout_and_cancellation() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-post-edit-budget-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_file = dir.join("files.log");

        let runner = Arc::new(LocalShellRunner::new(&dir));
        let hooks = vec![HookConfig {
            event: HookEvent::PostEdit,
            command: format!("sleep 0.15 && echo {{path}} >> \"{}\"", log_file.display())
                .replace("{path}", "{{path}}"),
            tools: Vec::new(),
            timeout_secs: Some(5),
            enabled: true,
        }];
        let hr = HookRunner::new(hooks, runner);
        let paths: Vec<String> = (1..=6).map(|i| format!("file{i}.rs")).collect();

        // Aggregate budget of 250ms must cut off the 6-file batch well before 6 * 150ms.
        let (_tx, rx) = watch::channel(false);
        let diag = hr
            .run_post_edit_with_budget("edit", &paths, Duration::from_millis(250), rx)
            .await;
        assert!(
            diag.as_deref()
                .is_some_and(|d| d.contains("batch timeout") || d.contains("timed out")),
            "expected batch timeout diagnostic, got {diag:?}"
        );
        let count = std::fs::read_to_string(&log_file)
            .unwrap_or_default()
            .lines()
            .count();
        assert!(count < paths.len(), "expected batch cutoff before all {} files, ran {count}", paths.len());

        // Cancellation between files stops remaining files immediately.
        let _ = std::fs::remove_file(&log_file);
        let (tx_cancel, rx_cancel) = watch::channel(false);
        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let _ = tx_cancel.send(true);
        });
        let _ = hr
            .run_post_edit_with_budget("edit", &paths, Duration::from_secs(10), rx_cancel)
            .await;
        cancel_task.await.unwrap();
        let cancel_count = std::fs::read_to_string(&log_file)
            .unwrap_or_default()
            .lines()
            .count();
        assert!(
            cancel_count < paths.len(),
            "expected cancellation to stop remaining files, ran {cancel_count}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_post_edit_check_reads_pyproject_ruff_without_precheck() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-hooks-pyproject-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("pyproject.toml"), "[tool.ruff]\nline-length = 100\n").unwrap();
        assert_eq!(detect_post_edit_check(&dir).as_deref(), Some("ruff check"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn user_prompt_pre_compact_and_session_start_hooks_work() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-hooks-lifecycle-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(dir.clone()));

        // 1. `user-prompt` hook can inject context on exit 0 and block on non-zero exit.
        let allow_hr = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::UserPrompt,
                command: "echo branch=main".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            }],
            runner.clone(),
        );
        let (_, rx) = watch::channel(false);
        assert_eq!(
            allow_hr.run_user_prompt("hello", rx.clone()).await,
            UserPromptHookOutcome::Allow {
                extra_context: Some("branch=main".into())
            }
        );

        let block_hr = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::UserPrompt,
                command: "echo secret detected && exit 2".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            }],
            runner.clone(),
        );
        match block_hr.run_user_prompt("deploy key", rx.clone()).await {
            UserPromptHookOutcome::Block { reason } => {
                assert!(reason.contains("secret detected"), "{reason}");
            }
            other => panic!("expected Block, got {other:?}"),
        }

        // 2. `pre-compact` hook returns stdout preservation guidance on exit 0.
        let compact_hr = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::PreCompact,
                command: "echo Preserve migration table IDs".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            }],
            runner.clone(),
        );
        assert_eq!(
            compact_hr.run_pre_compact(None, rx.clone()).await.as_deref(),
            Some("Preserve migration table IDs")
        );

        // 3. `session-start` hook runs silently on exit 0 and returns diagnostic on failure.
        let start_hr = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::SessionStart,
                command: "exit 0".into(),
                tools: Vec::new(),
                timeout_secs: Some(5),
                enabled: true,
            }],
            runner,
        );
        assert!(start_hr.run_session_start(rx).await.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stop_hook_wildcard_tools_requires_non_empty_executed_set() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-hook-stop-wildcard-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let runner: Arc<dyn CommandRunner> = Arc::new(LocalShellRunner::new(&dir));
        let (_tx, rx) = watch::channel(false);

        let hr = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::Stop,
                command: "echo fail && exit 1".into(),
                tools: vec!["*".into()],
                timeout_secs: Some(5),
                enabled: true,
            }],
            runner,
        );
        // `None` and empty set must both skip `tools = ["*"]` consistently.
        assert_eq!(hr.run_stop(rx.clone()).await, StopHookOutcome::Allow);
        let empty = std::collections::HashSet::new();
        assert_eq!(
            hr.run_stop_for_tools(Some(&empty), rx.clone()).await,
            StopHookOutcome::Allow
        );
        // Non-empty set triggers `tools = ["*"]`.
        let mut used = std::collections::HashSet::new();
        used.insert("edit".to_string());
        assert!(matches!(
            hr.run_stop_for_tools(Some(&used), rx.clone()).await,
            StopHookOutcome::Block { .. }
        ));

        // Wildcard `tools = ["*"]` checks `mutating_tools` only, while explicitly targeted hooks
        // match tools recorded in `explicit_tools` (e.g. read-only custom/MCP tools) without
        // triggering wildcard or `done_check` on read-only turns.
        let mut explicit_only = std::collections::HashSet::new();
        explicit_only.insert("mcp__docs__search".to_string());
        assert_eq!(
            hr.run_stop_for_tool_sets(Some(&empty), Some(&explicit_only), rx.clone())
                .await,
            StopHookOutcome::Allow
        );
        let targeted = HookRunner::new(
            vec![HookConfig {
                event: HookEvent::Stop,
                command: "echo custom stop fail && exit 1".into(),
                tools: vec!["mcp__docs__search".into()],
                timeout_secs: Some(5),
                enabled: true,
            }],
            Arc::new(LocalShellRunner::new(&dir)),
        );
        assert!(matches!(
            targeted
                .run_stop_for_tool_sets(Some(&empty), Some(&explicit_only), rx)
                .await,
            StopHookOutcome::Block { ref reason } if reason.contains("custom stop fail")
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
