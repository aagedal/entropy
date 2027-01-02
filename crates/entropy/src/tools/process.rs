//! Process execution, streaming shell runners (`CommandRunner`), and extensible `ToolProvider` / custom tools.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::sync::watch;

use super::{MAX_RESULT, ReplayPolicy, clip};

/// Bytes of command output kept from its start and its end.
pub const OUTPUT_HEAD: usize = 64 << 10;
pub const OUTPUT_TAIL: usize = 64 << 10;
pub const DEFAULT_TIMEOUT: u64 = 120;
pub const MAX_TIMEOUT: u64 = 600;
/// Upper safety ceiling for user-configured `max_bash_timeout_secs` (1 hour).
pub const MAX_CONFIGURABLE_TIMEOUT: u64 = 3600;
/// Default silent-output duration (seconds) before an interactive foreground `bash` command
/// without an explicit `timeout` is automatically promoted to [`BackgroundProcessManager`].
pub const DEFAULT_IDLE_BACKGROUND_SECS: u64 = 15;
/// Conservative silent-output duration (seconds) used by default in headless (`non_interactive`)
/// sessions so compilation/linking pauses (e.g. `cargo test`) complete synchronously without
/// burning extra polling turns.
pub const HEADLESS_IDLE_BACKGROUND_SECS: u64 = 45;
/// Default active foreground duration (seconds) before a long-running interactive `bash` command
/// without an explicit `timeout` is automatically promoted to [`BackgroundProcessManager`] so the
/// user can keep chatting with the agent while the command runs live in the background.
pub const DEFAULT_FOREGROUND_BACKGROUND_SECS: u64 = 30;
/// Rolling byte buffer retained per managed background process.
const BG_OUTPUT_CAP: usize = 128 << 10;
/// Brief startup settle window when spawning a background process to capture early logs / immediate crashes.
const BG_STARTUP_SETTLE: Duration = Duration::from_millis(150);


/// Output of a shell command run through a [`CommandRunner`].
#[derive(Debug, Clone)]
pub struct CommandOutput {
    pub output: String,
    pub exit_summary: String,
}

impl CommandOutput {
    pub fn format(self) -> String {
        if self.output.trim().is_empty() {
            format!("(no output, {})", self.exit_summary)
        } else {
            format!("{}\n({})", self.output.trim_end(), self.exit_summary)
        }
    }
}

fn unwrap_bash_status_line(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if !(trimmed.starts_with('(') && trimmed.ends_with(')')) {
        return None;
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.len() >= "no output,".len()
        && inner.is_char_boundary("no output,".len())
        && inner[.."no output,".len()].eq_ignore_ascii_case("no output,")
    {
        Some(inner["no output,".len()..].trim_start())
    } else {
        Some(inner)
    }
}

/// Returns `true` when `line` is a `CommandOutput::format` status line reporting exit code `0`.
pub(crate) fn is_bash_exit_zero_status_line(line: &str) -> bool {
    let Some(status) = unwrap_bash_status_line(line) else {
        return false;
    };
    const PREFIX: &str = "exit code ";
    status.len() > PREFIX.len()
        && status.is_char_boundary(PREFIX.len())
        && status[..PREFIX.len()].eq_ignore_ascii_case(PREFIX)
        && status[PREFIX.len()..].trim() == "0"
}

/// Returns `true` when `line` is a `CommandOutput::format` status line reporting a non-zero exit
/// code, signal termination, or timeout (covering both `(exit code N)` and `(no output, exit code N)`).
pub(crate) fn is_bash_failure_status_line(line: &str) -> bool {
    let Some(status) = unwrap_bash_status_line(line) else {
        return false;
    };
    const EXIT_PREFIX: &str = "exit code ";
    if status.len() > EXIT_PREFIX.len()
        && status.is_char_boundary(EXIT_PREFIX.len())
        && status[..EXIT_PREFIX.len()].eq_ignore_ascii_case(EXIT_PREFIX)
    {
        let code = status[EXIT_PREFIX.len()..].trim();
        return !code.is_empty() && code != "0";
    }
    if status.eq_ignore_ascii_case("killed by a signal") {
        return true;
    }
    const TIMED_OUT: &str = "timed out";
    (status.len() >= TIMED_OUT.len()
        && status.is_char_boundary(TIMED_OUT.len())
        && status[..TIMED_OUT.len()].eq_ignore_ascii_case(TIMED_OUT))
        || (status.len() >= TIMED_OUT.len()
            && status.is_char_boundary(status.len() - TIMED_OUT.len())
            && status[status.len() - TIMED_OUT.len()..].eq_ignore_ascii_case(TIMED_OUT))
}

/// Returns `true` when `bash` tool output ends with a non-zero exit, signal kill, or timeout
/// status footer (stopping at an explicit exit-code-0 footer so stdout lines cannot spoof failures).
pub(crate) fn bash_output_has_failure_footer(output: &str) -> bool {
    for line in output
        .lines()
        .rev()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(3)
    {
        if is_bash_exit_zero_status_line(line) {
            return false;
        }
        if is_bash_failure_status_line(line) {
            return true;
        }
    }
    false
}

/// Outcome of a foreground `bash` execution that may auto-promote silent commands to background.
#[derive(Debug, Clone)]
pub enum ForegroundOutcome {
    /// The command finished normally in the foreground.
    Completed(CommandOutput),
    /// The command emitted zero stdout/stderr for the idle threshold and was handed off alive
    /// to [`BackgroundProcessManager`].
    AutoBackgrounded {
        bg_id: String,
        pid: Option<u32>,
        idle_secs: u64,
        partial_output: String,
    },
    /// The command remained active past the foreground timeout and was handed off alive to
    /// [`BackgroundProcessManager`] instead of being killed.
    AutoBackgroundedOnTimeout {
        bg_id: String,
        pid: Option<u32>,
        timeout_secs: u64,
        partial_output: String,
    },
    /// The user explicitly asked to move the running foreground command to the background (`b` in
    /// the Commands inspector) so they can immediately continue chatting with the agent.
    UserBackgrounded {
        bg_id: String,
        pid: Option<u32>,
        partial_output: String,
    },
}

/// Callback receiving live stdout/stderr chunks while a tool command is executing.
pub type OutputCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Pluggable shell command runner (Seatbelt sandbox, Linux VM, or local shell).
pub trait CommandRunner: Send + Sync {
    /// Human-readable description appended to the `bash` tool schema, e.g. `"zsh"` or `"bash in Linux VM"`.
    fn shell_description(&self) -> &str {
        "shell"
    }

    /// Whether commands execute inside an OS sandbox (reflected in the `bash` tool description).
    fn is_sandboxed(&self) -> bool {
        true
    }

    /// Returns the runner's live working directory when it tracks persistent shell state across
    /// invocations (e.g. [`PersistentShellRunner`]), or `None` when commands always start at the
    /// workspace root.
    fn current_cwd(&self) -> Option<PathBuf> {
        None
    }

    fn run(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>>;

    /// Variant of [`CommandRunner::run`] that streams stdout/stderr chunks to `on_output` as they arrive.
    fn run_streaming(
        &self,
        command: &str,
        timeout: Duration,
        cancel: watch::Receiver<bool>,
        _on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = Result<CommandOutput, String>> + Send + '_>> {
        self.run(command, timeout, cancel)
    }

    /// Runs `command` in the foreground while monitoring for silent hangs: if the child emits zero
    /// stdout/stderr for `idle_timeout` (and this runner supports [`Self::build_command`]), the
    /// live child process is adopted into `bg_manager` instead of killing it or blocking for the
    /// full `timeout`.
    ///
    /// Runners without `build_command` fall back transparently to [`Self::run_streaming`].
    fn run_streaming_or_background<'a>(
        &'a self,
        command: &'a str,
        timeout: Duration,
        idle_timeout: Duration,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        bg_manager: &'a BackgroundProcessManager,
    ) -> Pin<Box<dyn Future<Output = Result<ForegroundOutcome, String>> + Send + 'a>> {
        self.run_streaming_or_background_with_policy(
            command,
            timeout,
            idle_timeout,
            true,
            cancel,
            on_output,
            bg_manager,
        )
    }

    /// Policy-aware variant of [`Self::run_streaming_or_background`]. When `promote_on_timeout` is
    /// `true`, hitting `timeout` migrates the live process to `bg_manager`
    /// (`AutoBackgroundedOnTimeout`); when `false`, hitting `timeout` kills the process and
    /// returns a timeout error (preserving hard-timeout semantics for headless/explicit caps).
    #[allow(clippy::too_many_arguments)]
    fn run_streaming_or_background_with_policy<'a>(
        &'a self,
        command: &'a str,
        timeout: Duration,
        idle_timeout: Duration,
        promote_on_timeout: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        bg_manager: &'a BackgroundProcessManager,
    ) -> Pin<Box<dyn Future<Output = Result<ForegroundOutcome, String>> + Send + 'a>> {
        Box::pin(async move {
            match build_command_blocking(self, command) {
                Ok(cmd) => {
                    let cmd_label = command.to_string();
                    let mut cleanup_guard = self.background_keepalive();
                    run_process_or_background(
                        cmd,
                        cmd_label,
                        timeout,
                        idle_timeout,
                        promote_on_timeout,
                        cancel,
                        on_output,
                        bg_manager,
                        &mut cleanup_guard,
                        None,
                    )
                    .await
                }
                Err(_) => self
                    .run_streaming(command, timeout, cancel, on_output)
                    .await
                    .map(ForegroundOutcome::Completed),
            }
        })
    }

    /// Optional hook constructing a raw `std::process::Command` for managed background execution.
    /// Implemented by [`LocalShellRunner`] and [`crate::sandbox::SandboxedShellRunner`].
    fn build_command(&self, _command: &str) -> Result<std::process::Command, String> {
        Err("background processes are not supported by this command runner".into())
    }

    /// Optional host-visible writable temporary directory permitted by this runner (used by
    /// [`PersistentShellRunner`] to persist session `cwd`/env cleanly inside OS sandboxes).
    fn writable_temp_dir(&self) -> Option<PathBuf> {
        None
    }

    /// Optional keepalive guard moved into backgrounded child monitors so runner-owned resources
    /// (such as a sandboxed session `$TMPDIR`) outlive the originating turn while a background
    /// command is still running.
    fn background_keepalive(&self) -> Option<Box<dyn Send + 'static>> {
        None
    }

    /// Optional underlying stateless runner when this runner wraps session-scoped mutable state
    /// (such as [`PersistentShellRunner`]). Used by `post_edit_check` and `verify` sub-agents so
    /// background/parallel checks run from the workspace root without racing on session `cwd`/`env`.
    fn stateless_inner(&self) -> Option<Arc<dyn CommandRunner>> {
        None
    }

    /// Optional factory producing an equivalent runner scoped to an isolated git `worktree_root`.
    ///
    /// Defaults to `None` (fail closed) so external VM sandboxes and host-controlled terminal
    /// runners (e.g. ACP `terminal/*`) are never silently downgraded or bypassed to a local shell.
    fn for_worktree(&self, _worktree_root: &Path) -> Option<Arc<dyn CommandRunner>> {
        None
    }
}

/// Invokes `runner.build_command(command)` without stalling Tokio worker threads on multi-threaded
/// runtimes (important when `runner` is `SandboxedShellRunner`, which walks `$HOME`/workspace dirs).
pub(crate) fn build_command_blocking(
    runner: &(impl CommandRunner + ?Sized),
    command: &str,
) -> Result<std::process::Command, String> {
    if tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(|| runner.build_command(command))
    } else {
        runner.build_command(command)
    }
}

/// Pluggable provider for additional tools (e.g. MCP servers or user-defined custom tools).
pub trait ToolProvider: Send + Sync {
    /// OpenAI-format tool definitions exposed to the model.
    fn definitions(&self) -> Vec<Value>;
    /// Whether this provider owns `name`.
    fn handles(&self, name: &str) -> bool;
    /// Whether calling `name` requires interactive user approval under `policy`.
    fn needs_approval(&self, name: &str, policy: crate::engine::ApprovalPolicy) -> bool;
    /// Argument-aware variant of [`Self::needs_approval`] (e.g. for lazy `mcp_call` dispatch).
    fn needs_approval_for_args(
        &self,
        name: &str,
        _arguments: &str,
        policy: crate::engine::ApprovalPolicy,
    ) -> bool {
        self.needs_approval(name, policy)
    }
    /// Whether `name` is safe to automatically replay if interrupted mid-execution.
    /// Defaults to [`ReplayPolicy::Unsafe`] so side-effecting tools are never duplicated.
    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Unsafe
    }
    /// Argument-aware variant of [`Self::replay_policy`] (e.g. for lazy `mcp_call` dispatch).
    fn replay_policy_for_args(&self, name: &str, _arguments: &str) -> ReplayPolicy {
        self.replay_policy(name)
    }
    /// Plan-mode guard: returns the refusal for a call that may have side effects, or `None` when
    /// it is read-only. Plan mode keeps provider schemas listed (so Plan ↔ Build never changes the
    /// tool list) and refuses these calls before approval. Defaults to refusing every call that
    /// isn't [`ReplayPolicy::Safe`], so only known read-only tools run in Plan mode.
    fn plan_mode_refusal(&self, name: &str, arguments: &str) -> Option<String> {
        (self.replay_policy_for_args(name, arguments) != ReplayPolicy::Safe).then(|| {
            format!("Error: `{name}` is disabled in Plan mode; describe the intended call instead.")
        })
    }
    /// Executes the tool call and returns its output string.
    fn run(
        &self,
        name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>>;

    /// Executes the tool call with tamper-proof [`crate::approval::ApprovalOrigin`] provenance
    /// (`ExplicitUser` vs `SessionRule` vs `AutoPolicy`). Defaults to calling [`Self::run`].
    fn run_with_origin(
        &self,
        name: &str,
        arguments: &str,
        _origin: crate::approval::ApprovalOrigin,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        self.run(name, arguments, cancel, on_output)
    }

    /// Optional lightweight async hook invoked once at the start of a turn before building
    /// `tool_definitions()` (e.g. to retry transiently failed HTTP MCP servers automatically on
    /// later turns without requiring `/mcp reconnect`).
    fn prepare_turn(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async {})
    }
}

/// Registry of user-defined custom command tools declared in `config.toml` (`[[tools]]`).
pub struct CustomToolRegistry {
    tools: Vec<crate::config::CustomToolConfig>,
    runner: Arc<dyn CommandRunner>,
}

impl CustomToolRegistry {
    pub fn new(tools: Vec<crate::config::CustomToolConfig>, runner: Arc<dyn CommandRunner>) -> Self {
        let stateless = runner.stateless_inner().unwrap_or(runner);
        Self { tools, runner: stateless }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

impl ToolProvider for CustomToolRegistry {
    fn definitions(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                let params = t
                    .parameters
                    .clone()
                    .filter(|v| v.is_object())
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": params
                    }
                })
            })
            .collect()
    }

    fn handles(&self, name: &str) -> bool {
        self.tools.iter().any(|t| t.name == name)
    }

    fn needs_approval(&self, name: &str, policy: crate::engine::ApprovalPolicy) -> bool {
        let read_only = self
            .tools
            .iter()
            .find(|t| t.name == name)
            .is_some_and(|t| t.read_only);
        match policy {
            crate::engine::ApprovalPolicy::Never => false,
            crate::engine::ApprovalPolicy::Commands => !read_only,
            // Under `Everything`, even `read_only` custom shell tools require approval.
            crate::engine::ApprovalPolicy::Everything => true,
        }
    }

    fn replay_policy(&self, name: &str) -> ReplayPolicy {
        let read_only = self
            .tools
            .iter()
            .find(|t| t.name == name)
            .is_some_and(|t| t.read_only);
        if read_only {
            ReplayPolicy::Safe
        } else {
            ReplayPolicy::Unsafe
        }
    }

    /// Custom tools are shell commands, so Plan mode refuses them even when declared `read_only`
    /// (that flag is the config author's claim, not something Entropy can verify).
    fn plan_mode_refusal(&self, name: &str, _arguments: &str) -> Option<String> {
        Some(format!(
            "Error: custom tool `{name}` runs a shell command and is disabled in Plan mode; suggest the call instead."
        ))
    }

    fn run(
        &self,
        name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        let tool = self.tools.iter().find(|t| t.name == name).cloned();
        let name = name.to_string();
        let args_str = arguments.to_string();
        Box::pin(async move {
            let Some(tool) = tool else {
                return format!("Error: unknown custom tool `{name}`");
            };
            let trimmed = args_str.trim();
            let args_val: Value = if trimmed.is_empty() {
                json!({})
            } else {
                match crate::wire::parse_tool_args_object(trimmed) {
                    Some(v) => v,
                    None => {
                        return format!(
                            "Error: invalid JSON object arguments for custom tool `{name}`"
                        );
                    }
                }
            };
            let body = interpolate_custom_command(&tool.command, &args_val);
            let args_json = args_val.to_string();
            let timeout = Duration::from_secs(DEFAULT_TIMEOUT);
            let res = match build_command_blocking(self.runner.as_ref(), &body) {
                Ok(mut cmd) => {
                    cmd.env("ENTROPY_TOOL_ARGS", &args_json);
                    run_process_streaming(cmd, timeout, cancel, on_output).await
                }
                Err(_) => {
                    #[cfg(unix)]
                    {
                        let cmd = format!(
                            "export ENTROPY_TOOL_ARGS={}; {}",
                            shell_single_quote(&args_json),
                            body
                        );
                        self.runner.run_streaming(&cmd, timeout, cancel, on_output).await
                    }
                    #[cfg(not(unix))]
                    {
                        self.runner.run_streaming(&body, timeout, cancel, on_output).await
                    }
                }
            };
            match res {
                Ok(out) => clip(&out.format(), MAX_RESULT),
                Err(e) => format!("Error: {e}"),
            }
        })
    }
}

/// Single-pass shell-quote-aware `{{key}}` template substitution.
///
/// Tracks shell quote state so substituted values are never re-scanned for placeholders and
/// cannot execute `$(...)`, backticks, `$VAR`, or break out of surrounding quotes:
/// - Sole quoted tokens (`'{{key}}'` or `"{{key}}"`) are replaced with `shell_single_quote(&val)`.
/// - Placeholders inside single quotes (`'Changed {{key}}'`) escape embedded `'` as `'\''`.
/// - Placeholders inside double quotes (`"Edited {{key}}"`, `"--file={{key}}"`) close the double
///   quote, splice `shell_single_quote(&val)`, and reopen the double quote.
/// - Unquoted placeholders are replaced with `shell_single_quote(&val)`.
pub(crate) fn interpolate_shell_template<F>(template: &str, mut lookup: F) -> String
where
    F: FnMut(&str) -> Option<String>,
{
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum QuoteState {
        Outside,
        #[cfg_attr(windows, allow(dead_code))]
        SingleQuoted,
        #[cfg_attr(windows, allow(dead_code))]
        AnsiCQuoted,
        DoubleQuoted,
    }

    #[cfg(not(windows))]
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FrameKind {
        Root,
        CmdSubst { paren_depth: usize },
        Backtick { in_double_quote: bool },
        ParamSubst { in_double_quote: bool },
    }

    struct QuoteFrame {
        state: QuoteState,
        quote_open_out_idx: Option<usize>,
        #[cfg(not(windows))]
        dq_escaped: bool,
        #[cfg(not(windows))]
        kind: FrameKind,
    }

    let mut out = String::with_capacity(template.len());
    #[cfg_attr(windows, allow(clippy::useless_vec))]
    let mut frames = vec![QuoteFrame {
        state: QuoteState::Outside,
        quote_open_out_idx: None,
        #[cfg(not(windows))]
        dq_escaped: false,
        #[cfg(not(windows))]
        kind: FrameKind::Root,
    }];
    #[cfg_attr(windows, allow(unused_mut))]
    let mut escaped = false;
    let mut i = 0;

    while i < template.len() {
        if !escaped
            && template[i..].starts_with("{{")
            && let Some(close) = template[i + 2..].find("}}")
        {
            let key = &template[i + 2..i + 2 + close];
            if let Some(val) = lookup(key) {
                let end = i + 2 + close + 2;
                #[cfg(not(windows))]
                let backtick_levels: Vec<bool> = frames
                    .iter()
                    .rev()
                    .filter_map(|f| match f.kind {
                        FrameKind::Backtick { in_double_quote } => Some(in_double_quote),
                        _ => None,
                    })
                    .collect();
                let frame = frames.last_mut().unwrap();
                #[cfg(not(windows))]
                let in_dq_param_subst =
                    matches!(frame.kind, FrameKind::ParamSubst { in_double_quote: true });
                match frame.state {
                    QuoteState::Outside => {
                        #[cfg(not(windows))]
                        if in_dq_param_subst {
                            // Inside `"${VAR:-{{key}}}"`, single quotes are literal characters and
                            // `"` opens a nested double-quoted word rather than closing the outer
                            // quote. Escape shell-active characters directly and quote `}` as `"}"`
                            // so bash 3.2 (macOS `/bin/sh`) does not retain a literal `\}`.
                            let escaped_val = escape_for_dq_param_subst(&val, false);
                            out.push_str(&escape_for_backticks(&escaped_val, &backtick_levels));
                            i = end;
                            continue;
                        }
                        #[cfg(not(windows))]
                        if ends_with_unescaped_dollar(&out) {
                            out.push_str("\"\"");
                        }
                        #[cfg(not(windows))]
                        out.push_str(&escape_for_backticks(
                            &shell_single_quote(&val),
                            &backtick_levels,
                        ));
                        #[cfg(windows)]
                        out.push_str(&shell_single_quote(&val));
                        i = end;
                    }
                    QuoteState::SingleQuoted => {
                        let is_sole_token = frame
                            .quote_open_out_idx
                            .is_some_and(|idx| idx + 1 == out.len())
                            && template[end..].starts_with('\'');
                        if is_sole_token {
                            out.pop();
                            #[cfg(not(windows))]
                            out.push_str(&escape_for_backticks(
                                &shell_single_quote(&val),
                                &backtick_levels,
                            ));
                            #[cfg(windows)]
                            out.push_str(&shell_single_quote(&val));
                            frame.state = QuoteState::Outside;
                            frame.quote_open_out_idx = None;
                            i = end + 1;
                        } else {
                            #[cfg(windows)]
                            {
                                out.push_str(&shell_single_quote(&val));
                            }
                            #[cfg(not(windows))]
                            {
                                out.push_str(&escape_for_backticks(
                                    &val.replace('\'', "'\\''"),
                                    &backtick_levels,
                                ));
                            }
                            frame.quote_open_out_idx = None;
                            i = end;
                        }
                    }
                    QuoteState::AnsiCQuoted => {
                        // Inside bash/zsh `$'...'`, backslashes are escape characters, so plain
                        // `'\''` substitution can break out when `val` contains `\'` or ends with `\`.
                        let is_sole_token = frame
                            .quote_open_out_idx
                            .is_some_and(|idx| idx + 2 == out.len())
                            && template[end..].starts_with('\'');
                        if is_sole_token {
                            // Pop both `'` and `$` and emit a safe literal single-quoted value.
                            out.pop();
                            out.pop();
                            #[cfg(not(windows))]
                            if ends_with_unescaped_dollar(&out) {
                                out.push_str("\"\"");
                            }
                            #[cfg(not(windows))]
                            out.push_str(&escape_for_backticks(
                                &shell_single_quote(&val),
                                &backtick_levels,
                            ));
                            #[cfg(windows)]
                            out.push_str(&shell_single_quote(&val));
                            frame.state = QuoteState::Outside;
                            frame.quote_open_out_idx = None;
                            i = end + 1;
                        } else {
                            // Close `$'...'`, splice a safe single-quoted literal, and reopen `$'`.
                            out.push('\'');
                            #[cfg(not(windows))]
                            out.push_str(&escape_for_backticks(
                                &shell_single_quote(&val),
                                &backtick_levels,
                            ));
                            #[cfg(windows)]
                            out.push_str(&shell_single_quote(&val));
                            out.push_str("$'");
                            frame.quote_open_out_idx = None;
                            i = end;
                        }
                    }
                    QuoteState::DoubleQuoted => {
                        #[cfg(not(windows))]
                        if in_dq_param_subst {
                            // Inside nested double quotes `"${VAR:-"foo {{key}}"}"`, keep the
                            // double quotes intact and splice `"` as `"\""` so bash 3.2 (macOS
                            // `/bin/sh`) does not retain a literal `\"` (`}` is literal here).
                            let escaped_val = escape_for_dq_param_subst(&val, true);
                            out.push_str(&escape_for_backticks(&escaped_val, &backtick_levels));
                            frame.quote_open_out_idx = None;
                            i = end;
                            continue;
                        }
                        #[cfg(not(windows))]
                        let preceded_by_dollar = frame
                            .quote_open_out_idx
                            .is_some_and(|idx| ends_with_unescaped_dollar(&out[..idx]));
                        #[cfg(windows)]
                        let preceded_by_dollar = false;
                        #[cfg(not(windows))]
                        let (delim_len, close_delim) = if frame.dq_escaped {
                            (2usize, "\\\"")
                        } else {
                            (1usize, "\"")
                        };
                        #[cfg(windows)]
                        let (delim_len, close_delim) = (1usize, "\"");
                        let is_sole_token = !preceded_by_dollar
                            && frame
                                .quote_open_out_idx
                                .is_some_and(|idx| idx + delim_len == out.len())
                            && template[end..].starts_with(close_delim);
                        if is_sole_token {
                            for _ in 0..delim_len {
                                out.pop();
                            }
                            #[cfg(not(windows))]
                            out.push_str(&escape_for_backticks(
                                &shell_single_quote(&val),
                                &backtick_levels,
                            ));
                            #[cfg(windows)]
                            out.push_str(&shell_single_quote(&val));
                            frame.state = QuoteState::Outside;
                            #[cfg(not(windows))]
                            {
                                frame.dq_escaped = false;
                            }
                            frame.quote_open_out_idx = None;
                            i = end + delim_len;
                        } else {
                            #[cfg(windows)]
                            {
                                let mut inner = sanitize_windows_cmd_inner(&val);
                                if template[end..].trim_start_matches('\\').starts_with('"') {
                                    let trailing_bs =
                                        inner.bytes().rev().take_while(|&b| b == b'\\').count();
                                    for _ in 0..trailing_bs {
                                        inner.push('\\');
                                    }
                                }
                                out.push_str(&inner);
                            }
                            #[cfg(not(windows))]
                            {
                                out.push_str(close_delim);
                                out.push_str(&escape_for_backticks(
                                    &shell_single_quote(&val),
                                    &backtick_levels,
                                ));
                                out.push_str(close_delim);
                            }
                            frame.quote_open_out_idx = None;
                            i = end;
                        }
                    }
                }
                continue;
            }
        }

        let ch = template[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if escaped {
            out.push(ch);
            escaped = false;
            i += ch_len;
            continue;
        }
        let cur_state = frames.last().unwrap().state;
        match cur_state {
            QuoteState::Outside => {
                #[cfg(not(windows))]
                if ch == '\\' {
                    if matches!(
                        frames.last().unwrap().kind,
                        FrameKind::Backtick {
                            in_double_quote: true
                        }
                    ) && template[i + ch_len..].starts_with('"')
                    {
                        let trailing_bs = out.bytes().rev().take_while(|&b| b == b'\\').count();
                        if (trailing_bs / 2).is_multiple_of(2) {
                            let frame = frames.last_mut().unwrap();
                            frame.quote_open_out_idx = Some(out.len());
                            frame.state = QuoteState::DoubleQuoted;
                            frame.dq_escaped = true;
                            out.push_str("\\\"");
                            i += ch_len + 1;
                            continue;
                        }
                    }
                    escaped = true;
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '$' && template[i + ch_len..].starts_with('(') {
                    frames.push(QuoteFrame {
                        state: QuoteState::Outside,
                        quote_open_out_idx: None,
                        dq_escaped: false,
                        kind: FrameKind::CmdSubst { paren_depth: 0 },
                    });
                    out.push_str("$(");
                    i += ch_len + 1;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '$'
                    && template[i + ch_len..].starts_with('{')
                    && !template[i + ch_len..].starts_with("{{")
                {
                    let parent_in_dq = matches!(
                        frames.last().unwrap().kind,
                        FrameKind::ParamSubst { in_double_quote: true }
                    );
                    frames.push(QuoteFrame {
                        state: QuoteState::Outside,
                        quote_open_out_idx: None,
                        dq_escaped: false,
                        kind: FrameKind::ParamSubst {
                            in_double_quote: parent_in_dq,
                        },
                    });
                    out.push_str("${");
                    i += ch_len + 1;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '}' {
                    if matches!(frames.last().unwrap().kind, FrameKind::ParamSubst { .. })
                        && frames.len() > 1
                    {
                        frames.pop();
                    }
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '$' && template[i + ch_len..].starts_with('\'')
                    && !matches!(
                        frames.last().unwrap().kind,
                        FrameKind::ParamSubst { in_double_quote: true }
                    )
                {
                    let frame = frames.last_mut().unwrap();
                    frame.quote_open_out_idx = Some(out.len());
                    frame.state = QuoteState::AnsiCQuoted;
                    out.push_str("$'");
                    i += ch_len + 1;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '`' {
                    if matches!(frames.last().unwrap().kind, FrameKind::Backtick { .. })
                        && frames.len() > 1
                    {
                        frames.pop();
                    } else {
                        frames.push(QuoteFrame {
                            state: QuoteState::Outside,
                            quote_open_out_idx: None,
                            dq_escaped: false,
                            kind: FrameKind::Backtick {
                                in_double_quote: false,
                            },
                        });
                    }
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '(' {
                    if let FrameKind::CmdSubst { paren_depth } =
                        &mut frames.last_mut().unwrap().kind
                    {
                        *paren_depth += 1;
                    }
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == ')' {
                    let pop_frame = match &mut frames.last_mut().unwrap().kind {
                        FrameKind::CmdSubst { paren_depth } => {
                            if *paren_depth > 0 {
                                *paren_depth -= 1;
                                false
                            } else {
                                true
                            }
                        }
                        FrameKind::Root
                        | FrameKind::Backtick { .. }
                        | FrameKind::ParamSubst { .. } => false,
                    };
                    if pop_frame && frames.len() > 1 {
                        frames.pop();
                    }
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '\''
                    && !matches!(
                        frames.last().unwrap().kind,
                        FrameKind::ParamSubst { in_double_quote: true }
                    )
                {
                    let frame = frames.last_mut().unwrap();
                    frame.quote_open_out_idx = Some(out.len());
                    frame.state = QuoteState::SingleQuoted;
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                if ch == '"' {
                    let frame = frames.last_mut().unwrap();
                    frame.quote_open_out_idx = Some(out.len());
                    frame.state = QuoteState::DoubleQuoted;
                    #[cfg(not(windows))]
                    {
                        frame.dq_escaped = false;
                    }
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                out.push(ch);
            }
            QuoteState::SingleQuoted => {
                if ch == '\'' {
                    let frame = frames.last_mut().unwrap();
                    frame.state = QuoteState::Outside;
                    frame.quote_open_out_idx = None;
                }
                out.push(ch);
            }
            QuoteState::AnsiCQuoted => {
                #[cfg(not(windows))]
                if ch == '\\' {
                    escaped = true;
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                if ch == '\'' {
                    let frame = frames.last_mut().unwrap();
                    frame.state = QuoteState::Outside;
                    frame.quote_open_out_idx = None;
                }
                out.push(ch);
            }
            QuoteState::DoubleQuoted => {
                #[cfg(not(windows))]
                if ch == '\\' {
                    if frames.last().unwrap().dq_escaped && template[i + ch_len..].starts_with('"')
                    {
                        let trailing_bs = out.bytes().rev().take_while(|&b| b == b'\\').count();
                        if (trailing_bs / 2).is_multiple_of(2) {
                            let frame = frames.last_mut().unwrap();
                            frame.state = QuoteState::Outside;
                            frame.dq_escaped = false;
                            frame.quote_open_out_idx = None;
                        }
                        out.push_str("\\\"");
                        i += ch_len + 1;
                        continue;
                    }
                    escaped = true;
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '$' && template[i + ch_len..].starts_with('(') {
                    frames.last_mut().unwrap().quote_open_out_idx = None;
                    frames.push(QuoteFrame {
                        state: QuoteState::Outside,
                        quote_open_out_idx: None,
                        dq_escaped: false,
                        kind: FrameKind::CmdSubst { paren_depth: 0 },
                    });
                    out.push_str("$(");
                    i += ch_len + 1;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '$'
                    && template[i + ch_len..].starts_with('{')
                    && !template[i + ch_len..].starts_with("{{")
                {
                    frames.last_mut().unwrap().quote_open_out_idx = None;
                    frames.push(QuoteFrame {
                        state: QuoteState::Outside,
                        quote_open_out_idx: None,
                        dq_escaped: false,
                        kind: FrameKind::ParamSubst {
                            in_double_quote: true,
                        },
                    });
                    out.push_str("${");
                    i += ch_len + 1;
                    continue;
                }
                #[cfg(not(windows))]
                if ch == '`' {
                    frames.last_mut().unwrap().quote_open_out_idx = None;
                    frames.push(QuoteFrame {
                        state: QuoteState::Outside,
                        quote_open_out_idx: None,
                        dq_escaped: false,
                        kind: FrameKind::Backtick {
                            in_double_quote: true,
                        },
                    });
                    out.push(ch);
                    i += ch_len;
                    continue;
                }
                if ch == '"' {
                    let frame = frames.last_mut().unwrap();
                    #[cfg(not(windows))]
                    let close_bare = !frame.dq_escaped;
                    #[cfg(windows)]
                    let close_bare = true;
                    if close_bare {
                        frame.state = QuoteState::Outside;
                        frame.quote_open_out_idx = None;
                    }
                }
                out.push(ch);
            }
        }
        i += ch_len;
    }

    out
}

#[cfg(not(windows))]
fn escape_for_dq_param_subst(s: &str, in_nested_double_quote: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '$' | '`' => {
                out.push('\\');
                out.push(ch);
            }
            '"' => {
                if in_nested_double_quote {
                    // Close the nested double quote, emit `\"` in the outer `"${...}"` context,
                    // and reopen the nested double quote so bash 3.2 does not retain the `\`.
                    out.push_str("\"\\\"\"");
                } else {
                    out.push_str("\\\"");
                }
            }
            '}' if !in_nested_double_quote => {
                // Wrap `}` in nested double quotes instead of `\}` so bash 3.2 (macOS `/bin/sh`)
                // does not preserve a literal backslash before `}`.
                out.push_str("\"}\"");
            }
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(not(windows))]
fn escape_for_backticks(s: &str, levels: &[bool]) -> String {
    if levels.is_empty() {
        return s.to_string();
    }
    let mut cur = s.to_string();
    for &in_double_quote in levels {
        let mut next = String::with_capacity(cur.len());
        for ch in cur.chars() {
            if matches!(ch, '\\' | '`' | '$') || (in_double_quote && ch == '"') {
                next.push('\\');
            }
            next.push(ch);
        }
        cur = next;
    }
    cur
}

/// Single-pass `{{key}}` template substitution for custom tool commands.
fn interpolate_custom_command(template: &str, args: &Value) -> String {
    let Some(map) = args.as_object() else {
        return template.to_string();
    };
    interpolate_shell_template(template, |key| {
        map.get(key).map(|val| match val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
    })
}

#[cfg(not(windows))]
fn ends_with_unescaped_dollar(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.last() != Some(&b'$') {
        return false;
    }
    let backslashes = bytes[..bytes.len() - 1]
        .iter()
        .rev()
        .take_while(|&&b| b == b'\\')
        .count();
    backslashes % 2 == 0
}

#[cfg(windows)]
fn sanitize_windows_cmd_inner(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' | '\n' | '\0' => out.push(' '),
            '"' | '%' | '!' | '&' | '|' | '<' | '>' | '^' => out.push('_'),
            other => out.push(other),
        }
    }
    out
}

pub(crate) fn shell_single_quote(s: &str) -> String {
    #[cfg(windows)]
    {
        // Escape for `cmd.exe /S /C` and Win32 `CommandLineToArgvW`: wrap in double quotes so
        // spaces stay intact as one argv token, double any trailing backslashes so they do not
        // escape the closing `"`, and neutralize control chars, `%`/`!` env expansion, quotes,
        // and cmd/batch separators (`&`, `|`, `<`, `>`, `^`).
        let mut inner = sanitize_windows_cmd_inner(s);
        let trailing_bs = inner.bytes().rev().take_while(|&b| b == b'\\').count();
        for _ in 0..trailing_bs {
            inner.push('\\');
        }
        format!("\"{inner}\"")
    }
    #[cfg(not(windows))]
    {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Direct local shell [`CommandRunner`] for standalone CLI/TUI sessions (no OS sandbox wrapper).
pub struct LocalShellRunner {
    cwd: PathBuf,
    shell_program: String,
    shell_label: String,
    extra_stripped_env: Vec<String>,
}

impl LocalShellRunner {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        #[cfg(unix)]
        let (shell_program, shell_label) = {
            // Restrict to POSIX-compatible shells (`sh`, `bash`, `zsh`, `dash`, `ksh`, `ash`) so
            // non-POSIX user login shells like `fish` (where `\'` escapes inside single quotes)
            // cannot break POSIX quoting in hooks, custom tools, or `bash` commands.
            let is_posix_shell = |p: &str| {
                Path::new(p)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| {
                        matches!(name, "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash")
                    })
            };
            let prog = std::env::var("SHELL")
                .ok()
                .filter(|s| !s.trim().is_empty() && Path::new(s).is_file() && is_posix_shell(s))
                .unwrap_or_else(|| {
                    if Path::new("/bin/zsh").is_file() {
                        "/bin/zsh".to_string()
                    } else if Path::new("/bin/bash").is_file() {
                        "/bin/bash".to_string()
                    } else {
                        "/bin/sh".to_string()
                    }
                });
            let label = Path::new(&prog)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("sh")
                .to_string();
            (prog, label)
        };
        #[cfg(windows)]
        let (shell_program, shell_label) = ("cmd.exe".to_string(), "cmd".to_string());

        Self {
            cwd: cwd.into(),
            shell_program,
            shell_label,
            extra_stripped_env: Vec::new(),
        }
    }

    /// Configures additional environment variable names to strip from child shell processes
    /// alongside [`crate::secrets::PROVIDER_SECRET_ENV_VARS`].
    pub fn with_stripped_env(mut self, vars: impl IntoIterator<Item = String>) -> Self {
        for var in vars {
            let trimmed = var.trim();
            if !trimmed.is_empty() && !self.extra_stripped_env.iter().any(|v| v == trimmed) {
                self.extra_stripped_env.push(trimmed.to_string());
            }
        }
        self
    }

    pub fn shell_label(&self) -> &str {
        &self.shell_label
    }
}

impl CommandRunner for LocalShellRunner {
    fn shell_description(&self) -> &str {
        &self.shell_label
    }

    fn is_sandboxed(&self) -> bool {
        false
    }

    fn for_worktree(&self, worktree_root: &Path) -> Option<Arc<dyn CommandRunner>> {
        Some(Arc::new(
            LocalShellRunner::new(worktree_root)
                .with_stripped_env(self.extra_stripped_env.clone()),
        ))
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
        match self.build_command(command) {
            Ok(cmd) => Box::pin(run_process_streaming(cmd, timeout, cancel, on_output)),
            Err(e) => Box::pin(async move { Err(e) }),
        }
    }

    fn build_command(&self, command: &str) -> Result<std::process::Command, String> {
        let mut cmd = std::process::Command::new(&self.shell_program);
        #[cfg(unix)]
        cmd.args(["-c", command]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            // `/S /C "<cmd>"` strips only the outer quotes and passes `<cmd>` verbatim to `cmd.exe`
            // without CRT `\"` escaping mangling embedded double-quoted paths or redirections.
            cmd.args(["/S", "/C"]).raw_arg(format!("\"{command}\""));
        }
        cmd.current_dir(&self.cwd);
        // Strip terminal Program Resume Protocol token (OSC 7577) so child tools cannot forge it.
        cmd.env_remove("OSC7577_TOKEN");
        // Strip harness/provider API keys so child commands do not accidentally inherit or leak them.
        crate::secrets::strip_provider_env(&mut cmd, &self.extra_stripped_env);
        apply_noninteractive_env(&mut cmd);
        Ok(cmd)
    }
}

/// Session-scoped persistent shell wrapper over any [`CommandRunner`] (including OS sandboxes).
///
/// Preserves working directory (`cd`) and exported environment variables (`export FOO=bar`)
/// across sequential `bash` invocations without maintaining a fragile interactive PTY, keeping
/// per-command timeouts, streaming output, process-group cleanup, and OS sandboxing intact.
pub struct PersistentShellRunner {
    inner: Arc<dyn CommandRunner>,
    root_cwd: PathBuf,
    state: Arc<Mutex<PersistentShellState>>,
    shell_label: String,
    #[cfg(unix)]
    extra_stripped_env: Arc<Vec<String>>,
    #[cfg(unix)]
    private_temp_dir: PathBuf,
    #[cfg(unix)]
    seq: AtomicU64,
}

#[derive(Debug, Clone)]
struct PersistentShellState {
    cwd: PathBuf,
    env: std::collections::BTreeMap<String, String>,
}

#[cfg(unix)]
const MAX_PERSISTENT_ENV_VARS: usize = 64;
#[cfg(unix)]
const MAX_PERSISTENT_ENV_VALUE_BYTES: usize = 4_096;
#[cfg(unix)]
const MAX_PERSISTENT_STATE_FILE_BYTES: u64 = 256 << 10;

#[cfg(unix)]
type StateAbsorbContext = (
    PathBuf,
    bool,
    Option<PathBuf>,
    Arc<Mutex<PersistentShellState>>,
    Arc<Vec<String>>,
);

#[cfg(unix)]
struct StateFileGuard {
    path: PathBuf,
    absorb: Option<StateAbsorbContext>,
    absorb_enabled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(unix)]
impl StateFileGuard {
    fn new(
        path: PathBuf,
        root_cwd: PathBuf,
        sandboxed: bool,
        writable_temp: Option<PathBuf>,
        state: Arc<Mutex<PersistentShellState>>,
        extra_stripped_env: Arc<Vec<String>>,
    ) -> Self {
        Self {
            path,
            absorb: Some((root_cwd, sandboxed, writable_temp, state, extra_stripped_env)),
            // Start disarmed so cancelled, timed-out, dropped, or auto-backgrounded commands never
            // mutate live foreground cwd/env. Callers opt in only after foreground completion.
            absorb_enabled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn absorb_handle(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.absorb_enabled)
    }

    fn disarm(&mut self) {
        self.absorb_enabled
            .store(false, std::sync::atomic::Ordering::Release);
        self.absorb = None;
    }

    fn absorb_now(&mut self) {
        if !self.absorb_enabled.load(std::sync::atomic::Ordering::Acquire) {
            self.absorb = None;
            return;
        }
        if let Some((root_cwd, sandboxed, writable_temp, state, extra_stripped_env)) =
            self.absorb.take()
        {
            absorb_state_file_into(
                &self.path,
                &root_cwd,
                sandboxed,
                writable_temp.as_deref(),
                &state,
                &extra_stripped_env,
            );
        }
    }

    async fn finish_async(mut self, absorb: bool) {
        if absorb {
            self.absorb_enabled
                .store(true, std::sync::atomic::Ordering::Release);
        } else {
            self.disarm();
        }
        let _ = tokio::task::spawn_blocking(move || drop(self)).await;
    }
}

#[cfg(unix)]
impl Drop for StateFileGuard {
    fn drop(&mut self) {
        self.absorb_now();
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(unix)]
impl Drop for PersistentShellRunner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.private_temp_dir);
    }
}

impl PersistentShellRunner {
    pub fn new(inner: Arc<dyn CommandRunner>, root_cwd: impl Into<PathBuf>) -> Self {
        let raw_root = root_cwd.into();
        let root = std::fs::canonicalize(&raw_root).unwrap_or(raw_root);
        let base_desc = inner.shell_description();
        #[cfg(unix)]
        let shell_label = if let Some(stripped) = base_desc.strip_suffix(')') {
            format!("{stripped}, persistent cwd/env)")
        } else {
            format!("{base_desc} (persistent cwd/env)")
        };
        #[cfg(not(unix))]
        let shell_label = base_desc.to_string();

        #[cfg(unix)]
        let private_temp_dir = {
            let mut rand_bytes = [0u8; 8];
            if getrandom::fill(&mut rand_bytes).is_err() {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0u64, |d| d.as_nanos() as u64);
                rand_bytes = nanos.to_le_bytes();
            }
            std::env::temp_dir().join(format!(
                "entropy-pshell-{}-{}",
                std::process::id(),
                hex::encode(rand_bytes)
            ))
        };

        Self {
            inner,
            root_cwd: root.clone(),
            state: Arc::new(Mutex::new(PersistentShellState {
                cwd: root,
                env: std::collections::BTreeMap::new(),
            })),
            shell_label,
            #[cfg(unix)]
            extra_stripped_env: Arc::new(Vec::new()),
            #[cfg(unix)]
            private_temp_dir,
            #[cfg(unix)]
            seq: AtomicU64::new(1),
        }
    }

    /// Configures additional custom environment variable names (e.g., profile `api_key_env` /
    /// `bearer_token_env`) that must never be persisted across persistent shell turns.
    #[cfg_attr(not(unix), allow(unused_mut))]
    pub fn with_extra_stripped_env(mut self, vars: impl IntoIterator<Item = String>) -> Self {
        #[cfg(unix)]
        {
            let mut list: Vec<String> = self.extra_stripped_env.as_ref().clone();
            for var in vars {
                let trimmed = var.trim();
                if !trimmed.is_empty() && !list.iter().any(|v| v.eq_ignore_ascii_case(trimmed)) {
                    list.push(trimmed.to_string());
                }
            }
            self.extra_stripped_env = Arc::new(list);
        }
        #[cfg(not(unix))]
        let _ = vars;
        self
    }

    pub fn current_cwd(&self) -> PathBuf {
        self.state
            .lock()
            .map(|g| g.cwd.clone())
            .unwrap_or_else(|_| self.root_cwd.clone())
    }

    pub fn reset(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.cwd = self.root_cwd.clone();
            g.env.clear();
        }
    }

    #[cfg(unix)]
    async fn create_state_file_async(&self) -> Option<StateFileGuard> {
        let private_temp_dir = self.private_temp_dir.clone();
        let root_cwd = self.root_cwd.clone();
        let inner = Arc::clone(&self.inner);
        let state = Arc::clone(&self.state);
        let extra_stripped_env = Arc::clone(&self.extra_stripped_env);
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        tokio::task::spawn_blocking(move || {
            let _ = detect_env_nul_cmd();
            let sandboxed = inner.is_sandboxed();
            let writable_temp = inner.writable_temp_dir();
            create_state_file_blocking(
                private_temp_dir,
                root_cwd,
                sandboxed,
                writable_temp,
                state,
                extra_stripped_env,
                seq,
            )
        })
        .await
        .ok()
        .flatten()
    }

    #[cfg(unix)]
    fn prefix_with_state(&self, command: &str, script: &mut String) {
        let (cwd, env_vars) = {
            let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (g.cwd.clone(), g.env.clone())
        };
        script.push_str("cd ");
        script.push_str(&shell_single_quote(&cwd.to_string_lossy()));
        script.push_str(" 2>/dev/null || true\n");
        for (k, v) in &env_vars {
            if is_trackable_persistent_env(k, v, &self.extra_stripped_env) {
                script.push_str("export ");
                script.push_str(k);
                script.push('=');
                script.push_str(&shell_single_quote(v));
                script.push('\n');
            }
        }
        script.push_str(command);
    }

    #[cfg(unix)]
    fn wrap_command(&self, command: &str, state_file: &Path) -> String {
        let mut script = String::with_capacity(command.len() + 512);
        let sf = shell_single_quote(&state_file.to_string_lossy());
        script.push_str(
            "__entropy_ps_save() { __ec=$?; ( unset LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT \
             DYLD_INSERT_LIBRARIES DYLD_LIBRARY_PATH DYLD_FRAMEWORK_PATH; \
             printf '__ENTROPY_PWD__=%s\\0' \"$PWD\"; ",
        );
        if let Some(env_bin) = detect_env_nul_cmd() {
            script.push_str("if ");
            script.push_str(env_bin);
            script.push_str(
                " -0 2>/dev/null; then \
                 printf '__ENTROPY_ENV_OK__\\0'; \
                 elif /usr/bin/awk 'BEGIN{for(k in ENVIRON){v=ENVIRON[k];if(index(v,\"\\n\")==0&&index(v,\"\\r\")==0)printf \"%s=%s\\n\",k,v}}' 2>/dev/null; then \
                 printf '__ENTROPY_ENV_LINES_OK__\\n'; \
                 fi; ) >| ",
            );
        } else {
            script.push_str(
                "if /usr/bin/awk 'BEGIN{for(k in ENVIRON){v=ENVIRON[k];if(index(v,\"\\n\")==0&&index(v,\"\\r\")==0)printf \"%s=%s\\n\",k,v}}' 2>/dev/null; then \
                 printf '__ENTROPY_ENV_LINES_OK__\\n'; \
                 fi; ) >| ",
            );
        }
        script.push_str(&sf);
        script.push_str(" 2>/dev/null || true; exit $__ec; }\n");
        script.push_str("trap __entropy_ps_save EXIT\n");
        self.prefix_with_state(command, &mut script);
        script
    }

}

/// Probes once whether `env -0` is supported on this host and caches the working binary path
/// (or `None` on platforms like macOS where BSD `env` lacks `-0`), avoiding repeated failing forks
/// on every persistent shell invocation.
#[cfg(unix)]
fn detect_env_nul_cmd() -> Option<&'static str> {
    static ENV_NUL_CMD: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *ENV_NUL_CMD.get_or_init(|| {
        for bin in ["/usr/bin/env", "/bin/env", "env"] {
            if let Ok(status) = std::process::Command::new(bin)
                .arg("-0")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                && status.success()
            {
                return Some(bin);
            }
        }
        None
    })
}

#[cfg(unix)]
fn ensure_private_temp_dir_blocking(private_temp_dir: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _};
    let my_uid = unsafe { libc::geteuid() };
    match std::fs::symlink_metadata(private_temp_dir) {
        Ok(meta)
            if meta.is_dir() && !meta.file_type().is_symlink() && meta.uid() == my_uid => {}
        Ok(_) => return None,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            if let Err(err) = builder.create(private_temp_dir)
                && err.kind() != std::io::ErrorKind::AlreadyExists
            {
                return None;
            }
            let meta = std::fs::symlink_metadata(private_temp_dir).ok()?;
            if !meta.is_dir() || meta.file_type().is_symlink() || meta.uid() != my_uid {
                return None;
            }
        }
        Err(_) => return None,
    }
    std::fs::canonicalize(private_temp_dir).ok()
}

#[cfg(unix)]
fn create_state_file_blocking(
    private_temp_dir: PathBuf,
    root_cwd: PathBuf,
    sandboxed: bool,
    writable_temp: Option<PathBuf>,
    state: Arc<Mutex<PersistentShellState>>,
    extra_stripped_env: Arc<Vec<String>>,
    seq: u64,
) -> Option<StateFileGuard> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let base = writable_temp
        .clone()
        .or_else(|| ensure_private_temp_dir_blocking(&private_temp_dir))?;
    let mut rand_bytes = [0u8; 6];
    if getrandom::fill(&mut rand_bytes).is_err() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u64, |d| d.as_nanos() as u64);
        rand_bytes.copy_from_slice(&nanos.to_le_bytes()[..6]);
    }
    let path = base.join(format!(
        ".entropy-pshell-{}-{seq}-{}.state",
        std::process::id(),
        hex::encode(rand_bytes)
    ));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .ok()?;
    Some(StateFileGuard::new(
        path,
        root_cwd,
        sandboxed,
        writable_temp,
        state,
        extra_stripped_env,
    ))
}

#[cfg(unix)]
fn absorb_state_file_into(
    state_file: &Path,
    root_cwd: &Path,
    sandboxed: bool,
    writable_temp: Option<&Path>,
    state: &Arc<Mutex<PersistentShellState>>,
    extra_stripped_env: &[String],
) {
        use std::io::Read as _;
        use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};

        let file = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(state_file)
        {
            Ok(f) => f,
            Err(_) => return,
        };
        let Ok(meta) = file.metadata() else {
            return;
        };
        let my_uid = unsafe { libc::geteuid() };
        if !meta.is_file() || meta.uid() != my_uid {
            return;
        }

        let mut buf = Vec::new();
        if file
            .take(MAX_PERSISTENT_STATE_FILE_BYTES)
            .read_to_end(&mut buf)
            .is_err()
        {
            return;
        }
        let _ = std::fs::remove_file(state_file);

        let Some(first_nul) = buf.iter().position(|&b| b == 0) else {
            return;
        };
        let mut new_cwd: Option<PathBuf> = None;
        if let Ok(pwd_rec) = std::str::from_utf8(&buf[..first_nul])
            && let Some(pwd_str) = pwd_rec.strip_prefix("__ENTROPY_PWD__=")
            && !pwd_str.is_empty()
        {
            let candidate = PathBuf::from(pwd_str);
            if candidate.is_dir()
                && let Ok(canon) = std::fs::canonicalize(&candidate)
            {
                let allowed = canon.starts_with(root_cwd)
                    || (sandboxed && writable_temp.is_some_and(|t| canon.starts_with(t)));
                if allowed {
                    new_cwd = Some(canon);
                }
            }
        }

        let env_bytes = &buf[first_nul + 1..];
        let mut observed_env: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        let mut saw_env_ok = false;

        let mut record_entry = |text: &str| {
            if let Some((k, v)) = text.split_once('=')
                && is_trackable_persistent_env(k, v, extra_stripped_env)
            {
                let host_val = std::env::var(k).ok();
                if host_val.as_deref() != Some(v) && observed_env.len() < MAX_PERSISTENT_ENV_VARS {
                    observed_env.insert(k.to_string(), v.to_string());
                }
            }
        };

        if env_bytes.contains(&0) {
            for record in env_bytes.split(|&b| b == 0) {
                if record.is_empty() {
                    continue;
                }
                let Ok(text) = std::str::from_utf8(record) else {
                    continue;
                };
                if text == "__ENTROPY_ENV_OK__" {
                    saw_env_ok = true;
                    continue;
                }
                record_entry(text);
            }
        } else {
            for raw_line in env_bytes.split(|&b| b == b'\n') {
                let raw_line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
                if raw_line.is_empty() {
                    continue;
                }
                let Ok(line) = std::str::from_utf8(raw_line) else {
                    continue;
                };
                if line == "__ENTROPY_ENV_LINES_OK__" {
                    saw_env_ok = true;
                    continue;
                }
                record_entry(line);
            }
        }

        if let Ok(mut g) = state.lock() {
            if let Some(dir) = new_cwd {
                g.cwd = dir;
            }
            if saw_env_ok {
                g.env = observed_env;
            }
        }
}

#[cfg(unix)]
fn is_valid_posix_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(unix)]
fn is_trackable_persistent_env(key: &str, val: &str, extra_stripped_env: &[String]) -> bool {
    if !is_valid_posix_env_name(key) || val.len() > MAX_PERSISTENT_ENV_VALUE_BYTES {
        return false;
    }
    if val.contains('\0') || val.contains('\n') || val.contains('\r') {
        return false;
    }
    // Never persist provider/service credentials into shell command lines (`-c "export ..."`),
    // which would expose them via `ps` / `/proc/<pid>/cmdline` and re-inject stripped secrets.
    if crate::sandbox::is_sensitive_sandbox_env_var(key)
        || crate::secrets::PROVIDER_SECRET_ENV_VARS
            .iter()
            .any(|v| v.eq_ignore_ascii_case(key))
        || extra_stripped_env
            .iter()
            .any(|v| v.eq_ignore_ascii_case(key))
    {
        return false;
    }
    // Explicitly allow common harmless developer runtime/logging env vars while keeping loader,
    // compiler-override, credential, and PATH hijacking variables blocked below.
    if matches!(
        key,
        "RUST_LOG" | "RUST_BACKTRACE" | "NODE_ENV" | "VIRTUAL_ENV" | "PYTHONUNBUFFERED"
    ) {
        return true;
    }
    let upper = key.to_ascii_uppercase();
    if upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || upper.starts_with("BASH_")
        || upper.starts_with("ZSH_")
        || upper.starts_with("CARGO_")
        || upper.starts_with("RUSTC")
        || upper.starts_with("RUSTUP_")
        || upper.starts_with("RUST_")
        || upper.starts_with("GIT_")
        || upper.starts_with("PYTHON")
        || upper.starts_with("PYTEST_")
        || upper.starts_with("PIP_")
        || upper.starts_with("UV_")
        || upper.starts_with("CMAKE_")
        || upper.starts_with("PKG_CONFIG")
        || upper.starts_with("ENTROPY_")
        || upper.starts_with("GO")
        || upper.starts_with("NPM_CONFIG_")
        || upper.starts_with("PERL5")
        || upper.starts_with("PERL_")
        || upper.starts_with("RUBY")
        || upper.starts_with("NODE_")
        || upper.starts_with("SSL_")
        || upper.starts_with("AWS_")
        || upper.ends_with("_PROXY")
        || upper.ends_with("_CA_BUNDLE")
        || upper.starts_with("__")
    {
        return false;
    }
    !matches!(
        upper.as_str(),
        "PWD"
            | "OLDPWD"
            | "SHLVL"
            | "_"
            | "TMPDIR"
            | "TERM"
            | "OSC7577_TOKEN"
            | "RANDOM"
            | "SECONDS"
            | "LINENO"
            | "HOME"
            | "USER"
            | "LOGNAME"
            | "SHELL"
            | "PATH"
            | "ENV"
            | "KSH_ENV"
            | "FPATH"
            | "ZDOTDIR"
            | "NULLCMD"
            | "READNULLCMD"
            | "MODULE_PATH"
            | "XDG_CONFIG_HOME"
            | "XDG_DATA_HOME"
            | "GCONV_PATH"
            | "HOSTALIASES"
            | "LOCPATH"
            | "CDPATH"
            | "IFS"
            | "PROMPT_COMMAND"
            | "PS4"
            | "SHELLOPTS"
            | "BASHOPTS"
            | "GLOBIGNORE"
            | "SSH_AUTH_SOCK"
            | "DOCKER_HOST"
            | "DOCKER_CONFIG"
            | "GH_CONFIG_DIR"
            | "KUBECONFIG"
            | "GNUPGHOME"
            | "GPG_AGENT_INFO"
            | "DBUS_SESSION_BUS_ADDRESS"
            | "TMUX"
            | "SSH_ASKPASS"
            | "SUDO_ASKPASS"
            | "RIPGREP_CONFIG_PATH"
            | "PAGER"
            | "EDITOR"
            | "VISUAL"
            | "CC"
            | "CXX"
            | "AR"
            | "LD"
            | "AS"
            | "CFLAGS"
            | "CXXFLAGS"
            | "CPPFLAGS"
            | "LDFLAGS"
            | "RUSTFLAGS"
            | "RUSTDOCFLAGS"
            | "MAKEFLAGS"
            | "GNUMAKEFLAGS"
            | "JAVA_TOOL_OPTIONS"
            | "_JAVA_OPTIONS"
            | "JDK_JAVA_OPTIONS"
            | "MAVEN_OPTS"
            | "GRADLE_OPTS"
            | "PERLLIB"
            | "OPENSSL_CONF"
            | "CURL_HOME"
            | "WGETRC"
            | "NETRC"
            | "LESSOPEN"
            | "LESSCLOSE"
            | "MANPAGER"
            | "BROWSER"
            | "AWKPATH"
            | "DEBIAN_FRONTEND"
            | "CI"
            | "TMP"
            | "TEMP"
            | "DOTNET_STARTUP_HOOKS"
            | "CORECLR_PROFILER"
            | "CORECLR_ENABLE_PROFILING"
            | "PHP_INI_SCAN_DIR"
            | "PHPRC"
            | "LUA_PATH"
            | "LUA_CPATH"
            | "CLASSPATH"
            | "R_PROFILE_USER"
            | "EXINIT"
            | "VIMINIT"
            | "GEM_HOME"
            | "GEM_PATH"
            | "RSYNC_RSH"
            | "DOCKER_TLS_VERIFY"
            | "TAR_OPTIONS"
            | "GREP_OPTIONS"
    )
}

impl CommandRunner for PersistentShellRunner {
    fn shell_description(&self) -> &str {
        &self.shell_label
    }

    fn is_sandboxed(&self) -> bool {
        self.inner.is_sandboxed()
    }

    fn current_cwd(&self) -> Option<PathBuf> {
        Some(self.current_cwd())
    }

    fn writable_temp_dir(&self) -> Option<PathBuf> {
        self.inner.writable_temp_dir()
    }

    fn stateless_inner(&self) -> Option<Arc<dyn CommandRunner>> {
        Some(Arc::clone(&self.inner))
    }

    fn for_worktree(&self, worktree_root: &Path) -> Option<Arc<dyn CommandRunner>> {
        self.inner.for_worktree(worktree_root)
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
        #[cfg(unix)]
        {
            let command = command.to_string();
            Box::pin(async move {
                let Some(guard) = self.create_state_file_async().await else {
                    // Fail safe: if we cannot create a private 0600 state file, run without state persistence.
                    let mut wrapped = String::with_capacity(command.len() + 128);
                    self.prefix_with_state(&command, &mut wrapped);
                    return self
                        .inner
                        .run_streaming(&wrapped, timeout, cancel, on_output)
                        .await;
                };
                let wrapped = self.wrap_command(&command, &guard.path);
                let res = self
                    .inner
                    .run_streaming(&wrapped, timeout, cancel, on_output)
                    .await;
                guard.finish_async(res.is_ok()).await;
                res
            })
        }
        #[cfg(not(unix))]
        {
            self.inner.run_streaming(command, timeout, cancel, on_output)
        }
    }

    fn run_streaming_or_background_with_policy<'a>(
        &'a self,
        command: &'a str,
        timeout: Duration,
        idle_timeout: Duration,
        promote_on_timeout: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
        bg_manager: &'a BackgroundProcessManager,
    ) -> Pin<Box<dyn Future<Output = Result<ForegroundOutcome, String>> + Send + 'a>> {
        #[cfg(unix)]
        {
            Box::pin(async move {
                let Some(guard) = self.create_state_file_async().await else {
                    let mut wrapped = String::with_capacity(command.len() + 128);
                    self.prefix_with_state(command, &mut wrapped);
                    let cmd_res = build_command_blocking(self.inner.as_ref(), &wrapped);
                    let cmd_label = command.to_string();
                    return match cmd_res {
                        Ok(cmd) => {
                            let mut cleanup_guard = self.inner.background_keepalive();
                            run_process_or_background(
                                cmd,
                                cmd_label,
                                timeout,
                                idle_timeout,
                                promote_on_timeout,
                                cancel,
                                on_output,
                                bg_manager,
                                &mut cleanup_guard,
                                None,
                            )
                            .await
                        }
                        Err(_) => self
                            .inner
                            .run_streaming(&wrapped, timeout, cancel, on_output)
                            .await
                            .map(ForegroundOutcome::Completed),
                    };
                };
                let wrapped = self.wrap_command(command, &guard.path);
                let cmd_res = build_command_blocking(self.inner.as_ref(), &wrapped);
                let cmd_label = command.to_string();
                match cmd_res {
                    Ok(cmd) => {
                        let absorb_flag = guard.absorb_handle();
                        let inner_keepalive = self.inner.background_keepalive();
                        let mut cleanup_guard: Option<Box<dyn Send + 'static>> =
                            Some(Box::new((guard, inner_keepalive)));
                        let res = run_process_or_background(
                            cmd,
                            cmd_label,
                            timeout,
                            idle_timeout,
                            promote_on_timeout,
                            cancel,
                            on_output,
                            bg_manager,
                            &mut cleanup_guard,
                            Some(&absorb_flag),
                        )
                        .await;
                        if matches!(res, Ok(ForegroundOutcome::Completed(_)))
                            && cleanup_guard.is_some()
                        {
                            absorb_flag.store(true, std::sync::atomic::Ordering::Release);
                        } else {
                            absorb_flag.store(false, std::sync::atomic::Ordering::Release);
                        }
                        if let Some(remaining_guard) = cleanup_guard.take() {
                            let _ =
                                tokio::task::spawn_blocking(move || drop(remaining_guard)).await;
                        }
                        res
                    }
                    Err(_) => {
                        let res = self
                            .inner
                            .run_streaming(&wrapped, timeout, cancel, on_output)
                            .await
                            .map(ForegroundOutcome::Completed);
                        guard.finish_async(res.is_ok()).await;
                        res
                    }
                }
            })
        }
        #[cfg(not(unix))]
        {
            self.inner.run_streaming_or_background_with_policy(
                command,
                timeout,
                idle_timeout,
                promote_on_timeout,
                cancel,
                on_output,
                bg_manager,
            )
        }
    }

    fn background_keepalive(&self) -> Option<Box<dyn Send + 'static>> {
        self.inner.background_keepalive()
    }

    fn build_command(&self, command: &str) -> Result<std::process::Command, String> {
        #[cfg(unix)]
        {
            // Apply persisted `cwd`/`env` inside the inner shell script rather than on the outer
            // `std::process::Command` so OS sandbox wrappers (`bwrap`/`sandbox-exec`) never receive
            // persisted env vars on the host and `bwrap --chdir` cannot override the persisted cwd.
            let mut wrapped = String::with_capacity(command.len() + 128);
            self.prefix_with_state(command, &mut wrapped);
            self.inner.build_command(&wrapped)
        }
        #[cfg(not(unix))]
        {
            self.inner.build_command(command)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BgStopSignal {
    None,
    #[cfg(unix)]
    Terminate,
    Kill,
}

fn send_stop_signal(tx: &watch::Sender<BgStopSignal>, signal: BgStopSignal) {
    tx.send_if_modified(|cur| {
        if signal > *cur {
            *cur = signal;
            true
        } else {
            false
        }
    });
}

async fn wait_stop_signal(
    rx: &mut watch::Receiver<BgStopSignal>,
    handled: BgStopSignal,
) -> BgStopSignal {
    let cur = *rx.borrow();
    if cur > handled {
        return cur;
    }
    while rx.changed().await.is_ok() {
        let cur = *rx.borrow();
        if cur > handled {
            return cur;
        }
    }
    std::future::pending::<BgStopSignal>().await
}

struct GroupGuard(Option<u32>);

impl Drop for GroupGuard {
    fn drop(&mut self) {
        kill_process_group(self.0);
    }
}

struct BgProcessState {
    command: String,
    started_at: Instant,
    finished_at: Option<Instant>,
    output: VecDeque<u8>,
    total_bytes: usize,
    read_offset: usize,
    exit_summary: Option<String>,
    /// Set once the model has seen this job's exit status (via `bg=output|wait|stop|list`, the
    /// start report, or a one-shot completion notice), so it is never announced twice.
    exit_reported: bool,
}

/// Read-only point-in-time snapshot of a managed background shell process (for UI inspection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundProcessSnapshot {
    pub id: String,
    pub command: String,
    pub running: bool,
    pub elapsed_ms: u64,
    pub exit_summary: Option<String>,
    pub output_tail: String,
    pub total_bytes: usize,
}

struct BgEntry {
    state: Arc<Mutex<BgProcessState>>,
    stop_tx: watch::Sender<BgStopSignal>,
    exited_rx: watch::Receiver<bool>,
    /// Live OS process group ID (cleared to `0` the instant the monitor task reaps or kills the
    /// child, narrowing any synchronous `Drop` signal window).
    live_pid: Arc<std::sync::atomic::AtomicU32>,
}

#[derive(Default)]
struct BgTable {
    entries: HashMap<String, BgEntry>,
    order: VecDeque<String>,
    /// Slots reserved by in-flight spawns that have not yet inserted their entry into `entries`.
    reserved_slots: usize,
}

struct BgSlotReservation<'a> {
    manager: &'a BackgroundProcessManager,
    armed: bool,
}

impl Drop for BgSlotReservation<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut table = self.manager.table.lock().unwrap_or_else(|e| e.into_inner());
            table.reserved_slots = table.reserved_slots.saturating_sub(1);
        }
    }
}

/// Manages background shell processes started via `bash(background: true)` across turns,
/// retaining rolling output buffers and guaranteeing process-group cleanup on drop.
pub struct BackgroundProcessManager {
    next_id: AtomicU64,
    finished_epoch: Arc<AtomicU64>,
    /// `finished_epoch` value at the last [`Self::take_finished_notices`] scan (fast-path skip).
    notice_epoch: AtomicU64,
    table: Mutex<BgTable>,
    bg_promote_tx: watch::Sender<u64>,
}

impl Default for BackgroundProcessManager {
    fn default() -> Self {
        Self::new()
    }
}

const MAX_RUNNING_BG: usize = 16;
const MAX_RETAINED_BG: usize = 32;

impl BackgroundProcessManager {
    pub fn new() -> Self {
        let (bg_promote_tx, _) = watch::channel(0u64);
        Self {
            next_id: AtomicU64::new(0),
            finished_epoch: Arc::new(AtomicU64::new(0)),
            notice_epoch: AtomicU64::new(0),
            table: Mutex::new(BgTable::default()),
            bg_promote_tx,
        }
    }

    /// Monotonically increasing counter incremented each time a managed background process exits
    /// or is stopped, allowing callers to detect actual completions without false-positive refreshes.
    pub fn finished_epoch(&self) -> u64 {
        self.finished_epoch.load(Ordering::Acquire)
    }

    /// Returns one compact line per background job that exited since the model last saw its
    /// status (e.g. `[bg_3 exited 0: cargo test — bg=output:bg_3]`), marking each as reported.
    ///
    /// Costs a single atomic load when no job finished since the previous scan, so callers can
    /// invoke it after every tool call.
    pub fn take_finished_notices(&self) -> Vec<String> {
        let epoch = self.finished_epoch();
        if self.notice_epoch.swap(epoch, Ordering::AcqRel) == epoch {
            return Vec::new();
        }
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let mut notices = Vec::new();
        for id in &table.order {
            let Some(entry) = table.entries.get(id) else {
                continue;
            };
            let mut g = entry.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.exit_reported {
                continue;
            }
            let Some(summary) = g.exit_summary.as_deref() else {
                continue;
            };
            let status = match summary.strip_prefix("exit code ") {
                Some(code) => format!("exited {code}"),
                None => summary.to_string(),
            };
            let first_line = g.command.trim().lines().next().unwrap_or_default();
            let mut cmd: String = first_line.chars().take(60).collect();
            if cmd.len() < g.command.trim().len() {
                cmd.push('…');
            }
            notices.push(format!("[{id} {status}: {cmd} — bg=output:{id}]"));
            g.exit_reported = true;
        }
        notices
    }

    /// Signals any active foreground `bash` command managed by this session to migrate immediately
    /// into the background without killing it so the agent & user can continue talking right away.
    pub fn request_background_foreground(&self) {
        self.bg_promote_tx.send_modify(|n| *n = n.wrapping_add(1));
    }

    /// Subscribes to user-triggered foreground-to-background migration requests.
    pub fn subscribe_background_request(&self) -> watch::Receiver<u64> {
        self.bg_promote_tx.subscribe()
    }

    /// Returns `true` if `id` has exited or is no longer tracked by this manager.
    pub fn is_finished(&self, id: &str) -> bool {
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        table
            .entries
            .get(id)
            .and_then(|e| e.state.lock().ok())
            .is_none_or(|g| g.exit_summary.is_some())
    }

    /// Returns a watch receiver that flips to `true` when background job `id` exits.
    pub fn subscribe_exit(&self, id: &str) -> Option<watch::Receiver<bool>> {
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        table.entries.get(id).map(|e| e.exited_rx.clone())
    }

    /// Atomically reserves a slot for another concurrent background process and evicts oldest
    /// exited entries above `MAX_RETAINED_BG`.
    fn reserve_slot(&self) -> Result<BgSlotReservation<'_>, String> {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let running = table
            .entries
            .values()
            .filter(|e| e.state.lock().map(|g| g.exit_summary.is_none()).unwrap_or(false))
            .count()
            + table.reserved_slots;
        if running >= MAX_RUNNING_BG {
            return Err(format!(
                "too many running background processes (max {MAX_RUNNING_BG}); stop one with `bash(bg=\"stop:<id>\")` first"
            ));
        }
        while table.order.len() + table.reserved_slots >= MAX_RETAINED_BG {
            let Some(pos) = table.order.iter().position(|id| {
                table
                    .entries
                    .get(id)
                    .and_then(|e| e.state.lock().ok())
                    .is_some_and(|g| g.exit_summary.is_some())
            }) else {
                break;
            };
            if let Some(evicted) = table.order.remove(pos) {
                table.entries.remove(&evicted);
            }
        }
        table.reserved_slots += 1;
        Ok(BgSlotReservation {
            manager: self,
            armed: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn register_and_monitor(
        &self,
        mut slot: BgSlotReservation<'_>,
        command: String,
        child: tokio::process::Child,
        mut stdout: tokio::process::ChildStdout,
        mut stderr: tokio::process::ChildStderr,
        mut out_done: bool,
        mut err_done: bool,
        initial_output: Vec<u8>,
        total_bytes: usize,
        read_offset: usize,
        started_at: Instant,
        cleanup_guard: Option<Box<dyn Send + 'static>>,
    ) -> (String, Option<u32>, Arc<Mutex<BgProcessState>>) {
        let pid = child.id();
        let id = format!("bg_{}", self.next_id.fetch_add(1, Ordering::Relaxed) + 1);
        let mut output = VecDeque::new();
        push_ring_bytes(&mut output, &initial_output, BG_OUTPUT_CAP);

        let state = Arc::new(Mutex::new(BgProcessState {
            command,
            started_at,
            finished_at: None,
            output,
            total_bytes,
            read_offset,
            exit_summary: None,
            exit_reported: false,
        }));
        let (stop_tx, mut stop_rx) = watch::channel(BgStopSignal::None);
        let (exited_tx, exited_rx) = watch::channel(false);
        let live_pid = Arc::new(std::sync::atomic::AtomicU32::new(pid.unwrap_or(0)));

        {
            let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            slot.armed = false;
            table.reserved_slots = table.reserved_slots.saturating_sub(1);
            table.entries.insert(
                id.clone(),
                BgEntry {
                    state: state.clone(),
                    stop_tx,
                    exited_rx,
                    live_pid: live_pid.clone(),
                },
            );
            table.order.push_back(id.clone());
        }

        let state_task = state.clone();
        let finished_epoch = self.finished_epoch.clone();
        tokio::spawn(async move {
            let mut cleanup_guard = cleanup_guard;
            // Declare `group_guard` AFTER `child` so task cancellation/drop runs
            // `GroupGuard::drop` (killing `-pgid`) before `child` is dropped and reaped.
            let mut child = child;
            let mut group_guard = GroupGuard(pid);
            let mut out_buf = vec![0u8; 4096];
            let mut err_buf = vec![0u8; 4096];

            let push_bytes = |st: &Arc<Mutex<BgProcessState>>, bytes: &[u8]| {
                let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
                g.total_bytes = g.total_bytes.saturating_add(bytes.len());
                push_ring_bytes(&mut g.output, bytes, BG_OUTPUT_CAP);
            };

            let mut handled_stop = BgStopSignal::None;
            let mut stopped_early = false;
            loop {
                if out_done && err_done {
                    break;
                }
                tokio::select! {
                    res = stdout.read(&mut out_buf), if !out_done => match res {
                        Ok(0) | Err(_) => out_done = true,
                        Ok(n) => push_bytes(&state_task, &out_buf[..n]),
                    },
                    res = stderr.read(&mut err_buf), if !err_done => match res {
                        Ok(0) | Err(_) => err_done = true,
                        Ok(n) => push_bytes(&state_task, &err_buf[..n]),
                    },
                    sig = wait_stop_signal(&mut stop_rx, handled_stop) => {
                        handled_stop = sig;
                        match sig {
                            BgStopSignal::None => {}
                            #[cfg(unix)]
                            BgStopSignal::Terminate => {
                                terminate_process_group(group_guard.0);
                            }
                            BgStopSignal::Kill => {
                                live_pid.store(0, Ordering::Release);
                                kill_process_group_async(group_guard.0.take()).await;
                                let _ = child.start_kill();
                                stopped_early = true;
                                break;
                            }
                        }
                    }
                }
            }

            let summary = if stopped_early {
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                "stopped".to_string()
            } else {
                // Exclusively own `child` and `group_guard` so `child.wait()` is fully
                // event-driven (zero polling) and `group_guard` is disarmed the instant the child
                // is reaped — eliminating any PID-recycling race.
                let mut kill_requested = false;
                let mut exit_result = None;
                {
                    let wait_fut = child.wait();
                    tokio::pin!(wait_fut);
                    loop {
                        tokio::select! {
                            res = &mut wait_fut => {
                                live_pid.store(0, Ordering::Release);
                                group_guard.0 = None;
                                exit_result = Some(res);
                                break;
                            }
                            sig = wait_stop_signal(&mut stop_rx, handled_stop) => {
                                handled_stop = sig;
                                match sig {
                                    BgStopSignal::None => {}
                                    #[cfg(unix)]
                                    BgStopSignal::Terminate => {
                                        terminate_process_group(group_guard.0);
                                    }
                                    BgStopSignal::Kill => {
                                        kill_requested = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(res) = exit_result {
                    match res {
                        Ok(status) => status
                            .code()
                            .map_or("killed by a signal".into(), |c| format!("exit code {c}")),
                        Err(e) => format!("unknown exit ({e})"),
                    }
                } else if kill_requested {
                    live_pid.store(0, Ordering::Release);
                    kill_process_group_async(group_guard.0.take()).await;
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                    "stopped".to_string()
                } else {
                    live_pid.store(0, Ordering::Release);
                    "stopped".to_string()
                }
            };
            {
                let mut g = state_task.lock().unwrap_or_else(|e| e.into_inner());
                if g.exit_summary.is_none() {
                    g.exit_summary = Some(summary);
                    g.finished_at = Some(Instant::now());
                }
            }
            finished_epoch.fetch_add(1, Ordering::Release);
            let _ = exited_tx.send(true);
            if let Some(guard) = cleanup_guard.take() {
                let _ = tokio::task::spawn_blocking(move || drop(guard)).await;
            }
        });

        (id, pid, state)
    }

    /// Spawns `command` in the background using `runner.build_command`, waits briefly to catch
    /// immediate output or startup errors, and returns a concise status report with handle ID.
    pub async fn start(
        &self,
        runner: &dyn CommandRunner,
        command: &str,
    ) -> Result<String, String> {
        self.start_with_id(runner, command)
            .await
            .map(|(_, msg)| msg)
    }

    pub(crate) async fn start_with_id(
        &self,
        runner: &dyn CommandRunner,
        command: &str,
    ) -> Result<(String, String), String> {
        let (_tx, cancel) = tokio::sync::watch::channel(false);
        self.start_with_id_cancellable(runner, command, cancel)
            .await
    }

    pub(crate) async fn start_with_id_cancellable(
        &self,
        runner: &dyn CommandRunner,
        command: &str,
        mut cancel: tokio::sync::watch::Receiver<bool>,
    ) -> Result<(String, String), String> {
        if *cancel.borrow() {
            return Err("command cancelled.".into());
        }
        let slot = self.reserve_slot()?;

        let mut std_cmd = build_command_blocking(runner, command)?;
        apply_noninteractive_env(&mut std_cmd);
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut std_cmd, 0);

        let mut tokio_cmd = tokio::process::Command::from(std_cmd);
        tokio_cmd
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = spawn_tokio_command(&mut tokio_cmd)
            .map_err(|e| format!("couldn't start background command: {e}"))?;

        let stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        let (id, pid, state) = self.register_and_monitor(
            slot,
            command.to_string(),
            child,
            stdout,
            stderr,
            false,
            false,
            Vec::new(),
            0,
            0,
            Instant::now(),
            runner.background_keepalive(),
        );

        tokio::select! {
            biased;
            _ = crate::wait_cancelled(&mut cancel) => {
                let _ = self.stop(&id).await;
                return Err("command cancelled.".into());
            }
            _ = tokio::time::sleep(BG_STARTUP_SETTLE) => {}
        }

        let (status_line, bytes) = {
            let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
            let status = match &g.exit_summary {
                Some(s) => format!("exited ({s})"),
                None => "running".to_string(),
            };
            g.exit_reported |= g.exit_summary.is_some();
            let bytes: Vec<u8> = g.output.iter().copied().collect();
            g.read_offset = g.total_bytes;
            (status, bytes)
        };
        let raw_text = String::from_utf8_lossy(&bytes);
        let initial_out = super::compact_output::compact_command_output(&raw_text)
            .trim()
            .to_string();

        let pid_note = pid.map_or(String::new(), |p| format!("pid {p}, "));
        let mut msg = format!(
            "Background process `{id}` ({pid_note}status: {status_line}).\n\
             Inspect logs with `bash(bg=\"output:{id}\")`, stop with `bash(bg=\"stop:{id}\")`, or list with `bash(bg=\"list\")`."
        );
        if !initial_out.is_empty() {
            msg.push_str("\n\nInitial output:\n");
            msg.push_str(&clip(&initial_out, 4_000));
        }
        Ok((id, msg))
    }

    /// Reads new output (or recent tail when nothing new arrived) and status of background job `id`.
    pub fn output(&self, id: &str) -> Result<String, String> {
        let state = {
            let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            table
                .entries
                .get(id)
                .map(|e| e.state.clone())
                .ok_or_else(|| format!("no background process `{id}` (use `bash(bg=\"list\")`)"))?
        };
        let (status, had_new, bytes, trim_prefix) = {
            let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
            let status = match &g.exit_summary {
                Some(s) => format!("exited ({s})"),
                None => format!("running, {}s", g.started_at.elapsed().as_secs()),
            };
            g.exit_reported |= g.exit_summary.is_some();
            let buf_start = g.total_bytes.saturating_sub(g.output.len());
            let new_bytes: Vec<u8> = if g.read_offset < g.total_bytes {
                let skip = g.read_offset.saturating_sub(buf_start).min(g.output.len());
                g.output.iter().skip(skip).copied().collect()
            } else {
                Vec::new()
            };
            let had_new = !new_bytes.is_empty();
            g.read_offset = g.total_bytes;

            if had_new {
                let trim_prefix = g.total_bytes > g.output.len();
                (status, true, new_bytes, trim_prefix)
            } else {
                let skip = g.output.len().saturating_sub(4_000);
                let tail: Vec<u8> = g.output.iter().skip(skip).copied().collect();
                let trim_prefix = skip > 0 || g.total_bytes > g.output.len();
                (status, false, tail, trim_prefix)
            }
        };

        let start = if trim_prefix {
            trim_utf8_continuation_prefix(&bytes)
        } else {
            0
        };
        let text = super::compact_command_output(&String::from_utf8_lossy(&bytes[start..]))
            .trim_end()
            .to_string();

        if text.is_empty() {
            Ok(format!("[{id} — {status}]\n(no output yet)"))
        } else if had_new {
            Ok(format!("[{id} — {status} (new output)]\n{text}"))
        } else {
            Ok(format!("[{id} — {status} (no new output; recent tail)]\n{text}"))
        }
    }

    /// Waits up to `timeout` for background process `id` to finish (or until cancelled) and returns
    /// its status + compacted output, avoiding repeated polling loops.
    pub async fn wait(
        &self,
        id: &str,
        timeout: Duration,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<String, String> {
        let mut exited_rx = {
            let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            table
                .entries
                .get(id)
                .map(|e| e.exited_rx.clone())
                .ok_or_else(|| format!("no background process `{id}` (use `bash(bg=\"list\")`)"))?
        };
        if !*exited_rx.borrow() {
            tokio::select! {
                _ = exited_rx.wait_for(|&done| done) => {}
                _ = tokio::time::sleep(timeout) => {}
                _ = wait_cancelled(&mut cancel) => {}
            }
        }
        self.output(id)
    }

    /// Terminates background process `id` (sending `SIGTERM` briefly before `SIGKILL` on Unix) and
    /// awaits process reap before returning its trailing compacted output.
    pub async fn stop(&self, id: &str) -> Result<String, String> {
        let (state, stop_tx, mut exited_rx) = {
            let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            let entry = table
                .entries
                .get(id)
                .ok_or_else(|| format!("no background process `{id}` (use `bash(bg=\"list\")`)"))?;
            (
                entry.state.clone(),
                entry.stop_tx.clone(),
                entry.exited_rx.clone(),
            )
        };

        // Give the process group a short grace window to handle SIGTERM cleanly before SIGKILL.
        #[cfg(unix)]
        if !*exited_rx.borrow() {
            send_stop_signal(&stop_tx, BgStopSignal::Terminate);
            let _ = tokio::time::timeout(
                Duration::from_millis(200),
                exited_rx.wait_for(|&done| done),
            )
            .await;
        }

        if !*exited_rx.borrow() {
            send_stop_signal(&stop_tx, BgStopSignal::Kill);
            // Wait for the monitor task to observe the OS reap (bounded so an unkillable
            // kernel D-state process never hangs teardown indefinitely).
            let _ = tokio::time::timeout(
                Duration::from_millis(500),
                exited_rx.wait_for(|&done| done),
            )
            .await;
        }

        let (summary, tail, trim_prefix) = {
            let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
            if g.exit_summary.is_none() {
                g.exit_summary = Some("stopped".into());
                g.finished_at = Some(Instant::now());
            }
            let summary = g.exit_summary.clone().unwrap_or_else(|| "stopped".into());
            g.exit_reported = true;
            let skip = g.output.len().saturating_sub(4_000);
            let tail: Vec<u8> = g.output.iter().skip(skip).copied().collect();
            let trim_prefix = skip > 0 || g.total_bytes > g.output.len();
            (summary, tail, trim_prefix)
        };
        let start = if trim_prefix {
            trim_utf8_continuation_prefix(&tail)
        } else {
            0
        };
        let text = super::compact_command_output(&String::from_utf8_lossy(&tail[start..]))
            .trim_end()
            .to_string();
        if text.is_empty() {
            Ok(format!("Stopped `{id}` ({summary})."))
        } else {
            Ok(format!("Stopped `{id}` ({summary}).\n\nTrailing output:\n{text}"))
        }
    }

    /// Returns `true` if at least one managed background process is currently running.
    pub fn has_running(&self) -> bool {
        let Ok(table) = self.table.lock() else {
            return false;
        };
        table.entries.values().any(|entry| {
            entry
                .state
                .lock()
                .map(|g| g.exit_summary.is_none())
                .unwrap_or(false)
        })
    }

    /// Returns point-in-time snapshots of all tracked background processes (oldest-to-newest
    /// creation order), capturing up to `max_tail_bytes` of each process's rolling output buffer.
    pub fn snapshots(&self, max_tail_bytes: usize) -> Vec<BackgroundProcessSnapshot> {
        self.snapshots_filtered(max_tail_bytes, false)
    }

    /// Returns point-in-time snapshots of only currently running background processes, avoiding
    /// output-tail cloning and ANSI cleaning for already-exited jobs on hot UI render ticks.
    pub fn running_snapshots(&self, max_tail_bytes: usize) -> Vec<BackgroundProcessSnapshot> {
        self.snapshots_filtered(max_tail_bytes, true)
    }

    fn snapshots_filtered(
        &self,
        max_tail_bytes: usize,
        running_only: bool,
    ) -> Vec<BackgroundProcessSnapshot> {
        let entries: Vec<(String, Arc<Mutex<BgProcessState>>)> = {
            let Ok(table) = self.table.lock() else {
                return Vec::new();
            };
            table
                .order
                .iter()
                .filter_map(|id| {
                    table
                        .entries
                        .get(id)
                        .map(|e| (id.clone(), e.state.clone()))
                })
                .collect()
        };
        let mut out = Vec::with_capacity(entries.len());
        for (id, state) in entries {
            let g = state.lock().unwrap_or_else(|e| e.into_inner());
            let running = g.exit_summary.is_none();
            if running_only && !running {
                continue;
            }
            let elapsed_ms = g
                .finished_at
                .map(|end| end.saturating_duration_since(g.started_at))
                .unwrap_or_else(|| g.started_at.elapsed())
                .as_millis() as u64;
            let output_tail = if max_tail_bytes == 0 || g.output.is_empty() {
                String::new()
            } else {
                let skip = g.output.len().saturating_sub(max_tail_bytes);
                let tail: Vec<u8> = g.output.iter().skip(skip).copied().collect();
                let trim_prefix = skip > 0 || g.total_bytes > g.output.len();
                let start = if trim_prefix {
                    trim_utf8_continuation_prefix(&tail)
                } else {
                    0
                };
                super::clean_ansi_and_cr(&String::from_utf8_lossy(&tail[start..]))
            };
            out.push(BackgroundProcessSnapshot {
                id,
                command: g.command.clone(),
                running,
                elapsed_ms,
                exit_summary: g.exit_summary.clone(),
                output_tail,
                total_bytes: g.total_bytes,
            });
        }
        out
    }

    /// Returns a cheap monotonic byte counter for `id`'s output buffer without copying bytes,
    /// allowing UI overlays to check cache freshness in O(1) before fetching tail text.
    pub fn output_epoch_for(&self, id: &str) -> Option<usize> {
        let state = {
            let table = self.table.lock().ok()?;
            table.entries.get(id)?.state.clone()
        };
        let g = state.lock().unwrap_or_else(|e| e.into_inner());
        Some(g.total_bytes)
    }

    /// Returns up to `max_tail_bytes` of cleaned tail output for a single background job `id`
    /// without cloning output buffers from other tracked jobs.
    pub fn output_tail_for(&self, id: &str, max_tail_bytes: usize) -> Option<String> {
        let state = {
            let table = self.table.lock().ok()?;
            table.entries.get(id)?.state.clone()
        };
        let g = state.lock().unwrap_or_else(|e| e.into_inner());
        if max_tail_bytes == 0 || g.output.is_empty() {
            return Some(String::new());
        }
        let skip = g.output.len().saturating_sub(max_tail_bytes);
        let tail: Vec<u8> = g.output.iter().skip(skip).copied().collect();
        let trim_prefix = skip > 0 || g.total_bytes > g.output.len();
        let start = if trim_prefix {
            trim_utf8_continuation_prefix(&tail)
        } else {
            0
        };
        Some(super::clean_ansi_and_cr(&String::from_utf8_lossy(
            &tail[start..],
        )))
    }

    /// Lists all tracked background processes and their current status.
    pub fn list(&self) -> String {
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if table.order.is_empty() {
            return "No background processes.".into();
        }
        let mut out = String::new();
        for id in &table.order {
            if let Some(entry) = table.entries.get(id) {
                let mut g = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                g.exit_reported |= g.exit_summary.is_some();
                let status = match &g.exit_summary {
                    Some(s) => format!("exited: {s}"),
                    None => format!("running, {}s", g.started_at.elapsed().as_secs()),
                };
                let cmd_short: String = g.command.chars().take(80).collect();
                out.push_str(&format!("{id} [{status}] {cmd_short}\n"));
            }
        }
        out
    }

    /// Stops all running background processes (called automatically on [`Drop`]).
    /// Uses `live_pid` cleared upon reap so synchronous fallback signaling avoids already-reaped
    /// PIDs, then sends `BgStopSignal::Kill` to every monitor task for full escalation and reaping.
    pub fn stop_all(&self) {
        let targets: Vec<(watch::Sender<BgStopSignal>, Option<u32>)> = {
            let Ok(table) = self.table.lock() else {
                return;
            };
            table
                .entries
                .values()
                .map(|e| {
                    let pid = e.live_pid.load(Ordering::Acquire);
                    (e.stop_tx.clone(), (pid != 0).then_some(pid))
                })
                .collect()
        };
        for (stop_tx, pid) in targets {
            #[cfg(unix)]
            terminate_process_group(pid);
            #[cfg(not(unix))]
            let _ = pid;
            send_stop_signal(&stop_tx, BgStopSignal::Kill);
        }
    }

    /// Sends `BgStopSignal::Kill` to all active background monitor tasks (so each task escalates
    /// SIGTERM->SIGKILL on Unix or `taskkill /T /F` on Windows without PID-recycling races) and
    /// awaits their exit up to `timeout`.
    pub async fn stop_all_and_wait(&self, timeout: Duration) {
        let targets: Vec<(watch::Sender<BgStopSignal>, watch::Receiver<bool>)> = {
            let Ok(table) = self.table.lock() else {
                return;
            };
            table
                .entries
                .values()
                .filter(|e| !*e.exited_rx.borrow())
                .map(|e| (e.stop_tx.clone(), e.exited_rx.clone()))
                .collect()
        };
        if targets.is_empty() {
            return;
        }
        let mut waiters = Vec::with_capacity(targets.len());
        for (stop_tx, mut exited_rx) in targets {
            send_stop_signal(&stop_tx, BgStopSignal::Kill);
            waiters.push(async move {
                while !*exited_rx.borrow() {
                    if exited_rx.changed().await.is_err() {
                        break;
                    }
                }
            });
        }
        let _ = tokio::time::timeout(timeout, futures_util::future::join_all(waiters)).await;
    }
}

impl Drop for BackgroundProcessManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

#[cfg(unix)]
fn terminate_process_group(pid: Option<u32>) {
    if let Some(pid) = pid
        && let Ok(raw) = i32::try_from(pid)
        && raw > 0
    {
        unsafe {
            libc::kill(-raw, libc::SIGTERM);
        }
    }
}

#[cfg(unix)]
pub(crate) fn child_has_exited_unreaped(pid: Option<u32>) -> bool {
    let Some(pid) = pid else {
        return false;
    };
    let id = libc::id_t::from(pid);
    if id == 0 {
        return false;
    }
    loop {
        let mut siginfo: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `waitid(P_PID, id, ..., WEXITED | WNOHANG | WNOWAIT)` probes whether our direct
        // child `pid` has exited without reaping it, keeping its PID pinned as a zombie so any
        // subsequent `kill(-pgid, SIGKILL)` can never target an OS-recycled PID.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                id,
                &mut siginfo,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            return siginfo.si_signo == libc::SIGCHLD;
        }
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    }
}

/// Terminates the process group (Unix) or process tree (Windows) rooted at `pid`.
pub fn kill_process_group(pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(pid) = pid
        && pid > 0
        && let Ok(pgid) = libc::pid_t::try_from(pid)
    {
        // SAFETY: `kill(-pgid, SIGKILL)` is an async-signal-safe POSIX syscall; `pgid > 0`
        // guarantees `-pgid < 0` targets only the child's dedicated process group (`process_group(0)`).
        unsafe {
            let _ = libc::kill(-pgid, libc::SIGKILL);
        }
    }
    #[cfg(windows)]
    if let Some(pid) = pid
        && pid > 0
    {
        // Terminate the entire `cmd.exe` process tree on Windows so grandchild daemons don't leak.
        let _ = std::process::Command::new("taskkill")
            .args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(any(unix, windows)))]
    let _ = pid;
}

/// Async counterpart to [`kill_process_group`]: offloads synchronous `taskkill` on Windows to
/// `spawn_blocking` while running the instant `kill(-pgid, SIGKILL)` syscall directly on Unix.
pub(crate) async fn kill_process_group_async(pid: Option<u32>) {
    #[cfg(windows)]
    if pid.is_some_and(|p| p > 0) {
        let _ = tokio::task::spawn_blocking(move || kill_process_group(pid)).await;
    }
    #[cfg(not(windows))]
    kill_process_group(pid);
}


/// Non-interactive defaults injected into agent-spawned shell commands when unset, preventing
/// silent hangs on `apt-get`/`debconf`, `git` HTTPS/SSH credential prompts, pagers, or
/// interactive watch modes.
pub(crate) const NONINTERACTIVE_SHELL_ENV_DEFAULTS: &[(&str, &str)] = &[
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_SSH_COMMAND", "ssh -o BatchMode=yes"),
    ("SSH_ASKPASS_REQUIRE", "never"),
    ("GIT_PAGER", "cat"),
    ("PAGER", "cat"),
    ("PIP_NO_INPUT", "1"),
    ("CI", "1"),
];

/// Applies non-interactive SSH environment defaults (`GIT_SSH_COMMAND="ssh -o BatchMode=yes"`,
/// `SSH_ASKPASS_REQUIRE="never"`) to `cmd` when not already set in the host environment or on
/// `cmd`, preventing `git` remote operations from hanging on SSH passphrases or host-key prompts.
pub(crate) fn apply_noninteractive_git_ssh_env(cmd: &mut std::process::Command) {
    let explicit: std::collections::HashSet<std::ffi::OsString> = cmd
        .get_envs()
        .map(|(k, _)| k.to_os_string())
        .collect();
    for &(key, value) in &[
        ("GIT_SSH_COMMAND", "ssh -o BatchMode=yes"),
        ("SSH_ASKPASS_REQUIRE", "never"),
    ] {
        let os_key = std::ffi::OsStr::new(key);
        if !explicit.contains(os_key) && std::env::var_os(os_key).is_none() {
            cmd.env(key, value);
        }
    }
}

/// Applies [`NONINTERACTIVE_SHELL_ENV_DEFAULTS`] to `cmd` without overriding variables that are
/// already set in the host environment or explicitly configured/removed on `cmd`.
pub(crate) fn apply_noninteractive_env(cmd: &mut std::process::Command) {
    let explicit: std::collections::HashSet<std::ffi::OsString> = cmd
        .get_envs()
        .map(|(k, _)| k.to_os_string())
        .collect();
    for &(key, value) in NONINTERACTIVE_SHELL_ENV_DEFAULTS {
        let os_key = std::ffi::OsStr::new(key);
        if !explicit.contains(os_key) && std::env::var_os(os_key).is_none() {
            cmd.env(key, value);
        }
    }
    apply_git_bare_repository_guard(cmd);
}

/// Adds `safe.bareRepository=explicit` to `cmd` through git's `GIT_CONFIG_COUNT` environment,
/// appending after any entries already set on `cmd` or inherited from the host.
///
/// File tools refuse to write `.git` metadata, but a folder holding only plain-text `HEAD`,
/// `config`, `objects/` and `refs/` is discovered as a bare repository. Its `config` can set
/// `core.worktree` plus `core.fsmonitor` (or similar), so an auto-allowed `git status` run there
/// (or at a non-git workspace root) would execute it. `explicit` stops implicit bare-repo
/// discovery while `--git-dir`/`GIT_DIR` (which need approval) keep working, and git only
/// honours this key from protected scopes, so repository config cannot turn it back off.
/// Left alone when the key is already configured or the existing count is malformed.
fn apply_git_bare_repository_guard(cmd: &mut std::process::Command) {
    const KEY: &str = "safe.bareRepository";
    let lookup = |name: &str| -> Option<Option<std::ffi::OsString>> {
        cmd.get_envs()
            .find(|(k, _)| *k == std::ffi::OsStr::new(name))
            .map(|(_, v)| v.map(std::ffi::OsStr::to_os_string))
            .or_else(|| std::env::var_os(name).map(Some))
    };
    let count = match lookup("GIT_CONFIG_COUNT") {
        None | Some(None) => 0,
        Some(Some(raw)) => match raw.to_str().map(str::trim).map(str::parse::<usize>) {
            Some(Ok(n)) => n,
            Some(Err(_)) if raw.to_str().is_some_and(|s| s.trim().is_empty()) => 0,
            _ => return,
        },
    };
    let already_set = (0..count).any(|i| {
        lookup(&format!("GIT_CONFIG_KEY_{i}"))
            .flatten()
            .is_some_and(|k| k.to_str().is_some_and(|k| k.trim().eq_ignore_ascii_case(KEY)))
    });
    if already_set {
        return;
    }
    cmd.env(format!("GIT_CONFIG_KEY_{count}"), KEY);
    cmd.env(format!("GIT_CONFIG_VALUE_{count}"), "explicit");
    cmd.env("GIT_CONFIG_COUNT", (count + 1).to_string());
}

/// Helper for running a `std::process::Command` with process-group isolation, head+tail capture,
/// timeout, and cancellation. Reused by both Seatbelt and Linux VM runners.
pub async fn run_process(
    std_command: std::process::Command,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
) -> Result<CommandOutput, String> {
    run_process_streaming(std_command, timeout, cancel, None).await
}

/// Stream selector for [`HeadTailBuffer`] so interleaved stdout/stderr chunks maintain
/// independent incomplete multi-byte UTF-8 carry buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputStream {
    Stdout,
    Stderr,
}

/// Bounded head+tail byte accumulator shared by foreground and auto-backgrounding process runners.
#[derive(Default)]
pub(super) struct HeadTailBuffer {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: usize,
    /// Trailing 0..=3 bytes of an incomplete multi-byte UTF-8 sequence split across stdout reads.
    stdout_utf8_carry: Vec<u8>,
    /// Trailing 0..=3 bytes of an incomplete multi-byte UTF-8 sequence split across stderr reads.
    stderr_utf8_carry: Vec<u8>,
}

impl HeadTailBuffer {
    #[cfg(test)]
    pub(super) fn push(&mut self, bytes: &[u8], on_output: &Option<OutputCallback>) {
        self.push_stream(OutputStream::Stdout, bytes, on_output);
    }

    pub(super) fn push_stream(
        &mut self,
        stream: OutputStream,
        bytes: &[u8],
        on_output: &Option<OutputCallback>,
    ) {
        self.total += bytes.len();
        if let Some(cb) = on_output {
            let carry = match stream {
                OutputStream::Stdout => &mut self.stdout_utf8_carry,
                OutputStream::Stderr => &mut self.stderr_utf8_carry,
            };
            if carry.is_empty() {
                let rem = trim_incomplete_utf8_suffix(bytes);
                let complete_len = bytes.len() - rem;
                if complete_len > 0 {
                    cb(&String::from_utf8_lossy(&bytes[..complete_len]));
                }
                if rem > 0 {
                    carry.extend_from_slice(&bytes[complete_len..]);
                }
            } else {
                let mut combined = std::mem::take(carry);
                combined.extend_from_slice(bytes);
                let rem = trim_incomplete_utf8_suffix(&combined);
                let complete_len = combined.len() - rem;
                if complete_len > 0 {
                    cb(&String::from_utf8_lossy(&combined[..complete_len]));
                }
                if rem > 0 {
                    carry.extend_from_slice(&combined[complete_len..]);
                }
            }
        }
        let head_rem = OUTPUT_HEAD.saturating_sub(self.head.len());
        if head_rem > 0 {
            let take = head_rem.min(bytes.len());
            self.head.extend_from_slice(&bytes[..take]);
            if take < bytes.len() {
                push_ring_bytes(&mut self.tail, &bytes[take..], OUTPUT_TAIL);
            }
        } else {
            push_ring_bytes(&mut self.tail, bytes, OUTPUT_TAIL);
        }
    }

    pub(super) fn flush_stream(&mut self, on_output: &Option<OutputCallback>) {
        for carry in [&mut self.stdout_utf8_carry, &mut self.stderr_utf8_carry] {
            if !carry.is_empty() {
                let trailing = std::mem::take(carry);
                if let Some(cb) = on_output {
                    cb(&String::from_utf8_lossy(&trailing));
                }
            }
        }
    }

    fn seed_bytes(&self) -> Vec<u8> {
        if self.tail.is_empty() {
            self.head.clone()
        } else if self.total == self.head.len() + self.tail.len() {
            let mut combined = Vec::with_capacity(self.total);
            combined.extend_from_slice(&self.head);
            combined.extend(self.tail.iter().copied());
            combined
        } else {
            self.tail.iter().copied().collect()
        }
    }

    pub(super) fn format_output(self) -> String {
        format_head_tail_output(self.head, self.tail, self.total)
    }

    fn format_timeout_err(self, timeout: Duration) -> String {
        let partial = self.format_output();
        let trimmed = partial.trim();
        if trimmed.is_empty() {
            format!("the command was stopped after {} s", timeout.as_secs())
        } else {
            format!(
                "the command was stopped after {} s\n\nPartial output before timeout:\n{}",
                timeout.as_secs(),
                clip(trimmed, 3_000)
            )
        }
    }
}

/// Serializes child process spawns across the process on Unix so concurrent `Command::spawn`
/// calls (parallel tools, MCP/LSP servers, `git`, hooks) cannot race on `pipe()` + `O_CLOEXEC`
/// (especially on macOS) and leak pipe write-ends into unrelated grandchildren.
pub(crate) fn spawn_tokio_command(
    cmd: &mut tokio::process::Command,
) -> std::io::Result<tokio::process::Child> {
    #[cfg(unix)]
    {
        static SPAWN_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
        let _guard = SPAWN_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cmd.spawn()
    }
    #[cfg(not(unix))]
    {
        cmd.spawn()
    }
}

/// Like [`run_process`], additionally streaming decoded stdout/stderr chunks to `on_output` live.
pub async fn run_process_streaming(
    std_command: std::process::Command,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
    on_output: Option<OutputCallback>,
) -> Result<CommandOutput, String> {
    run_process_inner(std_command, timeout, cancel, on_output, None).await
}

/// Like [`run_process`], but feeds `stdin_data` to the child's stdin (then closes it) instead of
/// attaching `/dev/null`. Used by output-rewriting lifecycle hooks; a child that exits without
/// reading its input is not an error.
pub async fn run_process_with_stdin(
    std_command: std::process::Command,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
    stdin_data: Vec<u8>,
) -> Result<CommandOutput, String> {
    run_process_inner(std_command, timeout, cancel, None, Some(stdin_data)).await
}

/// Aborts a spawned helper task when the owning future completes or is dropped.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn run_process_inner(
    mut std_command: std::process::Command,
    timeout: Duration,
    mut cancel: watch::Receiver<bool>,
    on_output: Option<OutputCallback>,
    stdin_data: Option<Vec<u8>>,
) -> Result<CommandOutput, String> {
    if *cancel.borrow() {
        return Err("the user stopped the command".to_string());
    }
    apply_noninteractive_env(&mut std_command);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut std_command, 0);

    let mut tokio_cmd = tokio::process::Command::from(std_command);
    tokio_cmd
        .stdin(if stdin_data.is_some() {
            std::process::Stdio::piped()
        } else {
            std::process::Stdio::null()
        })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = spawn_tokio_command(&mut tokio_cmd)
        .map_err(|e| format!("couldn't start the shell: {e}"))?;

    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = child.stderr.take().expect("piped");
    // Write stdin on a separate task so a child that fills its stdout pipe before draining
    // stdin can never deadlock against the output reader loop below. Dropping the handle
    // closes the pipe (EOF); broken-pipe errors from children that ignore stdin are expected.
    let _stdin_task = match (stdin_data, child.stdin.take()) {
        (Some(data), Some(mut pipe)) => Some(AbortOnDrop(tokio::spawn(async move {
            use tokio::io::AsyncWriteExt as _;
            let _ = pipe.write_all(&data).await;
            let _ = pipe.shutdown().await;
        }))),
        _ => None,
    };
    let pid = child.id();

    let mut capture = HeadTailBuffer::default();
    let mut out_buf = vec![0u8; 8192];
    let mut err_buf = vec![0u8; 8192];
    let (mut out_done, mut err_done) = (false, false);

    // Declare `group_guard` AFTER `child` so external cancellation/drop runs `GroupGuard::drop`
    // (signaling `-pgid`) before `child` is dropped and queued for reaping.
    let mut group_guard = GroupGuard(pid);
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    let mut reaped_status: Option<std::process::ExitStatus> = None;
    let mut exit_poll = tokio::time::interval(Duration::from_millis(250));
    exit_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    exit_poll.tick().await;

    while !(out_done && err_done) {
        tokio::select! {
            biased;
            _ = wait_cancelled(&mut cancel) => {
                capture.flush_stream(&on_output);
                kill_process_group_async(group_guard.0.take()).await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                return Err("the user stopped the command".to_string());
            }
            _ = &mut deadline => {
                capture.flush_stream(&on_output);
                kill_process_group_async(group_guard.0.take()).await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                return Err(capture.format_timeout_err(timeout));
            }
            _ = exit_poll.tick() => {
                #[cfg(unix)]
                let child_exited = child_has_exited_unreaped(group_guard.0);
                #[cfg(not(unix))]
                let child_exited = if let Ok(Some(status)) = child.try_wait() {
                    reaped_status = Some(status);
                    group_guard.0 = None;
                    true
                } else {
                    false
                };
                if child_exited {
                    drain_and_reap_exited_child(
                        &mut child,
                        &mut stdout,
                        &mut stderr,
                        &mut out_buf,
                        &mut err_buf,
                        &mut out_done,
                        &mut err_done,
                        &mut capture,
                        &on_output,
                        &mut group_guard,
                        &mut reaped_status,
                        &mut cancel,
                    )
                    .await;
                    break;
                }
            }
            pipe_read = read_either_pipe(
                &mut stdout,
                &mut stderr,
                &mut out_buf,
                &mut err_buf,
                out_done,
                err_done,
            ) => match pipe_read {
                PipeRead::Stdout(Ok(0)) | PipeRead::Stdout(Err(_)) => out_done = true,
                PipeRead::Stdout(Ok(n)) => {
                    capture.push_stream(OutputStream::Stdout, &out_buf[..n], &on_output)
                }
                PipeRead::Stderr(Ok(0)) | PipeRead::Stderr(Err(_)) => err_done = true,
                PipeRead::Stderr(Ok(n)) => {
                    capture.push_stream(OutputStream::Stderr, &err_buf[..n], &on_output)
                }
            },
        }
    }
    capture.flush_stream(&on_output);

    enum WaitOutcome {
        Exited(std::io::Result<std::process::ExitStatus>),
        TimedOut,
        Cancelled,
    }
    let wait_outcome = if let Some(status) = reaped_status {
        WaitOutcome::Exited(Ok(status))
    } else {
        tokio::select! {
            status = child.wait() => {
                group_guard.0 = None;
                WaitOutcome::Exited(status)
            }
            _ = &mut deadline => WaitOutcome::TimedOut,
            _ = wait_cancelled(&mut cancel) => WaitOutcome::Cancelled,
        }
    };
    let status = match wait_outcome {
        WaitOutcome::Exited(status) => status,
        WaitOutcome::TimedOut => {
            kill_process_group_async(group_guard.0.take()).await;
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            return Err(capture.format_timeout_err(timeout));
        }
        WaitOutcome::Cancelled => {
            kill_process_group_async(group_guard.0.take()).await;
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            return Err("the user stopped the command".to_string());
        }
    };

    let output = capture.format_output();
    let exit_summary = match status {
        Ok(status) => status
            .code()
            .map_or("killed by a signal".into(), |c| format!("exit code {c}")),
        Err(e) => format!("unknown exit ({e})"),
    };
    Ok(CommandOutput { output, exit_summary })
}

/// Runs `std_command` in the foreground, resetting an `idle_timeout` timer on every stdout/stderr
/// chunk. If the command produces zero output for `idle_timeout` while still running (and
/// `bg_manager` has capacity), hands ownership of the live child process and pipes to `bg_manager`
/// and returns [`ForegroundOutcome::AutoBackgrounded`] with all partial output captured so far.
enum PipeRead {
    Stdout(std::io::Result<usize>),
    Stderr(std::io::Result<usize>),
}

/// Reads whichever of `stdout`/`stderr` is ready using a fair (non-biased) inner `select!` so a
/// continuous `stdout` stream can never starve `stderr` (or deadlock an OS pipe buffer) while the
/// outer `select!` keeps `biased;` priority for cancellation, timeouts, and exit polling.
async fn read_either_pipe(
    stdout: &mut tokio::process::ChildStdout,
    stderr: &mut tokio::process::ChildStderr,
    out_buf: &mut [u8],
    err_buf: &mut [u8],
    out_done: bool,
    err_done: bool,
) -> PipeRead {
    tokio::select! {
        res = stdout.read(out_buf), if !out_done => PipeRead::Stdout(res),
        res = stderr.read(err_buf), if !err_done => PipeRead::Stderr(res),
    }
}

/// Drains any remaining buffered bytes from an already-exited direct child's pipes for up to
/// 50ms, kills any orphaned grandchildren keeping stdout/stderr open, and reaps the zombie.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(unix), allow(unused_variables))]
async fn drain_and_reap_exited_child(
    child: &mut tokio::process::Child,
    stdout: &mut tokio::process::ChildStdout,
    stderr: &mut tokio::process::ChildStderr,
    out_buf: &mut [u8],
    err_buf: &mut [u8],
    out_done: &mut bool,
    err_done: &mut bool,
    capture: &mut HeadTailBuffer,
    on_output: &Option<OutputCallback>,
    group_guard: &mut GroupGuard,
    reaped_status: &mut Option<std::process::ExitStatus>,
    cancel: &mut watch::Receiver<bool>,
) {
    let max_total_deadline = tokio::time::Instant::now() + Duration::from_millis(500);
    let drain_deadline = tokio::time::sleep(Duration::from_millis(50));
    tokio::pin!(drain_deadline);
    while !(*out_done && *err_done) {
        if *cancel.borrow() || tokio::time::Instant::now() >= max_total_deadline {
            break;
        }
        tokio::select! {
            biased;
            _ = wait_cancelled(cancel) => break,
            _ = &mut drain_deadline => break,
            pipe_read = read_either_pipe(
                stdout,
                stderr,
                out_buf,
                err_buf,
                *out_done,
                *err_done,
            ) => match pipe_read {
                PipeRead::Stdout(Ok(0)) | PipeRead::Stdout(Err(_)) => *out_done = true,
                PipeRead::Stdout(Ok(n)) => {
                    capture.push_stream(OutputStream::Stdout, &out_buf[..n], on_output);
                    let next = (tokio::time::Instant::now() + Duration::from_millis(50))
                        .min(max_total_deadline);
                    drain_deadline.as_mut().reset(next);
                }
                PipeRead::Stderr(Ok(0)) | PipeRead::Stderr(Err(_)) => *err_done = true,
                PipeRead::Stderr(Ok(n)) => {
                    capture.push_stream(OutputStream::Stderr, &err_buf[..n], on_output);
                    let next = (tokio::time::Instant::now() + Duration::from_millis(50))
                        .min(max_total_deadline);
                    drain_deadline.as_mut().reset(next);
                }
            },
        }
    }
    if !(*out_done && *err_done) {
        kill_process_group_async(group_guard.0.take()).await;
    } else {
        group_guard.0 = None;
    }
    #[cfg(unix)]
    if let Ok(Some(status)) = child.try_wait() {
        *reaped_status = Some(status);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_process_or_background(
    mut std_command: std::process::Command,
    command_label: String,
    timeout: Duration,
    idle_timeout: Duration,
    promote_on_timeout: bool,
    mut cancel: watch::Receiver<bool>,
    on_output: Option<OutputCallback>,
    bg_manager: &BackgroundProcessManager,
    cleanup_guard: &mut Option<Box<dyn Send + 'static>>,
    disarm_on_background: Option<&std::sync::atomic::AtomicBool>,
) -> Result<ForegroundOutcome, String> {
    if *cancel.borrow() {
        return Err("the user stopped the command".to_string());
    }
    apply_noninteractive_env(&mut std_command);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut std_command, 0);

    let started_at = Instant::now();
    let mut tokio_cmd = tokio::process::Command::from(std_command);
    tokio_cmd
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = spawn_tokio_command(&mut tokio_cmd)
        .map_err(|e| format!("couldn't start the shell: {e}"))?;

    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = child.stderr.take().expect("piped");
    let pid = child.id();

    let mut capture = HeadTailBuffer::default();
    let mut out_buf = vec![0u8; 8192];
    let mut err_buf = vec![0u8; 8192];
    let (mut out_done, mut err_done) = (false, false);

    // Declare `group_guard` AFTER `child` so external cancellation/drop runs `GroupGuard::drop`
    // before `child` is dropped. Disarmed (`group_guard.0 = None`) on normal exit OR handoff.
    let mut group_guard = GroupGuard(pid);
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    let idle_deadline = tokio::time::sleep(idle_timeout);
    tokio::pin!(idle_deadline);
    let mut idle_armed = !idle_timeout.is_zero() && idle_timeout < timeout;
    let mut bg_req_rx = bg_manager.subscribe_background_request();
    let mut reaped_status: Option<std::process::ExitStatus> = None;
    let mut exit_poll = tokio::time::interval(Duration::from_millis(250));
    exit_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    exit_poll.tick().await;

    while !(out_done && err_done) {
        tokio::select! {
            biased;
            _ = wait_cancelled(&mut cancel) => {
                capture.flush_stream(&on_output);
                kill_process_group_async(group_guard.0.take()).await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                return Err("the user stopped the command".to_string());
            }
            _ = bg_req_rx.changed() => {
                #[cfg(unix)]
                let child_exited = child_has_exited_unreaped(group_guard.0);
                #[cfg(not(unix))]
                let child_exited = if let Ok(Some(status)) = child.try_wait() {
                    reaped_status = Some(status);
                    group_guard.0 = None;
                    true
                } else {
                    false
                };
                if child_exited {
                    drain_and_reap_exited_child(
                        &mut child,
                        &mut stdout,
                        &mut stderr,
                        &mut out_buf,
                        &mut err_buf,
                        &mut out_done,
                        &mut err_done,
                        &mut capture,
                        &on_output,
                        &mut group_guard,
                        &mut reaped_status,
                        &mut cancel,
                    )
                    .await;
                    break;
                }
                if let Ok(slot) = bg_manager.reserve_slot() {
                    capture.flush_stream(&on_output);
                    let seed = capture.seed_bytes();
                    let total = capture.total;
                    let partial_output = capture.format_output();
                    group_guard.0 = None;
                    if let Some(flag) = disarm_on_background {
                        flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    let (bg_id, bg_pid, _) = bg_manager.register_and_monitor(
                        slot,
                        command_label,
                        child,
                        stdout,
                        stderr,
                        out_done,
                        err_done,
                        seed,
                        total,
                        total,
                        started_at,
                        cleanup_guard.take(),
                    );
                    return Ok(ForegroundOutcome::UserBackgrounded {
                        bg_id,
                        pid: bg_pid,
                        partial_output,
                    });
                }
            }
            _ = &mut deadline => {
                // If the process is still running and we have a free background slot, migrate it
                // cleanly into `BackgroundProcessManager` instead of killing active builds/tests.
                #[cfg(unix)]
                let child_exited = child_has_exited_unreaped(group_guard.0);
                #[cfg(not(unix))]
                let child_exited = if let Ok(Some(status)) = child.try_wait() {
                    reaped_status = Some(status);
                    group_guard.0 = None;
                    true
                } else {
                    false
                };
                if child_exited {
                    drain_and_reap_exited_child(
                        &mut child,
                        &mut stdout,
                        &mut stderr,
                        &mut out_buf,
                        &mut err_buf,
                        &mut out_done,
                        &mut err_done,
                        &mut capture,
                        &on_output,
                        &mut group_guard,
                        &mut reaped_status,
                        &mut cancel,
                    )
                    .await;
                    break;
                }
                if promote_on_timeout && let Ok(slot) = bg_manager.reserve_slot() {
                    capture.flush_stream(&on_output);
                    let seed = capture.seed_bytes();
                    let total = capture.total;
                    let partial_output = capture.format_output();
                    group_guard.0 = None;
                    if let Some(flag) = disarm_on_background {
                        flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    let (bg_id, bg_pid, _) = bg_manager.register_and_monitor(
                        slot,
                        command_label,
                        child,
                        stdout,
                        stderr,
                        out_done,
                        err_done,
                        seed,
                        total,
                        total,
                        started_at,
                        cleanup_guard.take(),
                    );
                    return Ok(ForegroundOutcome::AutoBackgroundedOnTimeout {
                        bg_id,
                        pid: bg_pid,
                        timeout_secs: timeout.as_secs(),
                        partial_output,
                    });
                }
                capture.flush_stream(&on_output);
                kill_process_group_async(group_guard.0.take()).await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                return Err(capture.format_timeout_err(timeout));
            }
            _ = &mut idle_deadline, if idle_armed => {
                #[cfg(unix)]
                let child_exited = child_has_exited_unreaped(group_guard.0);
                #[cfg(not(unix))]
                let child_exited = if let Ok(Some(status)) = child.try_wait() {
                    reaped_status = Some(status);
                    // On non-Unix targets `try_wait` reaps the process immediately, so Windows
                    // may recycle the PID; disarm `group_guard` so we never `taskkill` a reused PID.
                    group_guard.0 = None;
                    true
                } else {
                    false
                };
                if child_exited {
                    drain_and_reap_exited_child(
                        &mut child,
                        &mut stdout,
                        &mut stderr,
                        &mut out_buf,
                        &mut err_buf,
                        &mut out_done,
                        &mut err_done,
                        &mut capture,
                        &on_output,
                        &mut group_guard,
                        &mut reaped_status,
                        &mut cancel,
                    )
                    .await;
                    break;
                }
                if let Ok(slot) = bg_manager.reserve_slot() {
                    capture.flush_stream(&on_output);
                    let seed = capture.seed_bytes();
                    let total = capture.total;
                    let partial_output = capture.format_output();
                    // Disarm `group_guard` and any persistent-shell state absorption BEFORE
                    // transferring ownership to `bg_manager` so an immediate background exit
                    // can never race and overwrite live foreground cwd/env.
                    group_guard.0 = None;
                    if let Some(flag) = disarm_on_background {
                        flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    let (bg_id, bg_pid, _) = bg_manager.register_and_monitor(
                        slot,
                        command_label,
                        child,
                        stdout,
                        stderr,
                        out_done,
                        err_done,
                        seed,
                        total,
                        total,
                        started_at,
                        cleanup_guard.take(),
                    );
                    return Ok(ForegroundOutcome::AutoBackgrounded {
                        bg_id,
                        pid: bg_pid,
                        idle_secs: idle_timeout.as_secs(),
                        partial_output,
                    });
                }
                // Background manager at capacity; stay in foreground until `timeout`.
                idle_armed = false;
            }
            _ = exit_poll.tick() => {
                #[cfg(unix)]
                let child_exited = child_has_exited_unreaped(group_guard.0);
                #[cfg(not(unix))]
                let child_exited = if let Ok(Some(status)) = child.try_wait() {
                    reaped_status = Some(status);
                    group_guard.0 = None;
                    true
                } else {
                    false
                };
                if child_exited {
                    drain_and_reap_exited_child(
                        &mut child,
                        &mut stdout,
                        &mut stderr,
                        &mut out_buf,
                        &mut err_buf,
                        &mut out_done,
                        &mut err_done,
                        &mut capture,
                        &on_output,
                        &mut group_guard,
                        &mut reaped_status,
                        &mut cancel,
                    )
                    .await;
                    break;
                }
            }
            pipe_read = read_either_pipe(
                &mut stdout,
                &mut stderr,
                &mut out_buf,
                &mut err_buf,
                out_done,
                err_done,
            ) => match pipe_read {
                PipeRead::Stdout(Ok(0)) | PipeRead::Stdout(Err(_)) => out_done = true,
                PipeRead::Stdout(Ok(n)) => {
                    if idle_armed {
                        idle_deadline.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                    }
                    capture.push_stream(OutputStream::Stdout, &out_buf[..n], &on_output);
                }
                PipeRead::Stderr(Ok(0)) | PipeRead::Stderr(Err(_)) => err_done = true,
                PipeRead::Stderr(Ok(n)) => {
                    if idle_armed {
                        idle_deadline.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                    }
                    capture.push_stream(OutputStream::Stderr, &err_buf[..n], &on_output);
                }
            },
        }
    }
    capture.flush_stream(&on_output);

    enum WaitOrIdle {
        Exited(std::io::Result<std::process::ExitStatus>),
        Idle,
        UserRequested,
        TimedOut,
        Cancelled,
    }
    enum WaitOutcome {
        Exited(std::io::Result<std::process::ExitStatus>),
        TimedOut,
        Cancelled,
    }

    let status = if let Some(status) = reaped_status {
        Ok(status)
    } else {
        let first = tokio::select! {
            status = child.wait() => {
                group_guard.0 = None;
                WaitOrIdle::Exited(status)
            }
            _ = &mut idle_deadline, if idle_armed => WaitOrIdle::Idle,
            _ = bg_req_rx.changed() => WaitOrIdle::UserRequested,
            _ = &mut deadline => WaitOrIdle::TimedOut,
            _ = wait_cancelled(&mut cancel) => WaitOrIdle::Cancelled,
        };
        match first {
            WaitOrIdle::Exited(status) => status,
            WaitOrIdle::Idle | WaitOrIdle::UserRequested => {
                let user_requested = matches!(first, WaitOrIdle::UserRequested);
                if let Ok(Some(status)) = child.try_wait() {
                    group_guard.0 = None;
                    Ok(status)
                } else if let Ok(slot) = bg_manager.reserve_slot() {
                    let seed = capture.seed_bytes();
                    let total = capture.total;
                    let partial_output = capture.format_output();
                    group_guard.0 = None;
                    if let Some(flag) = disarm_on_background {
                        flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    let (bg_id, bg_pid, _) = bg_manager.register_and_monitor(
                        slot,
                        command_label,
                        child,
                        stdout,
                        stderr,
                        true,
                        true,
                        seed,
                        total,
                        total,
                        started_at,
                        cleanup_guard.take(),
                    );
                    if user_requested {
                        return Ok(ForegroundOutcome::UserBackgrounded {
                            bg_id,
                            pid: bg_pid,
                            partial_output,
                        });
                    }
                    return Ok(ForegroundOutcome::AutoBackgrounded {
                        bg_id,
                        pid: bg_pid,
                        idle_secs: idle_timeout.as_secs(),
                        partial_output,
                    });
                } else {
                    let second = tokio::select! {
                        status = child.wait() => {
                            group_guard.0 = None;
                            WaitOutcome::Exited(status)
                        }
                        _ = &mut deadline => WaitOutcome::TimedOut,
                        _ = wait_cancelled(&mut cancel) => WaitOutcome::Cancelled,
                    };
                    match second {
                        WaitOutcome::Exited(status) => status,
                        WaitOutcome::TimedOut => {
                            kill_process_group_async(group_guard.0.take()).await;
                            let _ = child.start_kill();
                            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait())
                                .await;
                            return Err(capture.format_timeout_err(timeout));
                        }
                        WaitOutcome::Cancelled => {
                            kill_process_group_async(group_guard.0.take()).await;
                            let _ = child.start_kill();
                            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait())
                                .await;
                            return Err("the user stopped the command".to_string());
                        }
                    }
                }
            }
            WaitOrIdle::TimedOut => {
                if let Ok(Some(status)) = child.try_wait() {
                    group_guard.0 = None;
                    Ok(status)
                } else if promote_on_timeout && let Ok(slot) = bg_manager.reserve_slot() {
                    let seed = capture.seed_bytes();
                    let total = capture.total;
                    let partial_output = capture.format_output();
                    group_guard.0 = None;
                    if let Some(flag) = disarm_on_background {
                        flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    let (bg_id, bg_pid, _) = bg_manager.register_and_monitor(
                        slot,
                        command_label,
                        child,
                        stdout,
                        stderr,
                        true,
                        true,
                        seed,
                        total,
                        total,
                        started_at,
                        cleanup_guard.take(),
                    );
                    return Ok(ForegroundOutcome::AutoBackgroundedOnTimeout {
                        bg_id,
                        pid: bg_pid,
                        timeout_secs: timeout.as_secs(),
                        partial_output,
                    });
                } else {
                    kill_process_group_async(group_guard.0.take()).await;
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                    return Err(capture.format_timeout_err(timeout));
                }
            }
            WaitOrIdle::Cancelled => {
                kill_process_group_async(group_guard.0.take()).await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
                return Err("the user stopped the command".to_string());
            }
        }
    };

    let output = capture.format_output();
    let exit_summary = match status {
        Ok(status) => status
            .code()
            .map_or("killed by a signal".into(), |c| format!("exit code {c}")),
        Err(e) => format!("unknown exit ({e})"),
    };
    Ok(ForegroundOutcome::Completed(CommandOutput { output, exit_summary }))
}

/// Returns the number of trailing bytes (0..=3) that form an incomplete UTF-8 codepoint at the
/// end of `bytes`.
fn trim_incomplete_utf8_suffix(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len == 0 {
        return 0;
    }
    let mut cont = 0usize;
    while cont < 3 && cont < len && (bytes[len - 1 - cont] & 0xC0) == 0x80 {
        cont += 1;
    }
    if cont == len {
        return 0;
    }
    let lead = bytes[len - 1 - cont];
    let expected = match lead {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 0,
    };
    let available = cont + 1;
    if available < expected { available } else { 0 }
}

/// Returns the number of leading UTF-8 continuation bytes (`10xxxxxx`, at most 3) at the start of
/// `bytes`, so a byte-sliced tail never produces spurious replacement characters for a split scalar.
fn trim_utf8_continuation_prefix(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .take(3)
        .take_while(|&&b| (b & 0xC0) == 0x80)
        .count()
}

pub(super) fn format_head_tail_output(mut head: Vec<u8>, mut tail: VecDeque<u8>, total: usize) -> String {
    if tail.is_empty() {
        return String::from_utf8_lossy(&head).into_owned();
    }
    let cut = total.saturating_sub(head.len() + tail.len());
    if cut == 0 {
        head.extend_from_slice(tail.make_contiguous());
        return String::from_utf8_lossy(&head).into_owned();
    }
    let drop_head = trim_incomplete_utf8_suffix(&head);
    let tail_slice = tail.make_contiguous();
    let drop_tail = trim_utf8_continuation_prefix(tail_slice);
    let total_cut = cut + drop_head + drop_tail;
    let mut output = String::from_utf8_lossy(&head[..head.len() - drop_head]).into_owned();
    output.push_str(&format!("\n… [{total_cut} bytes omitted] …\n"));
    output.push_str(&String::from_utf8_lossy(&tail_slice[drop_tail..]));
    output
}

fn push_ring_bytes(ring: &mut VecDeque<u8>, bytes: &[u8], cap: usize) {
    if cap == 0 || bytes.is_empty() {
        return;
    }
    if bytes.len() >= cap {
        ring.clear();
        ring.extend(&bytes[bytes.len() - cap..]);
    } else {
        let overflow = (ring.len() + bytes.len()).saturating_sub(cap);
        if overflow > 0 {
            ring.drain(..overflow);
        }
        ring.extend(bytes);
    }
}

use crate::wait_cancelled;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn persistent_shell_awk_fallback_survives_non_utf8_env_line() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-pshell-nonutf8-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let canon_dir = std::fs::canonicalize(&dir).unwrap();
        let canon_sub = std::fs::canonicalize(&sub).unwrap();

        let state_file = dir.join("test.state");
        let mut payload = Vec::new();
        payload.extend_from_slice(format!("__ENTROPY_PWD__={}\0", canon_sub.display()).as_bytes());
        payload.extend_from_slice(b"BEFORE_NON_UTF8=kept_before\n");
        payload.extend_from_slice(b"BAD_HOST_VAR=\xff\xfeinvalid\n");
        payload.extend_from_slice(b"AFTER_NON_UTF8=kept_after\r\n");
        payload.extend_from_slice(b"__ENTROPY_ENV_LINES_OK__\n");
        std::fs::write(&state_file, &payload).unwrap();

        let state = Arc::new(Mutex::new(PersistentShellState {
            cwd: canon_dir.clone(),
            env: std::collections::BTreeMap::new(),
        }));
        absorb_state_file_into(&state_file, &canon_dir, false, None, &state, &[]);

        let g = state.lock().unwrap();
        assert_eq!(g.cwd, canon_sub);
        assert_eq!(
            g.env.get("BEFORE_NON_UTF8").map(String::as_str),
            Some("kept_before")
        );
        assert_eq!(
            g.env.get("AFTER_NON_UTF8").map(String::as_str),
            Some("kept_after")
        );
        assert!(!g.env.contains_key("BAD_HOST_VAR"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn persistent_shell_does_not_absorb_state_on_cancel_or_timeout() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-pshell-noabsorb-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("sub_cancel");
        std::fs::create_dir_all(&sub).unwrap();
        let canon_dir = std::fs::canonicalize(&dir).unwrap();

        let inner = Arc::new(LocalShellRunner::new(&dir));
        let runner = PersistentShellRunner::new(inner, &dir);

        // 1. Timeout in `run_streaming`: command changes cwd + exports env, then sleeps past timeout.
        let (_tx, cancel) = watch::channel(false);
        let err = runner
            .run_streaming(
                "cd sub_cancel && export SHOULD_NOT_PERSIST=bad && sleep 10",
                Duration::from_millis(150),
                cancel,
                None,
            )
            .await;
        assert!(err.is_err(), "expected timeout error");
        assert_eq!(runner.current_cwd(), canon_dir);

        // 2. Cancellation in `run_streaming_or_background`: state must not be absorbed either.
        let (tx, cancel) = watch::channel(false);
        let bg_mgr = BackgroundProcessManager::new();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            let _ = tx.send(true);
        });
        let err2 = runner
            .run_streaming_or_background(
                "cd sub_cancel && export SHOULD_NOT_PERSIST=bad2 && sleep 10",
                Duration::from_secs(5),
                Duration::from_secs(4),
                cancel,
                None,
                &bg_mgr,
            )
            .await;
        assert!(err2.is_err(), "expected cancellation error");
        assert_eq!(runner.current_cwd(), canon_dir);

        // Verify persisted env is still empty on a subsequent successful command.
        let (_tx2, cancel2) = watch::channel(false);
        let check = runner
            .run(
                "printf 'val=%s' \"${SHOULD_NOT_PERSIST:-unset}\"",
                Duration::from_secs(5),
                cancel2,
            )
            .await
            .unwrap();
        assert_eq!(check.output, "val=unset");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_manager_zero_poll_monitor_exit_and_stop() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-bg-zeropoll-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let runner = LocalShellRunner::new(&dir);
        let mgr = BackgroundProcessManager::new();

        // 1. Process closes stdout & stderr immediately while continuing to run briefly, then exits.
        let (id1, _) = mgr
            .start_with_id(&runner, "exec >/dev/null 2>&1; sleep 0.1; exit 0")
            .await
            .unwrap();
        let waited = mgr
            .wait(&id1, Duration::from_secs(5), watch::channel(false).1)
            .await
            .unwrap();
        assert!(waited.contains("exited (exit code 0)"), "{waited}");
        assert!(mgr.is_finished(&id1));

        // 2. Process closes stdout & stderr immediately and traps SIGTERM; `stop()` must escalate
        // cleanly to SIGKILL through the monitor task without polling or hanging.
        let (id2, _) = mgr
            .start_with_id(
                &runner,
                "trap '' TERM; exec >/dev/null 2>&1; sleep 30",
            )
            .await
            .unwrap();
        let stopped = mgr.stop(&id2).await.unwrap();
        assert!(stopped.contains(&format!("Stopped `{id2}`")), "{stopped}");
        assert!(mgr.is_finished(&id2));

        // 3. Atomic slot reservation enforces MAX_RUNNING_BG without split-lock races.
        let mut slots = Vec::new();
        for _ in 0..MAX_RUNNING_BG {
            slots.push(mgr.reserve_slot().unwrap());
        }
        assert!(mgr.reserve_slot().is_err());
        drop(slots);
        assert!(mgr.reserve_slot().is_ok());

        // 4. `stop_all_and_wait` escalates SIGTERM->SIGKILL and waits for exit before returning.
        let (id3, _) = mgr
            .start_with_id(&runner, "trap '' TERM; exec >/dev/null 2>&1; sleep 30")
            .await
            .unwrap();
        let epoch_before = mgr.finished_epoch();
        mgr.stop_all_and_wait(Duration::from_secs(3)).await;
        assert!(mgr.is_finished(&id3), "expected stop_all_and_wait to finish trapped child");
        assert!(mgr.finished_epoch() > epoch_before);

        // 5. `run_process_or_background` with `idle_timeout = ZERO` must detect an exited child
        // whose orphaned grandchild keeps stdout open without waiting for the full timeout.
        let started = Instant::now();
        let outcome = runner
            .run_streaming_or_background_with_policy(
                "sleep 30 & echo orphan_done",
                Duration::from_secs(15),
                Duration::ZERO,
                false,
                watch::channel(false).1,
                None,
                &mgr,
            )
            .await
            .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "orphaned grandchild hung run_process_or_background: {:?}",
            started.elapsed()
        );
        match outcome {
            ForegroundOutcome::Completed(out) => {
                assert!(out.output.contains("orphan_done"), "{}", out.output);
            }
            other => panic!("expected Completed, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn interpolate_shell_template_blocks_injection_in_double_quoted_param_expansion() {
        let payload = r#"$(echo PWNED)`echo PWNED`"x"\y}z"#;
        for template in [
            r#"printf '%s' "${PREFIX:-{{path}}}""#,
            r#"printf '%s' "${PREFIX:-"nested {{path}}"}""#,
        ] {
            let rendered = interpolate_shell_template(template, |k| {
                (k == "path").then(|| payload.to_string())
            });
            for shell in ["/bin/sh", "bash"] {
                let out = std::process::Command::new(shell)
                    .args(["-c", &rendered])
                    .env_remove("PREFIX")
                    .output()
                    .unwrap_or_else(|e| panic!("failed to run {shell}: {e}"));
                assert!(
                    out.status.success(),
                    "{shell} failed for `{rendered}`: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    !stdout.contains("PWNED") || stdout.contains("$(echo PWNED)"),
                    "{shell} executed command substitution for `{rendered}`: {stdout:?}"
                );
                assert!(
                    stdout.contains(payload),
                    "{shell} altered payload for `{rendered}`: expected `{payload}`, got `{stdout}`"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn persistent_shell_never_persists_credential_env_vars() {
        for secret in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "STRIPE_SECRET_KEY",
            "GITHUB_TOKEN",
            "DATABASE_URL",
            "PGPASSWORD",
            "MY_SERVICE_API_KEY",
            "DB_PASSWORD",
            "API_KEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "PRIVATE_KEY",
            "GITHUB_PAT",
            "STRIPE_KEY",
            "SENTRY_AUTH",
        ] {
            assert!(
                !is_trackable_persistent_env(secret, "supersecretvalue", &[]),
                "expected `{secret}` to be excluded from persistent shell env"
            );
        }
        assert!(!is_trackable_persistent_env(
            "CUSTOM_CORP_HEADER",
            "supersecretvalue",
            &["CUSTOM_CORP_HEADER".to_string()],
        ));
        assert!(is_trackable_persistent_env(
            "MY_APP_MODE",
            "development",
            &[]
        ));
        assert!(is_trackable_persistent_env("RUST_LOG", "debug", &[]));
    }

    #[cfg(unix)]
    #[test]
    fn interpolate_shell_template_blocks_injection_in_double_quoted_backticks() {
        let payload = r#"$(echo PWNED) `echo PWNED` "quote" 'apos' a\"b"#;
        for template in [
            r#"echo "`printf '%s' \"{{msg}}\"`""#,
            r#"echo "`printf '%s' \"pre {{msg}} post\"`""#,
            r#"echo "`printf '%s' \"a\\\"{{msg}}\"`""#,
        ] {
            let rendered = interpolate_shell_template(template, |k| {
                (k == "msg").then(|| payload.to_string())
            });
            let out = std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg(&rendered)
                .output()
                .expect("run /bin/sh");
            assert!(
                out.status.success(),
                "/bin/sh failed for `{rendered}`: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(payload),
                "expected literal payload `{payload}` in `{stdout:?}` (rendered `{rendered}`)"
            );
            assert!(
                !stdout.contains("PWNED") || stdout.contains("$(echo PWNED)"),
                "command substitution executed in `{rendered}`: `{stdout:?}`"
            );
        }
    }
}

