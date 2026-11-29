//! Coding agent tools: `read`, `glob`, `grep`, `write`, `edit`, and sandboxed `bash`.
//!
//! Paths outside the project's folders are refused (with iterative symlink resolution so dangling
//! links cannot escape), and writes go only to writable folders. Shell execution is abstracted
//! behind [`CommandRunner`] so macOS Seatbelt, Linux VM (`container`), or test runners plug in
//! cleanly with zero platform coupling inside the harness.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::sync::watch;

use crate::checkpoint::CheckpointRecorder;
use crate::edit::{self, EditSpec};

/// Characters of a tool result the model reads when no dynamic cap is supplied.
const MAX_RESULT: usize = 30_000;
const POST_EDIT_TAIL_LINES: usize = 30;
const POST_EDIT_TAIL_CHARS: usize = 2_000;
const MAX_READ_LINES: usize = 2000;
const MAX_LINE: usize = 2000;
const MAX_MATCHES: usize = 200;
const MAX_LISTED: usize = 500;
const MAX_READ_FILE: u64 = 16 << 20;
const MAX_SEARCHED_FILE: u64 = 2 << 20;
/// Bytes of command output kept from its start and its end.
pub const OUTPUT_HEAD: usize = 64 << 10;
pub const OUTPUT_TAIL: usize = 64 << 10;
pub const DEFAULT_TIMEOUT: u64 = 120;
pub const MAX_TIMEOUT: u64 = 600;

/// One folder visible to the workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceFolder {
    pub path: PathBuf,
    pub writable: bool,
}

/// What a tool does, for deciding whether to ask first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Reads,
    Changes,
    Runs,
}

pub fn kind(name: &str) -> Kind {
    match name {
        "write" | "edit" => Kind::Changes,
        "bash" => Kind::Runs,
        _ => Kind::Reads,
    }
}

/// Whether an interrupted tool call can be automatically re-executed on crash recovery
/// (Pi-Durable-style replay policy).
///
/// Defaults to [`ReplayPolicy::Unsafe`] so side-effecting tools are never silently replayed
/// after an unexpected process termination; instead they settle as an explicit interrupted
/// receipt so the model inspects state before retrying.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReplayPolicy {
    /// Purely read-only / idempotent tool that is safe to re-run automatically if interrupted.
    Safe,
    /// Potentially side-effecting tool; must NOT be silently re-run on crash recovery.
    #[default]
    Unsafe,
}

/// Default replay policy for built-in Entropy tools.
pub fn replay_policy(name: &str) -> ReplayPolicy {
    match name {
        "read" | "glob" | "grep" | "subagent" | "mcp_discover" => ReplayPolicy::Safe,
        _ => ReplayPolicy::Unsafe,
    }
}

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
}

/// Pluggable provider for additional tools (e.g. MCP servers or user-defined custom tools).
pub trait ToolProvider: Send + Sync {
    /// OpenAI-format tool definitions exposed to the model.
    fn definitions(&self) -> Vec<Value>;
    /// Whether this provider owns `name`.
    fn handles(&self, name: &str) -> bool;
    /// Whether calling `name` requires interactive user approval under `policy`.
    fn needs_approval(&self, name: &str, policy: crate::engine::ApprovalPolicy) -> bool;
    /// Whether `name` is safe to automatically replay if interrupted mid-execution.
    /// Defaults to [`ReplayPolicy::Unsafe`] so side-effecting tools are never duplicated.
    fn replay_policy(&self, _name: &str) -> ReplayPolicy {
        ReplayPolicy::Unsafe
    }
    /// Executes the tool call and returns its output string.
    fn run(
        &self,
        name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>>;
}

/// Registry of user-defined custom command tools declared in `config.toml` (`[[tools]]`).
pub struct CustomToolRegistry {
    tools: Vec<crate::config::CustomToolConfig>,
    runner: Arc<dyn CommandRunner>,
}

impl CustomToolRegistry {
    pub fn new(tools: Vec<crate::config::CustomToolConfig>, runner: Arc<dyn CommandRunner>) -> Self {
        Self { tools, runner }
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
            crate::engine::ApprovalPolicy::Everything => !read_only,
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
            let args_val: Value = serde_json::from_str(if args_str.trim().is_empty() {
                "{}"
            } else {
                &args_str
            })
            .unwrap_or_else(|_| json!({}));
            let cmd = interpolate_custom_command(&tool.command, &args_val);
            match self
                .runner
                .run_streaming(&cmd, Duration::from_secs(DEFAULT_TIMEOUT), cancel, on_output)
                .await
            {
                Ok(out) => clip(&out.format(), MAX_RESULT),
                Err(e) => format!("Error: {e}"),
            }
        })
    }
}

fn interpolate_custom_command(template: &str, args: &Value) -> String {
    let mut cmd = template.to_string();
    if let Some(map) = args.as_object() {
        for (k, v) in map {
            let raw = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let quoted = shell_single_quote(&raw);
            cmd = cmd.replace(&format!("{{{{{k}}}}}"), &quoted);
        }
    }
    cmd
}

fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Direct local shell [`CommandRunner`] for standalone CLI/TUI sessions (no OS sandbox wrapper).
pub struct LocalShellRunner {
    cwd: PathBuf,
    shell_program: String,
    shell_label: String,
}

impl LocalShellRunner {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        #[cfg(unix)]
        let (shell_program, shell_label) = {
            let prog = std::env::var("SHELL")
                .ok()
                .filter(|s| !s.trim().is_empty() && Path::new(s).is_file())
                .unwrap_or_else(|| {
                    if Path::new("/bin/zsh").is_file() {
                        "/bin/zsh".to_string()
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
        }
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
        let mut cmd = std::process::Command::new(&self.shell_program);
        #[cfg(unix)]
        cmd.args(["-c", command]);
        #[cfg(windows)]
        cmd.args(["/C", command]);
        cmd.current_dir(&self.cwd);
        Box::pin(run_process_streaming(cmd, timeout, cancel, on_output))
    }
}

/// Optional mapper translating virtual paths (such as `/workspace/...` in a Linux VM) to host paths.
pub trait PathMapper: Send + Sync {
    fn to_host(&self, path: &Path) -> Option<PathBuf>;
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

/// Like [`run_process`], additionally streaming decoded stdout/stderr chunks to `on_output` live.
pub async fn run_process_streaming(
    mut std_command: std::process::Command,
    timeout: Duration,
    mut cancel: watch::Receiver<bool>,
    on_output: Option<OutputCallback>,
) -> Result<CommandOutput, String> {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut std_command, 0);

    let mut child = tokio::process::Command::from(std_command)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("couldn't start the shell: {e}"))?;

    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = child.stderr.take().expect("piped");
    let pid = child.id();

    struct GroupGuard(Option<u32>);
    impl Drop for GroupGuard {
        fn drop(&mut self) {
            #[cfg(unix)]
            if let Some(pid) = self.0 {
                let _ = std::process::Command::new("/bin/kill")
                    .args(["-KILL", &format!("-{pid}")])
                    .status();
            }
        }
    }
    let mut group_guard = GroupGuard(pid);

    let collect = async {
        let mut head = Vec::new();
        let mut tail = VecDeque::new();
        let mut total = 0usize;
        let mut push = |bytes: &[u8]| {
            total += bytes.len();
            if let Some(cb) = &on_output {
                cb(&String::from_utf8_lossy(bytes));
            }
            for &byte in bytes {
                if head.len() < OUTPUT_HEAD {
                    head.push(byte);
                } else {
                    tail.push_back(byte);
                    if tail.len() > OUTPUT_TAIL {
                        tail.pop_front();
                    }
                }
            }
        };
        let mut out_buf = [0u8; 8192];
        let mut err_buf = [0u8; 8192];
        let (mut out_done, mut err_done) = (false, false);
        while !(out_done && err_done) {
            tokio::select! {
                res = stdout.read(&mut out_buf), if !out_done => match res {
                    Ok(0) | Err(_) => out_done = true,
                    Ok(n) => push(&out_buf[..n]),
                },
                res = stderr.read(&mut err_buf), if !err_done => match res {
                    Ok(0) | Err(_) => err_done = true,
                    Ok(n) => push(&err_buf[..n]),
                },
            }
        }
        let status = child.wait().await;
        (head, tail, total, status)
    };

    let (head, tail, total, status) = tokio::select! {
        done = collect => {
            group_guard.0 = None;
            done
        }
        _ = tokio::time::sleep(timeout) => return Err(format!("the command was stopped after {} s", timeout.as_secs())),
        _ = wait_cancelled(&mut cancel) => return Err("the user stopped the command".to_string()),
    };

    let mut output = String::from_utf8_lossy(&head).into_owned();
    if !tail.is_empty() {
        let cut = total - head.len() - tail.len();
        if cut > 0 {
            output.push_str(&format!("\n… [{cut} bytes cut] …\n"));
        }
        output.push_str(&String::from_utf8_lossy(&tail.into_iter().collect::<Vec<u8>>()));
    }
    let exit_summary = match status {
        Ok(status) => status
            .code()
            .map_or("killed by a signal".into(), |c| format!("exit code {c}")),
        Err(e) => format!("unknown exit ({e})"),
    };
    Ok(CommandOutput { output, exit_summary })
}

async fn wait_cancelled(cancel: &mut watch::Receiver<bool>) {
    if *cancel.borrow() {
        return;
    }
    while cancel.changed().await.is_ok() {
        if *cancel.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

/// Lightweight content fingerprint for detecting external modifications between `read` and `edit`/`write`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: usize,
    hash: u64,
}

impl FileStamp {
    fn of(bytes: &[u8]) -> Self {
        // Fast FNV-1a 64-bit hash — catches same-millisecond external edits without extra deps.
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        Self { len: bytes.len(), hash: h }
    }
}

/// Thread-safe session tracker recording content fingerprints of files read or written by the agent.
///
/// Prevents `edit`/`write` from silently clobbering files that were modified externally (e.g. by
/// the user, `cargo fmt`, or `git checkout`) after the agent last read them.
#[derive(Debug, Default)]
pub struct FileReadTracker {
    stamps: Mutex<HashMap<PathBuf, FileStamp>>,
}

impl FileReadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, canonical_path: &Path, bytes: &[u8]) {
        self.stamps
            .lock()
            .unwrap()
            .insert(canonical_path.to_path_buf(), FileStamp::of(bytes));
    }

    /// Returns `false` when `canonical_path` was previously observed in this session and its
    /// on-disk contents have changed since then.
    pub fn is_fresh(&self, canonical_path: &Path, current_bytes: &[u8]) -> bool {
        let guard = self.stamps.lock().unwrap();
        if let Some(&recorded) = guard.get(canonical_path) {
            recorded == FileStamp::of(current_bytes)
        } else {
            true
        }
    }

    /// Updates the recorded stamp from disk if `canonical_path` is already tracked (used after a
    /// `post-edit` auto-formatter like `rustfmt` reformats an edited file).
    pub fn refresh_from_disk(&self, canonical_path: &Path) {
        let mut guard = self.stamps.lock().unwrap();
        if guard.contains_key(canonical_path)
            && let Ok(bytes) = std::fs::read(canonical_path)
        {
            guard.insert(canonical_path.to_path_buf(), FileStamp::of(&bytes));
        }
    }

    pub fn clear(&self) {
        self.stamps.lock().unwrap().clear();
    }
}

/// Optional post-edit checker command (e.g. `cargo check --message-format=short` or `tsc --noEmit`).
#[derive(Debug, Clone)]
pub struct PostEditChecker {
    pub command: String,
    pub timeout: Duration,
}

/// The folders the agent works in, and how it may use them.
pub struct Workspace {
    /// With symlinks resolved; the first is the main folder.
    folders: Vec<WorkspaceFolder>,
    /// Pluggable shell runner; `None` when commands are off.
    runner: Option<Arc<dyn CommandRunner>>,
    /// Optional virtual-path mapper (e.g. Linux VM `/workspace` → host path).
    path_mapper: Option<Arc<dyn PathMapper>>,
    /// Optional per-turn file checkpoint recorder for `/undo` and turn rewind.
    checkpoint: Option<Arc<CheckpointRecorder>>,
    /// Optional post-edit checker executed after successful `write`/`edit` calls.
    post_edit_check: Option<PostEditChecker>,
    /// Optional persistent LSP diagnostics manager queried after successful `write`/`edit` calls.
    lsp: Option<Arc<crate::lsp::LspManager>>,
    /// Session file-read tracker guarding against clobbering externally modified files.
    read_tracker: Arc<FileReadTracker>,
    edits: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Access {
    Read,
    Write,
}

impl Workspace {
    /// `folders` must exist; the first is the main one.
    pub fn new(
        folders: &[WorkspaceFolder],
        runner: Option<Arc<dyn CommandRunner>>,
        edits: bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!folders.is_empty(), "a project needs a folder");
        let folders = folders
            .iter()
            .map(|f| {
                Ok(WorkspaceFolder {
                    path: std::fs::canonicalize(&f.path)
                        .map_err(|e| anyhow::anyhow!("{}: {e}", f.path.display()))?,
                    writable: f.writable,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self {
            folders,
            runner,
            path_mapper: None,
            checkpoint: None,
            post_edit_check: None,
            lsp: None,
            read_tracker: Arc::new(FileReadTracker::new()),
            edits,
        })
    }

    pub fn with_read_tracker(mut self, tracker: Arc<FileReadTracker>) -> Self {
        self.read_tracker = tracker;
        self
    }

    /// Refreshes tracked file stamps from disk for `raw_paths` (call after `post-edit` auto-formatters).
    pub fn refresh_tracked_paths(&self, raw_paths: &[String]) {
        for raw in raw_paths {
            if let Ok(resolved) = self.resolve(raw, Access::Read) {
                self.read_tracker.refresh_from_disk(&resolved);
            }
        }
    }

    pub fn with_path_mapper(mut self, mapper: Arc<dyn PathMapper>) -> Self {
        self.path_mapper = Some(mapper);
        self
    }

    pub fn with_checkpoint(mut self, checkpoint: Arc<CheckpointRecorder>) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    pub fn with_post_edit_check(mut self, command: impl Into<String>, timeout: Duration) -> Self {
        let cmd = command.into();
        if !cmd.trim().is_empty() {
            self.post_edit_check = Some(PostEditChecker { command: cmd, timeout });
        }
        self
    }

    /// Attaches a persistent [`crate::lsp::LspManager`] for sub-second post-edit diagnostics.
    pub fn with_lsp(mut self, lsp: Arc<crate::lsp::LspManager>) -> Self {
        if lsp.is_active() {
            self.lsp = Some(lsp);
        }
        self
    }

    pub fn main(&self) -> &Path {
        &self.folders[0].path
    }

    /// The tools to offer the model, in OpenAI function-calling format.
    pub fn definitions(&self) -> Vec<Value> {
        let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required
                    }
                }
            })
        };
        let mut tools = vec![
            tool(
                "read",
                "Read a text file or list a directory.",
                json!({
                    "path": { "type": "string" },
                    "offset": { "type": "integer", "description": "1-based start line" },
                    "limit": { "type": "integer", "description": "Max lines (default 2000)" }
                }),
                &["path"],
            ),
            tool(
                "glob",
                "Find files by glob pattern (e.g. `**/*.rs`). Respects .gitignore.",
                json!({
                    "pattern": { "type": "string" },
                    "path": { "type": "string", "description": "Base dir (default: main folder)" }
                }),
                &["pattern"],
            ),
            tool(
                "grep",
                "Regex search across files (`file:line: text`). Respects .gitignore.",
                json!({
                    "pattern": { "type": "string", "description": "Regex; `(?i)` for case-insensitive" },
                    "path": { "type": "string" },
                    "include": { "type": "string", "description": "File glob filter, e.g. `*.rs`" }
                }),
                &["pattern"],
            ),
        ];
        if self.edits {
            tools.push(tool(
                "write",
                "Create or overwrite a file. Prefer `edit` for existing files.",
                json!({
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                }),
                &["path", "content"],
            ));
            tools.push(tool(
                "edit",
                "Replace text in a file (`old_string`/`new_string`, or atomic `edits` list). Read first.",
                json!({
                    "path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" },
                    "replace_all": { "type": "boolean" },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": { "type": "string" },
                                "new_string": { "type": "string" },
                                "replace_all": { "type": "boolean" }
                            },
                            "required": ["old_string", "new_string"]
                        }
                    }
                }),
                &["path"],
            ));
        }
        if let Some(runner) = &self.runner {
            let desc = if runner.is_sandboxed() {
                format!("Run a sandboxed {} command from the main folder.", runner.shell_description())
            } else {
                format!("Run a {} command in the main folder.", runner.shell_description())
            };
            tools.push(tool(
                "bash",
                &desc,
                json!({
                    "command": { "type": "string" },
                    "timeout": { "type": "integer", "description": "Timeout secs (default 120, max 600)" }
                }),
                &["command"],
            ));
        }
        tools
    }

    /// Runs a tool call; the returned text is what the model reads, errors included.
    pub async fn run(&self, name: &str, arguments: &str, cancel: watch::Receiver<bool>) -> String {
        self.run_streaming(name, arguments, cancel, None).await
    }

    /// Runs a tool call while optionally streaming live output chunks (e.g. for `bash`).
    pub async fn run_streaming(
        &self,
        name: &str,
        arguments: &str,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        self.run_streaming_for_call("", name, arguments, None, cancel, on_output)
            .await
    }

    /// Runs a tool call with optional temp-file output offloading capped at `max_inline_chars`.
    /// When `max_inline_chars` is `Some(cap)` and `call_id` is non-empty, oversized outputs are
    /// written in full to `<tmp>/entropy-out-<call_id>.txt` and a bounded head/tail + path is returned.
    pub async fn run_streaming_for_call(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        self.run_streaming_for_call_opts(
            call_id,
            name,
            arguments,
            max_inline_chars,
            false,
            cancel,
            on_output,
        )
        .await
    }

    /// Variant of [`Workspace::run_streaming_for_call`] allowing callers (such as `engine::run_turn`)
    /// to defer `post_edit_check` across contiguous `edit`/`write` calls so project-wide checkers
    /// run once per edit batch instead of failing noisily mid-refactor.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_streaming_for_call_opts(
        &self,
        call_id: &str,
        name: &str,
        arguments: &str,
        max_inline_chars: Option<usize>,
        defer_post_edit: bool,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> String {
        let raw_args = if arguments.trim().is_empty() { "{}" } else { arguments };
        let parsed = serde_json::from_str::<Value>(raw_args).or_else(|_| {
            let repaired = crate::wire::repair_tool_arguments(raw_args);
            serde_json::from_str::<Value>(&repaired)
        });
        let args: Value = match parsed {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return format!("Error: the arguments aren't a JSON object: {}", clip(arguments, 200)),
        };
        let read_budget = max_inline_chars.unwrap_or(MAX_RESULT);
        let result = match name {
            "read" => self.read(&args, read_budget),
            "glob" => self.glob(&args),
            "grep" => self.grep(&args),
            "write" if self.edits => self.write(&args),
            "edit" if self.edits => self.edit(&args),
            "bash" if self.runner.is_some() => self.bash(&args, cancel.clone(), on_output).await,
            _ => Err(format!("there is no tool called `{name}` here")),
        };
        match result {
            Ok(mut text) => {
                // `read` already enforces the exact line-boundary byte budget with an explicit
                // continuation header — never middle-chop it with `clip()` or `offload_if_large()`.
                if name == "read" {
                    return text;
                }
                if !defer_post_edit
                    && matches!(name, "write" | "edit")
                    && let Some(tail) = self.run_post_edit_check(&args, cancel).await
                {
                    text.push_str(&tail);
                }
                if let Some(cap) = max_inline_chars {
                    if !call_id.is_empty() {
                        offload_if_large(&text, call_id, cap)
                    } else {
                        clip(&text, cap)
                    }
                } else {
                    clip(&text, MAX_RESULT)
                }
            }
            Err(e) => format!("Error: {e}"),
        }
    }

    /// Runs the configured LSP diagnostics manager and/or shell `post_edit_check` once for a batch
    /// of edited paths.
    pub async fn run_post_edit_check_batch(
        &self,
        paths: &[String],
        cancel: watch::Receiver<bool>,
    ) -> Option<String> {
        let mut combined = String::new();

        if let Some(lsp) = &self.lsp {
            let resolved: Vec<PathBuf> = paths
                .iter()
                .filter_map(|raw| self.resolve(raw, Access::Read).ok())
                .collect();
            if let Some(lsp_diag) = lsp.diagnostics_for_paths(&resolved, cancel.clone()).await {
                combined.push_str(&lsp_diag);
            }
        }

        if let (Some(checker), Some(runner)) = (self.post_edit_check.as_ref(), self.runner.as_ref()) {
            let shell_diag = if checker.command.contains("{{path}}") {
                let mut diags = Vec::new();
                for raw_path in paths {
                    let cmd = checker
                        .command
                        .replace("{{path}}", &shell_single_quote(raw_path));
                    if let Some(d) =
                        exec_post_edit_cmd(runner.as_ref(), &cmd, checker.timeout, cancel.clone())
                            .await
                    {
                        diags.push(d);
                    }
                }
                (!diags.is_empty()).then(|| diags.join("\n"))
            } else {
                exec_post_edit_cmd(runner.as_ref(), &checker.command, checker.timeout, cancel).await
            };
            if let Some(d) = shell_diag {
                combined.push_str(&d);
            }
        }

        (!combined.is_empty()).then_some(combined)
    }

    async fn run_post_edit_check(&self, args: &Value, cancel: watch::Receiver<bool>) -> Option<String> {
        let raw_path = args.get("path").and_then(Value::as_str).unwrap_or("");
        self.run_post_edit_check_batch(&[raw_path.to_string()], cancel).await
    }

    /// `path` (relative to the main folder unless absolute) with symlinks resolved, if the
    /// project lets the agent use it so.
    fn resolve(&self, path: &str, access: Access) -> Result<PathBuf, String> {
        let path = path.trim();
        if path.is_empty() {
            return Err("no path given".into());
        }
        let mapped = self
            .path_mapper
            .as_ref()
            .and_then(|m| m.to_host(Path::new(path)));
        let path = match mapped {
            Some(host) => host,
            None => path.strip_prefix("~/").map_or_else(
                || PathBuf::from(path),
                |rest| directories::BaseDirs::new().map_or(PathBuf::from(path), |d| d.home_dir().join(rest)),
            ),
        };
        let joined = if path.is_absolute() { path } else { self.main().join(path) };
        let real = real_path(&joined).ok_or_else(|| format!("{}: can't resolve it", joined.display()))?;
        if access == Access::Read && is_offloaded_output_file(&real) {
            return Ok(real);
        }
        let folder = self
            .folders
            .iter()
            .filter(|f| real.starts_with(&f.path))
            .max_by_key(|f| f.path.as_os_str().len())
            .ok_or_else(|| format!("{} is outside the project's folders", real.display()))?;
        if access == Access::Write && !folder.writable {
            return Err(format!("{} is in a read-only folder of this project", real.display()));
        }
        Ok(real)
    }

    fn show(&self, path: &Path) -> String {
        match path.strip_prefix(self.main()) {
            Ok(rest) if rest.as_os_str().is_empty() => ".".into(),
            Ok(rest) => rest.display().to_string(),
            Err(_) => path.display().to_string(),
        }
    }

    fn read(&self, args: &Value, byte_budget: usize) -> Result<String, String> {
        let path = self.resolve(str_arg(args, "path")?, Access::Read)?;
        if path.is_dir() {
            return self.list(&path);
        }
        let shown = self.show(&path);
        let meta = std::fs::metadata(&path).map_err(|e| format!("{shown}: {e}"))?;
        if !meta.is_file() {
            return Err(format!("{shown} is not a regular file"));
        }
        if meta.len() > MAX_READ_FILE {
            return Err(format!("{shown} is too large to read ({} bytes)", meta.len()));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{shown}: {e}"))?;
        self.read_tracker.record(&path, &bytes);
        if bytes[..bytes.len().min(8000)].contains(&0) {
            return Ok(format!("{shown} is a binary file ({} bytes).", bytes.len()));
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            return Ok(format!("[{shown} — 0 lines (empty file)]\n"));
        }
        let total = lines.len();
        let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map_or(MAX_READ_LINES, |l| (l as usize).clamp(1, MAX_READ_LINES));
        if offset > total {
            return Err(format!("{shown} has only {total} lines"));
        }
        let max_end = (offset - 1 + limit).min(total);
        let num_width = total.to_string().len().max(3);
        // Reserve headroom for the header line so the full response stays within `byte_budget`.
        let header_reserve = shown.len() + 128;
        let body_budget = byte_budget.saturating_sub(header_reserve).max(512);

        let mut body = String::new();
        let mut end = offset - 1;
        let mut truncated_by_budget = false;

        for (i, line) in lines[offset - 1..max_end].iter().enumerate() {
            let line_no = offset + i;
            let formatted = format!(
                "{line_no:>num_width$} | {}\n",
                clip_inline(line, MAX_LINE)
            );
            if !body.is_empty() && body.len() + formatted.len() > body_budget {
                truncated_by_budget = true;
                break;
            }
            body.push_str(&formatted);
            end = line_no;
        }

        let header = if truncated_by_budget {
            let next = end + 1;
            format!(
                "[{shown} — lines {offset}–{end} of {total} (truncated at byte budget; call read(path={shown:?}, offset={next}) to continue)]\n"
            )
        } else if offset == 1 && end == total {
            format!("[{shown} — lines 1–{total} of {total} (complete file)]\n")
        } else if end < total {
            let next = end + 1;
            format!(
                "[{shown} — lines {offset}–{end} of {total} (call read(path={shown:?}, offset={next}) to continue)]\n"
            )
        } else {
            format!("[{shown} — lines {offset}–{end} of {total} (end of file)]\n")
        };

        let mut out = String::with_capacity(header.len() + body.len());
        out.push_str(&header);
        out.push_str(&body);
        Ok(out)
    }

    fn list(&self, dir: &Path) -> Result<String, String> {
        let mut entries: Vec<String> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", self.show(dir)))?
            .flatten()
            .map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if e.file_type().is_ok_and(|t| t.is_dir()) { format!("{name}/") } else { name }
            })
            .collect();
        entries.sort();
        let total = entries.len();
        entries.truncate(MAX_LISTED);
        let mut out = format!("{}/ ({total} entries)\n{}\n", self.show(dir), entries.join("\n"));
        if total > MAX_LISTED {
            out.push_str(&format!("({} more not shown)\n", total - MAX_LISTED));
        }
        Ok(out)
    }

    fn walk(&self, root: &Path, include: Option<&str>) -> Result<impl Iterator<Item = PathBuf>, String> {
        let mut builder = ignore::WalkBuilder::new(root);
        builder
            .hidden(false)
            .require_git(false)
            .filter_entry(|e| e.file_name() != ".git");
        // Build the include glob matcher separately instead of passing it to `builder.overrides(...)`:
        // in the `ignore` crate, positive `OverrideBuilder` rules take precedence over `.gitignore`
        // and would otherwise un-ignore `target/`, `node_modules/`, etc. on patterns like `*`.
        let matcher = match include {
            Some(pattern) => {
                let mut overrides = ignore::overrides::OverrideBuilder::new(root);
                overrides
                    .add(pattern)
                    .map_err(|e| format!("bad pattern {pattern}: {e}"))?;
                Some(overrides.build().map_err(|e| e.to_string())?)
            }
            None => None,
        };
        let root_owned = root.to_path_buf();
        Ok(builder
            .build()
            .flatten()
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .map(|e| e.into_path())
            .filter(move |path| match &matcher {
                Some(m) => {
                    let rel = path.strip_prefix(&root_owned).unwrap_or(path);
                    m.matched(rel, false).is_whitelist()
                }
                None => true,
            }))
    }

    fn glob(&self, args: &Value) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?;
        let root = self.resolve(args.get("path").and_then(Value::as_str).unwrap_or("."), Access::Read)?;
        let mut found: Vec<String> = self.walk(&root, Some(pattern))?.map(|p| self.show(&p)).collect();
        found.sort();
        if found.is_empty() {
            return Ok(format!("No files match {pattern}."));
        }
        let total = found.len();
        found.truncate(MAX_MATCHES);
        let mut out = found.join("\n") + "\n";
        if total > MAX_MATCHES {
            out.push_str(&format!("({} more; narrow the pattern)\n", total - MAX_MATCHES));
        }
        Ok(out)
    }

    fn grep(&self, args: &Value) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?;
        let regex = regex::Regex::new(pattern).map_err(|e| format!("bad regular expression: {e}"))?;
        let root = self.resolve(args.get("path").and_then(Value::as_str).unwrap_or("."), Access::Read)?;
        let files: Vec<PathBuf> = if root.is_file() {
            vec![root.clone()]
        } else {
            self.walk(&root, args.get("include").and_then(Value::as_str))?.collect()
        };
        let mut out = String::new();
        let mut matches = 0;
        for file in files {
            if std::fs::metadata(&file).map_or(true, |m| m.len() > MAX_SEARCHED_FILE) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&file) else { continue };
            if bytes[..bytes.len().min(8000)].contains(&0) {
                continue;
            }
            for (i, line) in String::from_utf8_lossy(&bytes).lines().enumerate() {
                if regex.is_match(line) {
                    matches += 1;
                    if matches <= MAX_MATCHES {
                        out.push_str(&format!("{}:{}: {}\n", self.show(&file), i + 1, clip_inline(line.trim(), 300)));
                    }
                }
            }
        }
        if matches == 0 {
            return Ok(format!("No matches for {pattern}."));
        }
        if matches > MAX_MATCHES {
            out.push_str(&format!("({} more matches; narrow the search)\n", matches - MAX_MATCHES));
        }
        Ok(out)
    }

    fn write(&self, args: &Value) -> Result<String, String> {
        let path = self.resolve(str_arg(args, "path")?, Access::Write)?;
        let content = str_arg(args, "content")?;
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("{} is a symlink", self.show(&path)));
        }
        let existed = path.exists();
        let before_bytes = existed.then(|| std::fs::read(&path).ok()).flatten();
        if let Some(bytes) = &before_bytes
            && !self.read_tracker.is_fresh(&path, bytes)
        {
            return Err(format!(
                "{} changed on disk since you last read it (modified externally or by a shell command). Call `read` on {} first before overwriting.",
                self.show(&path),
                self.show(&path),
            ));
        }
        let before = before_bytes.and_then(|b| String::from_utf8(b).ok());
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", self.show(parent)))?;
        }
        if let Some(ckpt) = &self.checkpoint {
            ckpt.record_before_write(&path);
        }
        std::fs::write(&path, content).map_err(|e| format!("{}: {e}", self.show(&path)))?;
        self.read_tracker.record(&path, content.as_bytes());
        let shown = self.show(&path);
        let mut msg = format!(
            "{} {} ({} lines).",
            if existed { "Replaced" } else { "Created" },
            shown,
            content.lines().count()
        );
        if let Some(prev) = before {
            let diff = edit::unified_diff(&shown, &prev, content, 2, 80);
            if !diff.is_empty() {
                msg.push_str("\n\n");
                msg.push_str(&diff);
            }
        }
        Ok(msg)
    }

    fn edit(&self, args: &Value) -> Result<String, String> {
        let path = self.resolve(str_arg(args, "path")?, Access::Write)?;
        let shown = self.show(&path);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{shown}: {e}"))?;
        if !self.read_tracker.is_fresh(&path, text.as_bytes()) {
            return Err(format!(
                "{shown} changed on disk since you last read it (modified externally or by a shell command). Call `read` on {shown} first before editing."
            ));
        }

        let outcome = if let Some(raw_edits) = args.get("edits") {
            let specs: Vec<EditSpec> = serde_json::from_value(raw_edits.clone())
                .map_err(|e| format!("invalid `edits` array: {e}"))?;
            edit::apply_multi_edit(&shown, &text, &specs)?
        } else {
            let old = str_arg(args, "old_string")?;
            let new = str_arg(args, "new_string")?;
            let all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
            edit::apply_edit(&shown, &text, old, new, all)?
        };

        if let Some(ckpt) = &self.checkpoint {
            ckpt.record_before_write(&path);
        }
        std::fs::write(&path, &outcome.updated).map_err(|e| format!("{shown}: {e}"))?;
        self.read_tracker.record(&path, outcome.updated.as_bytes());
        let note = if outcome.strategy == edit::MatchStrategy::Exact {
            String::new()
        } else {
            format!(" [{}]", outcome.strategy.label())
        };
        let mut summary = format!(
            "Edited {shown} ({} replacement{}){note}.",
            outcome.replacements,
            if outcome.replacements == 1 { "" } else { "s" }
        );
        if !outcome.diff.is_empty() {
            summary.push_str("\n\n");
            summary.push_str(&outcome.diff);
        }
        Ok(summary)
    }

    async fn bash(
        &self,
        args: &Value,
        cancel: watch::Receiver<bool>,
        on_output: Option<OutputCallback>,
    ) -> Result<String, String> {
        let command = str_arg(args, "command")?;
        let timeout = args
            .get("timeout")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_TIMEOUT)
            .clamp(1, MAX_TIMEOUT);
        let runner = self
            .runner
            .as_ref()
            .ok_or("commands are turned off for this project")?;
        let output = runner
            .run_streaming(command, Duration::from_secs(timeout), cancel, on_output)
            .await?;
        Ok(output.format())
    }
}

async fn exec_post_edit_cmd(
    runner: &dyn CommandRunner,
    cmd: &str,
    timeout: Duration,
    cancel: watch::Receiver<bool>,
) -> Option<String> {
    match runner.run(cmd, timeout, cancel).await {
        Ok(out) => {
            if out.exit_summary == "exit code 0" {
                None
            } else {
                let tail = tail_diagnostic(&out.output, POST_EDIT_TAIL_LINES, POST_EDIT_TAIL_CHARS);
                if tail.is_empty() {
                    Some(format!("\n\n[Post-edit check failed ({})]", out.exit_summary))
                } else {
                    Some(format!(
                        "\n\n[Post-edit check failed ({})]:\n{}",
                        out.exit_summary, tail
                    ))
                }
            }
        }
        Err(err) => Some(format!("\n\n[Post-edit check error: {err}]")),
    }
}

fn str_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("`{key}` is missing"))
}

/// `path` with symlinks resolved: its nearest existing ancestor resolved, the rest added.
/// Dangling symlinks are followed iteratively so a link inside the project cannot point
/// outside it; symlink loops and unresolved `..` climbs return `None`.
fn real_path(path: &Path) -> Option<PathBuf> {
    const MAX_SYMLINKS: usize = 40;
    let mut current = path.to_path_buf();
    let mut hops = 0usize;
    'resolve: loop {
        let mut existing = current.clone();
        let mut rest = Vec::new();
        loop {
            if let Ok(resolved) = std::fs::canonicalize(&existing) {
                return Some(rest.into_iter().rev().fold(resolved, |p: PathBuf, part| p.join(part)));
            }
            if std::fs::symlink_metadata(&existing).is_ok_and(|m| m.file_type().is_symlink()) {
                hops += 1;
                if hops > MAX_SYMLINKS {
                    return None;
                }
                let target = std::fs::read_link(&existing).ok()?;
                let base = if target.is_absolute() {
                    target
                } else {
                    let parent = existing.parent()?;
                    let resolved_parent = std::fs::canonicalize(parent).ok()?;
                    lexical_join(&resolved_parent, &target)?
                };
                current = rest.into_iter().rev().fold(base, |p: PathBuf, part| p.join(part));
                continue 'resolve;
            }
            match existing.components().next_back()? {
                std::path::Component::Normal(name) => rest.push(name.to_owned()),
                std::path::Component::CurDir => {}
                _ => return None,
            }
            existing = existing.parent()?.to_path_buf();
        }
    }
}

fn lexical_join(base: &Path, rel: &Path) -> Option<PathBuf> {
    let mut out = base.to_path_buf();
    for component in rel.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            std::path::Component::Normal(part) => out.push(part),
            _ => return None,
        }
    }
    Some(out)
}

/// Dynamic inline tool-output character cap scaled to the model's context window:
/// ~10 KB at 32k, ~20 KB at 64k, up to 30 KB at 128k+.
pub fn inline_output_cap(context_window: u64) -> usize {
    if context_window <= 16_384 {
        6_000
    } else if context_window <= 32_768 {
        let t = (context_window - 16_384) as f64 / 16_384.0;
        (8_000.0 + t * 2_000.0).round() as usize
    } else if context_window <= 65_536 {
        let t = (context_window - 32_768) as f64 / 32_768.0;
        (10_000.0 + t * 10_000.0).round() as usize
    } else {
        let t = ((context_window - 65_536) as f64 / 65_536.0).min(1.0);
        (20_000.0 + t * 10_000.0).round() as usize
    }
}

/// If `text` exceeds `max_inline_chars`, writes the full output to `<tmp>/entropy-out-<call_id>.txt`
/// and returns a bounded head/tail snippet pointing to the file for on-demand `read(offset, limit)` / `grep`.
pub fn offload_if_large(text: &str, call_id: &str, max_inline_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_inline_chars {
        return text.to_string();
    }
    let safe_id: String = call_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(64)
        .collect();
    let safe_id = if safe_id.is_empty() { "call".to_string() } else { safe_id };
    let path = std::env::temp_dir().join(format!("entropy-out-{safe_id}.txt"));

    let head_len = (max_inline_chars * 3) / 5;
    let tail_len = max_inline_chars.saturating_sub(head_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(count.saturating_sub(tail_len)).collect();
    let omitted = count.saturating_sub(head.chars().count() + tail.chars().count());
    let total_lines = text.lines().count();

    if std::fs::write(&path, text).is_ok() {
        let canonical = std::fs::canonicalize(&path).unwrap_or(path);
        format!(
            "{head}\n… [{omitted} chars omitted; full output ({} bytes, {total_lines} lines) saved to {} — use `read(path, offset, limit)` or `grep`] …\n{tail}",
            text.len(),
            canonical.display()
        )
    } else {
        format!("{head}\n… [{omitted} characters cut] …\n{tail}")
    }
}

fn is_offloaded_output_file(real: &Path) -> bool {
    let Ok(tmp_dir) = std::fs::canonicalize(std::env::temp_dir()) else {
        return false;
    };
    if real.parent() != Some(tmp_dir.as_path()) {
        return false;
    }
    real.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.starts_with("entropy-out-") && name.ends_with(".txt"))
}

fn tail_diagnostic(output: &str, max_lines: usize, max_chars: usize) -> String {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    let joined = lines[start..].join("\n");
    if joined.chars().count() <= max_chars {
        joined
    } else {
        let count = joined.chars().count();
        let tail: String = joined.chars().skip(count.saturating_sub(max_chars)).collect();
        format!("…{tail}")
    }
}

/// `line` cut to about `max` characters **inline on a single line** with no embedded newlines,
/// keeping its start and end (`{head} … [N chars omitted] … {tail}`).
pub fn clip_inline(line: &str, max: usize) -> String {
    let count = line.chars().count();
    if count <= max {
        return line.to_string();
    }
    let head_len = max * 2 / 3;
    let tail_len = max / 3;
    let head: String = line.chars().take(head_len).collect();
    let tail: String = line.chars().skip(count.saturating_sub(tail_len)).collect();
    let omitted = count.saturating_sub(head.chars().count() + tail.chars().count());
    format!("{head} … [{omitted} chars omitted] … {tail}")
}

/// `text` cut to about `max` characters, keeping its start and end.
pub fn clip(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    let head: String = text.chars().take(max * 2 / 3).collect();
    let tail: String = text.chars().skip(count - max / 3).collect();
    format!(
        "{head}\n… [{} characters cut] …\n{tail}",
        count - head.chars().count() - tail.chars().count()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(name: &str) -> (PathBuf, Workspace) {
        let root = std::env::temp_dir().join(format!("entropy-tools-{name}-{}", std::process::id()));
        let main = root.join("app");
        let docs = root.join("docs");
        std::fs::create_dir_all(main.join("src")).unwrap();
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(main.join("src/lib.rs"), "fn one() {}\nfn two() {}\n").unwrap();
        std::fs::write(main.join(".gitignore"), "target/\n").unwrap();
        std::fs::create_dir_all(main.join("target")).unwrap();
        std::fs::write(main.join("target/out.rs"), "fn one() {}\n").unwrap();
        std::fs::write(docs.join("guide.md"), "# Guide\n").unwrap();
        std::fs::write(root.join("secret.txt"), "key").unwrap();
        let folders = [
            WorkspaceFolder { path: main, writable: true },
            WorkspaceFolder { path: docs, writable: false },
        ];
        (root.clone(), Workspace::new(&folders, None, true).unwrap())
    }

    async fn run(ws: &Workspace, name: &str, args: Value) -> String {
        ws.run(name, &args.to_string(), watch::channel(false).1).await
    }

    #[tokio::test]
    async fn reads_only_inside_the_project() {
        let (root, ws) = workspace("read");
        let full = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
        assert!(full.starts_with("[src/lib.rs — lines 1–2 of 2 (complete file)]\n"), "{full}");
        assert!(full.contains("  2 | fn two() {}"), "{full}");

        let slice = run(&ws, "read", json!({"path": "src/lib.rs", "offset": 2})).await;
        assert!(slice.starts_with("[src/lib.rs — lines 2–2 of 2 (end of file)]\n"), "{slice}");
        assert!(run(&ws, "read", json!({"path": root.join("docs/guide.md")})).await.contains("# Guide"));
        assert!(run(&ws, "read", json!({"path": "../secret.txt"})).await.contains("outside the project's folders"));
        assert!(run(&ws, "read", json!({"path": "src"})).await.contains("lib.rs"));
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn read_stops_at_line_boundary_with_continuation_and_inline_line_truncation() {
        let (root, ws) = workspace("read-budget");
        let content: String = (1..=100)
            .map(|i| format!("    <div class=\"row-{i:03}\">payload-{i:03}</div>\n"))
            .collect();
        std::fs::write(root.join("app/presentation.html"), &content).unwrap();

        // Small byte budget forces clean line-boundary stop with exact continuation offset.
        let page1 = ws
            .run_streaming_for_call(
                "c_read_1",
                "read",
                &json!({"path": "presentation.html"}).to_string(),
                Some(1_000),
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(page1.starts_with("[presentation.html — lines 1–"), "{page1}");
        assert!(page1.contains("truncated at byte budget; call read(path=\"presentation.html\", offset="), "{page1}");
        // Must NEVER middle-chop via `clip()` or offload to temp file.
        assert!(!page1.contains("characters cut"), "{page1}");
        assert!(!page1.contains("entropy-out-"), "{page1}");
        // Delimiter keeps HTML indentation clean and distinct from line numbers.
        assert!(page1.contains("  1 |     <div class=\"row-001\">"), "{page1}");

        // Extract exact continuation offset from header and verify seamless resume.
        let next_offset: usize = page1
            .split("offset=")
            .nth(1)
            .unwrap()
            .split(')')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let page2 = ws
            .run_streaming_for_call(
                "c_read_2",
                "read",
                &json!({"path": "presentation.html", "offset": next_offset}).to_string(),
                Some(1_000),
                watch::channel(false).1,
                None,
            )
            .await;
        assert!(page2.starts_with(&format!("[presentation.html — lines {next_offset}–")), "{page2}");
        assert!(page2.contains(&format!("row-{next_offset:03}")), "{page2}");

        // Overlong single line must be truncated inline with NO embedded newline.
        let long_line = format!("{}{}", "A".repeat(1_500), "B".repeat(1_500));
        std::fs::write(root.join("app/long.txt"), format!("{long_line}\nsecond\n")).unwrap();
        let long_read = run(&ws, "read", json!({"path": "long.txt"})).await;
        let out_lines: Vec<&str> = long_read.lines().collect();
        // Header + 2 lines = exactly 3 lines total (no embedded newline from single-line truncation!).
        assert_eq!(out_lines.len(), 3, "unexpected newlines in:\n{long_read}");
        assert!(out_lines[1].contains(" … [") && out_lines[1].contains(" chars omitted] … "), "{}", out_lines[1]);
        assert!(out_lines[2].contains("  2 | second"), "{}", out_lines[2]);

        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn changes_only_writable_folders() {
        let (root, ws) = workspace("write");
        assert!(
            run(&ws, "write", json!({"path": "src/new/mod.rs", "content": "a\nb\n"}))
                .await
                .starts_with("Created src/new/mod.rs (2 lines)")
        );
        assert!(run(&ws, "write", json!({"path": root.join("docs/x.md"), "content": "x"})).await.contains("read-only folder"));
        assert!(run(&ws, "write", json!({"path": "../escape.txt", "content": "x"})).await.contains("outside"));
        assert!(!root.join("escape.txt").exists());
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn edits_exact_multi_and_returns_diff() {
        let (root, ws) = workspace("edit");
        let edit = |old: &str, new: &str, all: bool| {
            json!({"path": "src/lib.rs", "old_string": old, "new_string": new, "replace_all": all})
        };
        assert!(run(&ws, "edit", edit("fn ", "pub fn ", false)).await.contains("appears 2 times"));
        let res = run(&ws, "edit", edit("fn two", "fn second", false)).await;
        assert!(res.starts_with("Edited src/lib.rs (1 replacement)."), "{res}");
        assert!(res.contains("-fn two() {}") && res.contains("+fn second() {}"), "{res}");

        let multi = run(
            &ws,
            "edit",
            json!({
                "path": "src/lib.rs",
                "edits": [
                    {"old_string": "fn one()", "new_string": "pub fn one()"},
                    {"old_string": "fn second()", "new_string": "pub fn second()"}
                ]
            }),
        )
        .await;
        assert!(multi.starts_with("Edited src/lib.rs (2 replacements)."), "{multi}");
        assert_eq!(
            std::fs::read_to_string(root.join("app/src/lib.rs")).unwrap(),
            "pub fn one() {}\npub fn second() {}\n"
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn searches_skip_ignored_files() {
        let (root, ws) = workspace("search");
        assert_eq!(run(&ws, "glob", json!({"pattern": "*.rs"})).await, "src/lib.rs\n");
        let all = run(&ws, "glob", json!({"pattern": "*"})).await;
        assert!(all.contains("src/lib.rs"), "expected src/lib.rs in {all}");
        assert!(!all.contains("ignored"), "glob('*') must respect .gitignore, got: {all}");
        assert_eq!(run(&ws, "grep", json!({"pattern": "fn one"})).await, "src/lib.rs:1: fn one() {}\n");
        let inc = run(&ws, "grep", json!({"pattern": ".", "include": "*"})).await;
        assert!(!inc.contains("ignored"), "grep(include='*') must respect .gitignore, got: {inc}");
        assert!(run(&ws, "grep", json!({"pattern": "Guide", "path": root.join("docs")})).await.contains("guide.md:1: # Guide"));
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn refuses_what_the_project_turned_off() {
        let (root, _) = workspace("off");
        let ws = Workspace::new(&[WorkspaceFolder { path: root.join("app"), writable: true }], None, false).unwrap();
        let names: Vec<String> = ws.definitions().iter().map(|t| t["function"]["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, ["read", "glob", "grep"]);
        assert!(run(&ws, "bash", json!({"command": "ls"})).await.contains("no tool called `bash`"));
        assert!(run(&ws, "write", json!({"path": "x", "content": ""})).await.contains("no tool called"));
        std::fs::remove_dir_all(root).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dangling_symlinks_cannot_escape_project_on_write() {
        let (root, ws) = workspace("symlink-escape");
        let outside = root.join("outside-new.txt");
        let abs_link = root.join("app/abs-link");
        let rel_link = root.join("app/rel-link");
        std::os::unix::fs::symlink(&outside, &abs_link).unwrap();
        std::os::unix::fs::symlink("../outside-rel.txt", &rel_link).unwrap();
        assert!(run(&ws, "write", json!({"path": "abs-link", "content": "pwn"})).await.starts_with("Error:"));
        assert!(!outside.exists());
        assert!(run(&ws, "write", json!({"path": "rel-link", "content": "pwn"})).await.starts_with("Error:"));
        assert!(!root.join("outside-rel.txt").exists());
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn clips_long_text_at_both_ends() {
        let text = "a".repeat(100) + &"b".repeat(100);
        let clipped = clip(&text, 30);
        assert!(clipped.starts_with("aaaaaaaaaaaaaaaaaaaa\n…") && clipped.ends_with("bbbbbbbbbb"), "{clipped}");
    }

    #[test]
    fn inline_output_cap_scales_with_context_window() {
        let cap_32k = inline_output_cap(32_768);
        let cap_64k = inline_output_cap(65_536);
        assert!((8_000..=12_000).contains(&cap_32k), "32k cap was {cap_32k}");
        assert!((16_000..=24_000).contains(&cap_64k), "64k cap was {cap_64k}");
        assert!(cap_64k > cap_32k);
    }

    #[tokio::test]
    async fn offloads_large_output_and_allows_readonly_read_and_grep() {
        let (root, ws) = workspace("offload");
        let lines: Vec<String> = (1..=600)
            .map(|i| format!("line-{i:04}: payload needle-{i}"))
            .collect();
        let big = lines.join("\n") + "\n";
        let call_id = format!("test_offload_{}", std::process::id());
        let offloaded = offload_if_large(&big, &call_id, 1_000);
        assert!(offloaded.contains("entropy-out-"), "{offloaded}");
        assert!(offloaded.contains("saved to "), "{offloaded}");

        let path = std::fs::canonicalize(
            std::env::temp_dir().join(format!("entropy-out-{call_id}.txt")),
        )
        .unwrap();
        // Workspace read and grep can inspect the offloaded file.
        let read_res = run(&ws, "read", json!({"path": path, "offset": 250, "limit": 5})).await;
        assert!(read_res.contains("line-0250: payload needle-250"), "{read_res}");
        let grep_res = run(&ws, "grep", json!({"pattern": "needle-0?333", "path": path})).await;
        assert!(grep_res.contains("needle-333"), "{grep_res}");
        // Writing to an offloaded temp file is still forbidden.
        let write_res = run(&ws, "write", json!({"path": path, "content": "nope"})).await;
        assert!(write_res.starts_with("Error:"), "{write_res}");

        let _ = std::fs::remove_file(&path);
        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn post_edit_check_appends_error_tail_only_on_failure() {
        let (root, _) = workspace("postcheck");
        let main = root.join("app");
        let runner = Arc::new(LocalShellRunner::new(&main));
        let folders = [WorkspaceFolder { path: main.clone(), writable: true }];

        // Failing check appends concise tail.
        let ws_fail = Workspace::new(&folders, Some(runner.clone()), true)
            .unwrap()
            .with_post_edit_check("echo 'err line 1' && exit 1", Duration::from_secs(5));
        let res = run(
            &ws_fail,
            "edit",
            json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_b() {}"}),
        )
        .await;
        assert!(res.contains("Edited src/lib.rs"), "{res}");
        assert!(res.contains("[Post-edit check failed (exit code 1)]"), "{res}");
        assert!(res.contains("err line 1"), "{res}");

        // Passing check appends nothing.
        let ws_ok = Workspace::new(&folders, Some(runner), true)
            .unwrap()
            .with_post_edit_check("echo 'all good'", Duration::from_secs(5));
        let res_ok = run(
            &ws_ok,
            "edit",
            json!({"path": "src/lib.rs", "old_string": "fn two_b() {}", "new_string": "fn two_c() {}"}),
        )
        .await;
        assert!(!res_ok.contains("Post-edit check"), "{res_ok}");

        std::fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn stale_file_guard_rejects_edit_after_external_modification() {
        let (root, ws) = workspace("stale-guard");
        let file = root.join("app/src/lib.rs");

        // 1. Agent reads the file -> tracker records stamp.
        let read_out = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
        assert!(read_out.contains("fn one()"));

        // 2. Agent's own consecutive edits succeed because tracker updates after each edit.
        let edit1 = run(
            &ws,
            "edit",
            json!({"path": "src/lib.rs", "old_string": "fn one() {}", "new_string": "fn one_v2() {}"}),
        )
        .await;
        assert!(edit1.starts_with("Edited src/lib.rs"), "{edit1}");

        // 3. External modification (e.g. user edit or `git checkout`) invalidates the recorded stamp.
        std::fs::write(&file, "fn one_v2() {}\nfn two() {}\nfn external() {}\n").unwrap();

        let stale_edit = run(
            &ws,
            "edit",
            json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_v2() {}"}),
        )
        .await;
        assert!(stale_edit.contains("changed on disk since you last read it"), "{stale_edit}");

        let stale_write = run(
            &ws,
            "write",
            json!({"path": "src/lib.rs", "content": "clobbered\n"}),
        )
        .await;
        assert!(stale_write.contains("changed on disk since you last read it"), "{stale_write}");

        // 4. Re-reading refreshes the stamp so editing succeeds again.
        let _ = run(&ws, "read", json!({"path": "src/lib.rs"})).await;
        let fresh_edit = run(
            &ws,
            "edit",
            json!({"path": "src/lib.rs", "old_string": "fn two() {}", "new_string": "fn two_v2() {}"}),
        )
        .await;
        assert!(fresh_edit.starts_with("Edited src/lib.rs"), "{fresh_edit}");

        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn replay_policy_defaults_unsafe_except_readonly_tools() {
        assert_eq!(replay_policy("read"), ReplayPolicy::Safe);
        assert_eq!(replay_policy("glob"), ReplayPolicy::Safe);
        assert_eq!(replay_policy("grep"), ReplayPolicy::Safe);
        assert_eq!(replay_policy("subagent"), ReplayPolicy::Safe);
        assert_eq!(replay_policy("mcp_discover"), ReplayPolicy::Safe);

        assert_eq!(replay_policy("edit"), ReplayPolicy::Unsafe);
        assert_eq!(replay_policy("write"), ReplayPolicy::Unsafe);
        assert_eq!(replay_policy("bash"), ReplayPolicy::Unsafe);
        assert_eq!(replay_policy("unknown_custom_tool"), ReplayPolicy::Unsafe);

        let runner = Arc::new(LocalShellRunner::new(std::env::temp_dir()));
        let reg = CustomToolRegistry::new(
            vec![
                crate::config::CustomToolConfig {
                    name: "status".into(),
                    description: "read-only status".into(),
                    command: "echo ok".into(),
                    read_only: true,
                    parameters: None,
                },
                crate::config::CustomToolConfig {
                    name: "deploy".into(),
                    description: "deploy".into(),
                    command: "echo deploy".into(),
                    read_only: false,
                    parameters: None,
                },
            ],
            runner,
        );
        assert_eq!(reg.replay_policy("status"), ReplayPolicy::Safe);
        assert_eq!(reg.replay_policy("deploy"), ReplayPolicy::Unsafe);
    }
}
