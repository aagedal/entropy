//! Process execution, streaming shell runners (`CommandRunner`), and extensible `ToolProvider` / custom tools.

use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::sync::watch;

use super::{MAX_RESULT, ReplayPolicy, clip};

/// Bytes of command output kept from its start and its end.
pub const OUTPUT_HEAD: usize = 64 << 10;
pub const OUTPUT_TAIL: usize = 64 << 10;
pub const DEFAULT_TIMEOUT: u64 = 120;
pub const MAX_TIMEOUT: u64 = 600;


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

pub(super) fn shell_single_quote(s: &str) -> String {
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

