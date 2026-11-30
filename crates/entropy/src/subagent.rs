//! Built-in read-only sub-agent runner shared by the Entropy TUI and host apps (such as Agent Superviser).
//!
//! Sub-agents run in an isolated context window with read-only tools (`read`, `glob`, `grep`),
//! streaming progress and token usage through [`SubagentObserver`], persisting linked child
//! transcripts to [`ChatStore`], and performing a final no-tools synthesis pass if they reach
//! [`MAX_SUBAGENT_STEPS`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::approval::{ApprovalRules, extract_bash_command};
use crate::chat::{Chat, ChatStore};
use crate::context::{self, ContextBudget, PruneState};
use crate::engine::{
    DoomLoopGuard, ModelEndpoint, SessionManager, StreamReply, SubagentHandler, TokenUsage,
    ToolCall,
};
use crate::git::EphemeralWorktree;
use crate::lsp::LspManager;
use crate::models::is_local_url;
use crate::sandbox::{SandboxMode, SandboxedShellRunner};
use crate::tools::{
    CommandRunner, LocalShellRunner, Workspace, WorkspaceFolder, clip, inline_output_cap,
    offload_if_large,
};

/// Maximum steps an isolated read-only sub-agent may take before summarizing.
pub const MAX_SUBAGENT_STEPS: usize = 12;
/// Default wall-clock research budget for local sub-agents (leaves headroom for synthesis).
pub const DEFAULT_LOCAL_SUBAGENT_DURATION_SECS: u64 = 180;
/// Default wall-clock research budget for cloud sub-agents.
pub const DEFAULT_CLOUD_SUBAGENT_DURATION_SECS: u64 = 240;

const NOT_RUN: &str = "Not run: the user stopped the agent.";

/// Resource guardrails controlling when an isolated sub-agent wraps up and synthesizes findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubagentBudget {
    /// Maximum tool-calling steps before forcing a final no-tools synthesis pass.
    pub max_steps: usize,
    /// Optional cumulative total-token cap across sub-agent steps before forcing synthesis.
    pub max_tokens: Option<u64>,
    /// Optional wall-clock duration cap for the research loop before forcing synthesis.
    pub max_duration: Option<Duration>,
}

impl SubagentBudget {
    /// Adaptive defaults tuned to `endpoint`'s context window and locality:
    /// prevents local sub-agents from burning 300k+ tokens or timing out before synthesis.
    pub fn for_endpoint(endpoint: &ModelEndpoint) -> Self {
        let local = is_local_url(&endpoint.completions_url);
        let max_tokens = endpoint
            .context_window
            .saturating_mul(3)
            .clamp(48_000, 196_608);
        let max_secs = if local {
            DEFAULT_LOCAL_SUBAGENT_DURATION_SECS
        } else {
            DEFAULT_CLOUD_SUBAGENT_DURATION_SECS
        };
        Self {
            max_steps: MAX_SUBAGENT_STEPS,
            max_tokens: Some(max_tokens),
            max_duration: Some(Duration::from_secs(max_secs)),
        }
    }

    /// Applies optional config overrides (`Some(0)` explicitly disables token or duration caps).
    pub fn with_overrides(
        mut self,
        max_steps: Option<usize>,
        max_tokens: Option<u64>,
        max_duration_secs: Option<u64>,
    ) -> Self {
        if let Some(steps) = max_steps {
            self.max_steps = steps.max(1);
        }
        if let Some(tokens) = max_tokens {
            self.max_tokens = (tokens > 0).then_some(tokens);
        }
        if let Some(secs) = max_duration_secs {
            self.max_duration = (secs > 0).then(|| Duration::from_secs(secs));
        }
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetStopReason {
    StepLimit,
    TokenBudget,
    TimeBudget,
}

/// Execution mode for an isolated sub-agent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SubagentMode {
    /// Strictly read-only (`read`, `glob`, `grep`). Safe for parallel batches and crash replay.
    #[default]
    ReadOnly,
    /// Read-only files plus shell verification (`bash`) without polluting main context.
    Verify,
    /// Full read/edit/write/bash inside an ephemeral detached `git worktree`; returns a unified diff & patch.
    Worktree,
}

impl SubagentMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "verify" | "test" | "check" => Self::Verify,
            "worktree" | "write" | "edit" | "implement" => Self::Worktree,
            _ => Self::ReadOnly,
        }
    }

    /// Parses the requested [`SubagentMode`] from raw JSON `subagent` tool arguments.
    pub fn from_args(raw_args: &str) -> Self {
        serde_json::from_str::<Value>(raw_args)
            .ok()
            .and_then(|v| v.get("mode").and_then(Value::as_str).map(Self::parse))
            .unwrap_or(Self::ReadOnly)
    }

    pub fn is_readonly(self) -> bool {
        self == Self::ReadOnly
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Verify => "verify",
            Self::Worktree => "worktree",
        }
    }
}

/// Optional host capabilities granted to non-read-only sub-agents (`verify` / `worktree`).
#[derive(Clone, Default)]
pub struct SubagentCapabilities {
    /// Shell runner used by `verify` mode (and indicates shell execution is enabled for `worktree`).
    pub runner: Option<Arc<dyn CommandRunner>>,
    /// OS sandbox policy applied to shell commands spawned inside an ephemeral `worktree`.
    pub sandbox: SandboxMode,
    /// Extra writable cache directories forwarded to `SandboxedShellRunner` inside `worktree` mode.
    pub sandbox_writable_paths: Vec<std::path::PathBuf>,
    /// Whether writable `worktree` sub-agents are permitted (disabled in Plan / `--no-edits` mode).
    pub allow_worktree: bool,
    /// Approval/denylist rules enforced on shell commands inside `verify` / `worktree` sub-agents.
    pub rules: ApprovalRules,
}

/// Parsed fields from a `subagent` tool call.
#[derive(Debug, Clone)]
pub struct SubagentRequest {
    pub id: String,
    pub role: String,
    pub title: String,
    pub prompt: String,
    pub mode: SubagentMode,
}

impl SubagentRequest {
    pub fn from_call(call: &ToolCall) -> Result<Self, String> {
        let args: Value = serde_json::from_str(if call.arguments.trim().is_empty() {
            "{}"
        } else {
            &call.arguments
        })
        .unwrap_or_else(|_| json!({}));
        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .map(SubagentMode::parse)
            .unwrap_or(SubagentMode::ReadOnly);
        let default_role = match mode {
            SubagentMode::ReadOnly => "Explore",
            SubagentMode::Verify => "Verify",
            SubagentMode::Worktree => "Implement",
        };
        let role = title_case_role(args["role"].as_str().unwrap_or(default_role));
        let title = args["description"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Investigate codebase")
            .trim()
            .to_string();
        let prompt = args["prompt"]
            .as_str()
            .or_else(|| args["task"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if prompt.is_empty() {
            return Err("Error: subagent requires a non-empty `prompt`.".into());
        }
        Ok(Self {
            id: call.id.clone(),
            role,
            title,
            prompt,
            mode,
        })
    }
}

/// Builds an isolated read-only [`SubagentRequest`] for reviewing a collected [`crate::git::ReviewDiff`].
///
/// Keeps base prompt and tool schemas completely untouched while letting the reviewer use `read`,
/// `glob`, and `grep` to inspect surrounding context, call sites, and any truncated/untracked files.
pub fn build_review_request(
    call_id: impl Into<String>,
    review: &crate::git::ReviewDiff,
    focus: Option<&str>,
    max_diff_chars: usize,
) -> SubagentRequest {
    let mut prompt = format!(
        "Perform a thorough, high-signal code review of {}.\n\
         Prioritize concrete bugs, logic/edge-case flaws, security/data-loss risks, concurrency issues, regressions, and missing tests.\n\
         Skip formatting/style nitpicks unless they mask a real bug. Use `read`, `grep`, and `glob` to inspect surrounding code, callers, or untracked files before reporting an issue.\n\
         Group findings by severity (`Critical`, `Warning`, `Suggestion`) with exact `path:line` citations and concrete fixes; if everything looks solid, state that clearly.\n",
        review.label
    );

    if let Some(f) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str(&format!("\nFocus area requested by user: {f}\n"));
    }

    if !review.stat.trim().is_empty() {
        prompt.push_str("\n## Diff summary (`git diff --stat`)\n```\n");
        prompt.push_str(review.stat.trim());
        prompt.push_str("\n```\n");
    }

    if !review.untracked.is_empty() {
        prompt.push_str("\n## Untracked files (inspect with `read` as needed)\n");
        for file in review.untracked.iter().take(40) {
            prompt.push_str(&format!("- `{file}`\n"));
        }
        if review.untracked.len() > 40 {
            prompt.push_str(&format!("- … ({} more)\n", review.untracked.len() - 40));
        }
    }

    if !review.diff.trim().is_empty() {
        let cap = max_diff_chars.max(4_000);
        let diff_chars = review.diff.chars().count();
        let clipped = if diff_chars > cap {
            let head: String = review.diff.chars().take(cap).collect();
            format!(
                "{head}\n… [diff truncated at {cap} of {diff_chars} chars; use `read` / `grep` on files from the diff summary to inspect the rest]"
            )
        } else {
            review.diff.trim_end().to_string()
        };
        prompt.push_str("\n## Unified diff\n```diff\n");
        prompt.push_str(&clipped);
        prompt.push_str("\n```\n");
    }

    SubagentRequest {
        id: call_id.into(),
        role: "Code Review".into(),
        title: format!("Review {}", review.label),
        prompt,
        mode: SubagentMode::ReadOnly,
    }
}

/// Optional persistence target for saving a sub-agent's full transcript as a linked child chat.
#[derive(Debug, Clone)]
pub struct SubagentPersistence {
    pub store: ChatStore,
    pub project_id: String,
}

/// Lifecycle and progress events emitted during a sub-agent run.
#[derive(Debug, Clone)]
pub enum SubagentEvent {
    Started {
        id: String,
        parent_chat: String,
        child_chat: Option<String>,
        role: String,
        title: String,
        prompt: String,
        model_label: String,
    },
    StepStarted {
        id: String,
        step_id: String,
        verb: String,
        subject: String,
    },
    StepFinished {
        id: String,
        step_id: String,
        failed: bool,
        preview: String,
        full_output: String,
    },
    Usage {
        id: String,
        usage: TokenUsage,
    },
    LiveText {
        id: String,
        text: String,
    },
    Completed {
        id: String,
        result: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
    Cancelled {
        id: String,
        reason: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
    Failed {
        id: String,
        error: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
    },
}

/// Observer receiving live progress updates from [`run_subagent_loop`].
pub trait SubagentObserver: Send + Sync {
    fn on_event(&self, event: SubagentEvent);
}

/// Outcome of a read-only sub-agent run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentOutcome {
    Completed(String),
    Cancelled(String),
}

/// Runs a focused read-only sub-agent turn loop against `endpoint` over `folders`.
///
/// Supports both `parent_cancel` (the parent turn stopping) and an optional dedicated
/// `subagent_cancel` (e.g. pressing `x` in `/agents` to cancel one sub-agent).
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    parent_cancel: watch::Receiver<bool>,
    subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
) -> String {
    run_subagent_loop_with_options(
        project_name,
        parent_chat_id,
        folders,
        endpoint,
        model_label,
        req,
        parent_cancel,
        subagent_cancel,
        observer,
        None,
        MAX_SUBAGENT_STEPS,
    )
    .await
}

/// Full-featured variant of [`run_subagent_loop`] supporting persisted child transcripts via
/// [`SubagentPersistence`] and a configurable step cap.
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop_with_options(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    parent_cancel: watch::Receiver<bool>,
    subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
    persistence: Option<&SubagentPersistence>,
    max_steps: usize,
) -> String {
    let sub_budget = SubagentBudget::for_endpoint(endpoint).with_overrides(Some(max_steps), None, None);
    run_subagent_loop_with_budget(
        project_name,
        parent_chat_id,
        folders,
        endpoint,
        model_label,
        req,
        parent_cancel,
        subagent_cancel,
        observer,
        persistence,
        sub_budget,
        None,
    )
    .await
}

/// Full-featured sub-agent runner with adaptive [`SubagentBudget`] (step, token, and duration
/// guardrails) and optional warm [`LspManager`] for `read(outline: true)`.
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop_with_budget(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    parent_cancel: watch::Receiver<bool>,
    subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
    persistence: Option<&SubagentPersistence>,
    sub_budget: SubagentBudget,
    lsp: Option<Arc<LspManager>>,
) -> String {
    run_subagent_loop_with_capabilities(
        project_name,
        parent_chat_id,
        folders,
        endpoint,
        model_label,
        req,
        parent_cancel,
        subagent_cancel,
        observer,
        persistence,
        sub_budget,
        lsp,
        SubagentCapabilities::default(),
    )
    .await
}

/// Full-featured sub-agent runner supporting [`SubagentMode::ReadOnly`], [`SubagentMode::Verify`]
/// (shell verification), and [`SubagentMode::Worktree`] (isolated ephemeral git worktree edits).
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop_with_capabilities(
    project_name: &str,
    parent_chat_id: &str,
    folders: &[WorkspaceFolder],
    endpoint: &ModelEndpoint,
    model_label: &str,
    req: &SubagentRequest,
    mut parent_cancel: watch::Receiver<bool>,
    mut subagent_cancel: watch::Receiver<bool>,
    observer: Option<&dyn SubagentObserver>,
    persistence: Option<&SubagentPersistence>,
    sub_budget: SubagentBudget,
    lsp: Option<Arc<LspManager>>,
    caps: SubagentCapabilities,
) -> String {
    let started_at = Instant::now();
    let max_steps = sub_budget.max_steps.max(1);
    let mut child_chat = persistence.map(|p| {
        let mut chat = Chat::new_subagent(
            &p.project_id,
            parent_chat_id,
            &req.id,
            &req.role,
            &req.title,
            model_label,
        );
        chat.messages.push(json!({ "role": "user", "content": req.prompt }));
        let _ = p.store.save(&mut chat);
        chat
    });
    let child_chat_id = child_chat.as_ref().map(|c| c.id.clone());

    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Started {
            id: req.id.clone(),
            parent_chat: parent_chat_id.to_string(),
            child_chat: child_chat_id.clone(),
            role: req.role.clone(),
            title: req.title.clone(),
            prompt: req.prompt.clone(),
            model_label: model_label.to_string(),
        });
    }

    let mut cumulative_usage = TokenUsage::default();
    let mut has_usage = false;
    let mut est_cumulative_tokens: u64 = 0;
    let inline_cap = inline_output_cap(endpoint.context_window);

    let outcome: anyhow::Result<SubagentOutcome> = async {
        let mut worktree: Option<EphemeralWorktree> = None;
        let (mut workspace, system_text) = match req.mode {
            SubagentMode::ReadOnly => {
                let ws = Workspace::new(folders, None, false)?;
                let prompt = format!(
                    "You are a focused read-only sub-agent ({}) helping a parent coding agent on project \"{}\". \
                     Use `glob`, `grep` (with `files_only` or `context`), and `read` (with `outline: true` or targeted `offset`/`limit`) in parallel batches to gather exact file paths, symbols, and line numbers, then return a concise, structured summary directly answering the task.",
                    req.role,
                    project_name
                );
                (ws, prompt)
            }
            SubagentMode::Verify => {
                let Some(runner) = caps.runner.clone() else {
                    anyhow::bail!(
                        "`verify` sub-agent requires shell commands to be enabled (not available in Plan / `--no-bash` mode)."
                    );
                };
                let ws = Workspace::new(folders, Some(runner), false)?;
                let prompt = format!(
                    "You are a focused verification sub-agent ({}) helping a parent coding agent on project \"{}\". \
                     You may inspect files (`read`, `glob`, `grep`) and run verification commands (`bash`, e.g. tests, builds, linters) without editing files. Return a concise, structured summary of pass/fail results, exact failing locations, and root causes.",
                    req.role,
                    project_name
                );
                (ws, prompt)
            }
            SubagentMode::Worktree => {
                if !caps.allow_worktree {
                    anyhow::bail!(
                        "`worktree` sub-agent is disabled in read-only / Plan mode."
                    );
                }
                let main_folder = folders
                    .first()
                    .map(|f| f.path.as_path())
                    .ok_or_else(|| anyhow::anyhow!("workspace has no root folder"))?;
                let wt = EphemeralWorktree::create(main_folder, &req.id).await?;
                let wt_runner: Option<Arc<dyn CommandRunner>> = match caps.runner.as_ref() {
                    Some(_) if caps.sandbox.is_enabled() => Some(Arc::new(
                        SandboxedShellRunner::new(&wt.workspace_path, caps.sandbox)
                            .with_extra_writable_paths(caps.sandbox_writable_paths.clone()),
                    ) as Arc<dyn CommandRunner>),
                    // Never downgrade an external/custom sandboxed runner (e.g. Linux VM) to an
                    // unsandboxed host shell when `caps.sandbox` is Off — fail closed by disabling bash.
                    Some(runner) if runner.is_sandboxed() => None,
                    Some(_) => {
                        Some(Arc::new(LocalShellRunner::new(&wt.workspace_path))
                            as Arc<dyn CommandRunner>)
                    }
                    None => None,
                };
                let wt_folders = vec![WorkspaceFolder {
                    path: wt.workspace_path.clone(),
                    writable: true,
                }];
                let ws = Workspace::new(&wt_folders, wt_runner, true)?;
                let prompt = format!(
                    "You are an isolated implementation sub-agent ({}) working in a dedicated git worktree of \"{}\". \
                     Inspect relevant files, apply focused edits (`edit`/`write`), verify with `bash` when available, and return a concise summary of what changed and what was verified. Your worktree diff will be captured automatically for the parent agent.",
                    req.role,
                    project_name
                );
                worktree = Some(wt);
                (ws, prompt)
            }
        };
        if let Some(lsp_mgr) = lsp
            && req.mode != SubagentMode::Worktree
        {
            workspace = workspace.with_lsp(lsp_mgr);
        }
        let tools = workspace.definitions();
        let client = crate::wire::http_client();
        let wire = endpoint.wire_protocol();
        let budget = ContextBudget::for_window(endpoint.context_window);
        let mut prune_state = PruneState::default();
        let mut doom_guard = DoomLoopGuard::default();
        let system = json!({ "role": "system", "content": system_text });
        let mut messages = vec![json!({ "role": "user", "content": req.prompt })];
        let mut stop_reason = BudgetStopReason::StepLimit;
        let mut soft_nudged = false;

        for step in 0..max_steps {
            if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
            }
            let mut active: Vec<Value> = messages
                .iter()
                .map(|m| context::for_model_with_wire(m, wire))
                .collect();
            let prune_report = context::apply_pruning_epoch(
                &system,
                &mut active,
                &tools,
                &budget,
                &mut prune_state,
            );
            if prune_report.epoch_triggered {
                workspace.clear_read_cache();
            }
            let step_est_prompt = context::estimate_request_tokens(&system, &active, &tools);

            let reply = {
                let mut overflow_retried = false;
                loop {
                    let step_res = tokio::select! {
                        r = stream_subagent_reply(&req.id, &client, endpoint, &system_text, &active, &tools, observer) => r,
                        _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                        _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                    };
                    match step_res {
                        Ok(r) => break r,
                        Err(err)
                            if !overflow_retried && crate::wire::is_context_overflow_error(&err) =>
                        {
                            overflow_retried = true;
                            if context::emergency_prune_tool_outputs(&mut active, &mut prune_state) > 0
                            {
                                workspace.clear_read_cache();
                                continue;
                            }
                            return Err(err);
                        }
                        Err(err) => return Err(err),
                    }
                }
            };
            record_usage(
                &req.id,
                reply.usage,
                &mut cumulative_usage,
                &mut has_usage,
                observer,
            );
            let step_tokens = reply.usage.map_or_else(
                || {
                    let out_est = ((reply.content.len() + reply.reasoning.len()) as u64)
                        .div_ceil(4)
                        .max(1);
                    step_est_prompt.saturating_add(out_est)
                },
                |u| {
                    if u.total_tokens > 0 {
                        u.total_tokens
                    } else {
                        u.prompt_tokens.saturating_add(u.completion_tokens)
                    }
                },
            );
            est_cumulative_tokens = est_cumulative_tokens.saturating_add(step_tokens);

            let msg = build_assistant_message(&reply);
            messages.push(msg.clone());
            save_child_message(
                persistence,
                &mut child_chat,
                msg,
                "running",
                has_usage.then_some(cumulative_usage),
                started_at,
            );

            if reply.calls.is_empty() {
                let final_text =
                    finalize_worktree_summary(reply.content.trim().to_string(), worktree.as_ref(), &req.id)
                        .await;
                return Ok(SubagentOutcome::Completed(final_text));
            }

            if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
            }

            for sub_call in &reply.calls {
                let (verb, subject) = summarize_subagent_call(sub_call);
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::StepStarted {
                        id: req.id.clone(),
                        step_id: sub_call.id.clone(),
                        verb,
                        subject,
                    });
                }
            }

            let all_readonly = reply
                .calls
                .iter()
                .all(|c| matches!(c.name.as_str(), "read" | "glob" | "grep" | "lsp"));
            let outputs: Vec<String> = if all_readonly {
                let futs = reply.calls.iter().map(|sub_call| {
                    let ws_ref = &workspace;
                    let cancel_rx = subagent_cancel.clone();
                    async move {
                        ws_ref
                            .run_streaming_for_call(
                                &sub_call.id,
                                &sub_call.name,
                                &sub_call.arguments,
                                Some(inline_cap),
                                cancel_rx,
                                None,
                            )
                            .await
                    }
                });
                tokio::select! {
                    res = join_all(futs) => res,
                    _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                    _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                }
            } else {
                // Mutating or shell calls run sequentially with destructive-command denylist enforcement.
                let mut seq_out = Vec::with_capacity(reply.calls.len());
                for sub_call in &reply.calls {
                    if *parent_cancel.borrow() || *subagent_cancel.borrow() {
                        return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
                    }
                    if sub_call.name == "bash" {
                        let cmd = extract_bash_command(&sub_call.arguments);
                        if let Some(reason) = caps.rules.check_denied_command(&cmd) {
                            seq_out.push(format!("Error: Blocked by safety rule ({reason})."));
                            continue;
                        }
                    }
                    let res = tokio::select! {
                        r = workspace.run_streaming_for_call(
                            &sub_call.id,
                            &sub_call.name,
                            &sub_call.arguments,
                            Some(inline_cap),
                            subagent_cancel.clone(),
                            None,
                        ) => r,
                        _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                        _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                    };
                    seq_out.push(res);
                }
                seq_out
            };

            let total_calls = reply.calls.len();
            let used_tokens = if has_usage && cumulative_usage.total_tokens > 0 {
                cumulative_usage.total_tokens
            } else {
                est_cumulative_tokens
            };
            let elapsed = started_at.elapsed();
            let hit_token_budget = sub_budget
                .max_tokens
                .is_some_and(|cap| used_tokens >= cap);
            let hit_time_budget = sub_budget
                .max_duration
                .is_some_and(|cap| elapsed >= cap);

            let near_token_budget = sub_budget
                .max_tokens
                .is_some_and(|cap| used_tokens.saturating_mul(4) >= cap.saturating_mul(3));
            let near_time_budget = sub_budget
                .max_duration
                .is_some_and(|cap| elapsed.as_millis().saturating_mul(4) >= cap.as_millis().saturating_mul(3));
            let near_step_limit = max_steps > 1 && step + 2 == max_steps;
            let should_soft_nudge = !hit_token_budget
                && !hit_time_budget
                && !soft_nudged
                && step + 1 < max_steps
                && (near_token_budget || near_time_budget || near_step_limit);

            for (call_idx, (sub_call, mut tool_out)) in reply.calls.iter().zip(outputs).enumerate()
            {
                let failed = tool_out.starts_with("Error:");
                if let Some(nudge) = doom_guard.record(&sub_call.name, &sub_call.arguments, &tool_out)
                {
                    tool_out.push_str("\n\n");
                    tool_out.push_str(&nudge);
                }
                // Append a one-shot wrap-up nudge only to the trailing tool result of the batch so
                // earlier messages stay byte-for-byte stable for KV-cache prefix reuse.
                if should_soft_nudge && call_idx + 1 == total_calls {
                    soft_nudged = true;
                    tool_out.push_str(&format!(
                        "\n\n[Sub-agent budget: step {}/{}, ~{}k tok, {}s elapsed — wrap up now and return your concise final summary without further exploration.]",
                        step + 1,
                        max_steps,
                        used_tokens.div_ceil(1_000),
                        elapsed.as_secs(),
                    ));
                }
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::StepFinished {
                        id: req.id.clone(),
                        step_id: sub_call.id.clone(),
                        failed,
                        preview: tool_out.chars().take(600).collect(),
                        full_output: tool_out.clone(),
                    });
                }
                let tool_msg = json!({
                    "role": "tool",
                    "tool_call_id": sub_call.id,
                    "content": tool_out
                });
                messages.push(tool_msg.clone());
                save_child_message(
                    persistence,
                    &mut child_chat,
                    tool_msg,
                    "running",
                    has_usage.then_some(cumulative_usage),
                    started_at,
                );
            }

            if hit_token_budget {
                stop_reason = BudgetStopReason::TokenBudget;
                break;
            }
            if hit_time_budget {
                stop_reason = BudgetStopReason::TimeBudget;
                break;
            }
        }

        // Graceful budget-limit synthesis: make 1 final no-tools request summarizing gathered findings.
        if *parent_cancel.borrow() || *subagent_cancel.borrow() {
            return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
        }
        let limit_label = match stop_reason {
            BudgetStopReason::StepLimit => "research step limit",
            BudgetStopReason::TokenBudget => "research token budget",
            BudgetStopReason::TimeBudget => "research time budget",
        };
        let synthesis_prompt = json!({
            "role": "user",
            "content": format!("You reached your {limit_label}. Do not call any more tools. Synthesize all findings gathered so far (exact file paths, symbols, line numbers, and direct answers) into a concise final summary.")
        });
        messages.push(synthesis_prompt.clone());
        save_child_message(
            persistence,
            &mut child_chat,
            synthesis_prompt,
            "synthesizing",
            has_usage.then_some(cumulative_usage),
            started_at,
        );

        let mut active: Vec<Value> = messages
            .iter()
            .map(|m| context::for_model_with_wire(m, wire))
            .collect();
        context::apply_pruning_epoch(&system, &mut active, &[], &budget, &mut prune_state);
        let synth_reply = {
            let mut overflow_retried = false;
            loop {
                let synth_res = tokio::select! {
                    r = stream_subagent_reply(&req.id, &client, endpoint, &system_text, &active, &[], observer) => r,
                    _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                    _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                };
                match synth_res {
                    Ok(r) => break r,
                    Err(err)
                        if !overflow_retried && crate::wire::is_context_overflow_error(&err) =>
                    {
                        overflow_retried = true;
                        if context::emergency_prune_tool_outputs(&mut active, &mut prune_state) > 0 {
                            continue;
                        }
                        if worktree.is_some() {
                            let salvaged = finalize_worktree_summary(
                                format!("Sub-agent synthesis failed ({err}), but worktree edits were saved:"),
                                worktree.as_ref(),
                                &req.id,
                            )
                            .await;
                            return Ok(SubagentOutcome::Completed(salvaged));
                        }
                        return Err(err);
                    }
                    Err(err) => {
                        if worktree.is_some() {
                            let salvaged = finalize_worktree_summary(
                                format!("Sub-agent synthesis failed ({err}), but worktree edits were saved:"),
                                worktree.as_ref(),
                                &req.id,
                            )
                            .await;
                            return Ok(SubagentOutcome::Completed(salvaged));
                        }
                        return Err(err);
                    }
                }
            }
        };
        record_usage(
            &req.id,
            synth_reply.usage,
            &mut cumulative_usage,
            &mut has_usage,
            observer,
        );
        let synth_msg = build_assistant_message(&synth_reply);
        save_child_message(
            persistence,
            &mut child_chat,
            synth_msg,
            "done",
            has_usage.then_some(cumulative_usage),
            started_at,
        );

        let summary = synth_reply.content.trim().to_string();
        let base_summary = if summary.is_empty() {
            "Sub-agent reached its step limit without a final summary.".to_string()
        } else {
            summary
        };
        let final_text = finalize_worktree_summary(base_summary, worktree.as_ref(), &req.id).await;
        Ok(SubagentOutcome::Completed(final_text))
    }
    .await;

    let final_usage = has_usage.then_some(cumulative_usage);

    match outcome {
        Ok(SubagentOutcome::Completed(text)) => {
            finalize_child_meta(persistence, &mut child_chat, "done", final_usage, started_at);
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Completed {
                    id: req.id.clone(),
                    result: text.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            offload_if_large(&text, &req.id, inline_cap)
        }
        Ok(SubagentOutcome::Cancelled(msg)) => {
            finalize_child_meta(
                persistence,
                &mut child_chat,
                "cancelled",
                final_usage,
                started_at,
            );
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Cancelled {
                    id: req.id.clone(),
                    reason: msg.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            msg
        }
        Err(e) => {
            let err = format!("Sub-agent error: {e:#}");
            finalize_child_meta(
                persistence,
                &mut child_chat,
                &format!("failed: {e:#}"),
                final_usage,
                started_at,
            );
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Failed {
                    id: req.id.clone(),
                    error: err.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            err
        }
    }
}

fn build_assistant_message(reply: &StreamReply) -> Value {
    let mut msg = json!({ "role": "assistant", "content": reply.content });
    if !reply.reasoning.is_empty() {
        msg["reasoning"] = json!(reply.reasoning);
    }
    if let Some(sig) = &reply.reasoning_signature
        && !sig.is_empty()
    {
        msg["reasoning_signature"] = json!(sig);
    }
    if !reply.calls.is_empty() {
        msg["tool_calls"] = json!(
            reply
                .calls
                .iter()
                .map(|c| json!({
                    "id": c.id,
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments }
                }))
                .collect::<Vec<_>>()
        );
    }
    msg
}

fn record_usage(
    sub_id: &str,
    step_usage: Option<TokenUsage>,
    cumulative: &mut TokenUsage,
    has_usage: &mut bool,
    observer: Option<&dyn SubagentObserver>,
) {
    let Some(u) = step_usage else { return };
    *has_usage = true;
    cumulative.prompt_tokens = cumulative.prompt_tokens.saturating_add(u.prompt_tokens);
    cumulative.completion_tokens = cumulative
        .completion_tokens
        .saturating_add(u.completion_tokens);
    cumulative.total_tokens = cumulative.total_tokens.saturating_add(u.total_tokens);
    cumulative.cached_tokens = cumulative.cached_tokens.saturating_add(u.cached_tokens);
    cumulative.cache_write_tokens = cumulative
        .cache_write_tokens
        .saturating_add(u.cache_write_tokens);
    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Usage {
            id: sub_id.to_string(),
            usage: *cumulative,
        });
    }
}

fn save_child_message(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    message: Value,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: Instant,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    chat.messages.push(message);
    if let Some(meta) = chat.subagent.as_mut() {
        meta.status = Some(status.to_string());
        meta.elapsed_ms = Some(started_at.elapsed().as_millis() as u64);
        if let Some(u) = usage {
            meta.prompt_tokens = Some(u.prompt_tokens);
            meta.completion_tokens = Some(u.completion_tokens);
            meta.total_tokens = Some(u.total_tokens);
        }
    }
    let _ = p.store.save(chat);
}

fn finalize_child_meta(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: Instant,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    if let Some(meta) = chat.subagent.as_mut() {
        meta.status = Some(status.to_string());
        meta.elapsed_ms = Some(started_at.elapsed().as_millis() as u64);
        if let Some(u) = usage {
            meta.prompt_tokens = Some(u.prompt_tokens);
            meta.completion_tokens = Some(u.completion_tokens);
            meta.total_tokens = Some(u.total_tokens);
        }
    }
    let _ = p.store.save(chat);
}

/// Ready-to-use [`SubagentHandler`] backed by [`run_subagent_loop_with_capabilities`] using a fixed [`ModelEndpoint`].
pub struct DefaultSubagentHandler {
    pub project_name: String,
    pub folders: Vec<WorkspaceFolder>,
    pub endpoint: ModelEndpoint,
    pub observer: Option<Arc<dyn SubagentObserver>>,
    /// Optional chat store + project id for persisting linked sub-agent child transcripts.
    pub persistence: Option<SubagentPersistence>,
    /// Optional session manager enabling per-subagent cancellation (`cancel_subagent`).
    pub sessions: Option<Arc<SessionManager>>,
    /// Optional step limit override (defaults to [`MAX_SUBAGENT_STEPS`] when `None`).
    pub max_steps: Option<usize>,
    /// Optional cumulative token budget override (`Some(0)` disables the cap).
    pub max_tokens: Option<u64>,
    /// Optional wall-clock research duration limit in seconds (`Some(0)` disables the cap).
    pub max_duration_secs: Option<u64>,
    /// Optional warm LSP manager for `read(outline: true)` inside sub-agents.
    pub lsp: Option<Arc<LspManager>>,
    /// Optional shell / worktree capabilities for `verify` and `worktree` sub-agent modes.
    pub capabilities: SubagentCapabilities,
}

impl SubagentHandler for DefaultSubagentHandler {
    fn prefers_sequential(&self) -> bool {
        is_local_url(&self.endpoint.completions_url)
    }

    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        Box::pin(async move {
            let req = match SubagentRequest::from_call(&call) {
                Ok(req) => req,
                Err(msg) => return msg,
            };
            struct CancelCleanupGuard {
                sessions: Option<Arc<SessionManager>>,
                id: String,
            }
            impl Drop for CancelCleanupGuard {
                fn drop(&mut self) {
                    if let Some(sessions) = &self.sessions {
                        sessions.unregister_subagent_cancel(&self.id);
                    }
                }
            }

            let (_fallback_tx, sub_cancel) = if let Some(sessions) = &self.sessions {
                (None, sessions.register_subagent_cancel(&req.id))
            } else {
                let (tx, rx) = watch::channel(false);
                (Some(tx), rx)
            };
            let _cancel_guard = CancelCleanupGuard {
                sessions: self.sessions.clone(),
                id: req.id.clone(),
            };
            let sub_budget = SubagentBudget::for_endpoint(&self.endpoint).with_overrides(
                self.max_steps,
                self.max_tokens,
                self.max_duration_secs,
            );
            run_subagent_loop_with_capabilities(
                &self.project_name,
                &chat_id,
                &self.folders,
                &self.endpoint,
                &self.endpoint.model,
                &req,
                cancel,
                sub_cancel,
                self.observer.as_deref(),
                self.persistence.as_ref(),
                sub_budget,
                self.lsp.clone(),
                self.capabilities.clone(),
            )
            .await
        })
    }
}

/// Resolves only once `*rx` becomes `true`. Never treats a dropped sender (`RecvError`) as cancel.
async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    loop {
        match rx.changed().await {
            Ok(()) if *rx.borrow() => return,
            Ok(()) => {}
            Err(_) => std::future::pending::<()>().await,
        }
    }
}

async fn finalize_worktree_summary(
    mut summary: String,
    worktree: Option<&EphemeralWorktree>,
    call_id: &str,
) -> String {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static PATCH_SEQ: AtomicU64 = AtomicU64::new(1);

    let Some(wt) = worktree else {
        return summary;
    };
    match wt.collect_changes().await {
        Ok(changes) if !changes.is_empty() => {
            let safe_id: String = call_id
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .take(40)
                .collect();
            let safe_id = if safe_id.is_empty() { "wt".to_string() } else { safe_id };
            let seq = PATCH_SEQ.fetch_add(1, Ordering::Relaxed);
            // Named `entropy-out-*.txt` so the parent workspace's `read` tool can inspect it directly,
            // and also directly applicable via `git apply <path>`.
            let patch_path = std::env::temp_dir().join(format!(
                "entropy-out-wt-{}-{seq}-{safe_id}.txt",
                std::process::id()
            ));
            let written = if !changes.diff.trim().is_empty() {
                let mut opts = std::fs::OpenOptions::new();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt as _;
                    opts.mode(0o600);
                }
                opts.open(&patch_path)
                    .and_then(|mut f| f.write_all(changes.diff.as_bytes()))
                    .is_ok()
            } else {
                false
            };
            let saved_note = if written {
                let canon = std::fs::canonicalize(&patch_path).unwrap_or(patch_path);
                format!(
                    "\nPatch saved to `{}` (apply with `git apply {}` or inspect with `read`).",
                    canon.display(),
                    canon.display()
                )
            } else {
                String::new()
            };

            let mut section = String::from("\n\n## Worktree Changes");
            if !changes.stat.trim().is_empty() {
                section.push_str("\n```\n");
                section.push_str(changes.stat.trim());
                section.push_str("\n```");
            }
            if !changes.untracked.is_empty() {
                section.push_str(&format!(
                    "\nNew files: {}",
                    changes.untracked.join(", ")
                ));
            }
            section.push_str(&saved_note);
            if !changes.diff.trim().is_empty() {
                section.push_str("\n\n```diff\n");
                section.push_str(&clip(changes.diff.trim_end(), 8_000));
                section.push_str("\n```");
            }
            summary.push_str(&section);
        }
        Ok(_) => {
            summary.push_str("\n\n[Worktree changes: none]");
        }
        Err(e) => {
            summary.push_str(&format!("\n\n[Worktree diff error: {e:#}]"));
        }
    }
    summary
}

/// Formats a role string in clean title-case (`"explore"` → `"Explore"`).
pub fn title_case_role(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "Explore".into();
    }
    trimmed
        .split(['_', '-', ' '])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn summarize_subagent_call(call: &ToolCall) -> (String, String) {
    let args: Value = serde_json::from_str(&call.arguments).unwrap_or_default();
    let verb = match call.name.as_str() {
        "read" => "Read",
        "glob" | "grep" => "Search",
        "lsp" => "LSP",
        "edit" => "Edit",
        "write" => "Write",
        "bash" => "Run",
        other => other,
    }
    .to_string();
    let subject = if call.name == "lsp" {
        let op = args["op"].as_str().unwrap_or("query");
        let path = args["path"].as_str().unwrap_or("");
        format!("{op} {path}")
    } else {
        args["path"]
            .as_str()
            .or_else(|| args["pattern"].as_str())
            .or_else(|| args["command"].as_str())
            .unwrap_or("")
            .to_string()
    }
    .chars()
    .take(80)
    .collect();
    (verb, subject)
}

async fn stream_subagent_reply(
    sub_id: &str,
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    observer: Option<&dyn SubagentObserver>,
) -> anyhow::Result<StreamReply> {
    let mut on_delta = |content: &str, _reasoning: &str| {
        if !content.is_empty()
            && let Some(obs) = observer
        {
            obs.on_event(SubagentEvent::LiveText {
                id: sub_id.to_string(),
                text: content.to_string(),
            });
        }
    };
    let cache_hint = crate::wire::CacheHint::subagent(sub_id);
    crate::wire::stream_chat_with_cache(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        Duration::from_millis(120),
        crate::wire::StreamOptions::default(),
        Some(&cache_hint),
        Some(&mut on_delta),
        None,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct RecordingObserver(Mutex<Vec<SubagentEvent>>);
    impl SubagentObserver for RecordingObserver {
        fn on_event(&self, event: SubagentEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    async fn spawn_mock_sse_server(responses: Vec<String>) -> (String, Arc<Mutex<Vec<Value>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_clone = captured.clone();

        tokio::spawn(async move {
            for sse_body in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && raw.len() >= end + content_len
                    {
                        break;
                    }
                }
                if let Some(end) = header_end
                    && let Ok(val) = serde_json::from_slice::<Value>(&raw[end..])
                {
                    captured_clone.lock().unwrap().push(val);
                }
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse_body.len(),
                    sse_body
                );
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        (format!("http://{addr}/v1/chat/completions"), captured)
    }

    #[test]
    fn parses_subagent_request_and_defaults() {
        let call = ToolCall {
            id: "c1".into(),
            name: "subagent".into(),
            arguments: r#"{"role":"code_review","description":"Check auth","prompt":"Inspect src/auth.rs"}"#.into(),
        };
        let req = SubagentRequest::from_call(&call).unwrap();
        assert_eq!(req.role, "Code Review");
        assert_eq!(req.title, "Check auth");
        assert_eq!(req.prompt, "Inspect src/auth.rs");

        let empty = ToolCall {
            id: "c2".into(),
            name: "subagent".into(),
            arguments: r#"{"description":"Empty"}"#.into(),
        };
        assert!(SubagentRequest::from_call(&empty).is_err());
    }

    #[tokio::test]
    async fn synthesizes_findings_at_step_limit_tracks_usage_and_persists_child_chat() {
        let dir = std::env::temp_dir().join(format!("entropy-subagent-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() { println!(\"ok\"); }\n").unwrap();

        let step1_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"sc1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"src/main.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"total_tokens\":125}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let synth_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Summary: src/main.rs defines fn main().\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":180,\"completion_tokens\":20,\"total_tokens\":200}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();

        let (url, captured) = spawn_mock_sse_server(vec![step1_sse, synth_sse]).await;
        let endpoint = ModelEndpoint::new(url, "", "local-qwen", 32_768);
        let store = ChatStore::at(dir.join("chats"));
        let persistence = SubagentPersistence {
            store: store.clone(),
            project_id: "proj1".into(),
        };
        let observer = RecordingObserver(Mutex::new(Vec::new()));
        let req = SubagentRequest {
            id: "call_sub_1".into(),
            role: "Explore".into(),
            title: "Check main".into(),
            prompt: "Inspect src/main.rs".into(),
            mode: SubagentMode::ReadOnly,
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);

        // Max steps = 1: step 1 issues a tool call, then graceful step-limit synthesis fires!
        let result = run_subagent_loop_with_options(
            "demo",
            "parent1",
            &[WorkspaceFolder { path: dir.clone(), writable: false }],
            &endpoint,
            "local-qwen",
            &req,
            prx,
            srx,
            Some(&observer),
            Some(&persistence),
            1,
        )
        .await;

        assert!(result.contains("Summary: src/main.rs defines fn main()."), "{result}");

        // Verify requests: both included stream_options.include_usage, and request #2 omitted tools!
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["stream_options"]["include_usage"], json!(true));
        assert!(reqs[0].get("tools").is_some());
        assert_eq!(reqs[1]["stream_options"]["include_usage"], json!(true));
        assert!(reqs[1].get("tools").is_none(), "synthesis request must omit tools");

        // Verify SubagentEvent::Usage emitted with cumulative tokens (125 + 200 = 325).
        let events = observer.0.lock().unwrap();
        assert!(events.iter().any(|e| matches!(e, SubagentEvent::Usage { usage, .. } if usage.total_tokens == 325)));
        assert!(events.iter().any(|e| matches!(e, SubagentEvent::Completed { usage: Some(u), .. } if u.total_tokens == 325)));

        // Verify persisted child transcript.
        let children = store.list_children("proj1", "parent1");
        assert_eq!(children.len(), 1);
        let child = &children[0];
        let meta = child.subagent.as_ref().unwrap();
        assert_eq!(meta.parent_chat, "parent1");
        assert_eq!(meta.call_id, "call_sub_1");
        assert_eq!(meta.role, "Explore");
        assert_eq!(meta.model, "local-qwen");
        assert_eq!(meta.status.as_deref(), Some("done"));
        assert_eq!(meta.total_tokens, Some(325));
        assert!(child.messages.len() >= 4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn subagent_batches_reads_nudges_doom_loop_and_recovers_from_overflow() {
        let dir = std::env::temp_dir().join(format!("entropy-sub-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.rs"), "fn alpha() {}\n".repeat(120)).unwrap();
        std::fs::write(dir.join("b.rs"), "fn beta() {}\n").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_clone = captured.clone();

        tokio::spawn(async move {
            let responses: Vec<(u16, String)> = vec![
                // 0: Parallel batch read of a.rs and b.rs.
                (
                    200,
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
                        "{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}},",
                        "{\"index\":1,\"id\":\"r2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\"}\"}}",
                        "]}}]}\n\ndata: [DONE]\n\n"
                    )
                    .to_string(),
                ),
                // 1..3: Repeat identical failing read 3x to trigger DoomLoopGuard.
                (
                    200,
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"m1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"missing.rs\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n".to_string(),
                ),
                (
                    200,
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"m2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"missing.rs\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n".to_string(),
                ),
                (
                    200,
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"m3\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"missing.rs\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n".to_string(),
                ),
                // 4: Simulated server context overflow -> subagent must emergency-prune and retry!
                (
                    400,
                    r#"{"error":{"message":"request exceeds the available context size (n_ctx=4096)"}}"#.to_string(),
                ),
                // 5: Retry after emergency pruning succeeds with final summary.
                (
                    200,
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Found alpha and beta.\"}}]}\n\ndata: [DONE]\n\n".to_string(),
                ),
            ];

            for (status, body) in responses {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && raw.len() >= end + content_len
                    {
                        break;
                    }
                }
                if let Some(end) = header_end
                    && let Ok(val) = serde_json::from_slice::<Value>(&raw[end..])
                {
                    captured_clone.lock().unwrap().push(val);
                }
                let http = if status == 200 {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let endpoint = ModelEndpoint::new(
            format!("http://{addr}/v1/chat/completions"),
            "",
            "fast-local",
            65_536,
        );
        let req = SubagentRequest {
            id: "sub_parity".into(),
            role: "Explore".into(),
            title: "Inspect files".into(),
            prompt: "Inspect a.rs and b.rs".into(),
            mode: SubagentMode::ReadOnly,
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);

        let out = run_subagent_loop_with_options(
            "demo",
            "p1",
            &[WorkspaceFolder { path: dir.clone(), writable: false }],
            &endpoint,
            "fast-local",
            &req,
            prx,
            srx,
            None,
            None,
            8,
        )
        .await;

        assert_eq!(out, "Found alpha and beta.");

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 6);
        // Request #1 received both r1 and r2 in deterministic order.
        let step2_msgs = reqs[1]["messages"].as_array().unwrap();
        let tool_ids: Vec<&str> = step2_msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter_map(|m| m["tool_call_id"].as_str())
            .collect();
        assert_eq!(tool_ids, vec!["r1", "r2"]);

        // Request #4 includes the DoomLoopGuard nudge on m3.
        let req4_str = reqs[4].to_string();
        assert!(req4_str.contains("3× in a row"), "expected doom-loop nudge in req4: {req4_str}");

        // Request #5 (retry after 400 overflow) pruned the large `a.rs` output!
        let req5_str = reqs[5].to_string();
        assert!(req5_str.contains("Earlier tool output pruned"), "expected pruned stub in req5: {req5_str}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn subagent_budget_adapts_to_local_vs_cloud_and_honors_zero_disable() {
        let local = ModelEndpoint::new("http://127.0.0.1:8080/v1/chat/completions", "", "qwen", 65_536);
        let local_budget = SubagentBudget::for_endpoint(&local);
        assert_eq!(local_budget.max_steps, MAX_SUBAGENT_STEPS);
        assert_eq!(local_budget.max_tokens, Some(196_608));
        assert_eq!(local_budget.max_duration, Some(Duration::from_secs(DEFAULT_LOCAL_SUBAGENT_DURATION_SECS)));

        let cloud = ModelEndpoint::new("https://api.anthropic.com/v1/messages", "k", "claude", 200_000);
        let cloud_budget = SubagentBudget::for_endpoint(&cloud);
        assert_eq!(cloud_budget.max_duration, Some(Duration::from_secs(DEFAULT_CLOUD_SUBAGENT_DURATION_SECS)));

        let custom = local_budget.with_overrides(Some(6), Some(0), Some(0));
        assert_eq!(custom.max_steps, 6);
        assert_eq!(custom.max_tokens, None);
        assert_eq!(custom.max_duration, None);
    }

    #[tokio::test]
    async fn subagent_budget_soft_nudges_and_synthesizes_early_on_token_cap() {
        let dir = std::env::temp_dir().join(format!("entropy-sub-budget-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.rs"), "pub fn alpha() {}\n").unwrap();

        // Step 1 uses 800 tokens (80% of 1000 cap -> triggers soft wrap-up nudge).
        let step1_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"b1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":700,\"completion_tokens\":100,\"total_tokens\":800}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        // Step 2 still issues a tool call and crosses 1000 total tokens (800 + 300 = 1100 >= 1000 -> breaks before max_steps=10!).
        let step2_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"b2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":250,\"completion_tokens\":50,\"total_tokens\":300}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        // Step 3 is the forced no-tools synthesis pass.
        let synth_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Wrapped up early: alpha() in a.rs.\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":20,\"total_tokens\":320}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();

        let (url, captured) = spawn_mock_sse_server(vec![step1_sse, step2_sse, synth_sse]).await;
        let endpoint = ModelEndpoint::new(url, "", "local-qwen", 32_768);
        let req = SubagentRequest {
            id: "sub_budget_1".into(),
            role: "Explore".into(),
            title: "Survey".into(),
            prompt: "Find alpha".into(),
            mode: SubagentMode::ReadOnly,
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);
        let budget = SubagentBudget {
            max_steps: 10,
            max_tokens: Some(1_000),
            max_duration: None,
        };

        let out = run_subagent_loop_with_budget(
            "demo",
            "parent1",
            &[WorkspaceFolder { path: dir.clone(), writable: false }],
            &endpoint,
            "local-qwen",
            &req,
            prx,
            srx,
            None,
            None,
            budget,
            None,
        )
        .await;

        assert_eq!(out, "Wrapped up early: alpha() in a.rs.");
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 3, "expected 2 tool steps + 1 forced synthesis");
        // Request #2 (after 80% token use) must carry the soft wrap-up nudge in the tool result.
        let req2_str = reqs[1].to_string();
        assert!(req2_str.contains("[Sub-agent budget:"), "expected soft budget nudge in req2: {req2_str}");
        // Request #3 must omit tools and cite the research token budget.
        assert!(reqs[2].get("tools").is_none(), "synthesis request must omit tools");
        assert!(
            reqs[2].to_string().contains("research token budget"),
            "expected token budget synthesis prompt: {}",
            reqs[2]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_review_request_formats_diff_focus_and_truncation() {
        let diff = crate::git::ReviewDiff {
            label: "main...HEAD".into(),
            stat: " src/lib.rs | 12 ++++++------\n".into(),
            diff: "+fn added() {}\n".repeat(400),
            untracked: vec!["src/new.rs".into()],
        };
        let req = build_review_request("rev_1", &diff, Some("check error paths"), 4_000);
        assert_eq!(req.role, "Code Review");
        assert_eq!(req.title, "Review main...HEAD");
        assert!(req.prompt.contains("Focus area requested by user: check error paths"));
        assert!(req.prompt.contains("src/lib.rs | 12"));
        assert!(req.prompt.contains("- `src/new.rs`"));
        assert!(req.prompt.contains("diff truncated at 4000"));
    }

    #[tokio::test]
    async fn verify_subagent_runs_bash_and_blocks_dangerous_commands() {
        let dir = std::env::temp_dir().join(format!("entropy-sub-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Step 1 calls safe bash AND a catastrophic command (`rm -rf /`), step 2 summarizes.
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"v1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo verify_pass\\\"}\"}},",
            "{\"index\":1,\"id\":\"v2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf /\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Verification passed.\"}}]}\n\ndata: [DONE]\n\n"
                .to_string();

        let (url, captured) = spawn_mock_sse_server(vec![step1, step2]).await;
        let endpoint = ModelEndpoint::new(url, "", "local-qwen", 32_768);
        let req = SubagentRequest {
            id: "sub_verify_1".into(),
            role: "Verify".into(),
            title: "Run checks".into(),
            prompt: "Verify build".into(),
            mode: SubagentMode::Verify,
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);
        let runner = Arc::new(LocalShellRunner::new(&dir));
        let caps = SubagentCapabilities {
            runner: Some(runner),
            sandbox: SandboxMode::Off,
            sandbox_writable_paths: Vec::new(),
            allow_worktree: false,
            rules: ApprovalRules::default(),
        };

        let out = run_subagent_loop_with_capabilities(
            "demo",
            "p1",
            &[WorkspaceFolder { path: dir.clone(), writable: false }],
            &endpoint,
            "local-qwen",
            &req,
            prx,
            srx,
            None,
            None,
            SubagentBudget::for_endpoint(&endpoint),
            None,
            caps,
        )
        .await;

        assert_eq!(out, "Verification passed.");
        let reqs = captured.lock().unwrap();
        let req2 = reqs[1].to_string();
        assert!(req2.contains("verify_pass"), "expected bash output in req2: {req2}");
        assert!(req2.contains("Blocked by safety rule"), "expected dangerous command blocked in req2: {req2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn worktree_subagent_edits_isolated_git_worktree_captures_patch_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("entropy-sub-wt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Initialize a real temporary git repository.
        for args in [
            vec!["init"],
            vec!["config", "user.name", "Entropy Test"],
            vec!["config", "user.email", "test@example.com"],
        ] {
            let st = std::process::Command::new("git")
                .args(&args)
                .current_dir(&dir)
                .status()
                .unwrap();
            assert!(st.success());
        }
        std::fs::write(dir.join("lib.rs"), "pub fn val() -> i32 { 1 }\n").unwrap();
        crate::git::commit(&dir, "Initial", true).await.unwrap();

        // Step 1: edit lib.rs and create new.rs inside the isolated worktree; Step 2: report done.
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"w1\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"lib.rs\\\",\\\"old_string\\\":\\\"1\\\",\\\"new_string\\\":\\\"42\\\"}\"}},",
            "{\"index\":1,\"id\":\"w2\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"new.rs\\\",\\\"content\\\":\\\"pub fn extra() {}\\n\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Updated val() to 42 and added new.rs.\"}}]}\n\ndata: [DONE]\n\n"
                .to_string();

        let (url, _captured) = spawn_mock_sse_server(vec![step1, step2]).await;
        let endpoint = ModelEndpoint::new(url, "", "local-qwen", 32_768);
        let call_id = format!("sub_wt_{}", std::process::id());
        let req = SubagentRequest {
            id: call_id.clone(),
            role: "Implement".into(),
            title: "Update val".into(),
            prompt: "Change val to 42 and add new.rs".into(),
            mode: SubagentMode::Worktree,
        };
        let (_ptx, prx) = watch::channel(false);
        let (_stx, srx) = watch::channel(false);
        let caps = SubagentCapabilities {
            runner: Some(Arc::new(LocalShellRunner::new(&dir))),
            sandbox: SandboxMode::Off,
            sandbox_writable_paths: Vec::new(),
            allow_worktree: true,
            rules: ApprovalRules::default(),
        };

        let out = run_subagent_loop_with_capabilities(
            "demo",
            "p1",
            &[WorkspaceFolder { path: dir.clone(), writable: true }],
            &endpoint,
            "local-qwen",
            &req,
            prx,
            srx,
            None,
            None,
            SubagentBudget::for_endpoint(&endpoint),
            None,
            caps,
        )
        .await;

        assert!(out.contains("Updated val() to 42"), "{out}");
        assert!(out.contains("## Worktree Changes"), "{out}");
        assert!(out.contains("+pub fn val() -> i32 { 42 }"), "{out}");
        assert!(out.contains("New files: new.rs"), "{out}");
        assert!(out.contains("Patch saved to `"), "{out}");

        // Main checkout must remain 100% untouched!
        assert_eq!(
            std::fs::read_to_string(dir.join("lib.rs")).unwrap(),
            "pub fn val() -> i32 { 1 }\n"
        );
        assert!(!dir.join("new.rs").exists());

        // Saved patch file must exist and contain both modified and new file diffs.
        let marker = "Patch saved to `";
        let start = out.find(marker).unwrap() + marker.len();
        let end = out[start..].find('`').unwrap() + start;
        let patch_path = std::path::PathBuf::from(&out[start..end]);
        let patch_text = std::fs::read_to_string(&patch_path).unwrap();
        assert!(patch_text.contains("+pub fn val() -> i32 { 42 }"), "{patch_text}");
        assert!(patch_text.contains("new file mode 100644"), "{patch_text}");
        let _ = std::fs::remove_file(&patch_path);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_subagent_handler_prefers_sequential_only_for_local_endpoints() {
        let local = DefaultSubagentHandler {
            project_name: "demo".into(),
            folders: vec![],
            endpoint: ModelEndpoint::new("http://127.0.0.1:8787/v1/chat/completions", "", "qwen3", 65_536),
            observer: None,
            persistence: None,
            sessions: None,
            max_steps: None,
            max_tokens: None,
            max_duration_secs: None,
            lsp: None,
            capabilities: SubagentCapabilities::default(),
        };
        assert!(local.prefers_sequential());

        let cloud = DefaultSubagentHandler {
            endpoint: ModelEndpoint::new("https://api.anthropic.com/v1/messages", "sk-x", "claude", 200_000),
            ..local
        };
        assert!(!cloud.prefers_sequential());
    }
}
