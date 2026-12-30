//! Built-in read-only sub-agent runner shared by the Entropy TUI and host apps (such as Agent Superviser).
//!
//! Sub-agents run in an isolated context window with read-only tools (`read`, `glob`, `grep`),
//! streaming progress and token usage through [`SubagentObserver`], persisting linked child
//! transcripts to [`ChatStore`], and performing a final synthesis pass if they reach
//! [`MAX_SUBAGENT_STEPS`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::approval::{ApprovalRules, extract_bash_command};
use crate::chat::{Chat, ChatStore};
use crate::context::{self, ContextBudget};
use crate::engine::{
    DoomLoopGuard, ModelEndpoint, SessionManager, StreamReply, SubagentHandler, TokenUsage,
    ToolCall,
};
use crate::git::EphemeralWorktree;
use crate::lsp::LspManager;
use crate::models::is_local_url;
use crate::sandbox::{SandboxMode, SandboxedShellRunner};
use crate::tools::{
    CommandRunner, Workspace, WorkspaceFolder, clip,
    subagent_inline_output_cap,
};

/// Maximum steps an isolated cloud sub-agent may take before summarizing.
pub const MAX_SUBAGENT_STEPS: usize = 12;
/// Default step limit for local sub-agents (prevents meandering multi-read loops on 12B–32B GPUs).
pub const DEFAULT_LOCAL_SUBAGENT_STEPS: usize = 8;
/// Default wall-clock research budget for local sub-agents (leaves headroom for synthesis & follow-ups).
pub const DEFAULT_LOCAL_SUBAGENT_DURATION_SECS: u64 = 120;
/// Default wall-clock research budget for cloud sub-agents.
pub const DEFAULT_CLOUD_SUBAGENT_DURATION_SECS: u64 = 240;

const NOT_RUN: &str = "Not run: the user stopped the agent.";
/// Bounded grace period given to an in-flight tool future to observe `tool_cancel_rx` and run
/// cooperative teardown (killing child processes or sending remote stop RPCs) before force-drop.
const TOOL_CANCEL_GRACE: Duration = Duration::from_millis(500);

/// Tracks active local sub-agents so a single sub-agent on `CapableLocal` still pins
/// `SUBAGENT_CACHE_SLOT` (protecting the parent's Slot 0 KV cache), while concurrent local
/// sub-agents omit `id_slot` so multi-slot servers distribute them across free slots.
static ACTIVE_LOCAL_SUBAGENTS: AtomicUsize = AtomicUsize::new(0);

struct LocalSubagentGuard(bool);

impl LocalSubagentGuard {
    fn acquire(local: bool) -> Self {
        if local {
            ACTIVE_LOCAL_SUBAGENTS.fetch_add(1, Ordering::AcqRel);
        }
        Self(local)
    }
}

impl Drop for LocalSubagentGuard {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE_LOCAL_SUBAGENTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Timeout for the final synthesis pass after a sub-agent hits a budget/step limit.
/// Scales with `context_window` so large contexts (256k / 1M) don't abort mid-prefill.
pub(crate) fn subagent_synthesis_timeout(context_window: u64) -> Duration {
    if context_window > 262_144 {
        Duration::from_secs(180)
    } else if context_window > 65_536 {
        Duration::from_secs(120)
    } else {
        Duration::from_secs(60)
    }
}

/// Endpoint-aware timeout for the final synthesis pass.
///
/// Honors explicit `stream_idle_timeout_secs` overrides (`Some(0)` disables the synthesis cutoff;
/// positive overrides extend the base synthesis timeout to at least the configured idle timeout).
pub(crate) fn subagent_synthesis_timeout_for_endpoint(endpoint: &ModelEndpoint) -> Option<Duration> {
    let base = subagent_synthesis_timeout(endpoint.context_window);
    match endpoint.stream_idle_timeout_secs {
        Some(0) => None,
        Some(secs) => Some(base.max(Duration::from_secs(secs.max(10)))),
        None => Some(base),
    }
}

/// Selects the `llama-server` KV-cache slot hint for a sub-agent request.
///
/// - On a known single-slot server (`total_slots == Some(1)`), returns `None` to avoid an
///   extra HTTP 400 retry from `id_slot: 1`.
/// - When multiple local sub-agents run concurrently (`active_local_subagents > 1`), returns
///   `None` so `llama-server` assigns free slots instead of thrashing all workers on Slot 1.
/// - Otherwise pins `SUBAGENT_CACHE_SLOT` (Slot 1) to protect the parent agent's Slot 0 KV cache.
pub(crate) fn resolve_local_subagent_slot(
    local: bool,
    total_slots: Option<usize>,
    active_local_subagents: usize,
) -> Option<i32> {
    if !local {
        return Some(crate::wire::SUBAGENT_CACHE_SLOT);
    }
    if total_slots == Some(1) || active_local_subagents > 1 {
        None
    } else {
        Some(crate::wire::SUBAGENT_CACHE_SLOT)
    }
}

/// Resource guardrails controlling when an isolated sub-agent wraps up and synthesizes findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubagentBudget {
    /// Maximum tool-calling steps before forcing a final synthesis pass.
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
        let (max_steps, max_tokens, max_secs) = if local {
            (
                DEFAULT_LOCAL_SUBAGENT_STEPS,
                endpoint
                    .context_window
                    .saturating_mul(2)
                    .clamp(32_000, 131_072),
                DEFAULT_LOCAL_SUBAGENT_DURATION_SECS,
            )
        } else {
            (
                MAX_SUBAGENT_STEPS,
                endpoint
                    .context_window
                    .saturating_mul(3)
                    .clamp(48_000, 196_608),
                DEFAULT_CLOUD_SUBAGENT_DURATION_SECS,
            )
        };
        Self {
            max_steps,
            max_tokens: Some(max_tokens),
            max_duration: Some(Duration::from_secs(max_secs)),
        }
    }

    /// Adaptive defaults derived from a [`crate::profile::RuntimeProfile`] and execution [`SubagentMode`].
    ///
    /// Automatically tightens limits on memory-constrained local machines and lifts them on
    /// high-RAM local machines or large-window cloud APIs, while giving `worktree` sub-agents
    /// extra step headroom for read -> edit -> test -> verify loops.
    pub fn for_profile(profile: &crate::profile::RuntimeProfile, mode: SubagentMode) -> Self {
        let max_steps = match mode {
            SubagentMode::Worktree => profile.subagent_steps_worktree,
            SubagentMode::ReadOnly | SubagentMode::Verify => profile.subagent_steps_readonly,
        };
        Self {
            max_steps,
            max_tokens: Some(profile.subagent_max_tokens),
            max_duration: Some(Duration::from_secs(profile.subagent_duration_secs)),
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
    DoomLoop,
}

impl BudgetStopReason {
    fn synthesis_limit_label(self) -> &'static str {
        match self {
            Self::StepLimit => "research step limit",
            Self::TokenBudget => "research token budget",
            Self::TimeBudget => "research time budget",
            Self::DoomLoop => "repeated tool-call loop limit",
        }
    }

    fn fallback_label(self) -> &'static str {
        match self {
            Self::StepLimit => "step limit",
            Self::TokenBudget => "token budget",
            Self::TimeBudget => "wall-clock budget",
            Self::DoomLoop => "doom-loop guard",
        }
    }

    fn empty_synthesis_message(self) -> String {
        format!(
            "Sub-agent reached its {} without a final summary.",
            self.fallback_label()
        )
    }
}

/// Sub-agent result text when the parent session's `[budget]` spending cap is reached.
const SPEND_CAP_STOP: &str =
    "Sub-agent stopped: the session spending cap was reached before its next model request.";

fn budget_exhausted_reason(
    sub_budget: SubagentBudget,
    est_cumulative_tokens: u64,
    elapsed: Duration,
) -> Option<BudgetStopReason> {
    if sub_budget
        .max_tokens
        .is_some_and(|cap| est_cumulative_tokens >= cap)
    {
        return Some(BudgetStopReason::TokenBudget);
    }
    if sub_budget.max_duration.is_some_and(|cap| elapsed >= cap) {
        return Some(BudgetStopReason::TimeBudget);
    }
    None
}

fn can_retry_step_within_budget(
    step: usize,
    max_steps: usize,
    sub_budget: SubagentBudget,
    est_cumulative_tokens: u64,
    elapsed: Duration,
    parent_cancelled: bool,
    subagent_cancelled: bool,
) -> bool {
    step + 1 < max_steps
        && !parent_cancelled
        && !subagent_cancelled
        && budget_exhausted_reason(sub_budget, est_cumulative_tokens, elapsed).is_none()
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
        crate::wire::parse_tool_args_object(raw_args)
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
    /// Config-defined secret env var names to strip from child shells and mask in sub-agent output.
    pub secret_env_vars: Vec<String>,
    /// Literal secret values from `config.toml` to mask in sub-agent prompts, outputs, and errors.
    pub direct_secrets: Vec<String>,
    /// Maximum sub-agent nesting depth (`0` or `1` = no nested sub-agents; `2` = depth-1
    /// sub-agents may fan out focused read-only child sub-agents). Clamped to `1..=2`.
    pub max_depth: u8,
    /// Optional shared session spending tracker (`[budget]`): sub-agent requests are recorded
    /// against the parent session's cap and the sub-agent stops once the cap is reached.
    pub spend: Option<Arc<crate::budget::SpendTracker>>,
    /// Parent session hooks. Only `post-tool` `rewrite = true` hooks apply inside sub-agents, so
    /// redaction covers sub-agent tool results too (set from the parent's [`HookRunner`]).
    ///
    /// [`HookRunner`]: crate::hooks::HookRunner
    pub hooks: Option<crate::hooks::HookRunner>,
}

impl SubagentCapabilities {
    /// Returns the effective nesting depth clamped to `1..=2`.
    pub fn effective_max_depth(&self) -> u8 {
        self.max_depth.clamp(1, 2)
    }
}

/// Parsed fields from a `subagent` tool call.
#[derive(Debug, Clone)]
pub struct SubagentRequest {
    pub id: String,
    pub role: String,
    pub title: String,
    pub prompt: String,
    pub mode: SubagentMode,
    /// Optional prior sub-agent chat ID to resume with its saved conversation history.
    pub resume: Option<String>,
    /// Optional per-call step cap override (clamped by [`crate::profile::RuntimeProfile`]).
    pub max_steps: Option<usize>,
}

impl SubagentRequest {
    pub fn from_call(call: &ToolCall) -> Result<Self, String> {
        let args: Value = if call.arguments.trim().is_empty() {
            json!({})
        } else {
            crate::wire::parse_tool_args_object(&call.arguments).unwrap_or_else(|| json!({}))
        };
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
        let resume = args
            .get("resume")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let max_steps = args
            .get("max_steps")
            .and_then(Value::as_u64)
            .filter(|&n| n > 0)
            .map(|n| n as usize);
        Ok(Self {
            id: call.id.clone(),
            role,
            title,
            prompt,
            mode,
            resume,
            max_steps,
        })
    }
}

/// Extracts only the originating user's requests and active `/goal` from `chat`, explicitly
/// stripping all assistant prose, reasoning, and tool traces so an isolated code reviewer
/// evaluates changes against actual user intent without author confirmation bias.
pub fn extract_user_only_intent(chat: &Chat) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(goal) = chat
        .goal
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("Active goal: {}", clip(goal, 600)));
    }
    let clear_start = chat
        .clear_before_index
        .unwrap_or(0)
        .min(chat.messages.len());
    let user_msgs: Vec<String> = chat.messages[clear_start..]
        .iter()
        .filter(|m| m["role"].as_str() == Some("user"))
        .filter_map(|m| match &m["content"] {
            Value::String(s) => {
                let t = s.trim();
                (!t.is_empty()).then(|| t.to_string())
            }
            Value::Array(items) => {
                let joined: Vec<&str> = items
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                (!joined.is_empty()).then(|| joined.join("\n"))
            }
            _ => None,
        })
        .collect();
    if !user_msgs.is_empty() {
        let start = user_msgs.len().saturating_sub(6);
        for (i, msg) in user_msgs[start..].iter().enumerate() {
            parts.push(format!("- Request {}: {}", start + i + 1, clip(msg, 500)));
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(clip(&parts.join("\n"), 2_400))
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
    build_review_request_with_intent(call_id, review, focus, None, max_diff_chars)
}

/// Variant of [`build_review_request`] that optionally includes `user_intent` (extracted via
/// [`extract_user_only_intent`] with all author assistant prose/reasoning stripped) so the
/// reviewer verifies requirements without confirmation bias.
pub fn build_review_request_with_intent(
    call_id: impl Into<String>,
    review: &crate::git::ReviewDiff,
    focus: Option<&str>,
    user_intent: Option<&str>,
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

    if let Some(intent) = user_intent.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str("\n## User Request (author prose stripped)\n");
        prompt.push_str(intent);
        prompt.push('\n');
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
        resume: None,
        max_steps: None,
    }
}

/// Builds a read-only [`SubagentRequest`] for an `/oracle` frontier-advisor consultation
/// (zero base prompt token overhead on normal turns).
pub fn build_oracle_request(
    call_id: impl Into<String>,
    question: &str,
    context_summary: Option<&str>,
    max_steps: Option<usize>,
) -> SubagentRequest {
    let q = question.trim();
    let mut prompt = String::from(
        "You are the Oracle — a senior engineering advisor consulted for a second opinion on \
         root-cause debugging, architecture, edge cases, and subtle tradeoffs.\n\
         Use `read`, `grep`, and `glob` to verify facts directly in the repository before advising. \
         Cite exact `path:line` locations and return a concise, concrete recommendation.\n\n\
         ## Question\n",
    );
    prompt.push_str(q);
    prompt.push('\n');
    if let Some(ctx) = context_summary.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str("\n## Current session context\n");
        prompt.push_str(ctx);
        prompt.push('\n');
    }
    let short: String = q.chars().take(48).collect();
    let suffix = if q.chars().count() > 48 { "…" } else { "" };
    SubagentRequest {
        id: call_id.into(),
        role: "Oracle".into(),
        title: format!("Oracle: {short}{suffix}"),
        prompt,
        mode: SubagentMode::ReadOnly,
        resume: None,
        max_steps,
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
    /// Per-subagent context window occupancy and budget telemetry (emitted before and after each LLM step).
    Context {
        id: String,
        context_tokens: u64,
        context_window: u64,
        estimated: bool,
        max_tokens: Option<u64>,
        max_steps: usize,
        turn: usize,
        pruned_epochs: usize,
    },
    LiveText {
        id: String,
        text: String,
    },
    LiveThinking {
        id: String,
        text: String,
    },
    Completed {
        id: String,
        result: String,
        usage: Option<TokenUsage>,
        child_chat: Option<String>,
        patch_path: Option<std::path::PathBuf>,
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
///
/// Heap-pins the inner sub-agent state machine so callers do not embed a ~20 KiB future inline.
#[allow(clippy::too_many_arguments)]
pub async fn run_subagent_loop_with_capabilities(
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
    caps: SubagentCapabilities,
) -> String {
    // Standalone sub-agents (`/agent`, `/review`, ...) fire `subagent-stop` here; model-spawned
    // ones fire from [`DefaultSubagentHandler`].
    let mut stop_notice = SubagentStopNotice::new(caps.hooks.clone(), req, false, NOT_RUN);
    let (parent_probe, sub_probe) = (parent_cancel.clone(), subagent_cancel.clone());
    let out = Box::pin(run_subagent_loop_with_capabilities_inner(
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
        caps,
        None,
    ))
    .await
    .0;
    stop_notice.finish(&out, *parent_probe.borrow() || *sub_probe.borrow());
    out
}

/// Combines a parent sub-agent cancel receiver with a nested child's individual cancel receiver,
/// returning `(combined_rx, forwarder_handle)` so either cancelling the parent or cancelling the
/// nested child individually immediately cancels the child.
fn combine_nested_cancel(
    mut parent_sub_cancel: watch::Receiver<bool>,
    mut own_cancel: watch::Receiver<bool>,
) -> (watch::Receiver<bool>, tokio::task::JoinHandle<()>) {
    let initial = *parent_sub_cancel.borrow() || *own_cancel.borrow();
    let (tx, rx) = watch::channel(initial);
    let handle = tokio::spawn(async move {
        if initial {
            return;
        }
        tokio::select! {
            _ = wait_cancelled(&mut parent_sub_cancel) => { let _ = tx.send(true); }
            _ = wait_cancelled(&mut own_cancel) => { let _ = tx.send(true); }
            _ = tx.closed() => {}
        }
    });
    (rx, handle)
}

#[allow(clippy::too_many_arguments)]
async fn run_subagent_loop_with_capabilities_inner(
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
    caps: SubagentCapabilities,
    sessions: Option<&SessionManager>,
) -> (String, Option<TokenUsage>) {
    run_subagent_loop_with_capabilities_body(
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
        caps,
        sessions,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_subagent_loop_with_swarm_inner(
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
    caps: SubagentCapabilities,
    sessions: Option<&SessionManager>,
    board: Option<Arc<crate::tools::SwarmBoard>>,
    steer_rx: Option<tokio::sync::mpsc::UnboundedReceiver<String>>,
) -> (String, Option<TokenUsage>) {
    run_subagent_loop_with_capabilities_body(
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
        caps,
        sessions,
        board,
        steer_rx,
    )
    .await
}

fn try_close_or_drain_bg_steers(
    sessions: Option<&SessionManager>,
    steer_rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<String>>,
) -> Vec<String> {
    let Some(rx) = steer_rx.as_mut() else {
        return Vec::new();
    };
    if let Some(s) = sessions {
        s.background_subagents().try_close_or_drain_steers(rx)
    } else {
        let mut pending = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            let trimmed = msg.trim();
            if !trimmed.is_empty() {
                pending.push(trimmed.to_string());
            }
        }
        if pending.is_empty() {
            rx.close();
        }
        pending
    }
}

fn close_and_drain_bg_steers(
    sessions: Option<&SessionManager>,
    steer_rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<String>>,
) -> Vec<String> {
    let Some(rx) = steer_rx.as_mut() else {
        return Vec::new();
    };
    if let Some(s) = sessions {
        s.background_subagents().close_and_drain_steers(rx)
    } else {
        rx.close();
        let mut pending = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            let trimmed = msg.trim();
            if !trimmed.is_empty() {
                pending.push(trimmed.to_string());
            }
        }
        pending
    }
}

fn close_bg_steers(
    sessions: Option<&SessionManager>,
    steer_rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<String>>,
) {
    if let Some(rx) = steer_rx.as_mut() {
        if let Some(s) = sessions {
            s.background_subagents().close_steers(rx);
        } else {
            rx.close();
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_subagent_loop_with_capabilities_body(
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
    sessions: Option<&SessionManager>,
    board: Option<Arc<crate::tools::SwarmBoard>>,
    mut steer_rx: Option<tokio::sync::mpsc::UnboundedReceiver<String>>,
) -> (String, Option<TokenUsage>) {
    if *parent_cancel.borrow() {
        return (NOT_RUN.to_string(), None);
    }
    if *subagent_cancel.borrow() {
        return ("Stopped by user.".to_string(), None);
    }
    let started_at = Instant::now();
    let max_steps = sub_budget.max_steps.max(1);
    let mut prior_messages: Vec<Value> = Vec::new();
    let mut _resume_lock = if let Some(resume_id) = req.resume.as_deref() {
        match acquire_subagent_resume_lock(parent_chat_id, resume_id) {
            Some(guard) => Some(guard),
            None => {
                return (
                    format!(
                        "Sub-agent error: `{resume_id}` is already running concurrently and cannot be resumed in parallel."
                    ),
                    None,
                );
            }
        }
    } else {
        None
    };
    let mut loaded_resume_chat = if let Some(resume_id) = req.resume.as_deref() {
        let Some(p) = persistence else {
            return (
                "Sub-agent error: `resume` requires sub-agent transcript persistence.".into(),
                None,
            );
        };
        let store = p.store.clone();
        let project_id = p.project_id.clone();
        let resume_id_owned = resume_id.to_string();
        let load_res =
            tokio::task::spawn_blocking(move || store.load(&project_id, &resume_id_owned))
                .await
                .map_err(|e| anyhow::anyhow!("chat load task failed: {e}"))
                .and_then(|r| r);
        match load_res {
            Ok(loaded) => {
                let belongs_to_parent = loaded
                    .subagent
                    .as_ref()
                    .is_some_and(|m| m.parent_chat == parent_chat_id);
                if !belongs_to_parent {
                    return (
                        format!(
                            "Sub-agent error: `{resume_id}` is not a sub-agent belonging to this chat."
                        ),
                        None,
                    );
                }
                Some(loaded)
            }
            Err(e) => {
                return (
                    format!(
                        "Sub-agent error: couldn't load sub-agent `{resume_id}` to resume: {e:#}"
                    ),
                    None,
                );
            }
        }
    } else {
        None
    };

    // Prevent silently downgrading a resumed `worktree` sub-agent (to `read_only` or `verify`) or
    // a resumed `verify` sub-agent (to `read_only`), which would load a prior transcript against
    // the wrong workspace without recreating the worktree or re-applying its prior patch.
    if let Some(saved_mode) = loaded_resume_chat
        .as_ref()
        .and_then(|c| c.subagent.as_ref())
        .and_then(|m| m.mode.as_deref())
        && ((saved_mode == "worktree" && req.mode != SubagentMode::Worktree)
            || (saved_mode == "verify" && req.mode == SubagentMode::ReadOnly))
    {
        let cid = req.resume.as_deref().unwrap_or("");
        return (
            format!(
                "Error: sub-agent `{cid}` was created in `{saved_mode}` mode; pass `mode: \"{saved_mode}\"` alongside `resume: \"{cid}\"` to continue it."
            ),
            None,
        );
    }

    // Validate mode capabilities and set up the workspace / ephemeral worktree BEFORE mutating or
    // persisting `child_chat` or emitting `SubagentEvent::Started`, so pre-flight failures leave
    // any resumed child transcript untouched and avoid orphan failed chats on disk.
    let prior_patch_candidate: Option<std::path::PathBuf> = loaded_resume_chat
        .as_ref()
        .and_then(|c| c.subagent.as_ref())
        .and_then(|m| m.patch_path.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let mut prior_patch_missing: Option<std::path::PathBuf> = None;
    let mut prior_patch_apply_failed = false;
    let prior_patch_path: Option<std::path::PathBuf> = match prior_patch_candidate {
        Some(path) => {
            let check = path.clone();
            let valid = tokio::task::spawn_blocking(move || is_worktree_patch_file(&check))
                .await
                .unwrap_or(false);
            if valid {
                Some(path)
            } else {
                prior_patch_missing = Some(path);
                None
            }
        }
        None => None,
    };
    let mut worktree: Option<EphemeralWorktree> = None;
    let mut resume_patch_warning: Option<String> = None;
    let preflight: anyhow::Result<Result<(Workspace, String), String>> = async {
        match req.mode {
            SubagentMode::ReadOnly => {
                let ws = Workspace::new(folders, None, false)?
                    .with_path_rules(caps.rules.path_boundary_rules())
                    .with_secret_env_vars(caps.secret_env_vars.clone())
                    .with_direct_secrets(caps.direct_secrets.clone());
                // Keep `req.role` out of the system prompt prefix so sibling sub-agents share an
                // identical system + tools + AGENTS.md + MEMORY.md KV/prompt cache prefix.
                let prompt = format!(
                    "You are a focused read-only sub-agent helping a parent coding agent on project \"{project_name}\". \
                     Start with `read(outline: true)` (works on directories and files) or `grep` before full-file reads; batch targeted `read` (`offset`/`limit`) calls in parallel. \
                     Avoid re-reading files already inspected; once you have the required facts, stop calling tools and return a terse, structured bullet/table answer without redundant prose."
                );
                Ok(Ok((ws, prompt)))
            }
            SubagentMode::Verify => {
                let Some(runner) = caps.runner.clone() else {
                    anyhow::bail!(
                        "`verify` sub-agent requires shell commands to be enabled (not available in Plan / `--no-bash` mode)."
                    );
                };
                // Avoid sharing mutable session `PersistentShellRunner` state across parallel sub-agents.
                let verify_runner = runner.stateless_inner().unwrap_or(runner);
                let ws = Workspace::new(folders, Some(verify_runner), false)?
                    .with_path_rules(caps.rules.path_boundary_rules())
                    .with_idle_background_timeout(None)
                    .with_foreground_background_timeout(None)
                    .with_secret_env_vars(caps.secret_env_vars.clone())
                    .with_direct_secrets(caps.direct_secrets.clone());
                let prompt = format!(
                    "You are a focused verification sub-agent helping a parent coding agent on project \"{project_name}\". \
                     You may inspect files (`read`, `glob`, `grep`) and run verification commands (`bash`, e.g. tests, builds, linters) without editing files. Return a concise, structured summary of pass/fail results, exact failing locations, and root causes."
                );
                Ok(Ok((ws, prompt)))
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
                let resume_path_rules = caps.rules.path_boundary_rules();
                let wt = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut parent_cancel) => {
                        return Ok(Err(NOT_RUN.to_string()));
                    }
                    _ = wait_cancelled(&mut subagent_cancel) => {
                        return Ok(Err("Stopped by user.".to_string()));
                    }
                    res = EphemeralWorktree::create_with_rules(
                        main_folder,
                        &req.id,
                        &resume_path_rules,
                    ) => res?,
                };
                // When resuming a previous `worktree` sub-agent, re-apply its saved patch into the
                // fresh worktree so prior edits remain present on disk, enforcing subdirectory
                // containment and configured workspace path boundary rules.
                if let Some(patch_file) = prior_patch_path.as_deref() {
                    if let Err(err) = crate::git::apply_patch_file_with_rules(
                        &wt.workspace_path,
                        patch_file,
                        true,
                        Some(&resume_path_rules),
                    )
                    .await
                    {
                        prior_patch_apply_failed = true;
                        tracing::warn!(
                            patch = %patch_file.display(),
                            error = %err,
                            "failed to re-apply prior worktree patch on subagent resume"
                        );
                        resume_patch_warning = Some(format!(
                            "[Worktree resume warning: failed to re-apply prior patch `{}` ({err}). Your worktree is currently at clean HEAD without those earlier edits — inspect disk state before continuing.]",
                            patch_file.display()
                        ));
                    }
                } else if let Some(missing_patch) = prior_patch_missing.as_deref() {
                    tracing::warn!(
                        patch = %missing_patch.display(),
                        "prior worktree patch file missing or unavailable on subagent resume"
                    );
                    resume_patch_warning = Some(format!(
                        "[Worktree resume warning: prior patch `{}` is missing or unavailable. Your worktree is currently at clean HEAD without those earlier edits — inspect disk state before continuing.]",
                        missing_patch.display()
                    ));
                }
                // Delegate worktree runner construction to `caps.runner.for_worktree(...)` so
                // external VM sandboxes and host-controlled terminal runners (e.g. ACP) fail
                // closed (`None`) instead of silently downgrading or bypassing to a local shell.
                let wt_runner: Option<Arc<dyn CommandRunner>> = caps
                    .runner
                    .as_ref()
                    .and_then(|runner| runner.for_worktree(&wt.workspace_path))
                    .map(|wt_r| {
                        if caps.sandbox.is_enabled() && !wt_r.is_sandboxed() {
                            Arc::new(
                                SandboxedShellRunner::new(&wt.workspace_path, caps.sandbox)
                                    .with_extra_writable_paths(caps.sandbox_writable_paths.clone())
                                    .with_stripped_env(caps.secret_env_vars.clone())
                                    .with_path_rules(caps.rules.path_boundary_rules()),
                            ) as Arc<dyn CommandRunner>
                        } else {
                            wt_r
                        }
                    });
                let wt_folders = vec![WorkspaceFolder {
                    path: wt.workspace_path.clone(),
                    writable: true,
                }];
                let runtime_profile = crate::profile::RuntimeProfile::detect(endpoint);
                let ws_res = Workspace::new(&wt_folders, wt_runner, true);
                worktree = Some(wt);
                let ws = ws_res?
                    .with_path_rules(caps.rules.path_boundary_rules())
                    .with_idle_background_timeout(None)
                    .with_foreground_background_timeout(None)
                    .with_block_anchor_threshold(runtime_profile.block_anchor_threshold as f32)
                    .with_read_dedup_window(runtime_profile.read_dedup_window)
                    .with_secret_env_vars(caps.secret_env_vars.clone())
                    .with_direct_secrets(caps.direct_secrets.clone());
                let prompt = format!(
                    "You are an isolated implementation sub-agent working in a dedicated git worktree of \"{project_name}\". \
                     Inspect relevant files, apply focused edits (`edit`/`write`), verify with `bash` when available, and return a concise summary of what changed and what was verified. Your worktree diff will be captured automatically for the parent agent."
                );
                Ok(Ok((ws, prompt)))
            }
        }
    }
    .await;

    let (mut workspace, mut system_text) = match preflight {
        Ok(Ok(pair)) => pair,
        Ok(Err(cancel_msg)) => {
            if let Some(wt) = worktree.take() {
                wt.cleanup().await;
            }
            return (cancel_msg, None);
        }
        Err(err) => {
            if let Some(wt) = worktree.take() {
                wt.cleanup().await;
            }
            return (format!("Sub-agent error: {err:#}"), None);
        }
    };

    let endpoint_secrets = crate::secrets::collect_endpoint_direct_secrets(endpoint);
    let mut direct_keys: Vec<(&str, &str)> =
        Vec::with_capacity(caps.direct_secrets.len() + endpoint_secrets.len());
    for s in &endpoint_secrets {
        direct_keys.push(("ENDPOINT_SECRET", s.as_str()));
    }
    for s in &caps.direct_secrets {
        direct_keys.push(("CONFIG_SECRET", s.as_str()));
    }
    let secret_masker = crate::secrets::SecretMasker::from_provider_env(
        &caps.secret_env_vars,
        &direct_keys,
    );
    let masked_prompt = secret_masker.mask(&req.prompt).into_owned();
    let initial_user_prompt = if req.role.trim().is_empty() {
        masked_prompt.clone()
    } else {
        format!("[Role: {}]\n{}", req.role.trim(), masked_prompt)
    };
    let mut prior_elapsed_ms: u64 = 0;
    let mut prior_usage = TokenUsage::default();
    let mut has_prior_usage = false;
    let mut child_chat = if let Some(mut loaded) = loaded_resume_chat.take() {
        let p = persistence.expect("resume requires persistence");
        if let Some(meta) = loaded.subagent.as_mut() {
            prior_elapsed_ms = meta.elapsed_ms.unwrap_or(0);
            if meta.prompt_tokens.is_some()
                || meta.completion_tokens.is_some()
                || meta.total_tokens.is_some()
            {
                prior_usage.prompt_tokens = meta.prompt_tokens.unwrap_or(0);
                prior_usage.completion_tokens = meta.completion_tokens.unwrap_or(0);
                prior_usage.total_tokens = meta.total_tokens.unwrap_or(0);
                has_prior_usage = true;
            }
            meta.status = Some("running".into());
            // Promote to `worktree` when resumed in worktree mode, but never demote an
            // existing `worktree` sub-agent (or one with a saved patch) so its patch stays
            // visible in `list_worktree_patches`.
            let has_worktree_patch = meta
                .patch_path
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            let was_worktree = meta
                .mode
                .as_deref()
                .is_some_and(|m| SubagentMode::parse(m) == SubagentMode::Worktree);
            if req.mode == SubagentMode::Worktree || (!has_worktree_patch && !was_worktree) {
                meta.mode = Some(req.mode.label().to_string());
            }
        }
        // Strip an unanswered trailing harness synthesis prompt (from a previously failed or
        // cancelled budget-limit synthesis pass) so wire adapters do not merge `"Do not call any
        // more tools..."` into the resumed prompt.
        while loaded.messages.last().is_some_and(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("Do not call any more tools. Synthesize all findings gathered so far"))
        }) {
            loaded.messages.pop();
        }
        loaded
            .messages
            .push(json!({ "role": "user", "content": masked_prompt }));
        let _ = p.store.save_async(&mut loaded).await;
        prior_messages = loaded.messages.clone();
        Some(loaded)
    } else if let Some(p) = persistence {
        let mut chat = Chat::new_subagent(
            &p.project_id,
            parent_chat_id,
            &req.id,
            &req.role,
            &req.title,
            model_label,
        );
        if let Some(meta) = chat.subagent.as_mut() {
            meta.mode = Some(req.mode.label().to_string());
        }
        // Persist the exact `[Role: ...]`-framed first prompt sent to the model so `resume`
        // preserves KV-cache prefix parity and role framing on message 0.
        chat.messages
            .push(json!({ "role": "user", "content": initial_user_prompt }));
        let _ = p.store.save_async(&mut chat).await;
        Some(chat)
    } else {
        None
    };
    let child_chat_id = child_chat.as_ref().map(|c| c.id.clone());
    if _resume_lock.is_none()
        && let Some(cid) = child_chat_id.as_deref()
    {
        _resume_lock = acquire_subagent_resume_lock(parent_chat_id, cid);
    }

    if let Some(obs) = observer {
        obs.on_event(SubagentEvent::Started {
            id: req.id.clone(),
            parent_chat: parent_chat_id.to_string(),
            child_chat: child_chat_id.clone(),
            role: req.role.clone(),
            title: req.title.clone(),
            prompt: masked_prompt.clone(),
            model_label: model_label.to_string(),
        });
        obs.on_event(SubagentEvent::Context {
            id: req.id.clone(),
            context_tokens: 0,
            context_window: endpoint.context_window,
            estimated: true,
            max_tokens: sub_budget.max_tokens,
            max_steps,
            turn: 0,
            pruned_epochs: 0,
        });
    }
    struct SubagentTerminalEventGuard<'a> {
        observer: Option<&'a dyn SubagentObserver>,
        id: String,
        child_chat: Option<String>,
        armed: bool,
    }
    impl Drop for SubagentTerminalEventGuard<'_> {
        fn drop(&mut self) {
            if self.armed
                && let Some(obs) = self.observer
            {
                obs.on_event(SubagentEvent::Cancelled {
                    id: self.id.clone(),
                    reason: "Cancelled before sub-agent teardown completed.".to_string(),
                    usage: None,
                    child_chat: self.child_chat.clone(),
                });
            }
        }
    }
    let mut terminal_event_guard = SubagentTerminalEventGuard {
        observer,
        id: req.id.clone(),
        child_chat: child_chat_id.clone(),
        armed: observer.is_some(),
    };
    if let Some(chat) = child_chat.as_mut()
        && let Some(meta) = chat.subagent.as_mut()
    {
        meta.context_window = Some(endpoint.context_window);
    }

    let run_started_at = started_at;
    let started_at = ElapsedClock {
        run_started_at,
        prior_elapsed_ms,
    };
    // Track this invocation's token usage separately from `prior_usage` so observers and parent
    // callers count only the new work on resume, while persisted `SubagentMeta` totals accumulate
    // lifetime tokens across resumes.
    let mut run_usage = TokenUsage::default();
    let mut has_run_usage = false;
    // Track this sub-agent's own non-nested LLM usage, step count, and LLM stream duration so
    // `UsageStore` never double-counts nested children, never inflates `sessions` via synthetic
    // `subagent:<id>` keys, and reports accurate `tok/s` rather than wall-clock tool time.
    let mut own_usage = TokenUsage::default();
    let mut has_own_usage = false;
    let mut own_steps: u64 = 0;
    let long_context_above = crate::budget::long_context_threshold(
        caps.spend.as_deref(),
        &endpoint.model,
        &endpoint.completions_url,
    );
    let mut own_long_context = crate::models::UsageTokens::default();
    let mut own_llm_ms: u64 = 0;
    let mut est_cumulative_tokens: u64 = 0;
    let inline_cap = subagent_inline_output_cap(endpoint.context_window);
    let mut saved_patch_path: Option<std::path::PathBuf> = None;
    let mut worktree_diff_clean = false;
    let deadline = sub_budget
        .max_duration
        .map(|d| tokio::time::Instant::now() + d);

    // Combine parent and subagent cancel signals into a single receiver passed to child tools
    // so parent cancellation cleanly notifies `CommandRunner` and `LspManager` instead of abruptly
    // dropping futures mid-flight.
    struct AbortOnDrop(tokio::task::JoinHandle<()>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let (tool_cancel_tx, tool_cancel_rx) =
        watch::channel(*parent_cancel.borrow() || *subagent_cancel.borrow());
    let mut p_fwd = parent_cancel.clone();
    let mut s_fwd = subagent_cancel.clone();
    let fwd_tx = tool_cancel_tx.clone();
    let _cancel_fwd_guard = AbortOnDrop(tokio::spawn(async move {
        tokio::select! {
            _ = wait_cancelled(&mut p_fwd) => { let _ = fwd_tx.send(true); }
            _ = wait_cancelled(&mut s_fwd) => { let _ = fwd_tx.send(true); }
            _ = wait_deadline(deadline) => { let _ = fwd_tx.send(true); }
        }
    }));

    let _local_subagent_guard = LocalSubagentGuard::acquire(is_local_url(&endpoint.completions_url));
    let bg_procs_for_cleanup = workspace.background_processes_arc();
    let outcome: anyhow::Result<SubagentOutcome> = Box::pin(async {
        if let Some(lsp_mgr) = lsp
            && req.mode != SubagentMode::Worktree
            && lsp_mgr.is_active_async().await
        {
            workspace = workspace.with_lsp(lsp_mgr);
        }
        let main_ws_root = folders.first().map(|f| f.path.as_path());
        if let Some(root) = main_ws_root {
            let root_buf = root.to_path_buf();
            let path_rules = caps.rules.path_boundary_rules();
            let roots: Vec<std::path::PathBuf> = folders.iter().map(|f| f.path.clone()).collect();
            if let Ok(extra_sections) = tokio::task::spawn_blocking(move || {
                let mut sections = String::new();
                for name in ["AGENTS.md", "CLAUDE.md"] {
                    let p = root_buf.join(name);
                    if let Some(raw) = crate::prompt::read_contained_no_symlink_file(
                        &root_buf,
                        &p,
                        Some((&path_rules, &roots)),
                    ) {
                        let trimmed = raw.trim();
                        if !trimmed.is_empty() {
                            sections.push_str(&format!(
                                "\n\nProject instructions ({name}):\n{}",
                                crate::tools::clip(trimmed, 2_000)
                            ));
                            break;
                        }
                    }
                }
                if let Some(mem) =
                    crate::prompt::load_project_memory_with_rules(&root_buf, &path_rules, &roots)
                {
                    sections.push_str(&format!(
                        "\n\nProject memory (.entropy/MEMORY.md):\n{}",
                        crate::tools::clip(&mem, 1_500)
                    ));
                }
                sections
            })
            .await
            {
                system_text.push_str(&extra_sections);
            }
        }
        let board_provider = board.map(|b| {
            crate::tools::BoardToolProvider::new(b, parent_chat_id, req.role.clone())
        });
        let mut tools = workspace.definitions();
        if let Some(ref bp) = board_provider {
            use crate::tools::ToolProvider as _;
            tools.extend(bp.definitions());
        }
        let allow_nested_subagent = caps.effective_max_depth() >= 2;
        if allow_nested_subagent {
            tools.push(json!({
                "type": "function",
                "function": {
                    "name": "subagent",
                    "description": "Delegate a focused read-only research task to a nested child sub-agent.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "role": { "type": "string" },
                            "description": { "type": "string" },
                            "prompt": { "type": "string" },
                            "max_steps": { "type": "integer" }
                        },
                        "required": ["prompt"]
                    }
                }
            }));
        }
        let client = crate::wire::http_client();
        let wire = endpoint.wire_protocol();
        // Keep sub-agents below the model's long-context price tier like the main session.
        let budget = ContextBudget::for_subagent(endpoint.context_window).with_compaction_config(
            &crate::config::CompactionConfig {
                price_tier_tokens: long_context_above,
                ..Default::default()
            },
        );
        let mut prune_state = child_chat
            .as_ref()
            .map(|c| c.prune_state.clone())
            .unwrap_or_default();
        let mut calibrator = crate::context::load_cached_calibrator(
            &endpoint.completions_url,
            &endpoint.model,
        );
        let mut last_reported_prompt_tokens: Option<u64> = None;
        let mut doom_guard = DoomLoopGuard::default();
        let mut seen_call_ids = crate::engine::SeenCallIds::default();
        let system = json!({ "role": "system", "content": system_text });
        let mut messages = if prior_messages.is_empty() {
            vec![json!({ "role": "user", "content": initial_user_prompt })]
        } else {
            prior_messages
        };
        if let Some(warn) = resume_patch_warning {
            if let Some(last) = messages.last_mut()
                && last["role"].as_str() == Some("user")
                && let Some(prev) = last["content"].as_str().map(str::to_string)
            {
                last["content"] = json!(format!("{warn}\n\n{prev}"));
            } else {
                messages.push(json!({ "role": "user", "content": warn }));
            }
        }
        let mut stop_reason = BudgetStopReason::StepLimit;
        let mut soft_nudged = false;
        let mut truncation_retried = false;
        let mut thinking_only_retried = false;
        let mut repetition_retried = false;
        let mut malformed_tool_retried = false;
        let mut intent_nudged = false;
        let mut next_step_effort_override: Option<crate::models::ReasoningEffort> = None;
        let mut pruned_epochs: usize = 0;
        let mut last_turn: usize = 0;

        for step in 0..max_steps {
            last_turn = step + 1;
            if *parent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
            }
            if *subagent_cancel.borrow() {
                return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
            }
            if caps.spend.as_ref().is_some_and(|s| s.is_exhausted()) {
                return Ok(SubagentOutcome::Cancelled(SPEND_CAP_STOP.to_string()));
            }
            if let Some(rx) = steer_rx.as_mut() {
                let mut steers = Vec::new();
                while let Ok(msg) = rx.try_recv() {
                    let trimmed = msg.trim();
                    if !trimmed.is_empty() {
                        steers.push(trimmed.to_string());
                    }
                }
                if !steers.is_empty() {
                    let masked_body = secret_masker.mask(&steers.join("\n")).into_owned();
                    let combined = format!("[Coordinator steer]\n{masked_body}");
                    let steer_msg = json!({ "role": "user", "content": combined });
                    messages.push(steer_msg.clone());
                    doom_guard.reset_nudges();
                    truncation_retried = false;
                    thinking_only_retried = false;
                    repetition_retried = false;
                    malformed_tool_retried = false;
                    intent_nudged = false;
                    next_step_effort_override = None;
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        last_reported_prompt_tokens = None;
                    }
                    save_child_message(
                        persistence,
                        &mut child_chat,
                        steer_msg,
                        "running",
                        None,
                        started_at,
                    )
                    .await;
                }
            }
            let mut active = context::active_messages_for_wire_slice(&messages, wire);
            let (prune_report, mut step_est_prompt) = context::apply_pruning_epoch_with_observed(
                &system,
                &mut active,
                &tools,
                &budget,
                &mut prune_state,
                Some(&calibrator),
                last_reported_prompt_tokens,
            );
            if prune_report.epoch_triggered {
                pruned_epochs = pruned_epochs.saturating_add(1);
                last_reported_prompt_tokens = None;
                workspace.clear_read_cache();
                sync_prune_state(&mut child_chat, &prune_state);
            }

            let step_endpoint_override = next_step_effort_override.take().map(|eff| {
                let mut ep = endpoint.clone();
                ep.reasoning_effort = eff;
                ep
            });
            let active_endpoint = step_endpoint_override.as_ref().unwrap_or(endpoint);

            let reply = {
                let mut overflow_retried = false;
                loop {
                    let adjusted_est = calibrator.adjust(step_est_prompt);
                    if let Some(obs) = observer {
                        obs.on_event(SubagentEvent::Context {
                            id: req.id.clone(),
                            context_tokens: adjusted_est,
                            context_window: active_endpoint.context_window,
                            estimated: true,
                            max_tokens: sub_budget.max_tokens,
                            max_steps,
                            turn: step + 1,
                            pruned_epochs,
                        });
                    }
                    let llm_started = Instant::now();
                    let step_res = tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                        _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                        _ = wait_deadline(deadline) => {
                            stop_reason = BudgetStopReason::TimeBudget;
                            break None;
                        }
                        r = stream_subagent_reply(
                            &req.id,
                            &client,
                            active_endpoint,
                            &system_text,
                            &active,
                            &tools,
                            Some(adjusted_est),
                            observer,
                        ) => r,
                    };
                    own_llm_ms = own_llm_ms.saturating_add(llm_started.elapsed().as_millis() as u64);
                    match step_res {
                        Ok(r) => break Some(r),
                        Err(err)
                            if !overflow_retried && crate::wire::is_context_overflow_error(&err) =>
                        {
                            overflow_retried = true;
                            if context::emergency_prune_tool_outputs(&mut active, &mut prune_state) > 0
                            {
                                pruned_epochs = pruned_epochs.saturating_add(1);
                                last_reported_prompt_tokens = None;
                                workspace.clear_read_cache();
                                sync_prune_state(&mut child_chat, &prune_state);
                                step_est_prompt =
                                    context::estimate_request_tokens(&system, &active, &tools);
                                continue;
                            }
                            return Err(err);
                        }
                        Err(err) => return Err(err),
                    }
                }
            };
            let Some(reply) = reply else {
                break;
            };
            record_usage(
                &req.id,
                reply.usage,
                &mut run_usage,
                &mut has_run_usage,
                observer,
                caps.spend.as_deref(),
                endpoint,
            );
            own_steps = own_steps.saturating_add(1);
            if let Some(u) = reply.usage {
                has_own_usage = true;
                if long_context_above.is_some_and(|above| u.prompt_tokens > above) {
                    own_long_context = own_long_context.saturating_add(u.into());
                }
                own_usage.prompt_tokens = own_usage.prompt_tokens.saturating_add(u.prompt_tokens);
                own_usage.completion_tokens =
                    own_usage.completion_tokens.saturating_add(u.completion_tokens);
                own_usage.total_tokens = own_usage.total_tokens.saturating_add(u.total_tokens);
                own_usage.cached_tokens = own_usage.cached_tokens.saturating_add(u.cached_tokens);
                own_usage.cache_write_tokens =
                    own_usage.cache_write_tokens.saturating_add(u.cache_write_tokens);
            }
            if let Some(u) = reply.usage {
                let ctx_used = u
                    .prompt_tokens
                    .saturating_add(u.completion_tokens)
                    .max(u.total_tokens);
                if let Some(chat) = child_chat.as_mut()
                    && let Some(meta) = chat.subagent.as_mut()
                {
                    meta.last_context_tokens = Some(ctx_used);
                }
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::Context {
                        id: req.id.clone(),
                        context_tokens: ctx_used,
                        context_window: active_endpoint.context_window,
                        estimated: false,
                        max_tokens: sub_budget.max_tokens,
                        max_steps,
                        turn: step + 1,
                        pruned_epochs,
                    });
                }
                calibrator.record(step_est_prompt, u.prompt_tokens);
                crate::context::save_cached_calibrator(
                    &endpoint.completions_url,
                    &endpoint.model,
                    calibrator,
                );
                let has_valid_reasoning_blocks = match wire {
                    crate::WireProtocol::AnthropicMessages => {
                        reply.reasoning_blocks.iter().any(|b| match b["type"].as_str() {
                            Some("thinking") => b["signature"].as_str().is_some_and(|s| !s.is_empty()),
                            Some("redacted_thinking") => {
                                b["data"].as_str().is_some_and(|s| !s.is_empty())
                            }
                            _ => false,
                        })
                    }
                    crate::WireProtocol::OpenAiResponses => reply.reasoning_blocks.iter().any(|b| {
                        b["type"].as_str() == Some("reasoning")
                            && b["encrypted_content"].as_str().is_some_and(|s| !s.is_empty())
                    }),
                    _ => false,
                };
                let keeps_reasoning = (matches!(
                    wire,
                    crate::WireProtocol::AnthropicMessages
                        | crate::WireProtocol::GoogleGenAi
                        | crate::WireProtocol::OpenAiResponses
                ) && (reply.reasoning_signature.as_deref().is_some_and(|s| !s.is_empty())
                    || has_valid_reasoning_blocks))
                    || (wire == crate::WireProtocol::OpenAiCompletions && !reply.calls.is_empty());
                let stripped_reasoning_est = if keeps_reasoning {
                    0
                } else if reply.reasoning_tokens > 0 {
                    reply.reasoning_tokens
                } else if reply.reasoning.is_empty() {
                    0
                } else {
                    (reply.reasoning.len() as u64).div_ceil(4)
                };
                let carried_completion = u.completion_tokens.saturating_sub(stripped_reasoning_est);
                last_reported_prompt_tokens =
                    Some(u.prompt_tokens.saturating_add(carried_completion));
            } else {
                last_reported_prompt_tokens = None;
            }
            // Weight cached prompt tokens at 10% against the sub-agent token budget so 90%-cache-hit
            // local runs aren't cut off prematurely after a handful of fast KV-cached steps.
            let step_tokens = reply.usage.map_or_else(
                || {
                    let out_est = ((reply.content.len() + reply.reasoning.len()) as u64)
                        .div_ceil(4)
                        .max(1);
                    calibrator.adjust(step_est_prompt).saturating_add(out_est)
                },
                |u| weighted_budget_tokens(&u),
            );
            est_cumulative_tokens = est_cumulative_tokens.saturating_add(step_tokens);

            let mut reply = reply;
            if reply.content.trim().is_empty() && !reply.refusal.trim().is_empty() {
                reply.content = format!("Refusal: {}", reply.refusal.trim());
            }
            seen_call_ids.ensure_unique(&messages, &mut reply.calls);
            let msg = build_assistant_message(&reply, wire, true);
            messages.push(msg.clone());
            let mut persisted_msg = msg;
            mask_assistant_message(&mut persisted_msg, &secret_masker);
            save_child_message(
                persistence,
                &mut child_chat,
                persisted_msg,
                "running",
                combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage),
                started_at,
            )
            .await;

            if reply.calls.is_empty() {
                let trimmed = reply.content.trim();
                let can_retry = can_retry_step_within_budget(
                    step,
                    max_steps,
                    sub_budget,
                    est_cumulative_tokens,
                    run_started_at.elapsed(),
                    *parent_cancel.borrow(),
                    *subagent_cancel.borrow(),
                );
                if let Some(abort) = &reply.repetition_abort {
                    if !repetition_retried
                        && can_retry
                        && (abort.channel == crate::wire::RepetitionChannel::ToolArgs
                            || (abort.channel == crate::wire::RepetitionChannel::Reasoning
                                && trimmed.is_empty()))
                    {
                        repetition_retried = true;
                        next_step_effort_override = crate::engine::recovery_effort_override(
                            wire,
                            &endpoint.model,
                            endpoint.reasoning_effort,
                            abort.channel == crate::wire::RepetitionChannel::Reasoning
                                || !reply.reasoning.trim().is_empty(),
                        );
                        let nudge = if abort.channel == crate::wire::RepetitionChannel::ToolArgs {
                            "Your previous tool call repeated degenerately and was aborted. Emit a smaller, targeted tool call or summarize your current progress."
                        } else {
                            "Your previous reasoning repeated degenerately and was aborted. Skip lengthy reasoning and directly emit the next tool call or concise summary."
                        };
                        let retry_prompt = json!({ "role": "user", "content": nudge });
                        messages.push(retry_prompt.clone());
                        if wire == crate::WireProtocol::OpenAiCompletions {
                            last_reported_prompt_tokens = None;
                        }
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            retry_prompt,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                        continue;
                    }
                // Before completing, atomically drain any mid-flight coordinator steers or close
                // `steer_rx` under the manager lock so acknowledged steers are never dropped
                // during teardown or on the final step.
                let mut saved_late_steers = 0usize;
                if can_retry {
                    let late_steers = try_close_or_drain_bg_steers(sessions, &mut steer_rx);
                    if !late_steers.is_empty() {
                        let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
                        let combined = format!("[Coordinator steer]\n{masked_body}");
                        let steer_msg = json!({ "role": "user", "content": combined });
                        messages.push(steer_msg.clone());
                        doom_guard.reset_nudges();
                        truncation_retried = false;
                        thinking_only_retried = false;
                        repetition_retried = false;
                        malformed_tool_retried = false;
                        intent_nudged = false;
                        next_step_effort_override = None;
                        if wire == crate::WireProtocol::OpenAiCompletions {
                            last_reported_prompt_tokens = None;
                        }
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            steer_msg,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                        continue;
                    }
                } else {
                    let late_steers = close_and_drain_bg_steers(sessions, &mut steer_rx);
                    if !late_steers.is_empty() {
                        saved_late_steers = late_steers.len();
                        let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
                        let combined = format!("[Coordinator steer]\n{masked_body}");
                        let steer_msg = json!({ "role": "user", "content": combined });
                        messages.push(steer_msg.clone());
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            steer_msg,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                    }
                }
                let mut base = if trimmed.is_empty() {
                        format!(
                            "Sub-agent stopped early after a degenerate repetition loop ({}).",
                            abort.summary()
                        )
                    } else {
                        format!(
                            "{trimmed}\n\n[Note: sub-agent stopped early after a degenerate repetition loop ({}).]",
                            abort.summary()
                        )
                    };
                if saved_late_steers > 0 {
                    base.push_str(&format!(
                        "\n\n[Note: {saved_late_steers} late coordinator steer{} arrived at the sub-agent limit and {} saved for resume.]",
                        if saved_late_steers == 1 { "" } else { "s" },
                        if saved_late_steers == 1 { "was" } else { "were" },
                    ));
                }
                    workspace
                        .stop_background_processes_and_wait(Duration::from_secs(2))
                        .await;
                    let (final_text, patch, clean_diff) = finalize_worktree_summary(
                        base,
                        worktree.as_ref(),
                        &req.id,
                        main_ws_root,
                        &caps.rules.path_boundary_rules(),
                    )
                    .await;
                    saved_patch_path = patch;
                    worktree_diff_clean = clean_diff;
                    return Ok(SubagentOutcome::Completed(final_text));
                }
                if (reply.is_truncated() || reply.is_cut_mid_thought()) && trimmed.is_empty() {
                    if !truncation_retried && can_retry {
                        truncation_retried = true;
                        if reply.is_cut_mid_thought() {
                            next_step_effort_override = crate::engine::recovery_effort_override(
                                wire,
                                &endpoint.model,
                                endpoint.reasoning_effort,
                                true,
                            );
                        }
                        let retry_prompt = json!({
                            "role": "user",
                            "content": "Your previous response hit the token limit before producing a final answer. Provide your concise final summary directly."
                        });
                        messages.push(retry_prompt.clone());
                        if wire == crate::WireProtocol::OpenAiCompletions {
                            last_reported_prompt_tokens = None;
                        }
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            retry_prompt,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                        continue;
                    }
                    let mut saved_late_steers = 0usize;
                    if can_retry {
                        let late_steers = try_close_or_drain_bg_steers(sessions, &mut steer_rx);
                        if !late_steers.is_empty() {
                            let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
                            let combined = format!("[Coordinator steer]\n{masked_body}");
                            let steer_msg = json!({ "role": "user", "content": combined });
                            messages.push(steer_msg.clone());
                            doom_guard.reset_nudges();
                            truncation_retried = false;
                            thinking_only_retried = false;
                            repetition_retried = false;
                            malformed_tool_retried = false;
                            intent_nudged = false;
                            next_step_effort_override = None;
                            if wire == crate::WireProtocol::OpenAiCompletions {
                                last_reported_prompt_tokens = None;
                            }
                            save_child_message(
                                persistence,
                                &mut child_chat,
                                steer_msg,
                                "running",
                                combine_persisted_usage(
                                    prior_usage,
                                    has_prior_usage,
                                    run_usage,
                                    has_run_usage,
                                ),
                                started_at,
                            )
                            .await;
                            continue;
                        }
                    } else {
                        let late_steers = close_and_drain_bg_steers(sessions, &mut steer_rx);
                        if !late_steers.is_empty() {
                            saved_late_steers = late_steers.len();
                            let masked_body =
                                secret_masker.mask(&late_steers.join("\n")).into_owned();
                            let combined = format!("[Coordinator steer]\n{masked_body}");
                            let steer_msg = json!({ "role": "user", "content": combined });
                            messages.push(steer_msg.clone());
                            save_child_message(
                                persistence,
                                &mut child_chat,
                                steer_msg,
                                "running",
                                combine_persisted_usage(
                                    prior_usage,
                                    has_prior_usage,
                                    run_usage,
                                    has_run_usage,
                                ),
                                started_at,
                            )
                            .await;
                        }
                    }
                    let mut base = "Sub-agent response was truncated at the token limit before producing a final summary.".to_string();
                    if saved_late_steers > 0 {
                        base.push_str(&format!(
                            "\n\n[Note: {saved_late_steers} late coordinator steer{} arrived at the sub-agent limit and {} saved for resume.]",
                            if saved_late_steers == 1 { "" } else { "s" },
                            if saved_late_steers == 1 { "was" } else { "were" },
                        ));
                    }
                    workspace
                        .stop_background_processes_and_wait(Duration::from_secs(2))
                        .await;
                    let (final_text, patch, clean_diff) = finalize_worktree_summary(
                        base,
                        worktree.as_ref(),
                        &req.id,
                        main_ws_root,
                        &caps.rules.path_boundary_rules(),
                    )
                    .await;
                    saved_patch_path = patch;
                    worktree_diff_clean = clean_diff;
                    return Ok(SubagentOutcome::Completed(final_text));
                }
                let sub_tool_names = crate::engine::offered_tool_names(&tools);
                if !malformed_tool_retried
                    && can_retry
                    && !sub_tool_names.is_empty()
                    && !reply.is_truncated()
                    && !reply.is_cut_mid_thought()
                    && !reply.is_refusal()
                    && (reply.is_malformed_tool_call_stop()
                        || crate::engine::contains_unparsed_tool_call(&reply.content, &sub_tool_names))
                {
                    malformed_tool_retried = true;
                    let retry_prompt = json!({
                        "role": "user",
                        "content": crate::engine::MALFORMED_TOOL_CALL_NUDGE
                    });
                    messages.push(retry_prompt.clone());
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        last_reported_prompt_tokens = None;
                    }
                    save_child_message(
                        persistence,
                        &mut child_chat,
                        retry_prompt,
                        "running",
                        combine_persisted_usage(
                            prior_usage,
                            has_prior_usage,
                            run_usage,
                            has_run_usage,
                        ),
                        started_at,
                    )
                    .await;
                    continue;
                }
                if !thinking_only_retried && can_retry && reply.is_thinking_only_stop() {
                    thinking_only_retried = true;
                    next_step_effort_override = crate::engine::recovery_effort_override(
                        wire,
                        &endpoint.model,
                        endpoint.reasoning_effort,
                        true,
                    );
                    let retry_prompt = json!({
                        "role": "user",
                        "content": "Your previous response ended after reasoning without visible output or tool calls. Call the next needed tool or provide your concise final summary directly."
                    });
                    messages.push(retry_prompt.clone());
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        last_reported_prompt_tokens = None;
                    }
                    save_child_message(
                        persistence,
                        &mut child_chat,
                        retry_prompt,
                        "running",
                        combine_persisted_usage(
                            prior_usage,
                            has_prior_usage,
                            run_usage,
                            has_run_usage,
                        ),
                        started_at,
                    )
                    .await;
                    continue;
                }
                if !intent_nudged
                    && can_retry
                    && !sub_tool_names.is_empty()
                    && !reply.is_truncated()
                    && !reply.is_cut_mid_thought()
                    && !reply.is_refusal()
                    && crate::engine::is_short_intent_without_action(trimmed)
                {
                    intent_nudged = true;
                    let retry_prompt = json!({
                        "role": "user",
                        "content": "Proceed immediately with the tool call(s) you just described rather than only announcing them."
                    });
                    messages.push(retry_prompt.clone());
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        last_reported_prompt_tokens = None;
                    }
                    save_child_message(
                        persistence,
                        &mut child_chat,
                        retry_prompt,
                        "running",
                        combine_persisted_usage(
                            prior_usage,
                            has_prior_usage,
                            run_usage,
                            has_run_usage,
                        ),
                        started_at,
                    )
                    .await;
                    continue;
                }
                // Before completing, atomically drain any mid-flight coordinator steers or close
                // `steer_rx` under the manager lock so acknowledged steers are never dropped
                // during teardown or on the final step.
                let mut saved_late_steers = 0usize;
                if can_retry {
                    let late_steers = try_close_or_drain_bg_steers(sessions, &mut steer_rx);
                    if !late_steers.is_empty() {
                        let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
                        let combined = format!("[Coordinator steer]\n{masked_body}");
                        let steer_msg = json!({ "role": "user", "content": combined });
                        messages.push(steer_msg.clone());
                        doom_guard.reset_nudges();
                        truncation_retried = false;
                        thinking_only_retried = false;
                        repetition_retried = false;
                        malformed_tool_retried = false;
                        intent_nudged = false;
                        next_step_effort_override = None;
                        if wire == crate::WireProtocol::OpenAiCompletions {
                            last_reported_prompt_tokens = None;
                        }
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            steer_msg,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                        continue;
                    }
                } else {
                    let late_steers = close_and_drain_bg_steers(sessions, &mut steer_rx);
                    if !late_steers.is_empty() {
                        saved_late_steers = late_steers.len();
                        let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
                        let combined = format!("[Coordinator steer]\n{masked_body}");
                        let steer_msg = json!({ "role": "user", "content": combined });
                        messages.push(steer_msg.clone());
                        save_child_message(
                            persistence,
                            &mut child_chat,
                            steer_msg,
                            "running",
                            combine_persisted_usage(
                                prior_usage,
                                has_prior_usage,
                                run_usage,
                                has_run_usage,
                            ),
                            started_at,
                        )
                        .await;
                    }
                }
                let mut base = if trimmed.is_empty() {
                    if reply.is_thinking_only_stop() {
                        "Sub-agent stopped after reasoning without producing a final summary."
                            .to_string()
                    } else {
                        "Sub-agent returned an empty response without a final summary.".to_string()
                    }
                } else if reply.is_truncated() {
                    format!(
                        "{trimmed}\n\n[Note: sub-agent response reached the output token limit.]"
                    )
                } else {
                    trimmed.to_string()
                };
                if saved_late_steers > 0 {
                    base.push_str(&format!(
                        "\n\n[Note: {saved_late_steers} late coordinator steer{} arrived at the sub-agent limit and {} saved for resume.]",
                        if saved_late_steers == 1 { "" } else { "s" },
                        if saved_late_steers == 1 { "was" } else { "were" },
                    ));
                }
                workspace
                    .stop_background_processes_and_wait(Duration::from_secs(2))
                    .await;
                let (final_text, patch, clean_diff) = finalize_worktree_summary(
                    base,
                    worktree.as_ref(),
                    &req.id,
                    main_ws_root,
                    &caps.rules.path_boundary_rules(),
                )
                .await;
                saved_patch_path = patch;
                worktree_diff_clean = clean_diff;
                return Ok(SubagentOutcome::Completed(final_text));
            }

            if *parent_cancel.borrow() {
                record_cancelled_tool_batch(
                    &req.id,
                    &reply.calls,
                    &[],
                    NOT_RUN,
                    0..0,
                    observer,
                    &mut child_chat,
                    &secret_masker,
                );
                return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
            }
            if *subagent_cancel.borrow() {
                let reason = "Stopped by user.";
                record_cancelled_tool_batch(
                    &req.id,
                    &reply.calls,
                    &[],
                    reason,
                    0..0,
                    observer,
                    &mut child_chat,
                    &secret_masker,
                );
                return Ok(SubagentOutcome::Cancelled(reason.to_string()));
            }

            let all_readonly = reply.calls.iter().all(|c| {
                matches!(c.name.as_str(), "read" | "glob" | "grep")
                    || (c.name == "lsp" && !crate::lsp::is_lsp_mutating_args(&c.arguments))
                    || (allow_nested_subagent && c.name == "subagent")
            });
            let outputs: Vec<(bool, String)> = if all_readonly {
                for sub_call in &reply.calls {
                    emit_step_started(observer, &req.id, sub_call);
                }
                let reply_ref = &reply;
                let worktree_ws_path = worktree.as_ref().map(|wt| wt.workspace_path.clone());
                let nested_concurrency = crate::profile::RuntimeProfile::detect(endpoint)
                    .subagent_max_concurrency
                    .max(1);
                let nested_sem = Arc::new(tokio::sync::Semaphore::new(nested_concurrency));
                let parallel_nested_count = (reply
                    .calls
                    .iter()
                    .filter(|c| c.name == "subagent")
                    .count() as u64)
                    .max(1);
                let futs = reply.calls.iter().map(|sub_call| {
                    let ws_ref = &workspace;
                    let masker_ref = &secret_masker;
                    let cancel_rx = tool_cancel_rx.clone();
                    let parent_cancel_rx = parent_cancel.clone();
                    let wt_path = worktree_ws_path.clone();
                    let caps_ref = &caps;
                    let nested_sem = nested_sem.clone();
                    async move {
                        if crate::engine::sse::is_truncated_tool_call(reply_ref, sub_call) {
                            return (false, truncated_tool_call_error(&sub_call.name), None);
                        }
                        if allow_nested_subagent && sub_call.name == "subagent" {
                            match SubagentRequest::from_call(sub_call) {
                                Err(err_msg) => return (false, err_msg, None),
                                Ok(mut child_req) => {
                                    // Bound nested parallel sub-agent concurrency to match the
                                    // endpoint's RuntimeProfile / local KV-cache slot count,
                                    // aborting immediately if cancelled while queued.
                                    if *parent_cancel_rx.borrow() {
                                        return (false, NOT_RUN.to_string(), None);
                                    }
                                    if *cancel_rx.borrow() {
                                        return (false, "Stopped by user.".to_string(), None);
                                    }
                                    async fn wait_watch_true(rx: &mut watch::Receiver<bool>) {
                                        if *rx.borrow() {
                                            return;
                                        }
                                        while rx.changed().await.is_ok() {
                                            if *rx.borrow() {
                                                return;
                                            }
                                        }
                                        std::future::pending::<()>().await;
                                    }
                                    let mut wait_parent = parent_cancel_rx.clone();
                                    let mut wait_cancel = cancel_rx.clone();
                                    let _permit = tokio::select! {
                                        biased;
                                        _ = wait_watch_true(&mut wait_parent) => {
                                            return (false, NOT_RUN.to_string(), None);
                                        }
                                        _ = wait_watch_true(&mut wait_cancel) => {
                                            return (false, "Stopped by user.".to_string(), None);
                                        }
                                        permit = nested_sem.acquire_owned() => permit.ok(),
                                    };
                                    // Namespace nested child IDs under the parent subagent ID so
                                    // local servers that reset tool call IDs per conversation
                                    // (`call_0`, `call_1`, ...) never overwrite parent/sibling
                                    // observer state, prompt-cache keys, or persisted call_ids.
                                    child_req.id = format!("{}::{}", req.id, sub_call.id);
                                    child_req.mode = SubagentMode::ReadOnly;
                                    child_req.resume = None;
                                    let child_caps = SubagentCapabilities {
                                        runner: None,
                                        sandbox: caps_ref.sandbox,
                                        sandbox_writable_paths: Vec::new(),
                                        allow_worktree: false,
                                        rules: caps_ref.rules.clone(),
                                        secret_env_vars: caps_ref.secret_env_vars.clone(),
                                        direct_secrets: caps_ref.direct_secrets.clone(),
                                        max_depth: 1,
                                        spend: caps_ref.spend.clone(),
                                        hooks: caps_ref.hooks.clone(),
                                    };
                                    let max_steps_ceiling = sub_budget.max_steps.clamp(1, 8);
                                    let remaining_dur = deadline.map(|dl| {
                                        dl.saturating_duration_since(tokio::time::Instant::now())
                                    });
                                    let remaining_parent_tokens = sub_budget
                                        .max_tokens
                                        .map(|cap| cap.saturating_sub(est_cumulative_tokens));
                                    let child_budget = SubagentBudget {
        max_steps: child_req
            .max_steps
            .map(|s| s.clamp(1, max_steps_ceiling))
            .unwrap_or(max_steps_ceiling),
        max_tokens: sub_budget.max_tokens.map(|t| {
            let rem = remaining_parent_tokens.unwrap_or(t);
            let fair_share = rem / parallel_nested_count;
            fair_share.min(t / 2).max(1)
        }),
        max_duration: sub_budget.max_duration.map(|d| {
            let half = d / 2;
            remaining_dur.map_or(half, |rem| half.min(rem))
        }),
    };
                                    let child_folders_storage: Vec<WorkspaceFolder>;
                                    let child_folders: &[WorkspaceFolder] =
                                        if let Some(p) = wt_path {
                                            child_folders_storage = vec![WorkspaceFolder {
                                                path: p,
                                                writable: false,
                                            }];
                                            &child_folders_storage
                                        } else {
                                            folders
                                        };
                                    struct NestedCancelCleanup<'a> {
                                        sessions: Option<&'a SessionManager>,
                                        chat_id: &'a str,
                                        id: String,
                                        fwd: Option<tokio::task::JoinHandle<()>>,
                                    }
                                    impl Drop for NestedCancelCleanup<'_> {
                                        fn drop(&mut self) {
                                            if let Some(h) = self.fwd.take() {
                                                h.abort();
                                            }
                                            if let Some(s) = self.sessions {
                                                if self.chat_id.is_empty() {
                                                    s.unregister_subagent_cancel(&self.id);
                                                } else {
                                                    s.unregister_subagent_cancel_for_chat(
                                                        self.chat_id,
                                                        &self.id,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    let (effective_child_cancel, fwd_handle) =
                                        if let Some(s) = sessions {
                                            let own_rx = if parent_chat_id.is_empty() {
                                                s.register_subagent_cancel(&child_req.id)
                                            } else {
                                                s.register_subagent_cancel_for_chat(
                                                    parent_chat_id,
                                                    &child_req.id,
                                                )
                                            };
                                            let (combined, h) =
                                                combine_nested_cancel(cancel_rx, own_rx);
                                            (combined, Some(h))
                                        } else {
                                            (cancel_rx, None)
                                        };
                                    let _child_cancel_guard = NestedCancelCleanup {
                                        sessions,
                                        chat_id: parent_chat_id,
                                        id: child_req.id.clone(),
                                        fwd: fwd_handle,
                                    };
                                    let mut stop_notice = SubagentStopNotice::new(
                                        child_caps.hooks.clone(),
                                        &child_req,
                                        false,
                                        "Stopped by user.",
                                    );
                                    let child_cancel_probe = effective_child_cancel.clone();
                                    let (out, nested_usage) = Box::pin(
                                        run_subagent_loop_with_capabilities_inner(
                                            project_name,
                                            parent_chat_id,
                                            child_folders,
                                            endpoint,
                                            model_label,
                                            &child_req,
                                            parent_cancel_rx,
                                            effective_child_cancel,
                                            observer,
                                            persistence,
                                            child_budget,
                                            None,
                                            child_caps,
                                            sessions,
                                        ),
                                    )
                                    .await;
                                    stop_notice.finish(&out, *child_cancel_probe.borrow());
                                    return (true, out, nested_usage);
                                }
                            }
                        }
                        let out = ws_ref
                            .run_streaming_for_call_masked(
                                &sub_call.id,
                                &sub_call.name,
                                &sub_call.arguments,
                                Some(subagent_exec_inline_cap(
                                    caps_ref.hooks.as_ref(),
                                    &sub_call.name,
                                    inline_cap,
                                )),
                                false,
                                cancel_rx,
                                None,
                                Some(masker_ref),
                            )
                            .await;
                        (true, out, None)
                    }
                });
                let has_nested_subagent = allow_nested_subagent
                    && reply.calls.iter().any(|c| c.name == "subagent");
                let batch_grace = if has_nested_subagent {
                    TOOL_CANCEL_GRACE * 4
                } else {
                    TOOL_CANCEL_GRACE
                };
                match run_tool_future_with_grace(
                    join_all(futs),
                    &mut parent_cancel,
                    &mut subagent_cancel,
                    deadline,
                    &tool_cancel_tx,
                    batch_grace,
                )
                .await
                {
                    ToolWaitOutcome::Completed(res) => res
                        .into_iter()
                        .map(|(executed, out, child_usage)| {
                            if let Some(u) = child_usage {
                                // Always charge nested child tokens against the parent's token
                                // budget, but only fold into `run_usage` when there is no
                                // shared `observer` (otherwise the child already emitted its own
                                // `Usage`/`Completed` events and folding would double-count cost).
                                est_cumulative_tokens = est_cumulative_tokens
                                    .saturating_add(weighted_budget_tokens(&u));
                                if observer.is_none() {
                                    has_run_usage = true;
                                    run_usage.prompt_tokens =
                                        run_usage.prompt_tokens.saturating_add(u.prompt_tokens);
                                    run_usage.completion_tokens = run_usage
                                        .completion_tokens
                                        .saturating_add(u.completion_tokens);
                                    run_usage.total_tokens =
                                        run_usage.total_tokens.saturating_add(u.total_tokens);
                                    run_usage.cached_tokens =
                                        run_usage.cached_tokens.saturating_add(u.cached_tokens);
                                    run_usage.cache_write_tokens = run_usage
                                        .cache_write_tokens
                                        .saturating_add(u.cache_write_tokens);
                                }
                            }
                            (executed, out)
                        })
                        .collect(),
                    ToolWaitOutcome::ParentCancelled => {
                        record_cancelled_tool_batch(
                            &req.id,
                            &reply.calls,
                            &[],
                            NOT_RUN,
                            0..reply.calls.len(),
                            observer,
                            &mut child_chat,
                            &secret_masker,
                        );
                        return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
                    }
                    ToolWaitOutcome::SubagentCancelled => {
                        let reason = "Stopped by user.";
                        record_cancelled_tool_batch(
                            &req.id,
                            &reply.calls,
                            &[],
                            reason,
                            0..reply.calls.len(),
                            observer,
                            &mut child_chat,
                            &secret_masker,
                        );
                        return Ok(SubagentOutcome::Cancelled(reason.to_string()));
                    }
                    ToolWaitOutcome::DeadlineExceeded => {
                        stop_reason = BudgetStopReason::TimeBudget;
                        reply
                            .calls
                            .iter()
                            .map(|_| {
                                (
                                    false,
                                    "Error: Sub-agent wall-clock budget reached.".to_string(),
                                )
                            })
                            .collect()
                    }
                }
            } else {
                // Mutating or shell calls run sequentially with destructive-command denylist enforcement,
                // emitting StepStarted right before each call and StepFinished right after it completes.
                let mut seq_out = Vec::with_capacity(reply.calls.len());
                let mut seq_executed = Vec::with_capacity(reply.calls.len());
                for (call_idx, sub_call) in reply.calls.iter().enumerate() {
                    if *parent_cancel.borrow() {
                        record_cancelled_tool_batch(
                            &req.id,
                            &reply.calls,
                            &seq_out,
                            NOT_RUN,
                            0..0,
                            observer,
                            &mut child_chat,
                            &secret_masker,
                        );
                        return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
                    }
                    if *subagent_cancel.borrow() {
                        let reason = "Stopped by user.";
                        record_cancelled_tool_batch(
                            &req.id,
                            &reply.calls,
                            &seq_out,
                            reason,
                            0..0,
                            observer,
                            &mut child_chat,
                            &secret_masker,
                        );
                        return Ok(SubagentOutcome::Cancelled(reason.to_string()));
                    }
                    emit_step_started(observer, &req.id, sub_call);

                    let (executed, res) = if stop_reason == BudgetStopReason::TimeBudget {
                        (
                            false,
                            "Error: Sub-agent wall-clock budget reached.".to_string(),
                        )
                    } else if crate::engine::sse::is_truncated_tool_call(&reply, sub_call) {
                        (false, truncated_tool_call_error(&sub_call.name))
                    } else if allow_nested_subagent && sub_call.name == "subagent" {
                        match SubagentRequest::from_call(sub_call) {
                            Err(err_msg) => (false, err_msg),
                            Ok(mut child_req) => {
                                // Nested children are always read-only and depth-capped at 1.
                                // Namespace under parent `req.id` so local models that reuse
                                // `call_0` never collide with parent or sibling subagents.
                                child_req.id = format!("{}::{}", req.id, sub_call.id);
                                child_req.mode = SubagentMode::ReadOnly;
                                child_req.resume = None;
                                let child_caps = SubagentCapabilities {
                                    runner: None,
                                    sandbox: caps.sandbox,
                                    sandbox_writable_paths: Vec::new(),
                                    allow_worktree: false,
                                    rules: caps.rules.clone(),
                                    secret_env_vars: caps.secret_env_vars.clone(),
                                    direct_secrets: caps.direct_secrets.clone(),
                                    max_depth: 1,
                                    spend: caps.spend.clone(),
                                    hooks: caps.hooks.clone(),
                                };
                                let max_steps_ceiling = sub_budget.max_steps.clamp(1, 8);
                                let remaining_dur = deadline.map(|dl| {
                                    dl.saturating_duration_since(tokio::time::Instant::now())
                                });
                                let remaining_parent_tokens = sub_budget
                                    .max_tokens
                                    .map(|cap| cap.saturating_sub(est_cumulative_tokens));
                                let child_budget = SubagentBudget {
                                    max_steps: child_req
                                        .max_steps
                                        .map(|s| s.clamp(1, max_steps_ceiling))
                                        .unwrap_or(max_steps_ceiling),
                                    max_tokens: sub_budget.max_tokens.map(|t| {
                                        let rem = remaining_parent_tokens.unwrap_or(t);
                                        rem.min(t / 2).max(1)
                                    }),
                                    max_duration: sub_budget.max_duration.map(|d| {
                                        let half = d / 2;
                                        remaining_dur.map_or(half, |rem| half.min(rem))
                                    }),
                                };
                                let child_folders_storage: Vec<WorkspaceFolder>;
                                let child_folders: &[WorkspaceFolder] =
                                    if let Some(wt) = worktree.as_ref() {
                                        child_folders_storage = vec![WorkspaceFolder {
                                            path: wt.workspace_path.clone(),
                                            writable: false,
                                        }];
                                        &child_folders_storage
                                    } else {
                                        folders
                                    };
                                struct SeqNestedCancelCleanup<'a> {
                                    sessions: Option<&'a SessionManager>,
                                    chat_id: &'a str,
                                    id: String,
                                    fwd: Option<tokio::task::JoinHandle<()>>,
                                }
                                impl Drop for SeqNestedCancelCleanup<'_> {
                                    fn drop(&mut self) {
                                        if let Some(h) = self.fwd.take() {
                                            h.abort();
                                        }
                                        if let Some(s) = self.sessions {
                                            if self.chat_id.is_empty() {
                                                s.unregister_subagent_cancel(&self.id);
                                            } else {
                                                s.unregister_subagent_cancel_for_chat(
                                                    self.chat_id,
                                                    &self.id,
                                                );
                                            }
                                        }
                                    }
                                }
                                let (effective_child_cancel, fwd_handle) =
                                    if let Some(s) = sessions {
                                        let own_rx = if parent_chat_id.is_empty() {
                                            s.register_subagent_cancel(&child_req.id)
                                        } else {
                                            s.register_subagent_cancel_for_chat(
                                                parent_chat_id,
                                                &child_req.id,
                                            )
                                        };
                                        let (combined, h) = combine_nested_cancel(
                                            tool_cancel_rx.clone(),
                                            own_rx,
                                        );
                                        (combined, Some(h))
                                    } else {
                                        (tool_cancel_rx.clone(), None)
                                    };
                                let _child_cancel_guard = SeqNestedCancelCleanup {
                                    sessions,
                                    chat_id: parent_chat_id,
                                    id: child_req.id.clone(),
                                    fwd: fwd_handle,
                                };
                                // Fires on drop, so a cancelled (dropped) child still reports.
                                let mut stop_notice = SubagentStopNotice::new(
                                    child_caps.hooks.clone(),
                                    &child_req,
                                    false,
                                    "Stopped by user.",
                                );
                                let child_cancel_probe = effective_child_cancel.clone();
                                let child_fut =
                                    Box::pin(run_subagent_loop_with_capabilities_inner(
                                        project_name,
                                        parent_chat_id,
                                        child_folders,
                                        endpoint,
                                        model_label,
                                        &child_req,
                                        parent_cancel.clone(),
                                        effective_child_cancel,
                                        observer,
                                        persistence,
                                        child_budget,
                                        None,
                                        child_caps,
                                        sessions,
                                    ));
                                match run_tool_future_with_grace(
                                    child_fut,
                                    &mut parent_cancel,
                                    &mut subagent_cancel,
                                    deadline,
                                    &tool_cancel_tx,
                                    TOOL_CANCEL_GRACE * 4,
                                )
                                .await
                                {
                                    ToolWaitOutcome::Completed((r, child_usage)) => {
                                        stop_notice.finish(&r, *child_cancel_probe.borrow());
                                        if let Some(u) = child_usage {
                                            let weighted = weighted_budget_tokens(&u);
                                            est_cumulative_tokens =
                                                est_cumulative_tokens.saturating_add(weighted);
                                            if observer.is_none() {
                                                has_run_usage = true;
                                                run_usage.prompt_tokens = run_usage
                                                    .prompt_tokens
                                                    .saturating_add(u.prompt_tokens);
                                                run_usage.completion_tokens = run_usage
                                                    .completion_tokens
                                                    .saturating_add(u.completion_tokens);
                                                run_usage.total_tokens = run_usage
                                                    .total_tokens
                                                    .saturating_add(u.total_tokens);
                                                run_usage.cached_tokens = run_usage
                                                    .cached_tokens
                                                    .saturating_add(u.cached_tokens);
                                                run_usage.cache_write_tokens = run_usage
                                                    .cache_write_tokens
                                                    .saturating_add(u.cache_write_tokens);
                                            }
                                        }
                                        (true, r)
                                    }
                                    ToolWaitOutcome::ParentCancelled => {
                                        record_cancelled_tool_batch(
                                            &req.id,
                                            &reply.calls,
                                            &seq_out,
                                            NOT_RUN,
                                            call_idx..(call_idx + 1),
                                            observer,
                                            &mut child_chat,
                                            &secret_masker,
                                        );
                                        return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
                                    }
                                    ToolWaitOutcome::SubagentCancelled => {
                                        let reason = "Stopped by user.";
                                        record_cancelled_tool_batch(
                                            &req.id,
                                            &reply.calls,
                                            &seq_out,
                                            reason,
                                            call_idx..(call_idx + 1),
                                            observer,
                                            &mut child_chat,
                                            &secret_masker,
                                        );
                                        return Ok(SubagentOutcome::Cancelled(reason.to_string()));
                                    }
                                    ToolWaitOutcome::DeadlineExceeded => {
                                        stop_reason = BudgetStopReason::TimeBudget;
                                        stop_notice.finish("Error: Sub-agent wall-clock budget reached.", false);
                                        (
                                            false,
                                            "Error: Sub-agent wall-clock budget reached.".to_string(),
                                        )
                                    }
                                }
                            }
                        }
                    } else if sub_call.name == "board"
                        && let Some(ref bp) = board_provider
                    {
                        use crate::tools::ToolProvider as _;
                        let out = bp
                            .run(&sub_call.name, &sub_call.arguments, tool_cancel_rx.clone(), None)
                            .await;
                        (true, out)
                    } else {
                        match prepare_subagent_tool_args(
                            sub_call,
                            &tools,
                            req.mode,
                            &caps.rules,
                            workspace.main(),
                            caps.sandbox.is_enabled(),
                        ) {
                            Err(err_msg) => (false, err_msg),
                            Ok(effective_args) => {
                                let tool_fut = workspace.run_streaming_for_call_masked(
                                    &sub_call.id,
                                    &sub_call.name,
                                    &effective_args,
                                    Some(subagent_exec_inline_cap(
                                        caps.hooks.as_ref(),
                                        &sub_call.name,
                                        inline_cap,
                                    )),
                                    false,
                                    tool_cancel_rx.clone(),
                                    None,
                                    Some(&secret_masker),
                                );
                                match run_tool_future_with_grace(
                                    tool_fut,
                                    &mut parent_cancel,
                                    &mut subagent_cancel,
                                    deadline,
                                    &tool_cancel_tx,
                                    TOOL_CANCEL_GRACE,
                                )
                                .await
                                {
                                    ToolWaitOutcome::Completed(r) => (true, r),
                                    ToolWaitOutcome::ParentCancelled => {
                                        record_cancelled_tool_batch(
                                            &req.id,
                                            &reply.calls,
                                            &seq_out,
                                            NOT_RUN,
                                            call_idx..(call_idx + 1),
                                            observer,
                                            &mut child_chat,
                                            &secret_masker,
                                        );
                                        return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
                                    }
                                    ToolWaitOutcome::SubagentCancelled => {
                                        let reason = "Stopped by user.";
                                        record_cancelled_tool_batch(
                                            &req.id,
                                            &reply.calls,
                                            &seq_out,
                                            reason,
                                            call_idx..(call_idx + 1),
                                            observer,
                                            &mut child_chat,
                                            &secret_masker,
                                        );
                                        return Ok(SubagentOutcome::Cancelled(reason.to_string()));
                                    }
                                    ToolWaitOutcome::DeadlineExceeded => {
                                        stop_reason = BudgetStopReason::TimeBudget;
                                        (
                                            false,
                                            "Error: Sub-agent wall-clock budget reached."
                                                .to_string(),
                                        )
                                    }
                                }
                            }
                        }
                    };
                    // Redact before the observer preview and before `seq_out` (which a later
                    // cancellation records into the persisted child transcript).
                    let res = if executed {
                        redact_subagent_tool_output(
                            caps.hooks.as_ref(),
                            sub_call,
                            res,
                            inline_cap,
                            workspace.main(),
                        )
                        .await
                    } else {
                        res
                    };
                    if observer.is_some() {
                        let failed = tool_output_failed(&sub_call.name, &res);
                        let mut preview_msg =
                            crate::attachments::build_tool_message(&sub_call.id, &res);
                        secret_masker.mask_tool_message(&mut preview_msg);
                        emit_step_finished_from_msg(
                            observer,
                            &req.id,
                            sub_call,
                            &preview_msg,
                            &res,
                            failed,
                            &secret_masker,
                        );
                    }
                    seq_out.push(res);
                    seq_executed.push(executed);
                }
                seq_executed.into_iter().zip(seq_out).collect()
            };

            let total_calls = reply.calls.len();
            let used_tokens = est_cumulative_tokens;
            let elapsed = run_started_at.elapsed();
            let hit_token_budget = sub_budget
                .max_tokens
                .is_some_and(|cap| used_tokens >= cap);
            let hit_time_budget = stop_reason == BudgetStopReason::TimeBudget
                || sub_budget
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

            for (call_idx, (sub_call, (executed, mut tool_out))) in
                reply.calls.iter().zip(outputs).enumerate()
            {
                // Sequential calls were redacted as they finished (before any preview or cancel
                // record); parallel read-only batches are redacted here, before their preview.
                if executed && all_readonly {
                    tool_out = redact_subagent_tool_output(
                        caps.hooks.as_ref(),
                        sub_call,
                        tool_out,
                        inline_cap,
                        workspace.main(),
                    )
                    .await;
                }
                let failed = tool_output_failed(&sub_call.name, &tool_out);
                if executed
                    && let Some(nudge) =
                        doom_guard.record(&sub_call.name, &sub_call.arguments, &tool_out)
                {
                    crate::attachments::append_tool_result_note(
                        &mut tool_out,
                        &format!("\n\n{nudge}"),
                    );
                }
                // Append a one-shot wrap-up nudge only to the trailing tool result of the batch so
                // earlier messages stay byte-for-byte stable for KV-cache prefix reuse.
                if should_soft_nudge && call_idx + 1 == total_calls {
                    soft_nudged = true;
                    let note = format!(
                        "\n\n[Sub-agent budget: step {}/{}, ~{}k tok, {}s elapsed — wrap up now and return your concise final summary without further exploration.]",
                        step + 1,
                        max_steps,
                        used_tokens.div_ceil(1_000),
                        elapsed.as_secs(),
                    );
                    crate::attachments::append_tool_result_note(&mut tool_out, &note);
                }
                let mut tool_msg = crate::attachments::build_tool_message(&sub_call.id, &tool_out);
                secret_masker.mask_tool_message(&mut tool_msg);
                if all_readonly {
                    emit_step_finished_from_msg(
                        observer,
                        &req.id,
                        sub_call,
                        &tool_msg,
                        &tool_out,
                        failed,
                        &secret_masker,
                    );
                }
                messages.push(tool_msg.clone());
                if let Some(chat) = child_chat.as_mut() {
                    chat.messages.push(tool_msg);
                }
            }
            finalize_child_meta(
                persistence,
                &mut child_chat,
                "running",
                combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage),
                started_at,
            )
            .await;

            if hit_time_budget {
                stop_reason = BudgetStopReason::TimeBudget;
                break;
            }
            if hit_token_budget {
                stop_reason = BudgetStopReason::TokenBudget;
                break;
            }
            if doom_guard.total_nudges() >= 3 {
                stop_reason = BudgetStopReason::DoomLoop;
                break;
            }
        }

        // Graceful budget-limit synthesis: make 1 final request summarizing gathered findings.
        // Keep the exact same `tools` slice as the preceding steps so prompt-prefix / KV caches
        // stay byte-identical (dropping `tools` rewrites the Jinja system prompt at token 0 and
        // forces a full re-prefill). Only if the model ignores "Do not call any more tools" and
        // emits empty text alongside tool calls do we fall back once to a no-tools request.
        if *parent_cancel.borrow() {
            return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string()));
        }
        if *subagent_cancel.borrow() {
            return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string()));
        }
        if caps.spend.as_ref().is_some_and(|s| s.is_exhausted()) {
            return Ok(SubagentOutcome::Cancelled(SPEND_CAP_STOP.to_string()));
        }
        let late_steers = close_and_drain_bg_steers(sessions, &mut steer_rx);
        if !late_steers.is_empty() {
            let masked_body = secret_masker.mask(&late_steers.join("\n")).into_owned();
            let combined = format!("[Coordinator steer]\n{masked_body}");
            let steer_msg = json!({ "role": "user", "content": combined });
            messages.push(steer_msg.clone());
            save_child_message(
                persistence,
                &mut child_chat,
                steer_msg,
                "running",
                combine_persisted_usage(
                    prior_usage,
                    has_prior_usage,
                    run_usage,
                    has_run_usage,
                ),
                started_at,
            )
            .await;
        }
        let limit_label = stop_reason.synthesis_limit_label();
        let synthesis_prompt = json!({
            "role": "user",
            "content": format!("You reached your {limit_label}. Do not call any more tools. Synthesize all findings gathered so far (exact file paths, symbols, line numbers, and direct answers) into a concise final summary.")
        });
        // Prepare the wire prefix BEFORE pushing `synthesis_prompt` so `active_messages_for_wire_slice`
        // keeps prior steps' `reasoning_content` intact (preserving the warm KV cache prefix on
        // OpenAI-compatible thinking models) instead of stripping every prior turn's reasoning.
        let mut active = context::active_messages_for_wire_slice(&messages, wire);
        active.push(synthesis_prompt.clone());
        messages.push(synthesis_prompt.clone());
        save_child_message(
            persistence,
            &mut child_chat,
            synthesis_prompt,
            "synthesizing",
            combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage),
            started_at,
        )
        .await;

        let (synth_prune_report, mut synth_est_prompt) = context::apply_pruning_epoch_with_observed(
            &system,
            &mut active,
            &tools,
            &budget,
            &mut prune_state,
            Some(&calibrator),
            last_reported_prompt_tokens,
        );
        if synth_prune_report.epoch_triggered {
            pruned_epochs = pruned_epochs.saturating_add(1);
            workspace.clear_read_cache();
        }
        sync_prune_state(&mut child_chat, &prune_state);
        let synthesis_timeout = subagent_synthesis_timeout_for_endpoint(endpoint);
        let synth_deadline = synthesis_timeout.map(|d| tokio::time::Instant::now() + d);
        let synth_turn = last_turn.saturating_add(1);
        let mut synth_tools: &[Value] = &tools;
        let mut disable_tool_calls = false;
        let synth_reply = {
            let mut overflow_retried = false;
            let mut no_tools_fallback_used = false;
            loop {
                let adjusted_est = calibrator.adjust(synth_est_prompt);
                if let Some(obs) = observer {
                    obs.on_event(SubagentEvent::Context {
                        id: req.id.clone(),
                        context_tokens: adjusted_est,
                        context_window: endpoint.context_window,
                        estimated: true,
                        max_tokens: sub_budget.max_tokens,
                        max_steps,
                        turn: synth_turn,
                        pruned_epochs,
                    });
                }
                let synth_started = Instant::now();
                let synth_res = tokio::select! {
                    biased;
                    _ = wait_cancelled(&mut parent_cancel) => return Ok(SubagentOutcome::Cancelled(NOT_RUN.to_string())),
                    _ = wait_cancelled(&mut subagent_cancel) => return Ok(SubagentOutcome::Cancelled("Stopped by user.".to_string())),
                    _ = async {
                        match synth_deadline {
                            Some(deadline) => tokio::time::sleep_until(deadline).await,
                            None => std::future::pending::<()>().await,
                        }
                    } => {
                        let secs = synthesis_timeout.map_or(0, |d| d.as_secs());
                        Err(anyhow::anyhow!("sub-agent synthesis timed out after {secs}s"))
                    }
                    r = stream_subagent_reply_with_options(
                        &req.id,
                        &client,
                        endpoint,
                        &system_text,
                        &active,
                        synth_tools,
                        disable_tool_calls,
                        Some(adjusted_est),
                        observer,
                    ) => r,
                };
                own_llm_ms = own_llm_ms.saturating_add(synth_started.elapsed().as_millis() as u64);
                match synth_res {
                    Ok(r) => {
                        if r.content.trim().is_empty()
                            && !r.calls.is_empty()
                            && !synth_tools.is_empty()
                            && !no_tools_fallback_used
                        {
                            // Model ignored the stop instruction and emitted only tool calls;
                            // account for its tokens and retry once with tools disabled. On
                            // Anthropic, keep `tools` defined and set `tool_choice: { type: "none" }`
                            // because omitting `tools` when history has `tool_use`/`tool_result`
                            // blocks triggers HTTP 400.
                            record_usage(
                                &req.id,
                                r.usage,
                                &mut run_usage,
                                &mut has_run_usage,
                                observer,
                                caps.spend.as_deref(),
                                endpoint,
                            );
                            own_steps = own_steps.saturating_add(1);
                            if let Some(u) = r.usage {
                                has_own_usage = true;
                                if long_context_above.is_some_and(|above| u.prompt_tokens > above) {
                                    own_long_context = own_long_context.saturating_add(u.into());
                                }
                                own_usage.prompt_tokens =
                                    own_usage.prompt_tokens.saturating_add(u.prompt_tokens);
                                own_usage.completion_tokens =
                                    own_usage.completion_tokens.saturating_add(u.completion_tokens);
                                own_usage.total_tokens =
                                    own_usage.total_tokens.saturating_add(u.total_tokens);
                                own_usage.cached_tokens =
                                    own_usage.cached_tokens.saturating_add(u.cached_tokens);
                                own_usage.cache_write_tokens = own_usage
                                    .cache_write_tokens
                                    .saturating_add(u.cache_write_tokens);
                            }
                            no_tools_fallback_used = true;
                            if matches!(
                                wire,
                                crate::WireProtocol::AnthropicMessages
                                    | crate::WireProtocol::GoogleGenAi
                                    | crate::WireProtocol::OpenAiResponses
                            ) || !crate::is_local_url(&endpoint.completions_url)
                            {
                                disable_tool_calls = true;
                            } else {
                                synth_tools = &[];
                                synth_est_prompt =
                                    context::estimate_request_tokens(&system, &active, synth_tools);
                            }
                            continue;
                        }
                        break r;
                    }
                    Err(err)
                        if !overflow_retried && crate::wire::is_context_overflow_error(&err) =>
                    {
                        overflow_retried = true;
                        if context::emergency_prune_tool_outputs(&mut active, &mut prune_state) > 0 {
                            pruned_epochs = pruned_epochs.saturating_add(1);
                            workspace.clear_read_cache();
                            sync_prune_state(&mut child_chat, &prune_state);
                            synth_est_prompt =
                                context::estimate_request_tokens(&system, &active, synth_tools);
                            continue;
                        }
                        // Propagate to the unified post-outcome handler below, which stops
                        // background processes and salvages any worktree diff once.
                        return Err(err);
                    }
                    Err(err) => {
                        return Err(err);
                    }
                }
            }
        };
        record_usage(
            &req.id,
            synth_reply.usage,
            &mut run_usage,
            &mut has_run_usage,
            observer,
            caps.spend.as_deref(),
            endpoint,
        );
        own_steps = own_steps.saturating_add(1);
        if let Some(u) = synth_reply.usage {
            has_own_usage = true;
            if long_context_above.is_some_and(|above| u.prompt_tokens > above) {
                own_long_context = own_long_context.saturating_add(u.into());
            }
            own_usage.prompt_tokens = own_usage.prompt_tokens.saturating_add(u.prompt_tokens);
            own_usage.completion_tokens =
                own_usage.completion_tokens.saturating_add(u.completion_tokens);
            own_usage.total_tokens = own_usage.total_tokens.saturating_add(u.total_tokens);
            own_usage.cached_tokens = own_usage.cached_tokens.saturating_add(u.cached_tokens);
            own_usage.cache_write_tokens = own_usage
                .cache_write_tokens
                .saturating_add(u.cache_write_tokens);
        }
        if let Some(u) = synth_reply.usage {
            let ctx_used = u
                .prompt_tokens
                .saturating_add(u.completion_tokens)
                .max(u.total_tokens);
            if let Some(chat) = child_chat.as_mut()
                && let Some(meta) = chat.subagent.as_mut()
            {
                meta.last_context_tokens = Some(ctx_used);
            }
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Context {
                    id: req.id.clone(),
                    context_tokens: ctx_used,
                    context_window: endpoint.context_window,
                    estimated: false,
                    max_tokens: sub_budget.max_tokens,
                    max_steps,
                    turn: synth_turn,
                    pruned_epochs,
                });
            }
        }
        // Synthesis does not execute tool calls; omit any tool_calls so resuming this child
        // chat never starts after an unanswered assistant tool-call message.
        let mut synth_msg = build_assistant_message(&synth_reply, wire, false);
        mask_assistant_message(&mut synth_msg, &secret_masker);
        save_child_message(
            persistence,
            &mut child_chat,
            synth_msg,
            "done",
            combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage),
            started_at,
        )
        .await;

        let summary = synth_reply.content.trim().to_string();
        let base_summary = if summary.is_empty() {
            stop_reason.empty_synthesis_message()
        } else {
            summary
        };
        let main_ws_root = folders.first().map(|f| f.path.as_path());
        // Stop any background processes spawned inside the worktree and wait for reaping before
        // diff collection and directory cleanup so no lingering process mutates files or holds
        // open handles (including SIGTERM-trapping Unix children and Windows handles).
        workspace
            .stop_background_processes_and_wait(Duration::from_secs(2))
            .await;
        let (final_text, patch, clean_diff) = finalize_worktree_summary(
            base_summary,
            worktree.as_ref(),
            &req.id,
            main_ws_root,
            &caps.rules.path_boundary_rules(),
        )
        .await;
        saved_patch_path = patch;
        worktree_diff_clean = clean_diff;
        Ok(SubagentOutcome::Completed(final_text))
    })
    .await;

    close_bg_steers(sessions, &mut steer_rx);
    drop(_cancel_fwd_guard);
    // Ensure background processes are stopped and reaped on ALL exit paths (including Cancelled /
    // Err) before salvaging or removing the temporary worktree directory.
    bg_procs_for_cleanup
        .stop_all_and_wait(Duration::from_secs(2))
        .await;
    // If a mid-loop LLM/network error occurred after the worktree sub-agent had already edited
    // files, salvage its diff into a saved patch before cleaning up the ephemeral worktree.
    let outcome = match outcome {
        Err(err) if worktree.is_some() => {
            let main_ws_root = folders.first().map(|f| f.path.as_path());
            let salvage_path_rules = caps.rules.path_boundary_rules();
            if let Some((salvaged, patch, clean_diff)) = try_salvage_worktree_on_synthesis_error(
                &err,
                worktree.as_ref(),
                &req.id,
                main_ws_root,
                &salvage_path_rules,
                persistence,
                &mut child_chat,
                combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage),
                started_at,
                &secret_masker,
            )
            .await
            {
                saved_patch_path = Some(patch);
                worktree_diff_clean = clean_diff;
                Ok(SubagentOutcome::Completed(salvaged))
            } else {
                Err(err)
            }
        }
        other => other,
    };
    if let Some(wt) = worktree.take() {
        wt.cleanup().await;
    }
    let final_usage = has_run_usage.then_some(run_usage);
    let persisted_usage =
        combine_persisted_usage(prior_usage, has_prior_usage, run_usage, has_run_usage);

    if let Some(p) = persistence
        && has_own_usage
    {
        let model = if endpoint.model.trim().is_empty() {
            model_label.to_string()
        } else {
            endpoint.model.clone()
        };
        let _ = crate::usage_stats::UsageStore::for_chat_store(&p.store)
            .record_async(crate::usage_stats::UsageDelta {
                chat_id: parent_chat_id.to_string(),
                model,
                endpoint_url: endpoint.completions_url.clone(),
                turns: 1,
                steps: own_steps,
                tool_calls: 0,
                prompt_tokens: own_usage.prompt_tokens,
                completion_tokens: own_usage.completion_tokens,
                cached_tokens: own_usage.cached_tokens,
                cache_write_tokens: own_usage.cache_write_tokens,
                long_context: own_long_context,
                llm_ms: own_llm_ms,
            })
            .await;
    }

    match outcome {
        Ok(SubagentOutcome::Completed(mut text)) => {
            if let std::borrow::Cow::Owned(masked) = secret_masker.mask(&text) {
                text = masked;
            }
            if let Some(chat) = child_chat.as_mut()
                && let Some(meta) = chat.subagent.as_mut()
            {
                if let Some(patch) = saved_patch_path.as_ref() {
                    meta.patch_path = Some(patch.display().to_string());
                } else if req.mode == SubagentMode::Worktree
                    && worktree_diff_clean
                    && !prior_patch_apply_failed
                {
                    // Resumed worktree runs that cleanly revert all prior changes should not leave
                    // a stale `patch_path` behind for `/patches` or future resumes.
                    meta.patch_path = None;
                }
            }
            finalize_child_meta(
                persistence,
                &mut child_chat,
                "done",
                persisted_usage,
                started_at,
            )
            .await;
            terminal_event_guard.armed = false;
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Completed {
                    id: req.id.clone(),
                    result: text.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id.clone(),
                    patch_path: saved_patch_path.clone(),
                });
            }
            if let Some(cid) = &child_chat_id
                && !text.contains("[subagent_id:")
            {
                let mode_hint = match req.mode {
                    SubagentMode::ReadOnly => String::new(),
                    SubagentMode::Verify => " and mode=\"verify\"".to_string(),
                    SubagentMode::Worktree => " and mode=\"worktree\"".to_string(),
                };
                text.push_str(&format!(
                    "\n\n[subagent_id: {cid} — pass resume=\"{cid}\"{mode_hint} to continue with this sub-agent's context]"
                ));
            }
            (text, final_usage)
        }
        Ok(SubagentOutcome::Cancelled(msg)) => {
            finalize_child_meta(
                persistence,
                &mut child_chat,
                "cancelled",
                persisted_usage,
                started_at,
            )
            .await;
            terminal_event_guard.armed = false;
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Cancelled {
                    id: req.id.clone(),
                    reason: msg.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            (msg, final_usage)
        }
        Err(e) => {
            let masked_detail = secret_masker.mask(&format!("{e:#}")).into_owned();
            let err = format!("Sub-agent error: {masked_detail}");
            finalize_child_meta(
                persistence,
                &mut child_chat,
                &format!("failed: {masked_detail}"),
                persisted_usage,
                started_at,
            )
            .await;
            terminal_event_guard.armed = false;
            if let Some(obs) = observer {
                obs.on_event(SubagentEvent::Failed {
                    id: req.id.clone(),
                    error: err.clone(),
                    usage: final_usage,
                    child_chat: child_chat_id,
                });
            }
            (err, final_usage)
        }
    }
}

fn truncated_tool_call_error(tool_name: &str) -> String {
    format!(
        "Error: Your `{tool_name}` tool call arguments were truncated at the output/context token limit and could not be parsed. Retry with a smaller edit or shorter arguments."
    )
}

enum ToolWaitOutcome<T> {
    Completed(T),
    ParentCancelled,
    SubagentCancelled,
    DeadlineExceeded,
}

async fn run_tool_future_with_grace<T, F>(
    tool_fut: F,
    parent_cancel: &mut watch::Receiver<bool>,
    subagent_cancel: &mut watch::Receiver<bool>,
    deadline: Option<tokio::time::Instant>,
    tool_cancel_tx: &watch::Sender<bool>,
    grace: Duration,
) -> ToolWaitOutcome<T>
where
    F: Future<Output = T>,
{
    if *parent_cancel.borrow() {
        let _ = tool_cancel_tx.send(true);
        return ToolWaitOutcome::ParentCancelled;
    }
    if *subagent_cancel.borrow() {
        let _ = tool_cancel_tx.send(true);
        return ToolWaitOutcome::SubagentCancelled;
    }
    if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
        let _ = tool_cancel_tx.send(true);
        return ToolWaitOutcome::DeadlineExceeded;
    }
    tokio::pin!(tool_fut);
    let interrupt = tokio::select! {
        biased;
        _ = wait_cancelled(parent_cancel) => ToolWaitOutcome::ParentCancelled,
        _ = wait_cancelled(subagent_cancel) => ToolWaitOutcome::SubagentCancelled,
        _ = wait_deadline(deadline) => ToolWaitOutcome::DeadlineExceeded,
        res = &mut tool_fut => return ToolWaitOutcome::Completed(res),
    };
    let _ = tool_cancel_tx.send(true);
    let _ = tokio::time::timeout(grace, &mut tool_fut).await;
    interrupt
}

fn tool_output_failed(tool_name: &str, tool_out: &str) -> bool {
    tool_out.starts_with("Error:") || (tool_name == "bash" && has_nonzero_exit_code(tool_out))
}

fn emit_step_started(observer: Option<&dyn SubagentObserver>, req_id: &str, sub_call: &ToolCall) {
    if let Some(obs) = observer {
        let (verb, subject) = summarize_subagent_call(sub_call);
        obs.on_event(SubagentEvent::StepStarted {
            id: req_id.to_string(),
            step_id: sub_call.id.clone(),
            verb,
            subject,
        });
    }
}

fn emit_step_finished_from_msg(
    observer: Option<&dyn SubagentObserver>,
    req_id: &str,
    sub_call: &ToolCall,
    tool_msg: &Value,
    tool_out: &str,
    failed: bool,
    secret_masker: &crate::secrets::SecretMasker,
) {
    if let Some(obs) = observer {
        let display_out = subagent_step_display_text(tool_msg, tool_out, secret_masker);
        obs.on_event(SubagentEvent::StepFinished {
            id: req_id.to_string(),
            step_id: sub_call.id.clone(),
            failed,
            preview: display_out.chars().take(600).collect(),
            full_output: display_out.into_owned(),
        });
    }
}

fn weighted_budget_tokens(u: &TokenUsage) -> u64 {
    let cached = u.cached_tokens.min(u.prompt_tokens);
    let uncached = u.prompt_tokens.saturating_sub(cached);
    let weighted_prompt = uncached.saturating_add(cached / 10);
    let weighted = weighted_prompt.saturating_add(u.completion_tokens);
    if weighted > 0 {
        weighted
    } else {
        u.total_tokens
    }
}

fn prepare_subagent_tool_args(
    sub_call: &ToolCall,
    tools: &[Value],
    mode: SubagentMode,
    rules: &ApprovalRules,
    workspace_root: &std::path::Path,
    sandbox_enabled: bool,
) -> Result<String, String> {
    if sub_call.name != "bash" {
        return Ok(sub_call.arguments.clone());
    }
    // Repair bash arguments against the schema BEFORE evaluating policy gates
    // so stringified booleans (`"background": "true"`) or trailing-comma JSON
    // cannot bypass `Verify` mode's background-daemon prohibition.
    let bash_schema = crate::wire::find_tool_parameters_schema(tools, "bash");
    let effective_args = crate::wire::repair_tool_arguments_with_schema(
        if sub_call.arguments.trim().is_empty() {
            "{}"
        } else {
            &sub_call.arguments
        },
        bash_schema,
    );
    let cmd = extract_bash_command(&effective_args);
    if let Some(reason) = rules.check_denied_command(&cmd) {
        return Err(format!("Error: Blocked by safety rule ({reason})."));
    }
    // In `Verify` mode, enforce the read-only/verification contract: allow only
    // safe verification commands (built-in safe commands + user `allow_commands`,
    // without shell metacharacters) and disallow background daemons.
    if mode == SubagentMode::Verify {
        let parsed_obj = serde_json::from_str::<Value>(&effective_args)
            .ok()
            .filter(Value::is_object);
        let Some(obj) = parsed_obj else {
            return Err(
                "Error: `bash` arguments must be a valid JSON object in `verify` mode.".to_string(),
            );
        };
        let is_bg = match obj.get("background") {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => !s.trim().is_empty() && !s.eq_ignore_ascii_case("false"),
            Some(Value::Null) | None => false,
            Some(_) => true,
        };
        if is_bg {
            return Err(
                "Error: `verify` sub-agent cannot launch background processes.".to_string(),
            );
        }
        match rules.evaluate(
            "bash",
            &effective_args,
            crate::engine::ApprovalPolicy::Commands,
            None,
            &[],
            &[],
            false,
        ) {
            crate::approval::ApprovalDecision::Allow
                if !rules.bash_command_escapes_workspace_via_symlink(
                    &effective_args,
                    workspace_root,
                ) => {}
            crate::approval::ApprovalDecision::Allow => {
                return Err(
                    "Error: Blocked in `verify` mode — bash arguments traverse a symlink escaping the workspace or touching restricted paths."
                        .to_string(),
                );
            }
            crate::approval::ApprovalDecision::Deny { reason } => {
                return Err(format!("Error: Blocked by safety rule ({reason})."));
            }
            crate::approval::ApprovalDecision::Ask => {
                return Err(
                    "Error: Blocked in `verify` mode — only safe read-only/verification commands (e.g. tests, linters, builds without shell chaining) are permitted without approval."
                        .to_string(),
                );
            }
        }
    } else if mode == SubagentMode::Worktree
        && let Some(reason) =
            rules.check_worktree_bash_boundary(&effective_args, workspace_root, sandbox_enabled)
    {
        return Err(format!("Error: Blocked in `worktree` mode — {reason}."));
    }
    Ok(effective_args)
}

fn sync_prune_state(child_chat: &mut Option<Chat>, prune_state: &crate::context::PruneState) {
    if let Some(chat) = child_chat.as_mut() {
        chat.prune_state = prune_state.clone();
    }
}

fn mask_assistant_message(msg: &mut Value, secret_masker: &crate::secrets::SecretMasker) {
    if secret_masker.is_empty() {
        return;
    }
    if let Some(content) = msg.get("content").and_then(Value::as_str)
        && let std::borrow::Cow::Owned(masked) = secret_masker.mask(content)
    {
        msg["content"] = Value::String(masked);
    }
    if let Some(reasoning) = msg.get("reasoning").and_then(Value::as_str)
        && let std::borrow::Cow::Owned(masked) = secret_masker.mask(reasoning)
    {
        msg["reasoning"] = Value::String(masked);
    }
    if let Some(calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for call in calls {
            if let Some(func) = call.get_mut("function").and_then(Value::as_object_mut)
                && let Some(raw_args) = func.get("arguments").and_then(Value::as_str)
                && let std::borrow::Cow::Owned(masked) = secret_masker.mask(raw_args)
            {
                func.insert("arguments".into(), Value::String(masked));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ElapsedClock {
    run_started_at: Instant,
    prior_elapsed_ms: u64,
}

impl ElapsedClock {
    fn elapsed_ms(self) -> u64 {
        self.prior_elapsed_ms
            .saturating_add(self.run_started_at.elapsed().as_millis() as u64)
    }
}

#[allow(clippy::too_many_arguments)]
async fn try_salvage_worktree_on_synthesis_error(
    err: &anyhow::Error,
    worktree: Option<&EphemeralWorktree>,
    req_id: &str,
    main_ws_root: Option<&std::path::Path>,
    path_rules: &crate::path_rules::PathBoundaryRules,
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    usage: Option<TokenUsage>,
    started_at: ElapsedClock,
    secret_masker: &crate::secrets::SecretMasker,
) -> Option<(String, std::path::PathBuf, bool)> {
    worktree?;
    let (salvaged, patch, clean_diff) = finalize_worktree_summary(
        format!("Sub-agent synthesis failed ({err}), but worktree edits were saved:"),
        worktree,
        req_id,
        main_ws_root,
        path_rules,
    )
    .await;
    let patch = patch?;
    let mut salvaged_msg = json!({
        "role": "assistant",
        "content": salvaged,
    });
    mask_assistant_message(&mut salvaged_msg, secret_masker);
    save_child_message(
        persistence,
        child_chat,
        salvaged_msg,
        "done",
        usage,
        started_at,
    )
    .await;
    Some((salvaged, patch, clean_diff))
}

/// Inline cap for executing `tool_name` in a sub-agent: offloading is deferred when a rewrite
/// hook applies so the hook sees the full output (see [`redact_subagent_tool_output`]).
fn subagent_exec_inline_cap(
    hooks: Option<&crate::hooks::HookRunner>,
    tool_name: &str,
    inline_cap: usize,
) -> usize {
    crate::tools::exec_inline_cap(
        tool_name,
        inline_cap,
        hooks.is_some_and(|h| h.has_rewrite_for_tool(tool_name)),
    )
}

/// Runs `post-tool` rewrite (redaction) hooks over an executed sub-agent tool result, then
/// offloads the redacted text when large. Hooks run with a fresh channel: the bounded hook
/// timeout decides, and a stop must never let unredacted output into the child transcript.
async fn redact_subagent_tool_output(
    hooks: Option<&crate::hooks::HookRunner>,
    call: &ToolCall,
    mut out: String,
    inline_cap: usize,
    workspace_root: &std::path::Path,
) -> String {
    let Some(hooks) = hooks.filter(|h| h.has_rewrite_for_tool(&call.name)) else {
        return out;
    };
    let (_keep, hook_cancel) = watch::channel(false);
    let outcome = hooks
        .run_post_tool_with_output(
            &call.name,
            None,
            Some(&call.arguments),
            crate::attachments::tool_result_text(&out),
            hook_cancel,
        )
        .await;
    if let Some(rewritten) = &outcome.rewritten {
        crate::attachments::replace_tool_result_text(&mut out, rewritten);
    }
    let mut out = crate::tools::offload_tool_output_after_rewrite(
        out,
        &call.id,
        &call.name,
        inline_cap,
        Some(workspace_root.to_path_buf()),
    )
    .await;
    if let Some(diag) = &outcome.notes {
        crate::attachments::append_tool_result_note(&mut out, diag);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn record_cancelled_tool_batch(
    req_id: &str,
    calls: &[ToolCall],
    completed_outputs: &[String],
    cancel_reason: &str,
    emit_finished_indices: std::ops::Range<usize>,
    observer: Option<&dyn SubagentObserver>,
    child_chat: &mut Option<Chat>,
    secret_masker: &crate::secrets::SecretMasker,
) {
    for (idx, sub_call) in calls.iter().enumerate() {
        let (tool_out, failed) = if let Some(existing) = completed_outputs.get(idx) {
            (existing.clone(), tool_output_failed(&sub_call.name, existing))
        } else {
            let policy = crate::tools::replay_policy_for_args(&sub_call.name, &sub_call.arguments);
            let receipt = format!(
                "{} ({cancel_reason})",
                crate::chat::interrupted_tool_receipt(&sub_call.name, policy)
            );
            (receipt, true)
        };
        let mut tool_msg = crate::attachments::build_tool_message(&sub_call.id, &tool_out);
        secret_masker.mask_tool_message(&mut tool_msg);
        if emit_finished_indices.contains(&idx) {
            emit_step_finished_from_msg(
                observer,
                req_id,
                sub_call,
                &tool_msg,
                &tool_out,
                failed,
                secret_masker,
            );
        }
        if let Some(chat) = child_chat.as_mut() {
            chat.messages.push(tool_msg);
        }
    }
}

fn build_assistant_message(
    reply: &StreamReply,
    wire: crate::WireProtocol,
    include_tool_calls: bool,
) -> Value {
    let mut msg = json!({ "role": "assistant", "content": reply.content });
    if !reply.reasoning.is_empty() {
        msg["reasoning"] = json!(reply.reasoning);
    }
    let wire_tag = match wire {
        crate::WireProtocol::AnthropicMessages => "anthropic-messages",
        crate::WireProtocol::GoogleGenAi => "google-genai",
        crate::WireProtocol::OpenAiResponses => "openai-responses",
        crate::WireProtocol::OpenAiCompletions => "openai-completions",
    };
    let mut tagged_wire = false;
    if let Some(sig) = &reply.reasoning_signature
        && !sig.is_empty()
    {
        msg["reasoning_signature"] = json!(sig);
        tagged_wire = true;
    }
    if !reply.reasoning_blocks.is_empty() {
        msg["reasoning_blocks"] = Value::Array(reply.reasoning_blocks.clone());
        tagged_wire = true;
    }
    if tagged_wire {
        msg["reasoning_signature_wire"] = json!(wire_tag);
    }
    if include_tool_calls && !reply.calls.is_empty() {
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

fn combine_persisted_usage(
    prior: TokenUsage,
    has_prior: bool,
    run: TokenUsage,
    has_run: bool,
) -> Option<TokenUsage> {
    if !has_prior && !has_run {
        return None;
    }
    Some(TokenUsage {
        prompt_tokens: prior.prompt_tokens.saturating_add(run.prompt_tokens),
        completion_tokens: prior.completion_tokens.saturating_add(run.completion_tokens),
        total_tokens: prior.total_tokens.saturating_add(run.total_tokens),
        cached_tokens: prior.cached_tokens.saturating_add(run.cached_tokens),
        cache_write_tokens: prior
            .cache_write_tokens
            .saturating_add(run.cache_write_tokens),
    })
}

#[allow(clippy::too_many_arguments)]
fn record_usage(
    sub_id: &str,
    step_usage: Option<TokenUsage>,
    cumulative: &mut TokenUsage,
    has_usage: &mut bool,
    observer: Option<&dyn SubagentObserver>,
    spend: Option<&crate::budget::SpendTracker>,
    endpoint: &ModelEndpoint,
) {
    if let Some(spend) = spend {
        spend.record_usage(&endpoint.model, &endpoint.completions_url, step_usage);
    }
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

fn update_child_meta(
    chat: &mut Chat,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: ElapsedClock,
) {
    if let Some(meta) = chat.subagent.as_mut() {
        meta.status = Some(status.to_string());
        meta.elapsed_ms = Some(started_at.elapsed_ms());
        if let Some(u) = usage {
            meta.prompt_tokens = Some(u.prompt_tokens);
            meta.completion_tokens = Some(u.completion_tokens);
            meta.total_tokens = Some(u.total_tokens);
        }
    }
}

async fn save_child_message(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    message: Value,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: ElapsedClock,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    chat.messages.push(message);
    update_child_meta(chat, status, usage, started_at);
    let _ = p.store.save_async(chat).await;
}

async fn finalize_child_meta(
    persistence: Option<&SubagentPersistence>,
    child_chat: &mut Option<Chat>,
    status: &str,
    usage: Option<TokenUsage>,
    started_at: ElapsedClock,
) {
    let (Some(p), Some(chat)) = (persistence, child_chat.as_mut()) else {
        return;
    };
    update_child_meta(chat, status, usage, started_at);
    let _ = p.store.save_async(chat).await;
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
    /// When `true`, extends the `subagent` tool schema and runtime with async swarm controls
    /// (`background`, `action: status|wait|steer|cancel`, `id`, `timeout`, `dry_run`).
    pub swarm_enabled: bool,
    /// Optional shared session coordination board exposed inside child sub-agents as `board`.
    pub board: Option<Arc<crate::tools::SwarmBoard>>,
}

impl SubagentHandler for DefaultSubagentHandler {
    fn tool_definition(&self) -> Value {
        let mut modes = vec!["read_only"];
        if self.capabilities.runner.is_some() {
            modes.push("verify");
        }
        if self.capabilities.allow_worktree {
            modes.push("worktree");
        }
        let mut props = serde_json::Map::new();
        props.insert("role".into(), json!({ "type": "string" }));
        props.insert("description".into(), json!({ "type": "string" }));
        props.insert("prompt".into(), json!({ "type": "string" }));
        if modes.len() > 1 {
            props.insert("mode".into(), json!({ "type": "string", "enum": modes }));
        }
        if self.persistence.is_some() {
            props.insert("resume".into(), json!({ "type": "string", "description": "Prior id" }));
        }
        props.insert("max_steps".into(), json!({ "type": "integer" }));
        if self.capabilities.allow_worktree {
            props.insert(
                "apply_patch".into(),
                json!({ "type": "string", "description": "Patch path" }),
            );
            if self.swarm_enabled {
                props.insert(
                    "dry_run".into(),
                    json!({ "type": "boolean", "description": "Check apply_patch only" }),
                );
            }
        }
        if self.swarm_enabled {
            props.insert(
                "background".into(),
                json!({ "type": "boolean", "description": "Run async; return agent id" }),
            );
            props.insert(
                "action".into(),
                json!({ "type": "string", "enum": ["status", "wait", "steer", "cancel"] }),
            );
            props.insert(
                "id".into(),
                json!({ "type": "string", "description": "Agent id, or any/all for wait" }),
            );
            props.insert(
                "timeout".into(),
                json!({ "type": "integer", "description": "Wait timeout secs (default 60)" }),
            );
        }
        let desc = if self.swarm_enabled {
            "Delegate to an isolated sub-agent (sync or background), status/wait/steer/cancel workers, resume, or check/apply worktree patches."
        } else {
            match (
                self.capabilities.allow_worktree,
                self.capabilities.runner.is_some(),
                self.persistence.is_some(),
            ) {
                (true, _, true) => "Delegate to an isolated sub-agent, resume, or apply a worktree patch.",
                (true, _, false) => "Delegate to an isolated sub-agent, or apply a worktree patch.",
                (false, true, true) => "Delegate read-only/verify task to an isolated sub-agent, or resume.",
                (false, true, false) => "Delegate read-only/verify task to an isolated sub-agent.",
                (false, false, true) => "Delegate read-only task to an isolated sub-agent, or resume.",
                (false, false, false) => "Delegate read-only task to an isolated sub-agent.",
            }
        };
        json!({
            "type": "function",
            "function": {
                "name": "subagent",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": Value::Object(props),
                    "required": []
                }
            }
        })
    }

    fn prefers_sequential(&self) -> bool {
        crate::profile::RuntimeProfile::detect(&self.endpoint).subagent_max_concurrency <= 1
    }

    fn max_concurrency(&self) -> usize {
        crate::profile::RuntimeProfile::detect(&self.endpoint).subagent_max_concurrency.max(1)
    }

    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        self.run_impl(chat_id, call, cancel, None)
    }

    fn run_with_hooks(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
        hooks: Option<crate::hooks::HookRunner>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        self.run_impl(chat_id, call, cancel, hooks)
    }
}

/// Fires detached `subagent-stop` hooks for a finished sub-agent.
fn notify_subagent_stop(
    hooks: Option<&crate::hooks::HookRunner>,
    req: &SubagentRequest,
    background: bool,
    summary: &str,
    cancelled: bool,
) {
    let Some(hooks) = hooks else {
        return;
    };
    let outcome = crate::hooks::subagent_outcome(summary, cancelled);
    let ctx = crate::hooks::subagent_stop_context(
        &req.id,
        &req.role,
        req.mode.label(),
        outcome,
        background,
        summary,
    );
    hooks.spawn_notify(
        crate::hooks::HookEvent::SubagentStop,
        Some(&req.role),
        outcome,
        ctx,
    );
}

/// Fires `subagent-stop` hooks exactly once when dropped, so they also fire when a sub-agent's
/// future is dropped mid-run (cancellation) or its task panics. Call [`Self::finish`] with the
/// real summary on normal completion; until then it reports `pending` as a cancelled stop.
struct SubagentStopNotice {
    hooks: Option<crate::hooks::HookRunner>,
    req: Option<SubagentRequest>,
    background: bool,
    summary: String,
    cancelled: bool,
}

impl SubagentStopNotice {
    fn new(
        hooks: Option<crate::hooks::HookRunner>,
        req: &SubagentRequest,
        background: bool,
        pending: &str,
    ) -> Self {
        Self {
            req: hooks.is_some().then(|| req.clone()),
            hooks,
            background,
            summary: pending.to_string(),
            cancelled: true,
        }
    }

    fn finish(&mut self, summary: &str, cancelled: bool) {
        if self.hooks.is_some() {
            self.summary = summary.to_string();
        }
        self.cancelled = cancelled;
    }
}

impl Drop for SubagentStopNotice {
    fn drop(&mut self) {
        if let Some(req) = &self.req {
            notify_subagent_stop(
                self.hooks.as_ref(),
                req,
                self.background,
                &self.summary,
                self.cancelled,
            );
        }
    }
}

impl DefaultSubagentHandler {
    fn run_impl(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
        hooks: Option<crate::hooks::HookRunner>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        Box::pin(async move {
            let parsed_obj = crate::wire::parse_tool_args_object(&call.arguments);
            let action = parsed_obj
                .as_ref()
                .and_then(|v| v.get("action").and_then(Value::as_str))
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());

            // Swarm lifecycle control actions: status | wait | steer | cancel
            if let Some(act) = action {
                if !self.swarm_enabled {
                    return "Error: async swarm controls (`action`) require the `swarm` tool to be enabled in `/tools`.".into();
                }
                let Some(sessions) = &self.sessions else {
                    return "Error: background sub-agent management is unavailable in this session."
                        .into();
                };
                let bg = sessions.background_subagents();
                let target_id = parsed_obj
                    .as_ref()
                    .and_then(|v| v.get("id").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                return match act.as_str() {
                    "status" => bg.status_report(&chat_id, target_id),
                    "wait" => {
                        let secs = parsed_obj
                            .as_ref()
                            .and_then(|v| v.get("timeout").and_then(Value::as_u64))
                            .unwrap_or(60)
                            .clamp(1, 600);
                        bg.wait(&chat_id, target_id, Duration::from_secs(secs), cancel)
                            .await
                    }
                    "steer" => {
                        let Some(id) = target_id else {
                            return "Error: `subagent(action=\"steer\")` requires `id`.".into();
                        };
                        let msg = parsed_obj
                            .as_ref()
                            .and_then(|v| v.get("prompt").and_then(Value::as_str))
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        let Some(msg) = msg else {
                            return "Error: `subagent(action=\"steer\")` requires `prompt` (steering message).".into();
                        };
                        match bg.steer(&chat_id, id, msg) {
                            Ok(ok) | Err(ok) => ok,
                        }
                    }
                    "cancel" => {
                        let Some(id) = target_id else {
                            return "Error: `subagent(action=\"cancel\")` requires `id`.".into();
                        };
                        match bg.cancel(&chat_id, id) {
                            Ok(ok) | Err(ok) => ok,
                        }
                    }
                    other => format!(
                        "Error: unsupported `subagent` action `{other}` (use status, wait, steer, or cancel)."
                    ),
                };
            }

            let is_background = parsed_obj
                .as_ref()
                .and_then(|v| v.get("background").and_then(Value::as_bool))
                .unwrap_or(false);
            let mut req = match SubagentRequest::from_call(&call) {
                Ok(req) => req,
                Err(msg) => return msg,
            };

            let profile = crate::profile::RuntimeProfile::detect(&self.endpoint);
            let mut sub_budget = SubagentBudget::for_profile(&profile, req.mode).with_overrides(
                self.max_steps,
                self.max_tokens,
                self.max_duration_secs,
            );
            if let Some(req_steps) = req.max_steps {
                let ceiling = self
                    .max_steps
                    .unwrap_or(profile.subagent_max_steps_ceiling)
                    .max(1);
                sub_budget.max_steps = req_steps.clamp(1, ceiling);
            }

            if is_background {
                if !self.swarm_enabled {
                    return "Error: `subagent(background: true)` requires the `swarm` tool to be enabled in `/tools`.".into();
                }
                if *cancel.borrow() {
                    return NOT_RUN.to_string();
                }
                let Some(sessions) = self.sessions.clone() else {
                    return "Error: background sub-agents require an active session manager.".into();
                };
                let bg = sessions.background_subagents();
                const MAX_ACTIVE_BG_SUBAGENTS_PER_CHAT: usize = 16;
                if bg.running_count_for_chat(&chat_id) >= MAX_ACTIVE_BG_SUBAGENTS_PER_CHAT {
                    return format!(
                        "Error: maximum concurrent background sub-agents ({MAX_ACTIVE_BG_SUBAGENTS_PER_CHAT}) reached for this chat. Wait for or cancel an existing worker first."
                    );
                }
                let bg_sem = bg.concurrency_semaphore(&chat_id, self.max_concurrency());
                let (bg_id, steer_rx, own_cancel) =
                    bg.register(&chat_id, &req.role, req.mode.label());
                if *cancel.borrow() {
                    bg.finish(&chat_id, &bg_id, NOT_RUN.to_string(), true);
                    return NOT_RUN.to_string();
                }
                req.id = bg_id.clone();

                let project_name = self.project_name.clone();
                let folders = self.folders.clone();
                let endpoint = self.endpoint.clone();
                let observer = self.observer.clone();
                let persistence = self.persistence.clone();
                let lsp = self.lsp.clone();
                let mut capabilities = self.capabilities.clone();
                if hooks.is_some() {
                    capabilities.hooks = hooks.clone();
                }
                let board = self.board.clone();
                let spawn_chat_id = chat_id.clone();
                let spawn_id = bg_id.clone();
                let bg_for_task = Arc::clone(&bg);
                let sessions_for_task = Arc::clone(&sessions);
                let (_never_tx, parent_rx) = watch::channel(false);

                let role_label = req.role.clone();
                let mode_label = req.mode.label();
                let spawn_req = req;
                let bg_hooks = hooks;
                tokio::spawn(async move {
                    struct BgFinishGuard {
                        sessions: Arc<SessionManager>,
                        chat_id: String,
                        id: String,
                        armed: bool,
                    }
                    impl Drop for BgFinishGuard {
                        fn drop(&mut self) {
                            if self.armed {
                                self.sessions.background_subagents().finish(
                                    &self.chat_id,
                                    &self.id,
                                    "Sub-agent terminated unexpectedly.".into(),
                                    true,
                                );
                            }
                        }
                    }
                    let _keep_tx = _never_tx;
                    // Declared before `finish_guard` so it drops after it: on panic the worker is
                    // marked finished first, then `subagent-stop` fires as an error.
                    let mut stop_notice = SubagentStopNotice::new(
                        bg_hooks,
                        &spawn_req,
                        true,
                        "Sub-agent terminated unexpectedly.",
                    );
                    stop_notice.cancelled = false;
                    let mut finish_guard = BgFinishGuard {
                        sessions: Arc::clone(&sessions_for_task),
                        chat_id: spawn_chat_id.clone(),
                        id: spawn_id.clone(),
                        armed: true,
                    };
                    let mut wait_cancel = own_cancel.clone();
                    let _permit = if *wait_cancel.borrow() {
                        finish_guard.armed = false;
                        bg_for_task.finish(
                            &spawn_chat_id,
                            &spawn_id,
                            "Stopped by user.".into(),
                            true,
                        );
                        stop_notice.finish("Stopped by user.", true);
                        return;
                    } else {
                        tokio::select! {
                            biased;
                            _ = async {
                                while !*wait_cancel.borrow() {
                                    if wait_cancel.changed().await.is_err() {
                                        std::future::pending::<()>().await;
                                    }
                                }
                            } => {
                                finish_guard.armed = false;
                                bg_for_task.finish(
                                    &spawn_chat_id,
                                    &spawn_id,
                                    "Stopped by user.".into(),
                                    true,
                                );
                                stop_notice.finish("Stopped by user.", true);
                                return;
                            }
                            permit = bg_sem.acquire_owned() => match permit {
                                Ok(p) => p,
                                Err(_) => return,
                            },
                        }
                    };
                    let (summary, _) = Box::pin(run_subagent_loop_with_swarm_inner(
                        &project_name,
                        &spawn_chat_id,
                        &folders,
                        &endpoint,
                        &endpoint.model,
                        &spawn_req,
                        parent_rx,
                        own_cancel.clone(),
                        observer.as_deref(),
                        persistence.as_ref(),
                        sub_budget,
                        lsp,
                        capabilities,
                        Some(sessions_for_task.as_ref()),
                        board,
                        Some(steer_rx),
                    ))
                    .await;
                    let was_cancelled = *own_cancel.borrow();
                    finish_guard.armed = false;
                    stop_notice.finish(&summary, was_cancelled);
                    bg_for_task.finish(&spawn_chat_id, &spawn_id, summary, was_cancelled);
                });

                return format!(
                    "Started background sub-agent `{bg_id}` (role={role_label}, mode={mode_label}). Use `subagent(action=\"status\"|\"wait\"|\"steer\"|\"cancel\", id=\"{bg_id}\")`."
                );
            }

            struct CancelCleanupGuard {
                sessions: Option<Arc<SessionManager>>,
                chat_id: String,
                id: String,
            }
            impl Drop for CancelCleanupGuard {
                fn drop(&mut self) {
                    if let Some(sessions) = &self.sessions {
                        if self.chat_id.is_empty() {
                            sessions.unregister_subagent_cancel(&self.id);
                        } else {
                            sessions.unregister_subagent_cancel_for_chat(&self.chat_id, &self.id);
                        }
                    }
                }
            }

            let (_fallback_tx, sub_cancel) = if let Some(sessions) = &self.sessions {
                let rx = if chat_id.is_empty() {
                    sessions.register_subagent_cancel(&req.id)
                } else {
                    sessions.register_subagent_cancel_for_chat(&chat_id, &req.id)
                };
                (None, rx)
            } else {
                let (tx, rx) = watch::channel(false);
                (Some(tx), rx)
            };
            let _cancel_guard = CancelCleanupGuard {
                sessions: self.sessions.clone(),
                chat_id: chat_id.clone(),
                id: req.id.clone(),
            };
            let parent_cancel_probe = cancel.clone();
            let sub_cancel_probe = sub_cancel.clone();
            let mut stop_notice = SubagentStopNotice::new(hooks.clone(), &req, false, NOT_RUN);
            let summary = Box::pin(run_subagent_loop_with_swarm_inner(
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
                {
                    let mut caps = self.capabilities.clone();
                    if hooks.is_some() {
                        caps.hooks = hooks.clone();
                    }
                    caps
                },
                self.sessions.as_deref(),
                self.board.clone(),
                None,
            ))
            .await
            .0;
            let cancelled = *parent_cancel_probe.borrow() || *sub_cancel_probe.borrow();
            stop_notice.finish(&summary, cancelled);
            summary
        })
    }
}

use crate::wait_cancelled;

async fn wait_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending::<()>().await,
    }
}

fn subagent_step_display_text<'a>(
    tool_msg: &'a Value,
    tool_out: &str,
    secret_masker: &crate::secrets::SecretMasker,
) -> std::borrow::Cow<'a, str> {
    if let Some(display) = tool_msg.get("entropy_display").and_then(Value::as_str) {
        return std::borrow::Cow::Borrowed(display);
    }
    if let Some(content) = tool_msg.get("content").and_then(Value::as_str) {
        return std::borrow::Cow::Borrowed(content);
    }
    if let Some(parts) = tool_msg.get("content").and_then(Value::as_array) {
        let mut texts = Vec::new();
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                texts.push(text);
            }
        }
        if !texts.is_empty() {
            return std::borrow::Cow::Owned(texts.join("\n"));
        }
    }
    let redacted = crate::attachments::redact_tool_image_for_display(tool_out);
    std::borrow::Cow::Owned(secret_masker.mask(redacted).into_owned())
}

fn write_new_private_patch_file_with<F>(
    patch_path: &std::path::Path,
    write_fn: F,
) -> std::io::Result<()>
where
    F: FnOnce(&mut std::fs::File) -> std::io::Result<()>,
{
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts.open(patch_path)?;
    if let Err(err) = write_fn(&mut file) {
        drop(file);
        let _ = std::fs::remove_file(patch_path);
        return Err(err);
    }
    Ok(())
}

async fn finalize_worktree_summary(
    mut summary: String,
    worktree: Option<&EphemeralWorktree>,
    call_id: &str,
    workspace_root: Option<&std::path::Path>,
    path_rules: &crate::path_rules::PathBoundaryRules,
) -> (String, Option<std::path::PathBuf>, bool) {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static PATCH_SEQ: AtomicU64 = AtomicU64::new(1);

    let Some(wt) = worktree else {
        return (summary, None, false);
    };
    let ws_prefix: Option<String> = wt
        .workspace_path
        .strip_prefix(&wt.path)
        .ok()
        .and_then(|rel| {
            let posix = rel.to_string_lossy().replace('\\', "/");
            let trimmed = posix.trim_matches('/');
            if trimmed.is_empty() {
                None
            } else {
                Some(format!("{trimmed}/"))
            }
        });
    let mut saved_patch: Option<std::path::PathBuf> = None;
    let mut diff_collected_cleanly = false;
    match wt.collect_changes().await {
        Ok(changes) if !changes.is_empty() => {
            diff_collected_cleanly = true;
            let filtered_stat = crate::git::filter_git_stat_hidden_paths(
                &changes.stat,
                path_rules,
                ws_prefix.as_deref(),
            );
            let (clean_patch_diff, suppressed_diff_sections) =
                crate::git::filter_git_diff_hidden_paths_for_patch(
                    &changes.diff,
                    path_rules,
                    ws_prefix.as_deref(),
                );
            let mut omitted_untracked = 0usize;
            let filtered_untracked: Vec<String> = changes
                .untracked
                .into_iter()
                .filter(|rel| {
                    if !path_rules.hidden_paths.is_empty()
                        && crate::git::is_hidden_git_rel_path(
                            rel,
                            path_rules,
                            ws_prefix.as_deref(),
                        )
                    {
                        omitted_untracked += 1;
                        false
                    } else {
                        true
                    }
                })
                .collect();

            if clean_patch_diff.trim().is_empty()
                && filtered_untracked.is_empty()
                && (suppressed_diff_sections > 0 || omitted_untracked > 0)
            {
                summary.push_str(
                    "\n\n[Worktree changes: omitted changes matching hidden_paths]",
                );
                return (summary, None, true);
            }

            let safe_id: String = call_id
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .take(40)
                .collect();
            let safe_id = if safe_id.is_empty() { "wt".to_string() } else { safe_id };
            let seq = PATCH_SEQ.fetch_add(1, Ordering::Relaxed);
            let saved_canon = if !clean_patch_diff.trim().is_empty() {
                let diff_bytes = clean_patch_diff.clone().into_bytes();
                let safe_id_owned = safe_id.clone();
                tokio::task::spawn_blocking(move || {
                    let patch_dir =
                        ensure_private_worktree_patch_dir().unwrap_or_else(std::env::temp_dir);
                    let mut rand_bytes = [0u8; 8];
                    let _ = getrandom::fill(&mut rand_bytes);
                    let rand_hex = hex::encode(rand_bytes);
                    // Named `entropy-out-*.txt` inside a private `0700` per-user directory so the parent
                    // workspace's `read` tool can inspect it directly and `git apply` can apply it cleanly.
                    let patch_path = patch_dir.join(format!(
                        "entropy-out-wt-{}-{seq}-{rand_hex}-{safe_id_owned}.txt",
                        std::process::id()
                    ));
                    write_new_private_patch_file_with(&patch_path, |f| f.write_all(&diff_bytes))
                        .ok()
                        .map(|()| std::fs::canonicalize(&patch_path).unwrap_or(patch_path))
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            };
            let saved_note = if let Some(canon) = saved_canon {
                crate::tools::register_offloaded_output_file_for_workspace(
                    canon.clone(),
                    workspace_root.map(std::path::Path::to_path_buf),
                );
                let note = format!(
                    "\nPatch saved to `{}` (apply with `subagent(apply_patch=\"{}\")` or inspect with `read`).",
                    canon.display(),
                    canon.display()
                );
                saved_patch = Some(canon);
                note
            } else {
                String::new()
            };

            let mut section = String::from("\n\n## Worktree Changes");
            if !filtered_stat.trim().is_empty() {
                section.push_str("\n```\n");
                section.push_str(filtered_stat.trim());
                section.push_str("\n```");
            }
            if !filtered_untracked.is_empty() {
                section.push_str(&format!(
                    "\nNew files: {}",
                    filtered_untracked.join(", ")
                ));
            }
            if !clean_patch_diff.trim().is_empty() {
                section.push_str("\n\n```diff\n");
                section.push_str(&clip(clean_patch_diff.trim_end(), 8_000));
                section.push_str("\n```");
            }
            if suppressed_diff_sections > 0 {
                section.push_str(&format!(
                    "\n[omitted {suppressed_diff_sections} diff section(s) matching hidden_paths]"
                ));
            }
            // Place the saved-patch footer at the very end so head+tail truncation (`offload_if_large`)
            // never slices it out of the middle.
            section.push_str(&saved_note);
            summary.push_str(&section);
        }
        Ok(_) => {
            diff_collected_cleanly = true;
            summary.push_str("\n\n[Worktree changes: none]");
        }
        Err(e) => {
            summary.push_str(&format!("\n\n[Worktree diff error: {e:#}]"));
        }
    }
    (summary, saved_patch, diff_collected_cleanly)
}

struct SubagentResumeLockGuard {
    key: String,
}

impl Drop for SubagentResumeLockGuard {
    fn drop(&mut self) {
        active_subagent_resumes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.key);
    }
}

fn active_subagent_resumes() -> &'static std::sync::Mutex<std::collections::HashSet<String>> {
    static ACTIVE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    ACTIVE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn acquire_subagent_resume_lock(
    parent_chat_id: &str,
    resume_id: &str,
) -> Option<SubagentResumeLockGuard> {
    let key = format!("{parent_chat_id}\0{resume_id}");
    let inserted = active_subagent_resumes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.clone());
    inserted.then_some(SubagentResumeLockGuard { key })
}

pub(crate) fn unescape_git_diff_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return trimmed.to_string();
    };
    let mut bytes = Vec::with_capacity(inner.len());
    let raw_bytes = inner.as_bytes();
    let mut i = 0;
    while i < raw_bytes.len() {
        if raw_bytes[i] == b'\\' && i + 1 < raw_bytes.len() {
            match raw_bytes[i + 1] {
                b'\\' => {
                    bytes.push(b'\\');
                    i += 2;
                }
                b'"' => {
                    bytes.push(b'"');
                    i += 2;
                }
                b't' => {
                    bytes.push(b'\t');
                    i += 2;
                }
                b'n' => {
                    bytes.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    bytes.push(b'\r');
                    i += 2;
                }
                b'0'..=b'7' if i + 3 < raw_bytes.len() => {
                    if let Ok(oct) = std::str::from_utf8(&raw_bytes[i + 1..i + 4])
                        && let Ok(val) = u8::from_str_radix(oct, 8)
                    {
                        bytes.push(val);
                        i += 4;
                        continue;
                    }
                    bytes.push(raw_bytes[i]);
                    i += 1;
                }
                other => {
                    bytes.push(other);
                    i += 2;
                }
            }
        } else {
            bytes.push(raw_bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn parse_quoted_git_token(s: &str) -> Option<(&str, &str)> {
    if !s.starts_with('"') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 1;
    let mut esc = false;
    while i < bytes.len() {
        if esc {
            esc = false;
        } else if bytes[i] == b'\\' {
            esc = true;
        } else if bytes[i] == b'"' {
            return Some((&s[..=i], &s[i + 1..]));
        }
        i += 1;
    }
    None
}

fn push_diff_path(
    raw: &str,
    strip_ab_prefix: bool,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<String>,
) {
    let path_part = raw.split('\t').next().unwrap_or(raw).trim();
    let unescaped = unescape_git_diff_path(path_part);
    let path = if strip_ab_prefix {
        unescaped
            .strip_prefix("b/")
            .or_else(|| unescaped.strip_prefix("a/"))
            .unwrap_or(&unescaped)
    } else {
        unescaped.as_str()
    };
    if path.is_empty() || path == "/dev/null" {
        return;
    }
    if seen.insert(path.to_string()) {
        out.push(path.to_string());
    }
}

pub(crate) fn parse_diff_git_header(rest: &str, seen: &mut std::collections::HashSet<String>, out: &mut Vec<String>) {
    let trimmed = rest.trim();
    if let Some((tok1, after1)) = parse_quoted_git_token(trimmed) {
        push_diff_path(tok1, true, seen, out);
        let after1 = after1.trim_start();
        if let Some((tok2, _)) = parse_quoted_git_token(after1) {
            push_diff_path(tok2, true, seen, out);
        } else if !after1.is_empty() {
            push_diff_path(after1, true, seen, out);
        }
        return;
    }
    // Fast path for identical unquoted `a/<p> b/<p>` (handles spaces in `<p>` unambiguously).
    if trimmed.len() >= 5 && trimmed.len() % 2 == 1 {
        let mid = trimmed.len() / 2;
        if trimmed.as_bytes()[mid] == b' ' {
            let left = &trimmed[..mid];
            let right = &trimmed[mid + 1..];
            if let (Some(lp), Some(rp)) = (left.strip_prefix("a/"), right.strip_prefix("b/"))
                && lp == rp
            {
                push_diff_path(left, true, seen, out);
                return;
            }
        }
    }
    if let Some(idx) = trimmed.find(" \"b/") {
        push_diff_path(&trimmed[..idx], true, seen, out);
        if let Some((tok2, _)) = parse_quoted_git_token(&trimmed[idx + 1..]) {
            push_diff_path(tok2, true, seen, out);
        }
        return;
    }
    if let Some(idx) = trimmed.find(" b/") {
        push_diff_path(&trimmed[..idx], true, seen, out);
        push_diff_path(&trimmed[idx + 1..], true, seen, out);
        return;
    }
    if let Some((left, right)) = trimmed.split_once(' ') {
        push_diff_path(left, true, seen, out);
        push_diff_path(right, true, seen, out);
    }
}

/// Extracts repo-relative file paths touched by a unified/git diff so the parent turn can record
/// pre-apply snapshots for `/undo` and refresh trackers before applying a worktree patch.
pub fn extract_patch_touched_files(diff: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut in_header = true;
    // Defer heuristic `diff --git` header parsing until a block ends (or hunks begin): when git
    // emits unambiguous `+++`/`---`/`rename from`/`rename to`/`copy to` headers, prefer those so
    // renames of paths containing `" b/"` are never mis-split.
    let mut pending_diff_git: Option<&str> = None;
    let mut block_had_explicit_path = false;

    let flush_pending = |pending: &mut Option<&str>,
                         had_explicit: &mut bool,
                         seen: &mut std::collections::HashSet<String>,
                         out: &mut Vec<String>| {
        if let Some(rest) = pending.take()
            && !*had_explicit
        {
            parse_diff_git_header(rest, seen, out);
        }
        *had_explicit = false;
    };

    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_pending(&mut pending_diff_git, &mut block_had_explicit_path, &mut seen, &mut out);
            in_header = true;
            pending_diff_git = Some(rest);
            continue;
        }
        if line.starts_with("@@ ") || line == "GIT binary patch" {
            flush_pending(&mut pending_diff_git, &mut block_had_explicit_path, &mut seen, &mut out);
            in_header = false;
            continue;
        }
        if !in_header {
            continue;
        }
        if let Some(raw) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            block_had_explicit_path = true;
            push_diff_path(raw, true, &mut seen, &mut out);
        } else if let Some(raw) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
            .or_else(|| line.strip_prefix("copy to "))
        {
            // Git emits raw repo-relative paths on `rename`/`copy` lines (never `a/` or `b/`
            // diff prefixes), so do not strip a leading `a/` or `b/` directory segment.
            block_had_explicit_path = true;
            push_diff_path(raw, false, &mut seen, &mut out);
        }
    }
    flush_pending(&mut pending_diff_git, &mut block_had_explicit_path, &mut seen, &mut out);
    out
}

/// Extracts the saved unified-diff patch path from a completed `worktree` sub-agent summary.
/// Uses `rfind` so the harness-appended footer wins over any marker in model prose.
pub fn extract_worktree_patch_path(summary: &str) -> Option<std::path::PathBuf> {
    const MARKER: &str = "Patch saved to `";
    let start = summary.rfind(MARKER)? + MARKER.len();
    let rest = &summary[start..];
    let end = rest.find('`')?;
    let raw = rest[..end].trim();
    if raw.is_empty() {
        return None;
    }
    Some(std::path::PathBuf::from(raw))
}

/// Metadata describing one saved `worktree` sub-agent patch associated with a session.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorktreePatchInfo {
    pub subagent_id: String,
    pub child_chat_id: String,
    pub title: String,
    pub status: String,
    pub patch_path: std::path::PathBuf,
    pub exists: bool,
}

fn private_worktree_patch_dir_path() -> std::path::PathBuf {
    #[cfg(unix)]
    {
        let uid = unsafe { libc::geteuid() };
        std::env::temp_dir().join(format!("entropy-patches-{uid}"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join("entropy-patches")
    }
}

fn ensure_private_worktree_patch_dir() -> Option<std::path::PathBuf> {
    let dir = private_worktree_patch_dir_path();
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        if let Err(e) = builder.create(&dir)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            return None;
        }
        let meta = std::fs::symlink_metadata(&dir).ok()?;
        let uid = unsafe { libc::geteuid() };
        if meta.file_type().is_symlink() || !meta.is_dir() || meta.uid() != uid {
            return None;
        }
        if (meta.mode() & 0o077) != 0 {
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(&dir).ok()?;
        let meta = std::fs::symlink_metadata(&dir).ok()?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return None;
        }
    }
    std::fs::canonicalize(&dir).ok().or(Some(dir))
}

/// Returns `true` if `path` points to an Entropy-managed temp worktree patch file
/// (`entropy-out-wt-*.txt`) owned by the current user and not writable by group/others.
pub fn is_worktree_patch_file(path: &std::path::Path) -> bool {
    let Ok(tmp_dir) = std::fs::canonicalize(std::env::temp_dir()) else {
        return false;
    };
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let uid = unsafe { libc::geteuid() };
        if meta.uid() != uid || (meta.mode() & 0o022) != 0 {
            return false;
        }
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let parent_canon = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    let private_dir = private_worktree_patch_dir_path();
    let in_private_dir = std::fs::symlink_metadata(&private_dir)
        .ok()
        .is_some_and(|dir_meta| {
            if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
                return false;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt as _;
                let uid = unsafe { libc::geteuid() };
                if dir_meta.uid() != uid || (dir_meta.mode() & 0o022) != 0 {
                    return false;
                }
            }
            std::fs::canonicalize(&private_dir)
                .map(|c| c == parent_canon)
                .unwrap_or(false)
        });
    if parent_canon != tmp_dir && !in_private_dir {
        return false;
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.starts_with("entropy-out-wt-") && name.ends_with(".txt"))
}

/// Lists all saved `worktree` sub-agent patches persisted under `parent_chat_id` via
/// harness-recorded `SubagentMeta.patch_path`.
///
/// Deliberately ignores untrusted assistant prose and tool-output text scraping so a
/// prompt-injected sub-agent cannot spoof a `/tmp/entropy-out-wt-*.txt` path into auto-apply.
pub fn list_worktree_patches(
    store: &ChatStore,
    project_id: &str,
    parent_chat_id: &str,
) -> Vec<WorktreePatchInfo> {
    let mut patches = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();

    for child in store.list_children(project_id, parent_chat_id) {
        let Some(meta) = child.subagent.as_ref() else {
            continue;
        };
        let child_mode = meta.mode.as_deref().map(SubagentMode::parse);
        let patch_path = meta
            .patch_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .filter(|_| child_mode.is_none_or(|m| m == SubagentMode::Worktree))
            .map(std::path::PathBuf::from);
        let Some(patch_path) = patch_path.filter(|p| is_worktree_patch_file(p)) else {
            continue;
        };
        if seen_paths.insert(patch_path.clone()) {
            patches.push(WorktreePatchInfo {
                subagent_id: meta.call_id.clone(),
                child_chat_id: child.id.clone(),
                title: child.title.clone(),
                status: meta.status.clone().unwrap_or_else(|| "done".into()),
                exists: patch_path.is_file(),
                patch_path,
            });
        }
    }

    patches
}

/// Resolves a worktree patch by sub-agent ID, child chat ID, full path, or filename.
/// When `target` is empty, prefers the most recent existing patch (falling back to the latest entry).
pub fn resolve_worktree_patch<'a>(
    patches: &'a [WorktreePatchInfo],
    target: &str,
) -> Option<&'a WorktreePatchInfo> {
    if target.is_empty() {
        return patches
            .iter()
            .rev()
            .find(|p| p.exists)
            .or_else(|| patches.last());
    }
    patches.iter().rev().find(|p| {
        p.subagent_id == target
            || p.child_chat_id == target
            || p.patch_path.to_string_lossy() == target
            || p.patch_path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == target)
    })
}

/// Safely removes an Entropy-managed worktree patch file from the system temp directory.
pub fn discard_worktree_patch(path: &std::path::Path) -> anyhow::Result<bool> {
    if !is_worktree_patch_file(path) {
        anyhow::bail!(
            "Refusing to delete non-worktree-patch path: {}",
            path.display()
        );
    }
    if path.is_file() {
        std::fs::remove_file(path)?;
        Ok(true)
    } else {
        Ok(false)
    }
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

#[allow(clippy::too_many_arguments)]
async fn stream_subagent_reply(
    sub_id: &str,
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    precomputed_prompt_tokens: Option<u64>,
    observer: Option<&dyn SubagentObserver>,
) -> anyhow::Result<StreamReply> {
    stream_subagent_reply_with_options(
        sub_id,
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        false,
        precomputed_prompt_tokens,
        observer,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn stream_subagent_reply_with_options(
    sub_id: &str,
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    system_prompt: &str,
    messages: &[Value],
    tools: &[Value],
    disable_tool_calls: bool,
    precomputed_prompt_tokens: Option<u64>,
    observer: Option<&dyn SubagentObserver>,
) -> anyhow::Result<StreamReply> {
    const MAX_SUBAGENT_LIVE_BYTES: usize = 64 * 1024;
    fn tail_utf8_bytes(s: &str, max_bytes: usize) -> &str {
        if s.len() <= max_bytes {
            return s;
        }
        let mut start = s.len() - max_bytes;
        while start < s.len() && !s.is_char_boundary(start) {
            start += 1;
        }
        &s[start..]
    }

    let mut last_content_len = 0usize;
    let mut last_reasoning_len = 0usize;
    let mut on_delta = |content: &str, reasoning: &str| {
        if let Some(obs) = observer {
            // Only emit the channel that actually changed (including a reset back to empty on
            // stream retry) and cap to the trailing 64 KiB before cloning into the event channel.
            if reasoning.len() != last_reasoning_len {
                last_reasoning_len = reasoning.len();
                obs.on_event(SubagentEvent::LiveThinking {
                    id: sub_id.to_string(),
                    text: tail_utf8_bytes(reasoning, MAX_SUBAGENT_LIVE_BYTES).to_string(),
                });
            }
            if content.len() != last_content_len {
                last_content_len = content.len();
                obs.on_event(SubagentEvent::LiveText {
                    id: sub_id.to_string(),
                    text: tail_utf8_bytes(content, MAX_SUBAGENT_LIVE_BYTES).to_string(),
                });
            }
        }
    };
    let local = is_local_url(&endpoint.completions_url);
    let local_slot = resolve_local_subagent_slot(
        local,
        crate::wire::cached_local_total_slots(&endpoint.completions_url),
        ACTIVE_LOCAL_SUBAGENTS.load(Ordering::Relaxed),
    );
    let cache_hint = crate::wire::CacheHint::subagent_with_slot(sub_id, local_slot);
    let mut stream_opts = crate::wire::StreamOptions::for_endpoint(endpoint);
    if let Some(tokens) = precomputed_prompt_tokens {
        stream_opts = stream_opts.with_precomputed_prompt_tokens(tokens);
    }
    crate::wire::stream_chat_with_cache_and_tool_choice(
        client,
        endpoint,
        system_prompt,
        messages,
        tools,
        Duration::from_millis(120),
        stream_opts,
        Some(&cache_hint),
        disable_tool_calls,
        Some(&mut on_delta),
        None,
    )
    .await
}

/// Returns `true` when `bash` tool output ends with a non-zero exit marker such as
/// `(exit code 1)`, `(no output, exit code 1)`, `(killed by a signal)`, or `(timed out ...)`.
fn has_nonzero_exit_code(output: &str) -> bool {
    crate::tools::bash_output_has_failure_footer(output)
}

#[cfg(test)]
mod tests;
