//! Streaming turn execution loop, concurrent read-only tool batches, approvals, hooks, and pruning/compaction.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::bail;
use futures_util::future::join_all;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};

use crate::approval::ApprovalDecision;
use crate::chat::{Chat, ChatStore, interrupted_tool_receipt};
use crate::context::{self, ContextBudget};
use crate::hooks::{HookEvent, PreToolHookOutcome, StopHookOutcome};
use crate::subagent::SubagentMode;
use crate::tools::{
    OutputCallback, ReplayPolicy, inline_output_cap, offload_if_large_for_workspace_async,
};
use super::compact::{CompactionCacheContext, run_compaction_summary_with_plan};
use super::sse::is_truncated_tool_call;
use super::{
    ApprovalPolicy, CONTINUE_CUT_THOUGHT, CONTINUE_TRUNCATED, CONTINUE_TRUNCATED_EMPTY, DECLINED,
    DELTA_EVERY, DoomLoopGuard, EventSink, HEADLESS_DECLINED, HarnessEvent,
    INTENT_WITHOUT_ACTION_NUDGE, LOOP_BREAKER_SUMMARY_PROMPT, MALFORMED_TOOL_CALL_NUDGE, NOT_RUN, SKIPPED_STEERED,
    TOOLS_OFF_RETRY_PROMPT,
    SessionManager, ToolCall, TurnConfig, TurnMetrics, contains_unparsed_tool_call,
    is_short_intent_without_action, offered_tool_names,
};

fn parse_tool_args_repaired(raw_args: &str) -> Option<Value> {
    crate::wire::parse_tool_args_object(raw_args)
}

/// Awaits `stopped` becoming `true` and immediately drops the non-`Send` `watch::Ref` guard
/// before returning so `tokio::select!` arms can `.await` while keeping `run_turn` `Send`.
async fn wait_stopped(stopped: &mut watch::Receiver<bool>) {
    let _ = stopped.wait_for(|s| *s).await;
}

/// Computes an optional single-step reasoning-effort override for recovery turns (after a
/// repetition abort or mid-thought truncation). Never upgrades `Off` to `Low`, and never injects
/// `reasoning` / `thinkingConfig` into non-reasoning OpenAI Responses or non-thinking Gemini models.
pub(crate) fn recovery_effort_override(
    wire: crate::WireProtocol,
    model: &str,
    current_effort: crate::models::ReasoningEffort,
    saw_reasoning_or_cut_thought: bool,
) -> Option<crate::models::ReasoningEffort> {
    use crate::models::ReasoningEffort;
    if current_effort == ReasoningEffort::Off {
        return None;
    }
    match wire {
        crate::WireProtocol::OpenAiResponses => {
            if crate::wire::is_openai_reasoning_model(model)
                || matches!(
                    current_effort,
                    ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh
                )
            {
                Some(ReasoningEffort::Low)
            } else {
                None
            }
        }
        crate::WireProtocol::GoogleGenAi => {
            if crate::wire::is_gemini_thinking_model(model)
                || matches!(
                    current_effort,
                    ReasoningEffort::Medium | ReasoningEffort::High | ReasoningEffort::XHigh
                )
            {
                Some(ReasoningEffort::Low)
            } else {
                None
            }
        }
        _ => {
            if saw_reasoning_or_cut_thought
                || matches!(
                    current_effort,
                    ReasoningEffort::Low
                        | ReasoningEffort::Medium
                        | ReasoningEffort::High
                        | ReasoningEffort::XHigh
                )
            {
                Some(ReasoningEffort::Off)
            } else {
                None
            }
        }
    }
}

fn extract_subagent_apply_patch_path(raw_args: &str) -> Option<String> {
    parse_tool_args_repaired(raw_args).and_then(|v| {
        v.get("apply_patch")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    })
}

/// Chunk-boundary-safe streaming output emitter backed by [`crate::secrets::StreamingSecretMasker`].
/// Automatically flushes any buffered tail when dropped so no trailing output is lost.
struct StreamingOutputEmitter {
    sink: Arc<dyn EventSink>,
    chat_id: String,
    call_id: String,
    stream: Arc<std::sync::Mutex<crate::secrets::StreamingSecretMasker>>,
}

impl StreamingOutputEmitter {
    fn new(
        sink: Arc<dyn EventSink>,
        chat_id: String,
        call_id: String,
        masker: &Arc<crate::secrets::SecretMasker>,
    ) -> Self {
        Self {
            sink,
            chat_id,
            call_id,
            stream: Arc::new(std::sync::Mutex::new(masker.streaming())),
        }
    }

    fn callback(&self) -> OutputCallback {
        let sink = self.sink.clone();
        let chat_id = self.chat_id.clone();
        let call_id = self.call_id.clone();
        let stream = self.stream.clone();
        Arc::new(move |chunk: &str| {
            if chunk.is_empty() {
                return;
            }
            let out = stream
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(chunk);
            if !out.is_empty() {
                sink.emit(HarnessEvent::ToolOutput {
                    chat: chat_id.clone(),
                    call: call_id.clone(),
                    chunk: out,
                });
            }
        })
    }
}

impl Drop for StreamingOutputEmitter {
    fn drop(&mut self) {
        let tail = self
            .stream
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish();
        if !tail.is_empty() {
            self.sink.emit(HarnessEvent::ToolOutput {
                chat: self.chat_id.clone(),
                call: self.call_id.clone(),
                chunk: tail,
            });
        }
    }
}

async fn mask_and_offload_tool_output(
    mut raw: String,
    call_id: String,
    inline_cap: usize,
    ws_main: std::path::PathBuf,
    masker: &crate::secrets::SecretMasker,
) -> String {
    if !crate::attachments::is_encoded_tool_image(&raw)
        && let std::borrow::Cow::Owned(masked) = masker.mask(&raw)
    {
        raw = masked;
    }
    offload_if_large_for_workspace_async(raw, call_id, inline_cap, Some(ws_main)).await
}

/// `true` when a `post-tool` rewrite (redaction) hook applies to `tool_name`.
fn has_rewrite_hook(cfg: &TurnConfig, tool_name: &str) -> bool {
    cfg.hooks
        .as_ref()
        .is_some_and(|h| h.has_rewrite_for_tool(tool_name))
}

/// Inline cap to execute `call` with: offloading is deferred when a rewrite hook applies so the
/// hook sees the full output and no unredacted temp file is ever written or advertised.
fn call_exec_inline_cap(cfg: &TurnConfig, call: &ToolCall, inline_cap: usize) -> usize {
    crate::tools::exec_inline_cap(&call.name, inline_cap, has_rewrite_hook(cfg, &call.name))
}

/// Runs matching `post-tool` hooks (including rewrite/redaction hooks) over an executed call's
/// `result` and offloads the redacted text when large. No-op unless a rewrite hook applies (the
/// call must then have run with [`call_exec_inline_cap`]). Used by paths that otherwise skip
/// `post-tool` hooks (e.g. crash-recovery replay).
async fn apply_rewrite_hooks(
    cfg: &TurnConfig,
    call: &ToolCall,
    mut result: String,
    inline_cap: usize,
    stopped: &watch::Receiver<bool>,
) -> String {
    let Some(hooks) = cfg.hooks.as_ref().filter(|h| h.has_rewrite_for_tool(&call.name)) else {
        return result;
    };
    // Once stopped, run with a fresh channel so the bounded hook timeout decides.
    let hook_cancel = if *stopped.borrow() {
        watch::channel(false).1
    } else {
        stopped.clone()
    };
    let call_path = extract_tool_path(&call.arguments);
    let outcome = hooks
        .run_post_tool_with_output(
            &call.name,
            call_path.as_deref(),
            Some(&call.arguments),
            crate::attachments::tool_result_text(&result),
            hook_cancel,
        )
        .await;
    if let Some(rewritten) = &outcome.rewritten {
        crate::attachments::replace_tool_result_text(&mut result, rewritten);
    }
    let mut result = crate::tools::offload_tool_output_after_rewrite(
        result,
        &call.id,
        &call.name,
        inline_cap,
        Some(cfg.workspace.main().to_path_buf()),
    )
    .await;
    if let Some(diag) = &outcome.notes {
        crate::attachments::append_tool_result_note(&mut result, diag);
    }
    result
}

async fn flush_pending_post_edit(
    cfg: &TurnConfig,
    pending_edited_paths: &mut Vec<String>,
    pending_edited_by_tool: &mut Vec<(String, Vec<String>)>,
    stopped: &watch::Receiver<bool>,
) -> Vec<String> {
    let mut diags = Vec::new();
    if pending_edited_paths.is_empty() || *stopped.borrow() {
        return diags;
    }
    if let Some(hooks) = &cfg.hooks
        && hooks.has_event(HookEvent::PostEdit)
    {
        for (tool_name, paths) in pending_edited_by_tool.iter() {
            if let Some(diag) = hooks
                .run_post_edit(tool_name, paths, stopped.clone())
                .await
            {
                diags.push(diag);
            }
        }
        // Refresh tracked file stamps in case a `post-edit` auto-formatter modified disk.
        cfg.workspace
            .refresh_tracked_paths_async(pending_edited_paths)
            .await;
    }
    if let Some(diag) = cfg
        .workspace
        .run_post_edit_check_batch(pending_edited_paths, stopped.clone())
        .await
    {
        diags.push(diag);
    }
    pending_edited_paths.clear();
    pending_edited_by_tool.clear();
    diags
}

fn is_swarm_control_or_bg_subagent(arguments: &str) -> bool {
    let Some(obj) = crate::wire::parse_tool_args_object(arguments) else {
        return false;
    };
    let has_action = obj
        .get("action")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let is_bg = obj
        .get("background")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    has_action || is_bg
}

/// Plan-mode guard covering every tool the engine dispatches, returned before hooks or approval
/// so nothing is prompted (or auto-approved under `approvals = "never"`) only to be refused.
///
/// Plan mode keeps the Build-mode tool list byte-identical (prompt caches survive the toggle),
/// so side-effecting tools stay listed and are refused here instead: workspace edits, `bash`
/// and mutating `lsp` ops, `verify`/`worktree` sub-agents and worktree patch applies, steering a
/// background worker, custom tools, and any provider tool not known to be read-only (MCP tools,
/// `memory`/`board` writes). Read-only tools plus `tasks` (session to-do list) and `ask_user`
/// stay available.
pub(super) fn plan_mode_call_refusal(call: &ToolCall, cfg: &TurnConfig) -> Option<String> {
    if !cfg.workspace.is_plan_mode() {
        return None;
    }
    if call.name == "subagent" && cfg.subagents.is_some() {
        let args = crate::wire::parse_tool_args_object(&call.arguments);
        let flag = |key: &str| {
            args.as_ref()
                .and_then(|v| v.get(key).and_then(Value::as_bool))
                .unwrap_or(false)
        };
        let action = args
            .as_ref()
            .and_then(|v| v.get("action").and_then(Value::as_str))
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let refused = if let Some(action) = action {
            !matches!(action.as_str(), "status" | "wait" | "cancel")
        } else if extract_subagent_apply_patch_path(&call.arguments).is_some() {
            !flag("dry_run")
        } else {
            !SubagentMode::from_args(&call.arguments).is_readonly()
        };
        return refused.then(|| {
            "Error: only `read_only` sub-agents run in Plan mode (`verify`/`worktree` modes, applying patches and steering workers are disabled); describe the work instead.".to_string()
        });
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        return provider.plan_mode_refusal(&call.name, &call.arguments);
    }
    cfg.workspace.plan_mode_refusal(&call.name, &call.arguments)
}

/// Returns true when a tool call is purely read-only and never requires interactive approval,
/// making it safe to execute concurrently alongside other read-only calls in the same batch.
pub(super) fn is_parallel_readonly_call(call: &ToolCall, cfg: &TurnConfig) -> bool {
    if plan_mode_call_refusal(call, cfg).is_some() {
        return false;
    }
    // `has_rewrite_for_tool` also covers `batch` when a redaction hook is scoped to an operation
    // it can chain (`read`, `grep`, ...); such calls must take the sequential hook-running path.
    if cfg.hooks.as_ref().is_some_and(|h| {
        h.has_event_for_tool(HookEvent::PreTool, &call.name)
            || h.has_event_for_tool(HookEvent::PostTool, &call.name)
            || h.has_rewrite_for_tool(&call.name)
    }) {
        return false;
    }
    if call.name == "subagent" {
        return extract_subagent_apply_patch_path(&call.arguments).is_none()
            && !is_swarm_control_or_bg_subagent(&call.arguments)
            && cfg
                .subagents
                .as_ref()
                .is_some_and(|sub| !sub.prefers_sequential())
            && SubagentMode::from_args(&call.arguments).is_readonly();
    }
    if matches!(call.name.as_str(), "read" | "glob" | "grep") {
        return !cfg.approvals.asks(&call.name);
    }
    if call.name == "lsp" {
        return !crate::lsp::is_lsp_mutating_args(&call.arguments)
            && !cfg.approvals.asks(&call.name);
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        return !provider.needs_approval_for_args(&call.name, &call.arguments, cfg.approvals)
            && provider.replay_policy_for_args(&call.name, &call.arguments) == ReplayPolicy::Safe;
    }
    false
}

/// Returns true when a `subagent` call runs in an isolated context (`read_only` or ephemeral
/// `worktree`) and the sub-agent handler allows concurrent execution.
fn is_parallel_isolated_subagent_call(call: &ToolCall, cfg: &TurnConfig) -> bool {
    if plan_mode_call_refusal(call, cfg).is_some() {
        return false;
    }
    if cfg.hooks.as_ref().is_some_and(|h| {
        h.has_event_for_tool(HookEvent::PreTool, &call.name)
            || h.has_event_for_tool(HookEvent::PostTool, &call.name)
    }) {
        return false;
    }
    call.name == "subagent"
        && extract_subagent_apply_patch_path(&call.arguments).is_none()
        && !is_swarm_control_or_bg_subagent(&call.arguments)
        && cfg
            .subagents
            .as_ref()
            .is_some_and(|sub| !sub.prefers_sequential())
        && matches!(
            SubagentMode::from_args(&call.arguments),
            SubagentMode::ReadOnly | SubagentMode::Worktree
        )
}

/// State of an in-flight or already-computed background compaction task.
enum BackgroundCompactionState {
    Running(tokio::task::JoinHandle<anyhow::Result<String>>),
    Ready(String),
    Taken,
}

/// In-flight background compaction task spawned proactively before hitting the hard threshold.
/// Automatically aborts on drop so cancelled or completed turns never leak background requests.
struct PendingBackgroundCompaction {
    plan: Option<context::CompactionPlan>,
    state: BackgroundCompactionState,
}

impl PendingBackgroundCompaction {
    fn new(
        plan: context::CompactionPlan,
        handle: tokio::task::JoinHandle<anyhow::Result<String>>,
    ) -> Self {
        Self {
            plan: Some(plan),
            state: BackgroundCompactionState::Running(handle),
        }
    }

    fn plan_split_index(&self) -> Option<usize> {
        self.plan.as_ref().map(|p| p.split_index)
    }

    fn is_finished_running(&self) -> bool {
        matches!(&self.state, BackgroundCompactionState::Running(handle) if handle.is_finished())
    }

    fn take_running_handle(&mut self) -> Option<tokio::task::JoinHandle<anyhow::Result<String>>> {
        if matches!(self.state, BackgroundCompactionState::Running(_)) {
            match std::mem::replace(&mut self.state, BackgroundCompactionState::Taken) {
                BackgroundCompactionState::Running(handle) => Some(handle),
                _ => None,
            }
        } else {
            None
        }
    }

    fn mark_ready(&mut self, summary: String) {
        self.state = BackgroundCompactionState::Ready(summary);
    }

    fn into_parts(mut self) -> Option<(context::CompactionPlan, BackgroundCompactionState)> {
        let plan = self.plan.take()?;
        let state = std::mem::replace(&mut self.state, BackgroundCompactionState::Taken);
        match state {
            BackgroundCompactionState::Taken => None,
            other => Some((plan, other)),
        }
    }
}

impl Drop for PendingBackgroundCompaction {
    fn drop(&mut self) {
        if let BackgroundCompactionState::Running(handle) =
            std::mem::replace(&mut self.state, BackgroundCompactionState::Taken)
        {
            handle.abort();
        }
    }
}

/// Process-scoped cache of `(project, chat_id)` pairs whose orphaned sub-agents have already been
/// reconciled on their first turn after process start/resume, avoiding repeated full-directory
/// scans on every subsequent turn.
static RECONCILED_SUBAGENT_CHATS: OnceLock<Mutex<HashSet<(String, String)>>> = OnceLock::new();
const MAX_RECONCILED_SUBAGENT_CHATS: usize = 1_024;

fn needs_subagent_reconcile(project: &str, chat_id: &str) -> bool {
    let set = RECONCILED_SUBAGENT_CHATS.get_or_init(|| Mutex::new(HashSet::new()));
    let guard = set.lock().unwrap_or_else(|e| e.into_inner());
    !guard.contains(&(project.to_string(), chat_id.to_string()))
}

fn mark_subagent_reconciled(project: &str, chat_id: &str) {
    let set = RECONCILED_SUBAGENT_CHATS.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_RECONCILED_SUBAGENT_CHATS {
        guard.clear();
    }
    guard.insert((project.to_string(), chat_id.to_string()));
}

/// Completion marker emitted by the model when running in autonomous `/goal` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GoalMarker {
    None,
    Complete,
    Blocked,
}

fn detect_goal_marker(text: &str) -> GoalMarker {
    let mut in_fence = false;
    let mut fence_char = '\0';
    let mut fence_len = 0usize;
    let mut found_complete = false;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(ch) = trimmed.chars().next().filter(|&c| c == '`' || c == '~') {
            let run = trimmed.chars().take_while(|&c| c == ch).count();
            if run >= 3 {
                if !in_fence {
                    if ch == '~' || !trimmed[run..].contains('`') {
                        in_fence = true;
                        fence_char = ch;
                        fence_len = run;
                        continue;
                    }
                } else if ch == fence_char
                    && run >= fence_len
                    && trimmed[run..].trim().is_empty()
                {
                    in_fence = false;
                    continue;
                }
            }
        }
        if in_fence {
            continue;
        }
        let stripped = super::strip_inline_backticks(raw_line);
        let lower = stripped.to_ascii_lowercase();
        if lower.contains("<goal_blocked>") || lower.contains("[goal_blocked]") {
            return GoalMarker::Blocked;
        }
        if lower.contains("<goal_complete>") || lower.contains("[goal_complete]") {
            found_complete = true;
        }
    }
    if found_complete {
        GoalMarker::Complete
    } else {
        GoalMarker::None
    }
}

/// Recovery counters and per-prompt state reset whenever new user input (steering / follow-up)
/// arrives mid-turn.
struct TurnRecoveryState {
    last_reported_prompt_tokens: Option<u64>,
    truncation_recovered: bool,
    thinking_only_recovered: bool,
    repetition_recovered: bool,
    intent_nudges: usize,
    malformed_tool_nudges: usize,
    stop_hook_retries: usize,
    goal_continuations: usize,
    /// Consecutive tool batches in which every call named an unknown tool or had unparseable
    /// arguments; two in a row trip the tools-off loop breaker.
    invalid_tool_batches: usize,
    is_first_request_of_prompt: bool,
}

impl TurnRecoveryState {
    fn new() -> Self {
        Self {
            last_reported_prompt_tokens: None,
            truncation_recovered: false,
            thinking_only_recovered: false,
            repetition_recovered: false,
            intent_nudges: 0,
            malformed_tool_nudges: 0,
            stop_hook_retries: 0,
            goal_continuations: 0,
            invalid_tool_batches: 0,
            is_first_request_of_prompt: true,
        }
    }

    fn reset_on_user_input(
        &mut self,
        wire: crate::WireProtocol,
        doom_guard: &mut DoomLoopGuard,
    ) {
        if wire == crate::WireProtocol::OpenAiCompletions {
            // A new user boundary strips prior turns' interleaved `reasoning_content` on
            // OpenAI-compatible endpoints, so invalidate any stale pre-boundary prompt count.
            self.last_reported_prompt_tokens = None;
        }
        self.truncation_recovered = false;
        self.thinking_only_recovered = false;
        self.repetition_recovered = false;
        self.intent_nudges = 0;
        self.malformed_tool_nudges = 0;
        self.stop_hook_retries = 0;
        self.goal_continuations = 0;
        self.invalid_tool_batches = 0;
        self.is_first_request_of_prompt = true;
        doom_guard.reset_nudges();
    }
}

/// Builds a trimmed [`Chat`] and rebased [`context::CompactionPlan`] containing ONLY the messages
/// needed for background compaction (`start..split_index`, or `start..` for
/// [`crate::WireProtocol::AnthropicMessages`] to match
/// [`context::build_cached_compaction_messages`]), avoiding cloning already-compacted history.
///
/// The caller retains the original [`context::CompactionPlan`] (with the un-rebased
/// `plan.split_index`, `read_files`, and `modified_files`) when committing the resulting summary
/// back onto the real `chat`.
pub(super) fn build_bg_compaction_chat(
    chat: &Chat,
    plan: &context::CompactionPlan,
    wire: crate::WireProtocol,
) -> (Chat, context::CompactionPlan) {
    let start = chat.active_start_index();
    let end = if wire == crate::WireProtocol::AnthropicMessages {
        // `spawn_bg_compaction` is launched right after appending the new assistant `tool_calls`
        // message and BEFORE those calls execute. Exclude that unanswered trailing assistant
        // `tool_calls` message so Anthropic background compaction never runs
        // `repair_dangling_wire_tool_calls` (which would fabricate "Interrupted" receipts for
        // live in-flight calls and miss the warm prompt-cache breakpoint on the prior message).
        let mut e = chat.messages.len();
        if e > start
            && let Some(last) = chat.messages.last()
            && last["role"].as_str() == Some("assistant")
            && last["tool_calls"]
                .as_array()
                .is_some_and(|calls| !calls.is_empty())
        {
            e -= 1;
        }
        e
    } else {
        plan.split_index.min(chat.messages.len()).max(start)
    };
    let clear_start = chat
        .clear_before_index
        .unwrap_or(0)
        .min(chat.messages.len());
    let mut bg_compaction = chat
        .compaction
        .clone()
        .filter(|c| chat.clear_before_index.is_none() || c.before_index > clear_start);
    if let Some(c) = bg_compaction.as_mut() {
        c.before_index = 0;
    }
    let bg_chat = Chat {
        id: chat.id.clone(),
        project: chat.project.clone(),
        title: chat.title.clone(),
        created: chat.created,
        updated: chat.updated,
        parent_id: None,
        forked_at: None,
        subagent: None,
        external_session: None,
        tasks: Vec::new(),
        goal: chat.goal.clone(),
        session_cost_usd: 0.0,
        session_prompt_tokens: 0,
        session_completion_tokens: 0,
        messages: chat.messages[start..end].to_vec(),
        compaction: bg_compaction,
        clear_before_index: None,
        prune_state: chat.prune_state.clone(),
        frozen_system_prompt: chat.frozen_system_prompt.clone(),
        last_system_prompt: chat.last_system_prompt.clone(),
        prefix_fingerprint: chat.prefix_fingerprint,
        archived: false,
        pending_edits: Default::default(),
    };
    let bg_plan = context::CompactionPlan {
        split_index: plan.split_index.saturating_sub(start),
        is_split_turn: plan.is_split_turn,
        turn_user_index: plan.turn_user_index.and_then(|idx| idx.checked_sub(start)),
        read_files: Vec::new(),
        modified_files: Vec::new(),
    };
    (bg_chat, bg_plan)
}

#[allow(clippy::too_many_arguments)]
fn spawn_bg_compaction(
    client: &reqwest::Client,
    endpoint: &super::ModelEndpoint,
    chat: &Chat,
    plan: context::CompactionPlan,
    system_prompt: &str,
    tools: &[Value],
    budget: ContextBudget,
    hooks: Option<crate::hooks::HookRunner>,
    secret_masker: Arc<crate::secrets::SecretMasker>,
    stopped: watch::Receiver<bool>,
) -> PendingBackgroundCompaction {
    let wire = endpoint.wire_protocol();
    let bg_client = client.clone();
    let bg_endpoint = endpoint.clone();
    let start = chat.active_start_index();
    let orig_last_user_pos = chat.messages[start..]
        .iter()
        .rposition(|m| m["role"].as_str() == Some("user"));
    let (bg_chat, bg_plan) = build_bg_compaction_chat(chat, &plan, wire);
    let bg_system = system_prompt.to_string();
    let bg_tools = tools.to_vec();
    let bg_chat_id = chat.id.clone();
    let handle = tokio::spawn(async move {
        let pre_compact_focus = if let Some(hooks) = hooks.as_ref()
            && hooks.has_event(HookEvent::PreCompact)
        {
            hooks
                .run_pre_compact(None, stopped)
                .await
                .map(|raw| secret_masker.mask(&raw).into_owned())
        } else {
            None
        };
        let cache_ctx = CompactionCacheContext {
            system_prompt: &bg_system,
            tools: &bg_tools,
            chat_id: &bg_chat_id,
            budget,
            last_user_pos_override: Some(orig_last_user_pos),
        };
        run_compaction_summary_with_plan(
            &bg_client,
            &bg_endpoint,
            &bg_chat,
            &bg_plan,
            pre_compact_focus.as_deref(),
            Some(&cache_ctx),
        )
        .await
    });
    PendingBackgroundCompaction::new(plan, handle)
}

/// Runs one full agent turn (streaming replies, concurrent read-only tool batches, mid-batch
/// steering, separate follow-up queue, KV-cache-friendly pruning epochs, doom-loop detection,
/// temp-file output offloading, and auto-compacting when approaching the context limit).
///
/// Heap-pins the inner turn state machine via `Box::pin` so callers (`headless`, `acp`, `rpc`,
/// `tui`) do not embed a ~20 KiB future inline on their async stack frames.
pub async fn run_turn(
    sessions: &SessionManager,
    sink: Arc<dyn EventSink>,
    cfg: TurnConfig,
    chat: &mut Chat,
    stopped: watch::Receiver<bool>,
    steer_rx: mpsc::UnboundedReceiver<Value>,
    follow_up_rx: mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<()> {
    let bg_flusher = cfg.workspace.bg_git_flusher();
    let interrupt_hooks = cfg
        .hooks
        .clone()
        .filter(|h| h.has_event(HookEvent::Interrupt));
    let stopped_probe = stopped.clone();
    let result = Box::pin(run_turn_inner(
        sessions,
        sink,
        cfg,
        chat,
        stopped,
        steer_rx,
        follow_up_rx,
    ))
    .await;
    bg_flusher.flush_finished().await;
    if let Some(hooks) = interrupt_hooks
        && *stopped_probe.borrow()
        && !sessions.is_deleted(&chat.id)
    {
        let ctx = json!({ "chat": chat.id, "reason": "user" });
        hooks.spawn_notify(HookEvent::Interrupt, None, "user", ctx.to_string());
    }
    result
}

/// Emits any newly crossed `[budget]` warning thresholds as transcript notices.
fn emit_budget_notices(spend: &crate::budget::SpendTracker, sink: &dyn EventSink, chat_id: &str) {
    for text in spend.take_notices() {
        sink.emit(HarnessEvent::Notice {
            chat: chat_id.to_string(),
            text,
        });
    }
}

/// Charges a finished compaction summary against the `[budget]` spending cap.
///
/// Every compaction summary that is actually produced by the model (synchronous Stage 2, an
/// early-reaped background task, or a background task awaited inline at the hard threshold)
/// must pass through here exactly once. Must be called while `chat.compaction` is still the
/// checkpoint preceding `split_index` (i.e. before the summary is spliced in).
fn charge_compaction_summary(
    cfg: &TurnConfig,
    sink: &dyn EventSink,
    chat: &Chat,
    split_index: usize,
    summary: &str,
) {
    if let Some(spend) = cfg.spend.as_ref() {
        let usage = super::compact::estimate_pending_compaction_usage(chat, split_index, summary);
        spend.record_usage(&cfg.endpoint.model, &cfg.endpoint.completions_url, Some(usage));
        emit_budget_notices(spend, sink, &chat.id);
    }
}

/// Executes a synchronous Stage 2 compaction plan (with `PreCompact` hook, cancellation handling,
/// extractive fallback, read/instruction cache invalidation, persistence, and post-compaction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage2Outcome {
    Completed,
    CompletedWithSteer,
    Stopped,
}

/// Runs synchronous Stage 2 compaction (PreCompact hooks, LLM summary with extractive fallback,
/// cache/tracker invalidation, persistence, and post-compaction steering drain).
#[allow(clippy::too_many_arguments)]
async fn execute_stage2_compaction(
    sessions: &SessionManager,
    sink: &Arc<dyn EventSink>,
    cfg: &TurnConfig,
    client: &reqwest::Client,
    wire: crate::WireProtocol,
    secret_masker: &crate::secrets::SecretMasker,
    chat: &mut Chat,
    plan: context::CompactionPlan,
    cache_inputs: Option<(&[Value], ContextBudget)>,
    strict_save: bool,
    bg_compact: &mut Option<PendingBackgroundCompaction>,
    recovery: &mut TurnRecoveryState,
    doom_guard: &mut DoomLoopGuard,
    stopped: &mut watch::Receiver<bool>,
    steer_rx: &mut mpsc::UnboundedReceiver<Value>,
    follow_up_rx: &mut mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<Stage2Outcome> {
    let pre_compact_focus = if let Some(hooks) = cfg.hooks.as_ref()
        && hooks.has_event(HookEvent::PreCompact)
    {
        hooks
            .run_pre_compact(None, stopped.clone())
            .await
            .map(|raw| secret_masker.mask(&raw).into_owned())
    } else {
        None
    };
    let compact_res = {
        let cache_ctx = cache_inputs.map(|(tools, budget)| CompactionCacheContext {
            system_prompt: &cfg.system_prompt,
            tools,
            chat_id: &chat.id,
            budget,
            last_user_pos_override: None,
        });
        tokio::select! {
            r = run_compaction_summary_with_plan(
                client,
                &cfg.endpoint,
                chat,
                &plan,
                pre_compact_focus.as_deref(),
                cache_ctx.as_ref(),
            ) => Some(r),
            _ = wait_stopped(stopped) => None,
        }
    };
    let Some(compact_res) = compact_res else {
        drain_and_close_pending(
            sessions,
            sink.as_ref(),
            &cfg.store,
            chat,
            steer_rx,
            follow_up_rx,
        )
        .await;
        return Ok(Stage2Outcome::Stopped);
    };
    let summary = match compact_res {
        Ok(s) => {
            charge_compaction_summary(cfg, sink.as_ref(), chat, plan.split_index, &s);
            s
        }
        Err(err) => {
            tracing::warn!(
                chat = %chat.id,
                error = %err,
                "Stage 2 compaction LLM call failed; falling back to extractive summary"
            );
            context::fallback_extractive_summary(chat, plan.split_index)
        }
    };
    *bg_compact = None;
    chat.set_compaction_with_files(
        plan.split_index,
        summary,
        plan.read_files,
        plan.modified_files,
    );
    cfg.workspace.clear_read_cache();
    cfg.workspace.clear_loaded_instructions();
    if !sessions.is_deleted(&chat.id) {
        if strict_save {
            cfg.store.save_async(chat).await?;
        } else {
            let _ = cfg.store.save_async(chat).await;
        }
    }
    // Drain any steering message that arrived during synchronous Stage 2 compaction so
    // the very next inference call reflects the user's updated direction immediately.
    if drain_messages(sessions, sink.as_ref(), &cfg.store, chat, steer_rx).await? > 0 {
        recovery.reset_on_user_input(wire, doom_guard);
        return Ok(Stage2Outcome::CompletedWithSteer);
    }
    Ok(Stage2Outcome::Completed)
}

async fn run_turn_inner(
    sessions: &SessionManager,
    sink: Arc<dyn EventSink>,
    mut cfg: TurnConfig,
    chat: &mut Chat,
    mut stopped: watch::Receiver<bool>,
    mut steer_rx: mpsc::UnboundedReceiver<Value>,
    mut follow_up_rx: mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<()> {
    if cfg.minimal_context {
        cfg.approval_rules.default_deny_dangerous = true;
        cfg.approval_rules.ask_on_recursive_rm = true;
        cfg.subagents = None;
        cfg.extra_tools.clear();
    }
    if !cfg.extra_tools.is_empty() {
        for provider in &cfg.extra_tools {
            let cancelled = tokio::select! {
                biased;
                _ = crate::wait_cancelled(&mut stopped) => true,
                _ = provider.prepare_turn() => false,
            };
            if cancelled {
                break;
            }
        }
    }
    let tools = cfg.tool_definitions();
    let latest_system_prompt = super::prefix::turn_system_prompt(&cfg, chat);
    let (prefix_fingerprint, reprocess) =
        super::prefix::check_prefix(&cfg, chat, &tools, &latest_system_prompt);
    if let Some(notice) = reprocess {
        sink.emit(HarnessEvent::Notice {
            chat: chat.id.clone(),
            text: notice.message(),
        });
    }
    chat.prefix_fingerprint = Some(prefix_fingerprint);
    cfg.system_prompt = chat.sync_system_prompt_for_turn(&latest_system_prompt);
    let mut system = json!({ "role": "system", "content": cfg.system_prompt });
    let client = crate::wire::http_client();
    let wire = cfg.endpoint.wire_protocol();
    let endpoint_secrets = crate::secrets::collect_endpoint_direct_secrets(&cfg.endpoint);
    let mut direct_keys: Vec<(&str, &str)> =
        Vec::with_capacity(cfg.workspace.direct_secrets().len() + endpoint_secrets.len());
    for s in &endpoint_secrets {
        direct_keys.push(("ENDPOINT_SECRET", s.as_str()));
    }
    for s in cfg.workspace.direct_secrets() {
        direct_keys.push(("CONFIG_SECRET", s.as_str()));
    }
    let secret_masker = Arc::new(crate::secrets::SecretMasker::from_provider_env(
        cfg.workspace.secret_env_vars(),
        &direct_keys,
    ));
    let budget = ContextBudget::for_window_and_wire(cfg.endpoint.context_window, wire)
        .with_compaction_config(&cfg.compaction);
    let bg_compact_enabled = cfg.compaction.background_enabled();
    let mut bg_compact: Option<PendingBackgroundCompaction> = None;
    let mut bg_compact_backoff_until_step: usize = 0;
    let inline_cap = inline_output_cap(cfg.endpoint.context_window);
    let mut calibrator = context::load_cached_calibrator(
        &cfg.endpoint.completions_url,
        &cfg.endpoint.model,
    );
    let mut doom_guard = DoomLoopGuard::default();
    let mut recovery = TurnRecoveryState::new();
    let mut seen_call_ids = SeenCallIds::default();
    let mut executed_mutating_tools: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut executed_explicit_tools: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut mutated_since_last_bash = false;
    // Unverified-claim nudge state (outside persistent mode): whether the most recent `bash` run
    // failed, which commands ran, and which backticked checks the user literally asked for.
    let mut last_bash_failed = false;
    let mut bash_commands_run: Vec<String> = Vec::new();
    let requested_checks = chat
        .messages
        .iter()
        .rev()
        .find(|m| m["role"].as_str() == Some("user"))
        .and_then(|m| m["content"].as_str())
        .map(super::verify::requested_verification_commands)
        .unwrap_or_default();
    let mut claim_nudged = false;
    // Tools-off loop breaker: after repeated doom-loop nudges or invalid tool batches, run ONE
    // round with tool calling disabled so the model writes a real status summary; the canned stop
    // message is only the fallback when that round fails.
    let mut loop_breaker_pending: Option<String> = None;
    let mut loop_breaker_used = false;
    // One retry when a tools-off reply is just a tool call written as text.
    let mut tools_off_retry_used = false;
    const MAX_INTENT_NUDGES: usize = 1;
    const MAX_MALFORMED_TOOL_NUDGES: usize = 2;
    const MAX_STOP_HOOK_RETRIES: usize = 2;
    const MAX_GOAL_CONTINUATIONS: usize = 6;
    const MAX_INVALID_TOOL_BATCHES: usize = 2;
    let mut soft_step_nudged = false;
    let mut final_step_nudged = false;
    let mut next_step_effort_override: Option<crate::models::ReasoningEffort> = None;
    struct TurnMetricsGuard {
        store: crate::chat::ChatStore,
        chat_id: String,
        model: String,
        completions_url: String,
        sink: Arc<dyn EventSink>,
        started: Instant,
        steps: usize,
        tool_calls: usize,
        llm_ms: u64,
        tool_ms: u64,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
        cache_write_tokens: u64,
        /// Part of the token totals from requests billed at the long-context price tier.
        long_context: crate::models::UsageTokens,
        /// Prompt size above which a request is billed at the long-context tier, if priced so.
        long_context_above: Option<u64>,
        /// Per-request cost estimates summed over the turn (`None` when unpriced).
        estimated_cost_usd: Option<f64>,
        emitted: bool,
    }
    impl TurnMetricsGuard {
        fn record_step_usage(&mut self, usage: crate::TokenUsage) {
            self.prompt_tokens = self.prompt_tokens.saturating_add(usage.prompt_tokens);
            self.completion_tokens = self.completion_tokens.saturating_add(usage.completion_tokens);
            self.cached_tokens = self.cached_tokens.saturating_add(usage.cached_tokens);
            self.cache_write_tokens = self.cache_write_tokens.saturating_add(usage.cache_write_tokens);
            if self
                .long_context_above
                .is_some_and(|above| usage.prompt_tokens > above)
            {
                self.long_context = self.long_context.saturating_add(usage.into());
            }
            if let Some(cost) = crate::models::estimate_cost_usd(
                &self.model,
                &self.completions_url,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cached_tokens,
                usage.cache_write_tokens,
            ) {
                self.estimated_cost_usd = Some(self.estimated_cost_usd.unwrap_or(0.0) + cost);
            }
        }

        fn emit_now(&mut self, log_complete: bool) {
            if self.emitted || self.steps == 0 {
                self.emitted = true;
                return;
            }
            self.emitted = true;
            let elapsed_ms = self.started.elapsed().as_millis() as u64;
            let estimated_cost_usd = self.estimated_cost_usd;
            let metrics = TurnMetrics {
                steps: self.steps,
                tool_calls: self.tool_calls,
                elapsed_ms,
                llm_ms: self.llm_ms,
                tool_ms: self.tool_ms,
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
                cached_tokens: self.cached_tokens,
                cache_write_tokens: self.cache_write_tokens,
                estimated_cost_usd,
            };
            if log_complete {
                tracing::info!(
                    chat = %self.chat_id,
                    phase = "turn_complete",
                    steps = metrics.steps,
                    elapsed_ms = metrics.elapsed_ms,
                    llm_ms = metrics.llm_ms,
                    tool_ms = metrics.tool_ms,
                    estimated_cost_usd = metrics.estimated_cost_usd,
                    "finished turn"
                );
            }
            let usage_store = crate::usage_stats::UsageStore::for_chat_store(&self.store);
            let usage_delta = crate::usage_stats::UsageDelta {
                chat_id: self.chat_id.clone(),
                model: self.model.clone(),
                endpoint_url: self.completions_url.clone(),
                turns: 1,
                steps: self.steps as u64,
                tool_calls: self.tool_calls as u64,
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
                cached_tokens: self.cached_tokens,
                cache_write_tokens: self.cache_write_tokens,
                long_context: self.long_context,
                llm_ms: self.llm_ms,
            };
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    let _ = usage_store.record(&usage_delta);
                });
            } else {
                let _ = usage_store.record(&usage_delta);
            }
            self.sink.emit(HarnessEvent::Metrics {
                chat: self.chat_id.clone(),
                metrics,
            });
        }

        fn maybe_append_resource_meter(
            &self,
            enabled: bool,
            result: &mut String,
            used_tokens: u64,
            context_window: u64,
            step_usage: Option<crate::TokenUsage>,
        ) {
            if !enabled {
                return;
            }
            let cost = self.estimated_cost_usd;
            if let Some(meter) = format_resource_meter(
                used_tokens,
                context_window,
                step_usage.map(|u| u.prompt_tokens).unwrap_or(0),
                step_usage.map(|u| u.cached_tokens).unwrap_or(0),
                self.started.elapsed(),
                cost,
            ) {
                crate::attachments::append_tool_result_note(result, &meter);
            }
        }
    }
    impl Drop for TurnMetricsGuard {
        fn drop(&mut self) {
            self.emit_now(false);
        }
    }
    let mut metrics_guard = TurnMetricsGuard {
        store: cfg.store.clone(),
        chat_id: chat.id.clone(),
        model: cfg.endpoint.model.clone(),
        completions_url: cfg.endpoint.completions_url.clone(),
        sink: sink.clone(),
        started: Instant::now(),
        steps: 0,
        tool_calls: 0,
        llm_ms: 0,
        tool_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        cache_write_tokens: 0,
        long_context: crate::models::UsageTokens::default(),
        long_context_above: crate::budget::long_context_threshold(
            cfg.spend.as_deref(),
            &cfg.endpoint.model,
            &cfg.endpoint.completions_url,
        ),
        estimated_cost_usd: None,
        emitted: false,
    };

    // Lifecycle hooks: `session-start` (on opening turn of a fresh or `/clear`ed chat) and
    // `user-prompt` (before dispatching the prompt to the model; non-zero exit blocks the turn).
    // Slice from `clear_before_index` (not `active_start_index()`, which also advances on
    // compaction) so auto-compaction / `/compact` never spuriously re-triggers `SessionStart`.
    if let Some(hooks) = cfg.hooks.as_ref() {
        let clear_start = chat
            .clear_before_index
            .unwrap_or(0)
            .min(chat.messages.len());
        let user_msg_count = chat.messages[clear_start..]
            .iter()
            .filter(|m| m["role"].as_str() == Some("user"))
            .count();
        if user_msg_count <= 1 && hooks.has_event(HookEvent::SessionStart) {
            for note in hooks.run_session_start(stopped.clone()).await {
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: secret_masker.mask(note.trim()).into_owned(),
                });
            }
        }
        // Only invoke `UserPrompt` hooks when the trailing active message is a newly submitted
        // user message; `/continue` and crash-resume turns end on assistant/tool messages and
        // must not re-run hooks against or mutate historical user prompts.
        let trailing_is_active_user = {
            let active_start = chat.active_start_index();
            chat.messages[active_start..]
                .last()
                .is_some_and(|m| m["role"].as_str() == Some("user"))
        };
        if hooks.has_event(HookEvent::UserPrompt)
            && trailing_is_active_user
            && let Some(last_user) = chat.messages.last()
        {
            let prompt_text =
                crate::chat::user_message_title_source(&last_user["content"]).unwrap_or_default();
            match hooks.run_user_prompt(&prompt_text, stopped.clone()).await {
                crate::hooks::UserPromptHookOutcome::Cancelled => {
                    drain_and_close_pending(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        &mut steer_rx,
                        &mut follow_up_rx,
                    )
                    .await;
                    return Ok(());
                }
                crate::hooks::UserPromptHookOutcome::Block { reason } => {
                    let masked_reason = secret_masker.mask(&reason);
                    let msg = format!("Blocked by hook: {masked_reason}");
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: msg.clone(),
                    });
                    let assistant_msg = json!({ "role": "assistant", "content": msg });
                    append_and_save(sessions, sink.as_ref(), &cfg.store, chat, assistant_msg)
                        .await?;
                    drain_and_close_pending(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        &mut steer_rx,
                        &mut follow_up_rx,
                    )
                    .await;
                    return Ok(());
                }
                crate::hooks::UserPromptHookOutcome::Allow { extra_context } => {
                    if let Some(extra) = extra_context
                        && let Some(last_user_mut) = chat.messages.last_mut()
                    {
                        let masked_extra = secret_masker.mask(&extra);
                        if let Some(s) = last_user_mut["content"].as_str() {
                            last_user_mut["content"] =
                                json!(format!("{s}\n\n[Hook context]\n{masked_extra}"));
                        } else if let Some(arr) = last_user_mut["content"].as_array_mut() {
                            arr.push(json!({
                                "type": "text",
                                "text": format!("\n\n[Hook context]\n{masked_extra}")
                            }));
                        }
                    }
                }
            }
        }
    }

    // Pi-Durable-style crash recovery: reconcile any orphaned sub-agent statuses and unanswered
    // assistant `tool_calls` left behind by an earlier unexpected process termination.
    // - If dangling calls sit strictly at the tail (resuming an interrupted turn directly),
    //   `ReplayPolicy::Safe` calls are re-executed transparently while `ReplayPolicy::Unsafe`
    //   calls receive explicit interrupted receipts (never blindly replayed).
    // - If dangling calls precede a newer user message, all missing receipts are inserted
    //   in-place right after the interrupted assistant turn so every wire adapter stays valid.
    let orphaned_subagents = if needs_subagent_reconcile(&chat.project, &chat.id) {
        let count = cfg
            .store
            .reconcile_orphaned_subagents_async(&chat.project, &chat.id)
            .await;
        mark_subagent_reconciled(&chat.project, &chat.id);
        count
    } else {
        0
    };
    let dangling = chat.active_dangling_tool_calls();
    if !dangling.is_empty() {
        let all_at_tail = dangling.iter().all(|d| d.at_tail);
        if all_at_tail {
            let mut replayed = 0usize;
            let mut interrupted_unsafe = 0usize;
            let mut interrupted_other = 0usize;
            for item in dangling {
                let policy = replay_policy_for_tool_call(&item.call, &cfg);
                let tool_disabled = cfg.minimal_context
                    || plan_mode_call_refusal(&item.call, &cfg).is_some()
                    || (matches!(item.call.name.as_str(), "read" | "glob" | "grep" | "lsp")
                        && !cfg.workspace.is_tool_enabled(&item.call.name))
                    || (item.call.name == "tasks" && (cfg.non_interactive || !cfg.tasks_enabled));
                let can_replay = policy == ReplayPolicy::Safe
                    && !tool_disabled
                    && !*stopped.borrow()
                    && !tool_call_needs_approval(&item.call, &cfg);
                let content = if can_replay {
                    let call_path = extract_tool_path(&item.call.arguments);
                    let pre_hook_outcome = if let Some(hooks) = &cfg.hooks
                        && hooks.has_event(HookEvent::PreTool)
                    {
                        hooks
                            .run_pre_tool_with_args(
                                &item.call.name,
                                call_path.as_deref(),
                                Some(&item.call.arguments),
                                stopped.clone(),
                            )
                            .await
                    } else {
                        PreToolHookOutcome::Allow
                    };
                    match pre_hook_outcome {
                        PreToolHookOutcome::Block { reason } => {
                            interrupted_other += 1;
                            format!("Error: Blocked by hook ({reason})")
                        }
                        PreToolHookOutcome::Cancelled => {
                            interrupted_other += 1;
                            interrupted_tool_receipt(&item.call.name, policy)
                        }
                        PreToolHookOutcome::Allow => {
                            if item.call.name == "tasks" {
                                if cfg.minimal_context || cfg.non_interactive || !cfg.tasks_enabled {
                                    interrupted_other += 1;
                                    interrupted_tool_receipt(&item.call.name, policy)
                                } else {
                                    replayed += 1;
                                    super::run_tasks_tool(
                                        chat,
                                        &item.call.arguments,
                                        sink.as_ref(),
                                    )
                                }
                            } else if item.call.name == "subagent"
                                && cfg.subagents.is_some()
                                && let Some(raw_patch) =
                                    extract_subagent_apply_patch_path(&item.call.arguments)
                            {
                                replayed += 1;
                                let t0 = Instant::now();
                                let (returned_cfg, out) =
                                    check_subagent_worktree_patch(cfg, chat, &raw_patch).await?;
                                cfg = returned_cfg;
                                metrics_guard.tool_ms += t0.elapsed().as_millis() as u64;
                                out
                            } else {
                                replayed += 1;
                                let t0 = Instant::now();
                                let (_, out) = execute_readonly_call(
                                    &cfg,
                                    sink.clone(),
                                    &chat.id,
                                    &item.call,
                                    inline_cap,
                                    stopped.clone(),
                                    secret_masker.clone(),
                                )
                                .await;
                                metrics_guard.tool_ms += t0.elapsed().as_millis() as u64;
                                out
                            }
                        }
                    }
                } else {
                    if policy == ReplayPolicy::Unsafe {
                        interrupted_unsafe += 1;
                    } else {
                        interrupted_other += 1;
                    }
                    chat.interrupted_receipt_for(&item.call, policy)
                };
                let mut tool_msg = crate::attachments::build_tool_message(&item.call.id, &content);
                secret_masker.mask_tool_message(&mut tool_msg);
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    tool_msg,
                )
                .await?;
            }
            chat.pending_edits.clear();
            let mut parts = Vec::new();
            if replayed > 0 {
                parts.push(format!(
                    "replayed {replayed} read-only call{}",
                    if replayed == 1 { "" } else { "s" }
                ));
            }
            let marked = interrupted_unsafe + interrupted_other;
            if marked > 0 {
                parts.push(format!(
                    "marked {marked} interrupted call{}",
                    if marked == 1 { "" } else { "s" }
                ));
            }
            if !parts.is_empty() {
                tracing::info!(
                    chat = %chat.id,
                    phase = "reconcile_tail",
                    replayed,
                    interrupted_unsafe,
                    orphaned_subagents,
                    "recovered interrupted turn"
                );
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!("Recovered interrupted turn: {}.", parts.join(", ")),
                });
            }
        } else {
            let report = chat.reconcile_interrupted_with_call(|call| replay_policy_for_tool_call(call, &cfg));
            if report.repaired_calls > 0 {
                if !sessions.is_deleted(&chat.id) {
                    cfg.store.save_async(chat).await?;
                }
                tracing::info!(
                    chat = %chat.id,
                    phase = "reconcile_history",
                    repaired_calls = report.repaired_calls,
                    interrupted_unsafe = report.interrupted_unsafe_calls,
                    orphaned_subagents,
                    "reconciled interrupted tool calls in transcript"
                );
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Reconciled {} interrupted tool call{} from an earlier session.",
                        report.repaired_calls,
                        if report.repaired_calls == 1 { "" } else { "s" }
                    ),
                });
            }
        }
    }

    const MAX_FOLLOW_UP_STEP_EXTENSIONS: usize = 8;
    let mut next_step = 0usize;
    let mut effective_max_steps = if chat.goal.is_some() {
        cfg.max_steps.max(super::GOAL_MAX_STEPS)
    } else {
        cfg.max_steps
    };
    let mut follow_up_extensions = 0usize;
    let mut saved_unacted_steers = 0usize;

    while next_step < effective_max_steps {
        let step = next_step;
        next_step += 1;
        if *stopped.borrow() {
            drain_and_close_pending(
                sessions,
                sink.as_ref(),
                &cfg.store,
                chat,
                &mut steer_rx,
                &mut follow_up_rx,
            )
            .await;
            return Ok(());
        }
        // Session spending cap: stop cleanly at this step boundary (same drain path as a user
        // stop) once spend recorded by this turn, sub-agents, or sibling threads reaches the cap.
        if let Some(spend) = cfg.spend.as_ref() {
            if spend.is_exhausted() {
                let text = spend.note_halt();
                tracing::info!(chat = %chat.id, step, "spending cap reached; stopping turn");
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text,
                });
                drain_and_close_pending(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    &mut steer_rx,
                    &mut follow_up_rx,
                )
                .await;
                return Ok(());
            }
            emit_budget_notices(spend, sink.as_ref(), &chat.id);
        }

        // Drain any Pi-style mid-turn steering messages queued before this step.
        if drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut steer_rx).await? > 0 {
            recovery.reset_on_user_input(wire, &mut doom_guard);
        }

        // Build active request history and apply Stage 1 KV-cache-friendly pruning epochs FIRST
        // using the same TokenCalibrator + observed prompt tokens as Stage 2 so compaction never bypasses pruning.
        let mut active = context::active_messages_for_wire(chat, wire);
        let (prune_report, mut raw_sent_est) = context::apply_pruning_epoch_with_observed(
            &system,
            &mut active,
            &tools,
            &budget,
            &mut chat.prune_state,
            Some(&calibrator),
            recovery.last_reported_prompt_tokens,
        );
        if prune_report.epoch_triggered {
            // A fresh pruning epoch shrank the outgoing prompt; discard the stale pre-prune server total
            // and invalidate cached read-dedup ranges so pruned files can always be re-read in full.
            // Subdirectory `AGENTS.md` instructions remain in context until Stage 2 compaction.
            recovery.last_reported_prompt_tokens = None;
            cfg.workspace.clear_read_cache();
            if !sessions.is_deleted(&chat.id)
                && let Err(err) = cfg.store.save_async(chat).await
            {
                tracing::warn!(chat = %chat.id, error = %err, "failed saving chat after pruning");
            }
            tracing::debug!(
                chat = %chat.id,
                epoch = prune_report.epoch,
                newly_pruned = prune_report.newly_pruned,
                "triggered Stage 1 pruning epoch"
            );
        }

        // Stage 2: discard any obsolete background compaction, and reap any finished task
        // immediately so failures trigger backoff/retry before hitting the hard threshold.
        if bg_compact
            .as_ref()
            .and_then(PendingBackgroundCompaction::plan_split_index)
            .is_some_and(|split| {
                split > chat.messages.len()
                    || chat.compaction.as_ref().is_some_and(|c| c.before_index >= split)
            })
        {
            bg_compact = None;
        }
        if bg_compact
            .as_ref()
            .is_some_and(PendingBackgroundCompaction::is_finished_running)
            && let Some(handle) = bg_compact
                .as_mut()
                .and_then(PendingBackgroundCompaction::take_running_handle)
        {
            match handle.await {
                Ok(Ok(summary)) => {
                    // Charged here; the later `Ready` splice path must not charge again.
                    if let Some(split) = bg_compact
                        .as_ref()
                        .and_then(PendingBackgroundCompaction::plan_split_index)
                    {
                        charge_compaction_summary(&cfg, sink.as_ref(), chat, split, &summary);
                    }
                    if let Some(pending) = bg_compact.as_mut() {
                        pending.mark_ready(summary);
                    }
                }
                Ok(Err(err)) => {
                    tracing::warn!(chat = %chat.id, error = %err, "background compaction failed; backing off");
                    bg_compact = None;
                    bg_compact_backoff_until_step = step.saturating_add(3);
                }
                Err(err) => {
                    tracing::warn!(chat = %chat.id, error = %err, "background compaction task failed; backing off");
                    bg_compact = None;
                    bg_compact_backoff_until_step = step.saturating_add(3);
                }
            }
        }
        let mut est_now = calibrator.adjust(raw_sent_est);
        let mut effective_used = recovery
            .last_reported_prompt_tokens
            .map_or(est_now, |r| r.max(est_now));

        // Only splice a finished background compaction once context actually crosses the hard
        // `compact_threshold()` so cloud prompt caches are not invalidated prematurely.
        if effective_used >= budget.compact_threshold() {
            // Discard stale background compaction plans whose retained tail has since grown back
            // past `compact_threshold()`, avoiding back-to-back double compaction in one step.
            if let Some(split) = bg_compact
                .as_ref()
                .and_then(PendingBackgroundCompaction::plan_split_index)
                && split <= chat.messages.len()
            {
                let mut tail_wire = context::active_messages_for_wire_slice_with_active_fallback(
                    &chat.messages[split..],
                    wire,
                    true,
                );
                context::reapply_existing_pruning_stubs(&mut tail_wire, &budget, &chat.prune_state);
                let tail_est_raw = context::estimate_request_tokens(&system, &tail_wire, &tools)
                    .saturating_add(800);
                if calibrator.adjust(tail_est_raw) >= budget.compact_threshold() {
                    bg_compact = None;
                }
            }
            if bg_compact
                .as_ref()
                .and_then(PendingBackgroundCompaction::plan_split_index)
                .is_some_and(|split| {
                    split <= chat.messages.len()
                        && chat.compaction.as_ref().is_none_or(|c| c.before_index < split)
                })
                && let Some((plan, bg_state)) =
                    bg_compact.take().and_then(PendingBackgroundCompaction::into_parts)
            {
                let bg_res = match bg_state {
                    // Already charged when the finished task was reaped.
                    BackgroundCompactionState::Ready(summary) => Some(summary),
                    BackgroundCompactionState::Running(mut handle) => tokio::select! {
                        r = &mut handle => match r {
                            Ok(Ok(summary)) => {
                                charge_compaction_summary(
                                    &cfg,
                                    sink.as_ref(),
                                    chat,
                                    plan.split_index,
                                    &summary,
                                );
                                Some(summary)
                            }
                            Ok(Err(err)) => {
                                tracing::warn!(chat = %chat.id, error = %err, "background compaction failed; falling back");
                                bg_compact_backoff_until_step = step.saturating_add(3);
                                None
                            }
                            Err(err) => {
                                tracing::warn!(chat = %chat.id, error = %err, "background compaction task failed");
                                bg_compact_backoff_until_step = step.saturating_add(3);
                                None
                            }
                        },
                        _ = wait_stopped(&mut stopped) => {
                            handle.abort();
                            drain_and_close_pending(
                                sessions,
                                sink.as_ref(),
                                &cfg.store,
                                chat,
                                &mut steer_rx,
                                &mut follow_up_rx,
                            )
                            .await;
                            return Ok(());
                        }
                    },
                    BackgroundCompactionState::Taken => None,
                };
                if let Some(summary) = bg_res {
                    let before_used = effective_used;
                    chat.set_compaction_with_files(
                        plan.split_index,
                        summary,
                        plan.read_files,
                        plan.modified_files,
                    );
                    cfg.system_prompt = chat.sync_system_prompt_for_turn(&latest_system_prompt);
                    system = json!({ "role": "system", "content": cfg.system_prompt });
                    cfg.workspace.clear_read_cache();
                    cfg.workspace.clear_loaded_instructions();
                    if !sessions.is_deleted(&chat.id) {
                        cfg.store.save_async(chat).await?;
                    }
                    // Drain any steering message that arrived while waiting on background compaction.
                    if drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut steer_rx)
                        .await?
                        > 0
                    {
                        recovery.reset_on_user_input(wire, &mut doom_guard);
                    }
                    active = context::active_messages_for_wire(chat, wire);
                    let (_, post_compact_raw) = context::apply_pruning_epoch_with_calibrator(
                        &system,
                        &mut active,
                        &tools,
                        &budget,
                        &mut chat.prune_state,
                        Some(&calibrator),
                    );
                    raw_sent_est = post_compact_raw;
                    est_now = calibrator.adjust(raw_sent_est);
                    effective_used = est_now;
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: format!(
                            "Applied background compaction (~{}k → ~{}k tokens).",
                            before_used.div_ceil(1_000),
                            est_now.div_ceil(1_000)
                        ),
                    });
                }
            }
            if effective_used >= budget.compact_threshold()
                && let Some(plan) = context::plan_compaction_for_budget(
                    chat,
                    &system,
                    &tools,
                    &budget,
                    Some(&calibrator),
                    2,
                )
            {
                if execute_stage2_compaction(
                    sessions,
                    &sink,
                    &cfg,
                    &client,
                    wire,
                    &secret_masker,
                    chat,
                    plan,
                    Some((&tools, budget)),
                    true,
                    &mut bg_compact,
                    &mut recovery,
                    &mut doom_guard,
                    &mut stopped,
                    &mut steer_rx,
                    &mut follow_up_rx,
                )
                .await?
                    == Stage2Outcome::Stopped
                {
                    return Ok(());
                }
                cfg.system_prompt = chat.sync_system_prompt_for_turn(&latest_system_prompt);
                system = json!({ "role": "system", "content": cfg.system_prompt });
                active = context::active_messages_for_wire(chat, wire);
                let (_, post_compact_raw) = context::apply_pruning_epoch_with_calibrator(
                    &system,
                    &mut active,
                    &tools,
                    &budget,
                    &mut chat.prune_state,
                    Some(&calibrator),
                );
                raw_sent_est = post_compact_raw;
                est_now = calibrator.adjust(raw_sent_est);
                let before_used = effective_used;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Compacted earlier turns to keep context lean (~{}k → ~{}k tokens).",
                        before_used.div_ceil(1_000),
                        est_now.div_ceil(1_000)
                    ),
                });
            }
        } else if bg_compact_enabled
            && bg_compact.is_none()
            && step >= bg_compact_backoff_until_step
            && !crate::models::is_local_url(&cfg.endpoint.completions_url)
            && effective_used >= budget.background_compact_threshold()
            && let Some(plan) = context::plan_compaction_for_budget(
                chat,
                &system,
                &tools,
                &budget,
                Some(&calibrator),
                2,
            )
        {
            // Cloud endpoint crossing soft watermark: pre-compute compaction summary asynchronously
            // while the current step streams & executes tools so the next turn never stalls.
            bg_compact = Some(spawn_bg_compaction(
                &client,
                &cfg.endpoint,
                chat,
                plan,
                &cfg.system_prompt,
                &tools,
                budget,
                cfg.hooks.clone(),
                secret_masker.clone(),
                stopped.clone(),
            ));
        }

        sink.emit(HarnessEvent::Usage {
            chat: chat.id.clone(),
            used: est_now,
            size: budget.context_window,
            prompt: est_now,
            completion: 0,
            cached: 0,
            cache_write: 0,
            estimated: true,
        });

        let effective_step_effort = next_step_effort_override.take().or_else(|| {
            recovery
                .is_first_request_of_prompt
                .then_some(cfg.endpoint.first_step_effort)
                .flatten()
        });
        recovery.is_first_request_of_prompt = false;
        let step_endpoint = match effective_step_effort {
            Some(effort) if effort != cfg.endpoint.reasoning_effort => {
                let mut ep = cfg.endpoint.clone();
                ep.reasoning_effort = effort;
                std::borrow::Cow::Owned(ep)
            }
            _ => std::borrow::Cow::Borrowed(&cfg.endpoint),
        };

        // `Some(canned fallback)` when this request is the loop breaker's tools-off summary round.
        let breaker_round = loop_breaker_pending.take();
        // Disable tool calling on the loop-breaker round and on the final allowed step (matching the
        // final-step budget note) so the model summarizes instead of starting work it cannot finish.
        // Tool schemas stay in the request (`tool_choice: none`), keeping the KV/prompt-cache prefix.
        let tools_off = breaker_round.is_some()
            || (effective_max_steps >= 4 && step + 1 >= effective_max_steps);

        let llm_started = Instant::now();
        let mut reply = {
            let mut overflow_pruned = false;
            let mut overflow_compacted = false;
            loop {
                let wants_deltas = sink.wants_deltas();
                let chat_id_for_delta = chat.id.clone();
                let sink_for_delta = sink.clone();
                let mut emit_delta = |content: &str, reasoning: &str| {
                    let visible = crate::wire::visible_stream_prefix(content);
                    sink_for_delta.emit(HarnessEvent::Delta {
                        chat: chat_id_for_delta.clone(),
                        content: visible.to_string(),
                        reasoning: reasoning.to_string(),
                    });
                };
                let chat_id_for_retry = chat.id.clone();
                let sink_for_retry = sink.clone();
                let mut emit_retry = |attempt: usize, max: usize, delay: Duration, reason: &str| {
                    sink_for_retry.emit(HarnessEvent::Notice {
                        chat: chat_id_for_retry.clone(),
                        text: format!(
                            "Model server {reason}; retrying in {:.1}s ({attempt}/{max})…",
                            delay.as_secs_f32()
                        ),
                    });
                };
                let cache_hint = crate::wire::CacheHint::main(&chat.id);
                let precomputed_prompt_tokens = calibrator.adjust(raw_sent_est);
                let result = tokio::select! {
                    r = crate::wire::stream_chat_with_cache_and_tool_choice(
                        &client,
                        step_endpoint.as_ref(),
                        &cfg.system_prompt,
                        &active,
                        &tools,
                        DELTA_EVERY,
                        crate::wire::StreamOptions::for_endpoint(step_endpoint.as_ref())
                            .with_precomputed_prompt_tokens(precomputed_prompt_tokens),
                        Some(&cache_hint),
                        tools_off,
                        if wants_deltas { Some(&mut emit_delta) } else { None },
                        Some(&mut emit_retry),
                    ) => r,
                    _ = wait_stopped(&mut stopped) => {
                        drain_and_close_pending(
                            sessions,
                            sink.as_ref(),
                            &cfg.store,
                            chat,
                            &mut steer_rx,
                            &mut follow_up_rx,
                        )
                        .await;
                        return Ok(());
                    }
                };

                match result {
                    Ok(reply) => break reply,
                    Err(err)
                        if (!overflow_pruned || !overflow_compacted)
                            && crate::wire::is_context_overflow_error(&err) =>
                    {
                        // 1. Try aggressive Stage 1 pruning first (zero LLM calls).
                        if !overflow_pruned {
                            overflow_pruned = true;
                            let pruned = context::emergency_prune_tool_outputs(
                                &mut active,
                                &mut chat.prune_state,
                            );
                            if pruned > 0 {
                                cfg.workspace.clear_read_cache();
                                cfg.workspace.clear_loaded_instructions();
                                if !sessions.is_deleted(&chat.id) {
                                    let _ = cfg.store.save_async(chat).await;
                                }
                                raw_sent_est =
                                    context::estimate_request_tokens(&system, &active, &tools);
                                let est_recovered = calibrator.adjust(raw_sent_est);
                                sink.emit(HarnessEvent::Usage {
                                    chat: chat.id.clone(),
                                    used: est_recovered,
                                    size: budget.context_window,
                                    prompt: est_recovered,
                                    completion: 0,
                                    cached: 0,
                                    cache_write: 0,
                                    estimated: true,
                                });
                                sink.emit(HarnessEvent::Notice {
                                    chat: chat.id.clone(),
                                    text: format!(
                                        "Server context limit hit; pruned {pruned} older tool output{} and retrying…",
                                        if pruned == 1 { "" } else { "s" }
                                    ),
                                });
                                continue;
                            }
                        }
                        // 2. Otherwise escalate to emergency Stage 2 compaction (with deterministic fallback).
                        if !overflow_compacted {
                            overflow_compacted = true;
                            let fixed_overhead =
                                context::estimate_request_tokens(&system, &[], &tools);
                            let emergency_keep = (budget
                                .compact_tail_budget(fixed_overhead, Some(&calibrator))
                                / 2)
                                .min(budget.keep_recent_tokens / 2)
                                .max(1_024);
                            if let Some(plan) = context::plan_compaction(chat, emergency_keep, 2) {
                                if execute_stage2_compaction(
                                    sessions,
                                    &sink,
                                    &cfg,
                                    &client,
                                    wire,
                                    &secret_masker,
                                    chat,
                                    plan,
                                    None,
                                    false,
                                    &mut bg_compact,
                                    &mut recovery,
                                    &mut doom_guard,
                                    &mut stopped,
                                    &mut steer_rx,
                                    &mut follow_up_rx,
                                )
                                .await?
                                    == Stage2Outcome::Stopped
                                {
                                    return Ok(());
                                }
                                cfg.system_prompt =
                                    chat.sync_system_prompt_for_turn(&latest_system_prompt);
                                system = json!({ "role": "system", "content": cfg.system_prompt });
                                active = context::active_messages_for_wire(chat, wire);
                                // Re-apply any retained prune stubs (and allow one emergency prune pass
                                // on the compacted tail if it still overflows).
                                let (_, post_compact_raw) =
                                    context::apply_pruning_epoch_with_calibrator(
                                        &system,
                                        &mut active,
                                        &tools,
                                        &budget,
                                        &mut chat.prune_state,
                                        Some(&calibrator),
                                    );
                                overflow_pruned = false;
                                raw_sent_est = post_compact_raw;
                                let est_recovered = calibrator.adjust(raw_sent_est);
                                sink.emit(HarnessEvent::Usage {
                                    chat: chat.id.clone(),
                                    used: est_recovered,
                                    size: budget.context_window,
                                    prompt: est_recovered,
                                    completion: 0,
                                    cached: 0,
                                    cache_write: 0,
                                    estimated: true,
                                });
                                sink.emit(HarnessEvent::Notice {
                                    chat: chat.id.clone(),
                                    text: format!(
                                        "Server context limit hit; compacted earlier turns (~{}k tok) and retrying…",
                                        est_recovered.div_ceil(1_000)
                                    ),
                                });
                                continue;
                            }
                        }
                        if let Some(canned) = &breaker_round {
                            tracing::warn!(
                                chat = %chat.id,
                                error = %err,
                                "tools-off loop-breaker round failed; using canned stop message"
                            );
                            append_and_save(
                                sessions,
                                sink.as_ref(),
                                &cfg.store,
                                chat,
                                json!({ "role": "assistant", "content": canned }),
                            )
                            .await?;
                        }
                        drain_and_close_pending(
                            sessions,
                            sink.as_ref(),
                            &cfg.store,
                            chat,
                            &mut steer_rx,
                            &mut follow_up_rx,
                        )
                        .await;
                        if breaker_round.is_some() {
                            metrics_guard.emit_now(true);
                            return Ok(());
                        }
                        return Err(err);
                    }
                    Err(err) => {
                        if let Some(canned) = &breaker_round {
                            tracing::warn!(
                                chat = %chat.id,
                                error = %err,
                                "tools-off loop-breaker round failed; using canned stop message"
                            );
                            append_and_save(
                                sessions,
                                sink.as_ref(),
                                &cfg.store,
                                chat,
                                json!({ "role": "assistant", "content": canned }),
                            )
                            .await?;
                        }
                        drain_and_close_pending(
                            sessions,
                            sink.as_ref(),
                            &cfg.store,
                            chat,
                            &mut steer_rx,
                            &mut follow_up_rx,
                        )
                        .await;
                        if breaker_round.is_some() {
                            metrics_guard.emit_now(true);
                            return Ok(());
                        }
                        return Err(err);
                    }
                }
            }
        };

        let llm_ms = llm_started.elapsed().as_millis() as u64;
        metrics_guard.llm_ms += llm_ms;
        metrics_guard.steps += 1;
        if tools_off {
            // Servers that ignore `tool_choice: none` may still emit calls; never run them here.
            reply.calls.clear();
            // Local models often keep writing their next tool call as text (Qwen XML, `<tool_call>`)
            // when tool calling is off. That is not a summary: drop the reply and ask once, plainly.
            let offered = offered_tool_names(&tools);
            if contains_unparsed_tool_call(&reply.content, &offered) {
                if !tools_off_retry_used && !*stopped.borrow() {
                    tools_off_retry_used = true;
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: "Model tried to call a tool with tools off; asking for a plain-text summary…"
                            .to_string(),
                    });
                    append_and_save(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        json!({ "role": "user", "content": TOOLS_OFF_RETRY_PROMPT }),
                    )
                    .await?;
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        recovery.last_reported_prompt_tokens = None;
                    }
                    if next_step >= effective_max_steps {
                        effective_max_steps = effective_max_steps.saturating_add(1);
                    }
                    // Keep the retry tools-off: the breaker keeps its canned fallback, and the final
                    // step stays final because the budget was only extended by one.
                    loop_breaker_pending = breaker_round.clone();
                    continue;
                }
                let (cleaned, _) = crate::wire::extract_text_tool_calls(&reply.content, &tools);
                reply.content = if contains_unparsed_tool_call(&cleaned, &offered) {
                    String::new()
                } else {
                    cleaned
                };
                // What is left is usually "Let me fix X:", so say plainly that the run stopped.
                let stop = match &breaker_round {
                    Some(canned) => canned.clone(),
                    None => format!(
                        "Stopped at the step limit ({effective_max_steps} steps) before finishing; send a message or `/continue` to resume."
                    ),
                };
                reply.content = if reply.content.trim().is_empty() {
                    stop
                } else {
                    format!("{}\n\n{stop}", reply.content.trim_end())
                };
            }
            if reply.content.trim().is_empty() {
                reply.content = match &breaker_round {
                    Some(canned) => canned.clone(),
                    None => format!(
                        "Stopped at the step limit ({effective_max_steps} steps) before finishing; send a message or `/continue` to resume."
                    ),
                };
            }
        }
        metrics_guard.tool_calls += reply.calls.len();
        tracing::debug!(
            chat = %chat.id,
            phase = "llm_stream",
            step,
            llm_ms,
            tool_calls = reply.calls.len(),
            prompt_tokens = reply.usage.map(|u| u.prompt_tokens).unwrap_or(0),
            cached_tokens = reply.usage.map(|u| u.cached_tokens).unwrap_or(0),
            "completed model step"
        );

        if let Some(usage) = reply.usage {
            calibrator.record(raw_sent_est, usage.prompt_tokens);
            context::save_cached_calibrator(
                &cfg.endpoint.completions_url,
                &cfg.endpoint.model,
                calibrator,
            );
            // Exclude stripped reasoning tokens from the carried-forward context estimate so a
            // long thinking block dropped by `for_model_with_wire` never triggers premature compaction.
            let has_valid_reasoning_blocks = match wire {
                crate::WireProtocol::AnthropicMessages => {
                    reply.reasoning_blocks.iter().any(|b| match b["type"].as_str() {
                        Some("thinking") => b["signature"].as_str().is_some_and(|s| !s.is_empty()),
                        Some("redacted_thinking") => b["data"].as_str().is_some_and(|s| !s.is_empty()),
                        _ => false,
                    })
                }
                crate::WireProtocol::OpenAiResponses => {
                    reply.reasoning_blocks.iter().any(|b| {
                        b["type"].as_str() == Some("reasoning")
                            && b["encrypted_content"].as_str().is_some_and(|s| !s.is_empty())
                    })
                }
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
            let carried_completion = usage.completion_tokens.saturating_sub(stripped_reasoning_est);
            recovery.last_reported_prompt_tokens =
                Some(usage.prompt_tokens.saturating_add(carried_completion));
            metrics_guard.record_step_usage(usage);
            sink.emit(HarnessEvent::Usage {
                chat: chat.id.clone(),
                used: usage.total_tokens,
                size: budget.context_window,
                prompt: usage.prompt_tokens,
                completion: usage.completion_tokens,
                cached: usage.cached_tokens,
                cache_write: usage.cache_write_tokens,
                estimated: false,
            });
        } else {
            recovery.last_reported_prompt_tokens = None;
        }
        if let Some(spend) = cfg.spend.as_ref() {
            spend.record_usage(&cfg.endpoint.model, &cfg.endpoint.completions_url, reply.usage);
            emit_budget_notices(spend, sink.as_ref(), &chat.id);
        }

        if reply.content.trim().is_empty() && !reply.refusal.trim().is_empty() {
            reply.content = format!("Provider refused the response: {}", reply.refusal.trim());
        }

        let mut message = json!({ "role": "assistant", "content": reply.content });
        if !reply.reasoning.is_empty() {
            message["reasoning"] = json!(reply.reasoning);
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
            message["reasoning_signature"] = json!(sig);
            tagged_wire = true;
        }
        if !reply.reasoning_blocks.is_empty() {
            message["reasoning_blocks"] = Value::Array(reply.reasoning_blocks.clone());
            tagged_wire = true;
        }
        if tagged_wire {
            message["reasoning_signature_wire"] = json!(wire_tag);
        }
        if !reply.calls.is_empty() {
            // Ensure tool_call IDs are globally unique across `chat.messages` so local servers
            // that reset IDs (`call_0`, `0`, `1`) per turn never collide in `PruneState` or
            // rewrite earlier turns' pruned stubs.
            seen_call_ids.ensure_unique(&chat.messages, &mut reply.calls);
            // Fingerprint files that `write`/`edit`/`apply_patch` calls are about to change and
            // persist them with the assistant message, so a crash mid-call can be reconciled on
            // `/continue` as applied vs. not applied.
            if cfg.workspace.allows_edits() {
                let pending: Vec<(String, String, String)> = reply
                    .calls
                    .iter()
                    .filter(|c| matches!(c.name.as_str(), "write" | "edit" | "apply_patch"))
                    .map(|c| (c.id.clone(), c.name.clone(), c.arguments.clone()))
                    .collect();
                if !pending.is_empty() {
                    let root = cfg.workspace.main().to_path_buf();
                    let records = tokio::task::spawn_blocking(move || {
                        pending
                            .into_iter()
                            .filter_map(|(id, name, args)| {
                                crate::edit_journal::record_for_call(&name, &args, &root)
                                    .map(|r| (id, r))
                            })
                            .collect::<Vec<_>>()
                    })
                    .await
                    .unwrap_or_default();
                    chat.pending_edits.extend(records);
                }
            }
            message["tool_calls"] = json!(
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
        append_and_save(sessions, sink.as_ref(), &cfg.store, chat, message).await?;

        if let Some(abort) = &reply.repetition_abort {
            tracing::warn!(
                chat = %chat.id,
                channel = abort.channel.label(),
                detail = %abort.detail,
                "aborted degenerate repetition loop during streaming"
            );
            sink.emit(HarnessEvent::Notice {
                chat: chat.id.clone(),
                text: format!(
                    "Stopped degenerate repetition loop ({}); preserved non-degenerate prefix.",
                    abort.summary()
                ),
            });
        }

        if reply.is_refusal() {
            let reason = match &reply.stop_reason {
                Some(crate::engine::StopReason::Other(r)) if !r.trim().is_empty() => r.trim(),
                _ => "refusal",
            };
            sink.emit(HarnessEvent::Notice {
                chat: chat.id.clone(),
                text: format!("Provider blocked or refused the response ({reason})."),
            });
        } else if reply.is_malformed_tool_call_stop() {
            let reason = match &reply.stop_reason {
                Some(crate::engine::StopReason::Other(r)) => r.trim(),
                _ => "malformed_function_call",
            };
            sink.emit(HarnessEvent::Notice {
                chat: chat.id.clone(),
                text: format!("Provider stopped due to tool-call syntax error ({reason})."),
            });
        }

        if reply.calls.is_empty() {
            // Drain any steering message first, then handle single-shot mid-text/cut-thought
            // truncation recovery, short-intent-without-action nudge, then queued follow-ups.
            let drained_steers =
                drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut steer_rx).await?;
            if drained_steers > 0 {
                recovery.reset_on_user_input(wire, &mut doom_guard);
                if next_step >= effective_max_steps {
                    if follow_up_extensions < MAX_FOLLOW_UP_STEP_EXTENSIONS {
                        effective_max_steps = effective_max_steps.saturating_add(1);
                        follow_up_extensions += 1;
                        final_step_nudged = false;
                    } else {
                        saved_unacted_steers += drained_steers;
                    }
                }
                continue;
            }
            if breaker_round.is_some() {
                // The tools-off summary IS the pause point: skip every continuation nudge.
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Paused after the loop-breaker summary — reply with guidance to continue."
                        .to_string(),
                });
                drain_and_close_pending(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    &mut steer_rx,
                    &mut follow_up_rx,
                )
                .await;
                metrics_guard.emit_now(true);
                return Ok(());
            }
            // Single-shot recovery when a repetition loop aborted inside Reasoning (with no visible
            // text yet) or ToolArgs (where partial tool calls were dropped even after a brief
            // preamble), so local models recover cleanly instead of terminating on an incomplete turn.
            if let Some(abort) = &reply.repetition_abort
                && (abort.channel == crate::wire::RepetitionChannel::ToolArgs
                    || (abort.channel == crate::wire::RepetitionChannel::Reasoning
                        && reply.content.trim().is_empty()))
                && !recovery.repetition_recovered
                && step + 1 < effective_max_steps
                && !*stopped.borrow()
            {
                recovery.repetition_recovered = true;
                next_step_effort_override = recovery_effort_override(
                    wire,
                    &cfg.endpoint.model,
                    cfg.endpoint.reasoning_effort,
                    abort.channel == crate::wire::RepetitionChannel::Reasoning
                        || !reply.reasoning.trim().is_empty(),
                );
                let nudge = if abort.channel == crate::wire::RepetitionChannel::ToolArgs {
                    "Your previous tool call repeated degenerately and was aborted. Emit a smaller, targeted tool call or summarize your current progress."
                } else {
                    "Your previous reasoning repeated degenerately and was aborted. Skip lengthy reasoning and directly emit the next tool call or concise answer."
                };
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": nudge }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            }
            let cut_thought = reply.is_cut_mid_thought();
            if (reply.is_truncated() || cut_thought) && !*stopped.borrow() {
                if !recovery.truncation_recovered && step + 1 < effective_max_steps {
                    recovery.truncation_recovered = true;
                    let mut post_active = context::active_messages_for_wire(chat, wire);
                    // Re-apply already-pruned tool stubs before estimating post-step tokens so
                    // truncation recovery doesn't double-count raw outputs and over-prune.
                    context::reapply_existing_pruning_stubs(
                        &mut post_active,
                        &budget,
                        &chat.prune_state,
                    );
                    let mut post_est = calibrator.adjust(context::estimate_request_tokens(
                        &system,
                        &post_active,
                        &tools,
                    ));
                    let mut used_after = recovery
                        .last_reported_prompt_tokens
                        .map_or(post_est, |r| r.max(post_est));
                    let mut freed_note: Option<String> = None;

                    if used_after >= budget.compact_threshold() {
                        let pruned = context::emergency_prune_tool_outputs(
                            &mut post_active,
                            &mut chat.prune_state,
                        );
                        if pruned > 0 {
                            recovery.last_reported_prompt_tokens = None;
                            cfg.workspace.clear_read_cache();
                            cfg.workspace.clear_loaded_instructions();
                            if !sessions.is_deleted(&chat.id) {
                                let _ = cfg.store.save_async(chat).await;
                            }
                            post_est = calibrator.adjust(context::estimate_request_tokens(
                                &system,
                                &post_active,
                                &tools,
                            ));
                            used_after = post_est;
                            freed_note = Some(format!(
                                "pruned {pruned} older tool output{}",
                                if pruned == 1 { "" } else { "s" }
                            ));
                        }
                        if used_after >= budget.compact_threshold() {
                            let fixed_overhead =
                                context::estimate_request_tokens(&system, &[], &tools);
                            let emergency_keep = (budget
                                .compact_tail_budget(fixed_overhead, Some(&calibrator))
                                / 2)
                                .min(budget.keep_recent_tokens / 2)
                                .max(1_024);
                            if let Some(plan) = context::plan_compaction(chat, emergency_keep, 2) {
                                match execute_stage2_compaction(
                                    sessions,
                                    &sink,
                                    &cfg,
                                    &client,
                                    wire,
                                    &secret_masker,
                                    chat,
                                    plan,
                                    None,
                                    false,
                                    &mut bg_compact,
                                    &mut recovery,
                                    &mut doom_guard,
                                    &mut stopped,
                                    &mut steer_rx,
                                    &mut follow_up_rx,
                                )
                                .await?
                                {
                                    Stage2Outcome::Stopped => return Ok(()),
                                    Stage2Outcome::CompletedWithSteer => {
                                        cfg.system_prompt = chat
                                            .sync_system_prompt_for_turn(&latest_system_prompt);
                                        system = json!({
                                            "role": "system",
                                            "content": cfg.system_prompt
                                        });
                                        recovery.last_reported_prompt_tokens = None;
                                        continue;
                                    }
                                    Stage2Outcome::Completed => {
                                        cfg.system_prompt = chat
                                            .sync_system_prompt_for_turn(&latest_system_prompt);
                                        system = json!({
                                            "role": "system",
                                            "content": cfg.system_prompt
                                        });
                                    }
                                }
                                recovery.last_reported_prompt_tokens = None;
                                freed_note = Some("compacted earlier turns".to_string());
                            }
                        }
                    }

                    let notice = match (cut_thought, freed_note) {
                        (true, Some(note)) => format!(
                            "Response hit token limit mid-thought; {note} and continuing directly…"
                        ),
                        (true, None) => {
                            "Response hit token limit mid-thought; closing thought and continuing directly…"
                                .to_string()
                        }
                        (false, Some(note)) => format!(
                            "Response hit token limit; {note} and continuing automatically…"
                        ),
                        (false, None) => {
                            "Response hit token limit; continuing automatically…".to_string()
                        }
                    };
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: notice,
                    });
                    let prompt = if cut_thought {
                        // Temper reasoning on the single recovery step so the model does not
                        // exhaust the next token budget inside thinking again.
                        next_step_effort_override = recovery_effort_override(
                            wire,
                            &cfg.endpoint.model,
                            cfg.endpoint.reasoning_effort,
                            true,
                        );
                        build_cut_thought_recovery_prompt(&reply.reasoning)
                    } else if reply.content.trim().is_empty() {
                        CONTINUE_TRUNCATED_EMPTY.to_string()
                    } else {
                        CONTINUE_TRUNCATED.to_string()
                    };
                    append_and_save(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        json!({ "role": "user", "content": prompt }),
                    )
                    .await?;
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        recovery.last_reported_prompt_tokens = None;
                    }
                    continue;
                } else {
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: "Response reached the token limit again; send a message to continue."
                            .to_string(),
                    });
                }
            }
            let tool_names = offered_tool_names(&tools);
            if recovery.malformed_tool_nudges < MAX_MALFORMED_TOOL_NUDGES
                && !tool_names.is_empty()
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
                && !cut_thought
                && step + 2 < effective_max_steps
                && (reply.is_malformed_tool_call_stop()
                    || contains_unparsed_tool_call(&reply.content, &tool_names))
            {
                recovery.malformed_tool_nudges += 1;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: if reply.is_malformed_tool_call_stop() {
                        "Provider reported a malformed tool call; nudging the model to retry cleanly…"
                            .to_string()
                    } else {
                        "Model emitted an unparsed/malformed tool call as plain text; nudging it to invoke the tool properly…"
                            .to_string()
                    },
                });
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": MALFORMED_TOOL_CALL_NUDGE }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            }
            // Local thinking models occasionally close `</think>` and immediately emit EOS with
            // empty visible content and no tool calls. Recover once directly from the thought.
            if reply.is_thinking_only_stop()
                && !recovery.thinking_only_recovered
                && !*stopped.borrow()
                && step + 1 < effective_max_steps
            {
                recovery.thinking_only_recovered = true;
                next_step_effort_override = recovery_effort_override(
                    wire,
                    &cfg.endpoint.model,
                    cfg.endpoint.reasoning_effort,
                    true,
                );
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Model ended after reasoning without visible output; nudging it to act or reply…"
                        .to_string(),
                });
                let prompt = build_cut_thought_recovery_prompt(&reply.reasoning);
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": prompt }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            }
            if recovery.intent_nudges < MAX_INTENT_NUDGES
                && !tools.is_empty()
                && cfg.workspace.allows_actions()
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
                && !cut_thought
                && step + 2 < effective_max_steps
                && is_short_intent_without_action(&reply.content)
            {
                recovery.intent_nudges += 1;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Model narrated intent without calling a tool; nudging it to act…"
                        .to_string(),
                });
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": INTENT_WITHOUT_ACTION_NUDGE }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            }
            let can_continue_for_queued = next_step < effective_max_steps
                || follow_up_extensions < MAX_FOLLOW_UP_STEP_EXTENSIONS;
            if can_continue_for_queued
                && !sessions.follow_ups_discarded(&chat.id)
                && drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut follow_up_rx)
                    .await?
                    > 0
            {
                recovery.reset_on_user_input(wire, &mut doom_guard);
                if next_step >= effective_max_steps {
                    effective_max_steps = effective_max_steps.saturating_add(1);
                    follow_up_extensions += 1;
                    final_step_nudged = false;
                }
                continue;
            }
            let mut stop_hook_failed = false;
            if let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::Stop)
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !cut_thought
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
                && let StopHookOutcome::Block { reason } = hooks
                    .run_stop_for_tool_sets(
                        Some(&executed_mutating_tools),
                        Some(&executed_explicit_tools),
                        stopped.clone(),
                    )
                    .await
            {
                let reason = secret_masker.mask(&reason);
                if recovery.stop_hook_retries < MAX_STOP_HOOK_RETRIES
                    && step + 2 < effective_max_steps
                {
                    recovery.stop_hook_retries += 1;
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: format!(
                            "Stop hook blocked completion ({}/{MAX_STOP_HOOK_RETRIES}); asking agent to fix…",
                            recovery.stop_hook_retries
                        ),
                    });
                    append_and_save(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        json!({
                            "role": "user",
                            "content": format!(
                                "A project `stop` verification hook failed before finishing:\n{reason}\n\nFix the issue and verify before finishing."
                            )
                        }),
                    )
                    .await?;
                    if wire == crate::WireProtocol::OpenAiCompletions {
                        recovery.last_reported_prompt_tokens = None;
                    }
                    continue;
                }
                stop_hook_failed = true;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Stop hook still failing after {} retr{}; finishing turn:\n{reason}",
                        recovery.stop_hook_retries,
                        if recovery.stop_hook_retries == 1 { "y" } else { "ies" }
                    ),
                });
            }
            if !stop_hook_failed
                && let Some(active_goal) = chat.goal.clone()
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !cut_thought
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
            {
                let goal_status = detect_goal_marker(&reply.content);
                let tasks_available =
                    !cfg.minimal_context && !cfg.non_interactive && cfg.tasks_enabled;
                let open_tasks: Vec<String> = if tasks_available {
                    chat.tasks
                        .iter()
                        .filter(|t| !matches!(t.status, crate::chat::TaskStatus::Done))
                        .map(|t| format!("{} {}", t.status.symbol(), t.title))
                        .collect()
                } else {
                    Vec::new()
                };
                match goal_status {
                    GoalMarker::Blocked => {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: "Goal paused: agent reported a blocker (reply to unblock, or run `/goal clear` to exit).".into(),
                        });
                    }
                    GoalMarker::Complete if open_tasks.is_empty() => {
                        chat.goal = None;
                        if !sessions.is_deleted(&chat.id) {
                            let _ = cfg.store.save_async(chat).await;
                        }
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: "Goal verified complete.".into(),
                        });
                    }
                    GoalMarker::Complete | GoalMarker::None => {
                        if recovery.goal_continuations < MAX_GOAL_CONTINUATIONS
                            && step + 2 < effective_max_steps
                        {
                            recovery.goal_continuations += 1;
                            let nudge = if goal_status == GoalMarker::Complete {
                                format!(
                                    "You marked the goal complete, but {} task(s) are still incomplete:\n{}\n\n\
                                     Finish or update the remaining tasks, re-verify the active goal (\"{active_goal}\"), \
                                     and end with `<goal_complete>` once verified (or `<goal_blocked>` if genuinely blocked on user input).",
                                    open_tasks.len(),
                                    open_tasks.join("\n"),
                                )
                            } else {
                                let task_hint = if open_tasks.is_empty() {
                                    String::new()
                                } else {
                                    format!("\nRemaining tasks:\n{}\n", open_tasks.join("\n"))
                                };
                                format!(
                                    "Goal mode is active — do not stop early. Re-check the full goal:\n\"{active_goal}\"{task_hint}\n\
                                     Verify your work (run builds, tests, or checks where applicable), complete any remaining gaps, \
                                     and end your final response with `<goal_complete>` once everything is genuinely complete \
                                     (or `<goal_blocked>` if genuinely blocked on user input)."
                                )
                            };
                            sink.emit(HarnessEvent::Notice {
                                chat: chat.id.clone(),
                                text: format!(
                                    "Goal mode: verifying completion ({}/{MAX_GOAL_CONTINUATIONS})…",
                                    recovery.goal_continuations
                                ),
                            });
                            append_and_save(
                                sessions,
                                sink.as_ref(),
                                &cfg.store,
                                chat,
                                json!({ "role": "user", "content": nudge }),
                            )
                            .await?;
                            if wire == crate::WireProtocol::OpenAiCompletions {
                                recovery.last_reported_prompt_tokens = None;
                            }
                            continue;
                        }
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: format!(
                                "Goal mode paused after {} verification check(s) (run `/continue` to keep going, or `/goal clear` to exit).",
                                recovery.goal_continuations
                            ),
                        });
                    }
                }
            } else if !stop_hook_failed
                && cfg.persistent
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !cut_thought
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
                && mutated_since_last_bash
                && tools
                    .iter()
                    .any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some("bash"))
                && recovery.goal_continuations < 2
                && step + 2 < effective_max_steps
            {
                recovery.goal_continuations += 1;
                mutated_since_last_bash = false;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Persistent mode: nudging verification pass ({}/2)…",
                        recovery.goal_continuations
                    ),
                });
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({
                        "role": "user",
                        "content": "Persistent mode is active: you modified files without running a verification check afterward. Run the relevant build/test/lint check now, fix any failures, and then present your final verified result."
                    }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            } else if !stop_hook_failed
                && !claim_nudged
                && !*stopped.borrow()
                && !reply.is_truncated()
                && !cut_thought
                && !reply.is_repetition_aborted()
                && !reply.is_refusal()
                && step + 2 < effective_max_steps
                && tools
                    .iter()
                    .any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some("bash"))
                && let Some(gap) = super::verify::unverified_claim(
                    &reply.content,
                    mutated_since_last_bash,
                    last_bash_failed,
                    &requested_checks,
                    &bash_commands_run,
                )
            {
                claim_nudged = true;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Reply claims checks pass without supporting evidence; asking the model to verify…"
                        .to_string(),
                });
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": gap.nudge() }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                continue;
            }
            if let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PostTurn)
                && !*stopped.borrow()
            {
                for note in hooks.run_post_turn(stopped.clone()).await {
                    let masked_note = secret_masker.mask(note.trim());
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: masked_note.into_owned(),
                    });
                }
            }
            // Atomically check for steer/follow-up messages that arrived during PostTurn or right
            // before exit; if none arrived, close both channels under the session lock so no
            // concurrent `steer()` / `follow_up()` can return `true` and be silently dropped.
            let late_messages =
                sessions.try_finish_or_drain(&chat.id, &mut steer_rx, &mut follow_up_rx);
            if !late_messages.is_empty() {
                append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, late_messages)
                    .await?;
                if next_step < effective_max_steps
                    || follow_up_extensions < MAX_FOLLOW_UP_STEP_EXTENSIONS
                {
                    recovery.reset_on_user_input(wire, &mut doom_guard);
                    if next_step >= effective_max_steps {
                        effective_max_steps = effective_max_steps.saturating_add(1);
                        follow_up_extensions += 1;
                        final_step_nudged = false;
                    }
                    continue;
                }
                // Follow-up step extensions are exhausted: keep draining until both channels
                // close atomically under the session lock so no accepted message is lost.
                loop {
                    let more =
                        sessions.try_finish_or_drain(&chat.id, &mut steer_rx, &mut follow_up_rx);
                    if more.is_empty() {
                        break;
                    }
                    append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, more).await?;
                }
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Queued follow-up message saved, but maximum follow-up step extensions were reached. Run `/continue` to resume.".into(),
                });
                return Err(anyhow::anyhow!(
                    "step limit reached ({effective_max_steps}) with queued follow-up message saved"
                ));
            }
            metrics_guard.emit_now(true);
            return Ok(());
        }

        // Proactively spawn background compaction while tools execute on cloud endpoints if
        // context has crossed the soft background watermark. Local single-slot servers are skipped
        // so fast read/glob/grep batches don't collide with an in-flight background generation.
        let post_reply_used = recovery.last_reported_prompt_tokens.unwrap_or(est_now);
        if bg_compact_enabled
            && bg_compact.is_none()
            && step >= bg_compact_backoff_until_step
            && !crate::models::is_local_url(&cfg.endpoint.completions_url)
            && post_reply_used >= budget.background_compact_threshold()
            && let Some(plan) = context::plan_compaction_for_budget(
                chat,
                &system,
                &tools,
                &budget,
                Some(&calibrator),
                2,
            )
        {
            bg_compact = Some(spawn_bg_compaction(
                &client,
                &cfg.endpoint,
                chat,
                plan,
                &cfg.system_prompt,
                &tools,
                budget,
                cfg.hooks.clone(),
                secret_masker.clone(),
                stopped.clone(),
            ));
        }

        // Execute tool calls: contiguous runs of purely read-only calls execute concurrently via
        // `join_all` (preserving deterministic result order); mutating/approval calls execute
        // sequentially. Contiguous `edit`/`write` calls batch their `post-edit` hooks and
        // `post_edit_check` so project-wide checkers run ONCE per edit batch.
        let all_calls_invalid = reply.calls.iter().all(|c| {
            let known = tools.iter().any(|t| {
                t.pointer("/function/name").and_then(Value::as_str) == Some(c.name.as_str())
            }) || cfg.extra_tools.iter().any(|p| p.handles(&c.name));
            let args_ok = c.arguments.trim().is_empty()
                || crate::wire::parse_tool_args_object(&c.arguments).is_some();
            !known || !args_ok
        });
        if all_calls_invalid {
            recovery.invalid_tool_batches += 1;
        } else {
            recovery.invalid_tool_batches = 0;
        }
        let tool_batch_started = Instant::now();
        let mut pending_steers: Vec<Value> = Vec::new();
        let mut pending_edited_paths: Vec<String> = Vec::new();
        let mut pending_edited_by_tool: Vec<(String, Vec<String>)> = Vec::new();
        let mut idx = 0usize;
        let total_calls = reply.calls.len();

        while idx < total_calls {
            while let Ok(steer_msg) = steer_rx.try_recv() {
                pending_steers.push(steer_msg);
            }
            if !pending_steers.is_empty() {
                // Flush post-edit hooks / checks for any edits already applied before steering.
                let steer_diag = flush_pending_post_edit(
                    &cfg,
                    &mut pending_edited_paths,
                    &mut pending_edited_by_tool,
                    &stopped,
                )
                .await
                .concat();
                let skipped_count = total_calls - idx;
                let mut skipped_msgs: Vec<Value> = reply.calls[idx..]
                    .iter()
                    .enumerate()
                    .map(|(offset, skipped_call)| {
                        let content = if offset == 0 && !steer_diag.is_empty() {
                            format!("{SKIPPED_STEERED}{steer_diag}")
                        } else {
                            SKIPPED_STEERED.to_string()
                        };
                        json!({
                            "role": "tool",
                            "tool_call_id": skipped_call.id,
                            "content": content
                        })
                    })
                    .collect();
                for msg in &mut skipped_msgs {
                    secret_masker.mask_tool_message(msg);
                }
                append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, skipped_msgs)
                    .await?;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Applied mid-batch steer (skipped {skipped_count} queued tool call{}).",
                        if skipped_count == 1 { "" } else { "s" }
                    ),
                });
                break;
            }

            // Detect a contiguous run of >=2 purely read-only calls safe for concurrent `join_all`.
            if !*stopped.borrow()
                && !is_truncated_tool_call(&reply, &reply.calls[idx])
                && is_parallel_readonly_call(&reply.calls[idx], &cfg)
            {
                let mut run_end = idx + 1;
                while run_end < total_calls
                    && !is_truncated_tool_call(&reply, &reply.calls[run_end])
                    && is_parallel_readonly_call(&reply.calls[run_end], &cfg)
                {
                    run_end += 1;
                }
                if run_end - idx >= 2 {
                    let slice = &reply.calls[idx..run_end];
                    let chat_id = chat.id.clone();
                    let sub_sem = cfg
                        .subagents
                        .as_ref()
                        .map(|sub| Arc::new(tokio::sync::Semaphore::new(sub.max_concurrency().max(1))));
                    let futs = slice.iter().map(|call| {
                        let sink = sink.clone();
                        let chat_id = chat_id.clone();
                        let stopped = stopped.clone();
                        let cfg_ref = &cfg;
                        let sub_sem = sub_sem.clone();
                        let masker = secret_masker.clone();
                        async move {
                            let mut stopped = stopped;
                            let _permit = if call.name == "subagent"
                                && let Some(sem) = sub_sem
                            {
                                match acquire_owned_cancellable(sem, &mut stopped).await {
                                    Some(p) => Some(p),
                                    None => return (false, NOT_RUN.to_string()),
                                }
                            } else {
                                None
                            };
                            execute_readonly_call(
                                cfg_ref,
                                sink,
                                &chat_id,
                                call,
                                inline_cap,
                                stopped,
                                masker,
                            )
                            .await
                        }
                    });
                    let results = join_all(futs).await;
                    let mut batch_msgs = Vec::with_capacity(slice.len());
                    for (offset, (call, (executed, mut result))) in
                        slice.iter().zip(results).enumerate()
                    {
                        if executed
                            && !result.starts_with("Error:")
                            && call.name != "lsp"
                            && call.name != "subagent"
                        {
                            executed_explicit_tools.insert(call.name.clone());
                        }
                        let is_final = run_end == total_calls
                            && offset + 1 == slice.len()
                            && !*stopped.borrow()
                            && pending_steers.is_empty();
                        attach_tool_result_nudges(
                            &mut doom_guard,
                            sink.as_ref(),
                            &chat.id,
                            call,
                            &mut result,
                            executed,
                            is_final,
                            step,
                            effective_max_steps,
                            &mut soft_step_nudged,
                            &mut final_step_nudged,
                        );
                        metrics_guard.maybe_append_resource_meter(
                            cfg.resource_meter && is_final,
                            &mut result,
                            recovery.last_reported_prompt_tokens.unwrap_or(0),
                            budget.context_window,
                            reply.usage,
                        );
                        let mut tool_msg = crate::attachments::build_tool_message(&call.id, &result);
                        secret_masker.mask_tool_message(&mut tool_msg);
                        batch_msgs.push(tool_msg);
                    }
                    append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, batch_msgs)
                        .await?;
                    idx = run_end;
                    continue;
                }
            }

            // Detect a contiguous run of >=2 isolated sub-agent calls (including parallel `worktree`
            // implementations). Authorize each mutating call sequentially first so interactive
            // approval prompts never race, then execute all approved sub-agents concurrently.
            if !*stopped.borrow()
                && !is_truncated_tool_call(&reply, &reply.calls[idx])
                && is_parallel_isolated_subagent_call(&reply.calls[idx], &cfg)
                && let Some(sub) = &cfg.subagents
            {
                let mut run_end = idx + 1;
                while run_end < total_calls
                    && !is_truncated_tool_call(&reply, &reply.calls[run_end])
                    && is_parallel_isolated_subagent_call(&reply.calls[run_end], &cfg)
                {
                    run_end += 1;
                }
                if run_end - idx >= 2 {
                    let slice = &reply.calls[idx..run_end];
                    let mut auth_results: Vec<Result<(), String>> = Vec::with_capacity(slice.len());
                    let mut steered_skipped = 0usize;
                    for call in slice {
                        while let Ok(steer_msg) = steer_rx.try_recv() {
                            pending_steers.push(steer_msg);
                        }
                        if !pending_steers.is_empty() {
                            auth_results.push(Err(SKIPPED_STEERED.to_string()));
                            steered_skipped += 1;
                            continue;
                        }
                        if *stopped.borrow() {
                            auth_results.push(Err(NOT_RUN.to_string()));
                            continue;
                        }
                        if SubagentMode::from_args(&call.arguments).is_readonly() {
                            auth_results.push(Ok(()));
                        } else {
                            let needs_approval = cfg.approvals != ApprovalPolicy::Never;
                            let res = authorize_call(
                                sessions,
                                sink.as_ref(),
                                &cfg,
                                &chat.id,
                                call,
                                Some(needs_approval),
                                &mut stopped,
                            )
                            .await
                            .map(|_| ());
                            auth_results.push(res);
                        }
                    }
                    // Re-drain steering after the authorization loop so a steer that arrived while
                    // awaiting approval cancels already-authorized subagents before launching them.
                    while let Ok(steer_msg) = steer_rx.try_recv() {
                        pending_steers.push(steer_msg);
                    }
                    if !pending_steers.is_empty() {
                        for res in &mut auth_results {
                            if res.is_ok() {
                                *res = Err(SKIPPED_STEERED.to_string());
                                steered_skipped += 1;
                            }
                        }
                    }
                    if steered_skipped > 0 {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: format!(
                                "Applied mid-batch steer (skipped {steered_skipped} queued tool call{}).",
                                if steered_skipped == 1 { "" } else { "s" }
                            ),
                        });
                    }
                    let chat_id = chat.id.clone();
                    let sem = Arc::new(tokio::sync::Semaphore::new(sub.max_concurrency().max(1)));
                    let futs = slice.iter().zip(auth_results).map(|(call, auth)| {
                        let chat_id = chat_id.clone();
                        let stopped = stopped.clone();
                        let sub = sub.clone();
                        let sem = sem.clone();
                        let ws_main = cfg.workspace.main().to_path_buf();
                        let masker = secret_masker.clone();
                        let subagent_hooks = subagent_hooks(&cfg);
                        async move {
                            let mut stopped = stopped;
                            match auth {
                                Ok(()) => {
                                    let _permit = match acquire_owned_cancellable(sem, &mut stopped).await {
                                        Some(p) => p,
                                        None => return (false, NOT_RUN.to_string()),
                                    };
                                    if *stopped.borrow() {
                                        (false, NOT_RUN.to_string())
                                    } else {
                                        let raw = sub
                                            .run_with_hooks(
                                                chat_id,
                                                call.clone(),
                                                stopped,
                                                subagent_hooks,
                                            )
                                            .await;
                                        let out = mask_and_offload_tool_output(
                                            raw,
                                            call.id.clone(),
                                            inline_cap,
                                            ws_main,
                                            &masker,
                                        )
                                        .await;
                                        (true, out)
                                    }
                                }
                                Err(msg) => (false, msg),
                            }
                        }
                    });
                    let results = join_all(futs).await;
                    let mut batch_msgs = Vec::with_capacity(slice.len());
                    for (offset, (call, (executed, mut result))) in
                        slice.iter().zip(results).enumerate()
                    {
                        if executed
                            && !result.starts_with("Error:")
                            && call.name != "lsp"
                            && call.name != "subagent"
                        {
                            executed_explicit_tools.insert(call.name.clone());
                        }
                        let is_final = run_end == total_calls
                            && offset + 1 == slice.len()
                            && !*stopped.borrow()
                            && pending_steers.is_empty();
                        attach_tool_result_nudges(
                            &mut doom_guard,
                            sink.as_ref(),
                            &chat.id,
                            call,
                            &mut result,
                            executed,
                            is_final,
                            step,
                            effective_max_steps,
                            &mut soft_step_nudged,
                            &mut final_step_nudged,
                        );
                        metrics_guard.maybe_append_resource_meter(
                            cfg.resource_meter && is_final,
                            &mut result,
                            recovery.last_reported_prompt_tokens.unwrap_or(0),
                            budget.context_window,
                            reply.usage,
                        );
                        let mut tool_msg = crate::attachments::build_tool_message(&call.id, &result);
                        secret_masker.mask_tool_message(&mut tool_msg);
                        batch_msgs.push(tool_msg);
                    }
                    append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, batch_msgs)
                        .await?;
                    idx = run_end;
                    continue;
                }
            }

            let call = &reply.calls[idx];
            let call_path = extract_tool_path(&call.arguments);
            let is_lsp_mutating =
                call.name == "lsp" && crate::lsp::is_lsp_mutating_args(&call.arguments);
            let is_apply_patch_mutating = call.name == "apply_patch"
                && !crate::wire::parse_tool_args_object(&call.arguments)
                    .and_then(|v| v.get("dry_run").and_then(Value::as_bool))
                    .unwrap_or(false);
            let is_edit_call = matches!(call.name.as_str(), "write" | "edit");
            let next_is_edit = reply
                .calls
                .get(idx + 1)
                .is_some_and(|c| matches!(c.name.as_str(), "write" | "edit"));
            let make_output_emitter = || {
                StreamingOutputEmitter::new(
                    sink.clone(),
                    chat.id.clone(),
                    call.id.clone(),
                    &secret_masker,
                )
            };

            let mut executed = false;
            let mut is_extra_tool_mutating = false;
            let mut result = if *stopped.borrow() {
                NOT_RUN.to_string()
            } else if is_truncated_tool_call(&reply, call) {
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!(
                        "Truncated `{}` arguments (token limit); asking model to retry with a smaller call.",
                        call.name
                    ),
                });
                format!(
                    "Error: Your `{}` tool call arguments were truncated at the output/context token limit and could not be parsed. Retry with a smaller edit or shorter arguments.",
                    call.name
                )
            } else if let Some(refusal) = plan_mode_call_refusal(call, &cfg) {
                refusal
            } else if let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PreTool)
                && let Some(hook_short_circuit) = match hooks
                    .run_pre_tool_with_args(
                        &call.name,
                        call_path.as_deref(),
                        Some(&call.arguments),
                        stopped.clone(),
                    )
                    .await
                {
                    PreToolHookOutcome::Allow => None,
                    PreToolHookOutcome::Cancelled => Some(NOT_RUN.to_string()),
                    PreToolHookOutcome::Block { reason } => {
                        let masked_reason = secret_masker.mask(&reason);
                        sink.emit(HarnessEvent::Notice {
                            chat: chat.id.clone(),
                            text: format!("Hook blocked `{}`: {masked_reason}", call.name),
                        });
                        Some(format!("Error: Blocked by hook ({masked_reason})"))
                    }
                }
            {
                hook_short_circuit
            } else if call.name == "tasks"
                && !cfg.minimal_context
                && !cfg.non_interactive
                && cfg.tasks_enabled
            {
                executed = true;
                super::run_tasks_tool(chat, &call.arguments, sink.as_ref())
            } else if call.name == "ask_user"
                && cfg.ask_user
                && !cfg.minimal_context
                && !cfg.non_interactive
            {
                executed = true;
                match super::parse_ask_user_questions(&call.arguments) {
                    Ok(questions) => {
                        if !*stopped.borrow() {
                            notify_needs_input_question(&cfg, &chat.id, &questions);
                        }
                        sessions
                            .wait_user_question(sink.as_ref(), &chat.id, questions, &mut stopped)
                            .await
                    }
                    Err(msg) => msg,
                }
            } else if call.name == "subagent"
                && cfg.subagents.is_some()
                && let Some(raw_patch) = extract_subagent_apply_patch_path(&call.arguments)
            {
                let dry_run = crate::wire::parse_tool_args_object(&call.arguments)
                    .and_then(|v| v.get("dry_run").and_then(Value::as_bool))
                    .unwrap_or(false);
                if dry_run {
                    executed = true;
                    let (returned_cfg, out) = check_subagent_worktree_patch(
                        cfg,
                        chat,
                        &raw_patch,
                    )
                    .await?;
                    cfg = returned_cfg;
                    out
                } else if !cfg.workspace.allows_edits() {
                    "Error: applying worktree patches is disabled in read-only / Plan mode.".into()
                } else {
                    let needs_approval = cfg.approvals == ApprovalPolicy::Everything;
                    match authorize_call(
                        sessions,
                        sink.as_ref(),
                        &cfg,
                        &chat.id,
                        call,
                        Some(needs_approval),
                        &mut stopped,
                    )
                    .await
                    {
                        Ok(_) => {
                            executed = true;
                            let (returned_cfg, out) =
                                apply_subagent_worktree_patch(cfg, chat, &raw_patch, stopped.clone())
                                    .await?;
                            cfg = returned_cfg;
                            out
                        }
                        Err(msg) => msg,
                    }
                }
            } else if call.name == "subagent"
                && let Some(sub) = &cfg.subagents
            {
                let needs_approval = !SubagentMode::from_args(&call.arguments).is_readonly()
                    && cfg.approvals != ApprovalPolicy::Never;
                match authorize_call(
                    sessions,
                    sink.as_ref(),
                    &cfg,
                    &chat.id,
                    call,
                    Some(needs_approval),
                    &mut stopped,
                )
                .await
                {
                    Ok(_) => {
                        executed = true;
                        let raw = sub
                            .run_with_hooks(
                                chat.id.clone(),
                                call.clone(),
                                stopped.clone(),
                                subagent_hooks(&cfg),
                            )
                            .await;
                        mask_and_offload_tool_output(
                            raw,
                            call.id.clone(),
                            call_exec_inline_cap(&cfg, call, inline_cap),
                            cfg.workspace.main().to_path_buf(),
                            &secret_masker,
                        )
                        .await
                    }
                    Err(msg) => msg,
                }
            } else if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
                is_extra_tool_mutating = provider.replay_policy_for_args(&call.name, &call.arguments)
                    == ReplayPolicy::Unsafe;
                match authorize_call(
                    sessions,
                    sink.as_ref(),
                    &cfg,
                    &chat.id,
                    call,
                    Some(provider.needs_approval_for_args(&call.name, &call.arguments, cfg.approvals)),
                    &mut stopped,
                )
                .await
                {
                    Ok(origin) => {
                        executed = true;
                        let emitter = make_output_emitter();
                        let raw = run_extra_tool_with_grace(
                            provider.run_with_origin(
                                &call.name,
                                &call.arguments,
                                origin,
                                stopped.clone(),
                                Some(emitter.callback()),
                            ),
                            &mut stopped,
                        )
                        .await;
                        drop(emitter);
                        mask_and_offload_tool_output(
                            raw,
                            call.id.clone(),
                            call_exec_inline_cap(&cfg, call, inline_cap),
                            cfg.workspace.main().to_path_buf(),
                            &secret_masker,
                        )
                        .await
                    }
                    Err(msg) => msg,
                }
            } else if !crate::tools::Workspace::is_builtin_tool_name(&call.name)
                && !offered_tool_names(&tools).contains(&call.name.as_str())
            {
                let offered = offered_tool_names(&tools);
                format!(
                    "Error: {}",
                    crate::wire::unknown_tool_message(&call.name, &offered)
                )
            } else {
                match authorize_call(
                    sessions,
                    sink.as_ref(),
                    &cfg,
                    &chat.id,
                    call,
                    None,
                    &mut stopped,
                )
                .await
                {
                    Ok(_) => {
                        executed = true;
                        let emitter = make_output_emitter();
                        let mut out = cfg
                            .workspace
                            .run_streaming_for_call_masked(
                                &call.id,
                                &call.name,
                                &call.arguments,
                                Some(call_exec_inline_cap(&cfg, call, inline_cap)),
                                is_edit_call,
                                stopped.clone(),
                                Some(emitter.callback()),
                                Some(&secret_masker),
                            )
                            .await;
                        drop(emitter);

                        // One-shot "Retry outside sandbox" approval when OS sandbox restrictions
                        // blocked a `bash` command in an interactive session. Never inherits
                        // `ApprovalPolicy::Never`, session auto-allow, or prefix allowlists.
                        let sandbox_denied = call.name == "bash"
                            && cfg.workspace.take_sandbox_denied_for_call(&call.id);
                        if sandbox_denied
                            && !cfg.non_interactive
                            && !*stopped.borrow()
                            && cfg.workspace.is_bash_sandboxed()
                            && cfg.workspace.can_retry_bash_unsandboxed()
                        {
                            let cmd = crate::approval::extract_bash_command(&call.arguments);
                            let is_bg_ctrl = crate::wire::parse_tool_args_object(&call.arguments)
                                .and_then(|v| v["bg"].as_str().map(str::trim).map(str::to_string))
                                .is_some_and(|s| !s.is_empty());
                            let default_bash_cwd_owned = cfg
                                .workspace
                                .persistent_shell_cwd()
                                .and_then(|p| relative_persisted_bash_cwd(&p, cfg.workspace.main()));
                            let is_denied = matches!(
                                cfg.approval_rules.evaluate_with_default_cwd(
                                    "bash",
                                    &call.arguments,
                                    ApprovalPolicy::Commands,
                                    None,
                                    &[],
                                    &[],
                                    false,
                                    default_bash_cwd_owned.as_deref(),
                                ),
                                ApprovalDecision::Deny { .. }
                            );
                            if !is_bg_ctrl && !cmd.trim().is_empty() && !is_denied {
                                let retry_call = ToolCall {
                                    id: format!("{}:unsandboxed", call.id),
                                    name: crate::SANDBOX_RETRY_TOOL_NAME.to_string(),
                                    arguments: call.arguments.clone(),
                                };
                                if !*stopped.borrow() {
                                    notify_needs_input_approval(&cfg, &chat.id, &retry_call);
                                }
                                if sessions
                                    .wait_approval(sink.as_ref(), &chat.id, &retry_call, &mut stopped)
                                    .await
                                {
                                    let retry_emitter = make_output_emitter();
                                    out = cfg
                                        .workspace
                                        .run_bash_unsandboxed_for_call_masked(
                                            &call.id,
                                            &call.arguments,
                                            Some(call_exec_inline_cap(&cfg, call, inline_cap)),
                                            stopped.clone(),
                                            Some(retry_emitter.callback()),
                                            Some(&secret_masker),
                                        )
                                        .await;
                                    drop(retry_emitter);
                                }
                            }
                        }
                        out
                    }
                    Err(msg) => msg,
                }
            };

            // Always consume recorded multi-file LSP / apply_patch edit paths for this call so
            // entries never linger in `Workspace::lsp_edit_paths` when `PostEdit` hooks are disabled.
            let multi_edit_touched_paths = if is_lsp_mutating || is_apply_patch_mutating {
                cfg.workspace.take_lsp_edit_paths_for_call(&call.id)
            } else {
                Vec::new()
            };

            // Run `post-edit` hooks for mutating `lsp` / `apply_patch` calls. Multi-file
            // `post_edit_check` / LSP diagnostics already ran inside `Workspace` over every file
            // touched by the batch.
            if executed
                && (is_lsp_mutating || is_apply_patch_mutating)
                && !result.starts_with("Error:")
                && !*stopped.borrow()
                && let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PostEdit)
            {
                let hook_paths: Vec<String> = if !multi_edit_touched_paths.is_empty() {
                    multi_edit_touched_paths
                } else {
                    call_path.iter().cloned().collect()
                };
                if let Some(diag) = hooks
                    .run_post_edit(&call.name, &hook_paths, stopped.clone())
                    .await
                {
                    crate::attachments::append_tool_result_note(&mut result, &diag);
                }
                if !hook_paths.is_empty() {
                    cfg.workspace
                        .refresh_tracked_paths_async(&hook_paths)
                        .await;
                }
            }

            if executed && call.name == "bash" {
                // `result` is still the raw tool output here (PostTool hooks run later).
                last_bash_failed = result.starts_with("Error:")
                    || crate::tools::bash_output_has_failure_footer(&result);
                if let Some(cmd) = parse_tool_args_repaired(&call.arguments)
                    .and_then(|v| v.get("command").and_then(Value::as_str).map(str::to_string))
                {
                    bash_commands_run.push(cmd);
                }
            }
            if executed && !result.starts_with("Error:") {
                let is_subagent_apply_patch_mutating = call.name == "subagent"
                    && extract_subagent_apply_patch_path(&call.arguments).is_some()
                    && !crate::wire::parse_tool_args_object(&call.arguments)
                        .and_then(|v| v.get("dry_run").and_then(Value::as_bool))
                        .unwrap_or(false);
                let is_mutating_builtin = is_edit_call
                    || is_lsp_mutating
                    || is_apply_patch_mutating
                    || call.name == "bash"
                    || is_subagent_apply_patch_mutating;
                if is_mutating_builtin || is_extra_tool_mutating {
                    executed_mutating_tools.insert(call.name.clone());
                }
                if matches!(call.name.as_str(), "write" | "edit" | "apply_patch")
                    || is_lsp_mutating
                    || is_subagent_apply_patch_mutating
                {
                    mutated_since_last_bash = true;
                } else if call.name == "bash" {
                    mutated_since_last_bash = false;
                }
                // Record non-hybrid tools (all custom `[[tools]]`, `mcp__*`, and non-hybrid
                // builtins) so user-configured `stop` hooks naming them fire, while read-only
                // `lsp`/`subagent` never trip built-in `done_check` and read-only turns never
                // trip `tools = ["*"]`.
                if call.name != "lsp" && call.name != "subagent" {
                    executed_explicit_tools.insert(call.name.clone());
                }
            }

            // Track successful edits in this contiguous run so post-edit hooks and `post_edit_check`
            // execute once when the edit batch completes.
            if executed && is_edit_call && !result.starts_with("Error:") {
                let p = call_path.clone().unwrap_or_default();
                if !pending_edited_paths.contains(&p) {
                    pending_edited_paths.push(p.clone());
                }
                if let Some((_, tool_paths)) = pending_edited_by_tool
                    .iter_mut()
                    .find(|(name, _)| name == &call.name)
                {
                    if !tool_paths.contains(&p) {
                        tool_paths.push(p);
                    }
                } else {
                    pending_edited_by_tool.push((call.name.clone(), vec![p]));
                }
            }

            if !next_is_edit && !pending_edited_paths.is_empty() && !*stopped.borrow() {
                for diag in flush_pending_post_edit(
                    &cfg,
                    &mut pending_edited_paths,
                    &mut pending_edited_by_tool,
                    &stopped,
                )
                .await
                {
                    crate::attachments::append_tool_result_note(&mut result, &diag);
                }
            }

            let mut pre_post_tool_result: Option<String> = None;
            // Rewrite (redaction) hooks must run even when the turn was already stopped: the
            // tool result is still persisted and replayed to the model on the next turn.
            let needs_rewrite = executed
                && cfg
                    .hooks
                    .as_ref()
                    .is_some_and(|h| h.has_rewrite_for_tool(&call.name));
            if executed
                && (!*stopped.borrow() || needs_rewrite)
                && let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PostTool)
            {
                let outcome = if needs_rewrite {
                    // Once stopped, run with a fresh (never-cancelled) channel so the bounded
                    // hook timeout, not the stop, decides; mid-hook stops still fail closed.
                    let hook_cancel = if *stopped.borrow() {
                        watch::channel(false).1
                    } else {
                        stopped.clone()
                    };
                    hooks
                        .run_post_tool_with_output(
                            &call.name,
                            call_path.as_deref(),
                            Some(&call.arguments),
                            crate::attachments::tool_result_text(&result),
                            hook_cancel,
                        )
                        .await
                } else {
                    crate::hooks::PostToolHookResult {
                        rewritten: None,
                        notes: hooks
                            .run_post_tool_with_args(
                                &call.name,
                                call_path.as_deref(),
                                Some(&call.arguments),
                                stopped.clone(),
                            )
                            .await,
                    }
                };
                if outcome.rewritten.is_some() || outcome.notes.is_some() {
                    // Preserve the raw pre-hook tool output for `DoomLoopGuard` so multi-line
                    // `PostTool` diagnostics never push a failing `bash` exit footer out of the
                    // tail window inspected by `bash_output_has_failure_footer`.
                    pre_post_tool_result = Some(result.clone());
                }
                if let Some(rewritten) = &outcome.rewritten {
                    crate::attachments::replace_tool_result_text(&mut result, rewritten);
                }
                if needs_rewrite {
                    // The tool ran with offloading deferred; offload only the redacted text.
                    result = crate::tools::offload_tool_output_after_rewrite(
                        result,
                        &call.id,
                        &call.name,
                        inline_cap,
                        Some(cfg.workspace.main().to_path_buf()),
                    )
                    .await;
                }
                if let Some(diag) = &outcome.notes {
                    crate::attachments::append_tool_result_note(&mut result, diag);
                }
            }

            let is_final = idx + 1 == total_calls && !*stopped.borrow() && pending_steers.is_empty();
            attach_tool_result_nudges_with_raw(
                &mut doom_guard,
                sink.as_ref(),
                &chat.id,
                call,
                &mut result,
                pre_post_tool_result.as_deref(),
                executed,
                is_final,
                step,
                effective_max_steps,
                &mut soft_step_nudged,
                &mut final_step_nudged,
            );
            metrics_guard.maybe_append_resource_meter(
                cfg.resource_meter && is_final,
                &mut result,
                recovery.last_reported_prompt_tokens.unwrap_or(0),
                budget.context_window,
                reply.usage,
            );

            let mut tool_msg = crate::attachments::build_tool_message(&call.id, &result);
            secret_masker.mask_tool_message(&mut tool_msg);
            append_and_save(
                sessions,
                sink.as_ref(),
                &cfg.store,
                chat,
                tool_msg,
            )
            .await?;
            idx += 1;
        }

        // Every call in the batch now has a persisted result; the pre-edit fingerprints are only
        // needed for calls interrupted mid-flight (persisted with the next save).
        chat.pending_edits.clear();

        // Drain any steering messages that arrived while the final tool call / batch was running
        // so the doom-loop circuit breaker respects late user redirection instead of stopping.
        while let Ok(steer_msg) = steer_rx.try_recv() {
            pending_steers.push(steer_msg);
        }

        // Persist any mid-batch steering messages immediately after the tool results.
        let steer_count = pending_steers.len();
        let had_steers = steer_count > 0;
        if had_steers {
            recovery.reset_on_user_input(wire, &mut doom_guard);
            append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, pending_steers)
                .await?;
            if next_step >= effective_max_steps && !*stopped.borrow() {
                if follow_up_extensions < MAX_FOLLOW_UP_STEP_EXTENSIONS {
                    effective_max_steps = effective_max_steps.saturating_add(1);
                    follow_up_extensions += 1;
                    final_step_nudged = false;
                } else {
                    saved_unacted_steers += steer_count;
                }
            }
        }
        let batch_ms = tool_batch_started.elapsed().as_millis() as u64;
        metrics_guard.tool_ms += batch_ms;
        tracing::debug!(
            chat = %chat.id,
            phase = "tool_batch",
            step,
            tool_calls = total_calls,
            tool_ms = batch_ms,
            "completed tool batch"
        );
        // Circuit-breaker: if the model ignored repeated doom-loop nudges (or kept emitting invalid
        // tool calls) with no user steering, pause cleanly so the user can redirect instead of
        // burning all remaining steps. First give the model ONE tools-off round to summarize; the
        // canned stop message is the fallback if that round fails.
        let doom_tripped = doom_guard.total_nudges() >= DoomLoopGuard::CIRCUIT_BREAKER_NUDGES;
        let invalid_tripped = recovery.invalid_tool_batches >= MAX_INVALID_TOOL_BATCHES;
        if !had_steers && !*stopped.borrow() && (doom_tripped || invalid_tripped) {
            let (notice, canned) = if doom_tripped {
                (
                    format!(
                        "Paused turn after {} repeated doom-loop detections — reply with guidance to continue.",
                        doom_guard.total_nudges()
                    ),
                    format!(
                        "Stopped automatically after repeated tool-call loops ({} nudges). Please provide guidance or clarify the next step.",
                        doom_guard.total_nudges()
                    ),
                )
            } else {
                (
                    format!(
                        "Paused turn after {} consecutive batches of invalid tool calls — reply with guidance to continue.",
                        recovery.invalid_tool_batches
                    ),
                    format!(
                        "Stopped automatically after {} consecutive batches of invalid tool calls. Please provide guidance or clarify the next step.",
                        recovery.invalid_tool_batches
                    ),
                )
            };
            if !loop_breaker_used {
                loop_breaker_used = true;
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: "Tool calls are looping; asking the model to summarize with tools disabled…"
                        .to_string(),
                });
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "user", "content": LOOP_BREAKER_SUMMARY_PROMPT }),
                )
                .await?;
                if wire == crate::WireProtocol::OpenAiCompletions {
                    recovery.last_reported_prompt_tokens = None;
                }
                if next_step >= effective_max_steps {
                    effective_max_steps = effective_max_steps.saturating_add(1);
                }
                loop_breaker_pending = Some(canned);
                continue;
            }
            sink.emit(HarnessEvent::Notice {
                chat: chat.id.clone(),
                text: notice,
            });
            append_and_save(
                sessions,
                sink.as_ref(),
                &cfg.store,
                chat,
                json!({ "role": "assistant", "content": canned }),
            )
            .await?;
            drain_and_close_pending(
                sessions,
                sink.as_ref(),
                &cfg.store,
                chat,
                &mut steer_rx,
                &mut follow_up_rx,
            )
            .await;
            metrics_guard.emit_now(true);
            return Ok(());
        }
    }

    // If the user stopped the agent during the final allowed step's tool batch, exit cleanly
    // instead of reporting a spurious step-limit error.
    if *stopped.borrow() {
        drain_and_close_pending(
            sessions,
            sink.as_ref(),
            &cfg.store,
            chat,
            &mut steer_rx,
            &mut follow_up_rx,
        )
        .await;
        metrics_guard.emit_now(false);
        return Ok(());
    }

    // Atomically drain and close steer/follow-up channels before exiting on step-limit exhaustion
    // so any accepted follow-up message is persisted to the chat instead of silently dropped.
    let mut saved_queued = saved_unacted_steers;
    loop {
        let more = sessions.try_finish_or_drain(&chat.id, &mut steer_rx, &mut follow_up_rx);
        if more.is_empty() {
            break;
        }
        saved_queued += more.len();
        append_batch_and_save(sessions, sink.as_ref(), &cfg.store, chat, more).await?;
    }

    metrics_guard.emit_now(false);

    if saved_queued > 0 {
        sink.emit(HarnessEvent::Notice {
            chat: chat.id.clone(),
            text: format!(
                "Saved {saved_queued} queued message{}, but the step limit ({effective_max_steps}) was reached. Run `/continue` to resume.",
                if saved_queued == 1 { "" } else { "s" }
            ),
        });
        bail!(
            "The agent took {} steps without finishing (queued messages were saved); send a message or `/continue` to resume.",
            effective_max_steps
        )
    }

    bail!(
        "The agent took {} steps without finishing; send a message to let it continue.",
        effective_max_steps
    )
}

/// Computes an optional one-shot step-budget wrap-up note appended to the trailing tool result
/// of a step so earlier messages remain byte-for-byte stable for KV-cache prefix reuse while
/// steering the model to converge cleanly before hitting `effective_max_steps`.
///
/// - **Soft wrap-up warning** (`effective_max_steps >= 6`, when remaining steps reach
///   `(effective_max_steps / 6).clamp(2, 5)`): tells the model to stop adding extra tests or
///   refactors, finish any open fix, verify once, and summarize.
/// - **Final-step warning** (`effective_max_steps >= 4`, when `remaining == 1`): tells the model
///   the next step is its last so it should return a concise status summary (what is done,
///   verification status, and what remains) without calling more tools, letting the user choose
///   whether to continue.
pub(super) fn main_step_budget_note(
    step: usize,
    effective_max_steps: usize,
    soft_nudged: &mut bool,
    final_nudged: &mut bool,
) -> Option<(String, String)> {
    let completed_steps = step.saturating_add(1);
    let remaining = effective_max_steps.saturating_sub(completed_steps);
    if remaining == 0 {
        return None;
    }
    if remaining == 1 && effective_max_steps >= 4 && !*final_nudged {
        *final_nudged = true;
        *soft_nudged = true;
        let note = format!(
            "\n\n[Step budget: final step ({completed_steps}/{effective_max_steps} used, 1 step remaining) — do NOT call more tools; return a concise summary of what is completed, verification results, and any remaining work so the user can choose whether to continue.]"
        );
        let notice = format!(
            "Step budget: final step ({completed_steps}/{effective_max_steps}) — asking model to summarize so you can choose whether to continue."
        );
        return Some((note, notice));
    }
    let soft_threshold = (effective_max_steps / 6).clamp(2, 5);
    if effective_max_steps >= 6 && remaining <= soft_threshold && !*soft_nudged {
        *soft_nudged = true;
        let note = format!(
            "\n\n[Step budget: step {completed_steps}/{effective_max_steps} ({remaining} steps remaining) — wrap up soon: stop adding extra tests or refactors, finish any remaining fix, run final verification once, and summarize.]"
        );
        let notice = format!(
            "Step budget: {remaining} steps remaining ({completed_steps}/{effective_max_steps}); nudged model to wrap up."
        );
        return Some((note, notice));
    }
    None
}

/// Applies doom-loop detection (when `executed` is true) and (on the final tool call of a step)
/// step-budget wrap-up nudges to a completed tool result, emitting corresponding UI notices.
#[allow(clippy::too_many_arguments)]
fn attach_tool_result_nudges(
    doom_guard: &mut DoomLoopGuard,
    sink: &dyn EventSink,
    chat_id: &str,
    call: &ToolCall,
    result: &mut String,
    executed: bool,
    is_final_call_of_step: bool,
    step: usize,
    effective_max_steps: usize,
    soft_step_nudged: &mut bool,
    final_step_nudged: &mut bool,
) {
    attach_tool_result_nudges_with_raw(
        doom_guard,
        sink,
        chat_id,
        call,
        result,
        None,
        executed,
        is_final_call_of_step,
        step,
        effective_max_steps,
        soft_step_nudged,
        final_step_nudged,
    );
}

#[allow(clippy::too_many_arguments)]
fn attach_tool_result_nudges_with_raw(
    doom_guard: &mut DoomLoopGuard,
    sink: &dyn EventSink,
    chat_id: &str,
    call: &ToolCall,
    result: &mut String,
    raw_for_doom: Option<&str>,
    executed: bool,
    is_final_call_of_step: bool,
    step: usize,
    effective_max_steps: usize,
    soft_step_nudged: &mut bool,
    final_step_nudged: &mut bool,
) {
    if executed
        && let Some(nudge) =
            doom_guard.record(&call.name, &call.arguments, raw_for_doom.unwrap_or(result))
    {
        crate::attachments::append_tool_result_note(result, &format!("\n\n{nudge}"));
        sink.emit(HarnessEvent::Notice {
            chat: chat_id.to_string(),
            text: format!("Doom-loop guard nudged model after repeated `{}` calls.", call.name),
        });
    }
    if is_final_call_of_step
        && let Some((note, notice)) = main_step_budget_note(
            step,
            effective_max_steps,
            soft_step_nudged,
            final_step_nudged,
        )
    {
        crate::attachments::append_tool_result_note(result, &note);
        sink.emit(HarnessEvent::Notice {
            chat: chat_id.to_string(),
            text: notice,
        });
    }
}

fn format_compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{:.2}M", tokens as f64 / 1_000_000.0)
    } else if tokens >= 10_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else if tokens >= 1_000 {
        if tokens.is_multiple_of(1_000) {
            format!("{}k", tokens / 1_000)
        } else {
            format!("{:.1}k", tokens as f64 / 1_000.0)
        }
    } else {
        tokens.to_string()
    }
}

/// Formats a compact, append-only resource meter footer for the final tool result of a step
/// (never mutating earlier messages, preserving KV-cache prefix byte-identity).
pub(crate) fn format_resource_meter(
    used_tokens: u64,
    context_window: u64,
    step_prompt_tokens: u64,
    step_cached_tokens: u64,
    elapsed: Duration,
    cost_usd: Option<f64>,
) -> Option<String> {
    if used_tokens == 0 || context_window == 0 {
        return None;
    }
    let pct = ((used_tokens as f64 / context_window as f64) * 100.0).round() as u64;
    let mut parts = vec![format!(
        "ctx: {}/{} ({pct}%)",
        format_compact_tokens(used_tokens),
        format_compact_tokens(context_window),
    )];
    if step_prompt_tokens > 0 && step_cached_tokens > 0 {
        let cache_pct = ((step_cached_tokens.min(step_prompt_tokens) as f64
            / step_prompt_tokens as f64)
            * 100.0)
            .round() as u64;
        parts.push(format!("cache: {cache_pct}%"));
    }
    let secs = elapsed.as_secs();
    if secs >= 60 {
        parts.push(format!("{}m{:02}s", secs / 60, secs % 60));
    } else {
        parts.push(format!("{secs}s"));
    }
    if let Some(cost) = cost_usd
        && cost >= 0.005
    {
        parts.push(format!("${cost:.2}"));
    }
    Some(format!("\n[{}]", parts.join(" · ")))
}

/// Incrementally tracks seen `tool_call_id`s across a turn so uniqueness checks stay O(delta)
/// instead of rescanning the full transcript on every step.
#[derive(Default)]
pub(crate) struct SeenCallIds {
    ids: std::collections::HashSet<String>,
    scanned_len: usize,
}

impl SeenCallIds {
    pub(crate) fn ensure_unique(&mut self, messages: &[Value], calls: &mut [ToolCall]) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static TURN_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

        if messages.len() < self.scanned_len {
            self.ids.clear();
            self.scanned_len = 0;
        }
        for msg in &messages[self.scanned_len..] {
            if let Some(id) = msg["tool_call_id"].as_str().filter(|s| !s.is_empty()) {
                self.ids.insert(id.to_string());
            }
            if let Some(arr) = msg["tool_calls"].as_array() {
                for c in arr {
                    if let Some(id) = c["id"].as_str().filter(|s| !s.is_empty()) {
                        self.ids.insert(id.to_string());
                    }
                }
            }
        }
        self.scanned_len = messages.len();
        for call in calls.iter_mut() {
            if call.id.is_empty() || !self.ids.insert(call.id.clone()) {
                loop {
                    let seq = TURN_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
                    let candidate = format!("call_u{seq}");
                    if self.ids.insert(candidate.clone()) {
                        call.id = candidate;
                        break;
                    }
                }
            }
        }
    }
}

async fn wait_until_stopped(stopped: &mut watch::Receiver<bool>) {
    if *stopped.borrow() {
        return;
    }
    while stopped.changed().await.is_ok() {
        if *stopped.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await;
}

async fn acquire_owned_cancellable(
    sem: Arc<tokio::sync::Semaphore>,
    stopped: &mut watch::Receiver<bool>,
) -> Option<tokio::sync::OwnedSemaphorePermit> {
    if *stopped.borrow() {
        return None;
    }
    tokio::select! {
        biased;
        _ = wait_until_stopped(stopped) => None,
        permit = sem.acquire_owned() => permit.ok(),
    }
}

async fn run_extra_tool_with_grace<F>(tool_fut: F, stopped: &mut watch::Receiver<bool>) -> String
where
    F: std::future::Future<Output = String>,
{
    if *stopped.borrow() {
        return NOT_RUN.to_string();
    }
    tokio::pin!(tool_fut);
    tokio::select! {
        biased;
        _ = wait_until_stopped(stopped) => {
            // Give cooperative providers a short teardown window before dropping the future.
            match tokio::time::timeout(Duration::from_secs(3), &mut tool_fut).await {
                Ok(out) => out,
                Err(_) => NOT_RUN.to_string(),
            }
        }
        out = &mut tool_fut => out,
    }
}

fn build_cut_thought_recovery_prompt(reasoning: &str) -> String {
    let trimmed = reasoning.trim();
    if trimmed.is_empty() {
        return CONTINUE_CUT_THOUGHT.to_string();
    }
    const MAX_EXCERPT_CHARS: usize = 600;
    let total_chars = trimmed.chars().count();
    let excerpt: String = if total_chars <= MAX_EXCERPT_CHARS {
        trimmed.to_string()
    } else {
        let tail: String = trimmed
            .chars()
            .skip(total_chars.saturating_sub(MAX_EXCERPT_CHARS))
            .collect();
        format!("…{tail}")
    };
    format!("[Previous reasoning ended here before reaching a final answer]\n{excerpt}\n\n{CONTINUE_CUT_THOUGHT}")
}

pub(super) fn replay_policy_for_tool_call(call: &ToolCall, cfg: &TurnConfig) -> ReplayPolicy {
    if call.name == "subagent" {
        return if cfg.subagents.is_some() {
            crate::tools::replay_policy_for_args(&call.name, &call.arguments)
        } else {
            ReplayPolicy::Unsafe
        };
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        return provider.replay_policy_for_args(&call.name, &call.arguments);
    }
    // Only built-in workspace/engine tools available in the current session may replay here;
    // disabled optional providers (`web_fetch`, `web_search`, `mcp_*`) and unavailable `lsp`
    // must settle as interrupted receipts instead of replaying into an unknown-tool error.
    match call.name.as_str() {
        "read" | "glob" | "grep" | "tasks" => {
            crate::tools::replay_policy_for_args(&call.name, &call.arguments)
        }
        "lsp" if cfg.workspace.has_lsp() => {
            crate::tools::replay_policy_for_args(&call.name, &call.arguments)
        }
        _ => ReplayPolicy::Unsafe,
    }
}

fn tool_call_needs_approval(call: &ToolCall, cfg: &TurnConfig) -> bool {
    if call.name == "subagent" && cfg.subagents.is_some() {
        if extract_subagent_apply_patch_path(&call.arguments).is_some() {
            let dry_run = crate::wire::parse_tool_args_object(&call.arguments)
                .and_then(|v| v.get("dry_run").and_then(Value::as_bool))
                .unwrap_or(false);
            if dry_run {
                return false;
            }
            return cfg.approvals == ApprovalPolicy::Everything;
        }
        return !SubagentMode::from_args(&call.arguments).is_readonly()
            && cfg.approvals != ApprovalPolicy::Never;
    }
    if call.name == "lsp" && crate::lsp::is_lsp_mutating_args(&call.arguments) {
        return cfg.approvals == ApprovalPolicy::Everything;
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        return provider.needs_approval_for_args(&call.name, &call.arguments, cfg.approvals);
    }
    cfg.approvals.asks(&call.name)
}

fn extract_tool_path(raw_args: &str) -> Option<String> {
    parse_tool_args_repaired(raw_args)
        .and_then(|v| v.get("path").and_then(Value::as_str).map(str::to_string))
}

fn relative_persisted_bash_cwd(
    persisted: &std::path::Path,
    workspace_root: &std::path::Path,
) -> Option<String> {
    if let Some(rel) = crate::path_rules::strip_prefix_posix_fs(persisted, workspace_root) {
        return (!rel.is_empty()).then(|| rel.into_owned());
    }
    if let Ok(canon_root) = std::fs::canonicalize(workspace_root)
        && let Some(rel) = crate::path_rules::strip_prefix_posix_fs(persisted, &canon_root)
    {
        return (!rel.is_empty()).then(|| rel.into_owned());
    }
    Some(persisted.to_string_lossy().into_owned())
}

/// Hooks handed to model-spawned sub-agents: the parent's full runner, so `post-tool` rewrite
/// (redaction) hooks apply to the child's tool results and `subagent-stop` fires when it ends.
pub(super) fn subagent_hooks(cfg: &TurnConfig) -> Option<crate::hooks::HookRunner> {
    cfg.hooks.clone().filter(|h| !h.is_empty())
}

/// Max bytes of tool arguments embedded in `needs-input` hook context.
const NEEDS_INPUT_ARGS_BYTES: usize = 4 * 1024;

/// Fires detached `needs-input` hooks for a pending tool approval (never delays the prompt).
fn notify_needs_input_approval(cfg: &TurnConfig, chat_id: &str, call: &ToolCall) {
    let Some(hooks) = cfg
        .hooks
        .as_ref()
        .filter(|h| h.has_event(HookEvent::NeedsInput))
    else {
        return;
    };
    let mut args = call.arguments.as_str();
    if args.len() > NEEDS_INPUT_ARGS_BYTES {
        let mut end = NEEDS_INPUT_ARGS_BYTES;
        while !args.is_char_boundary(end) {
            end -= 1;
        }
        args = &args[..end];
    }
    let ctx = json!({
        "chat": chat_id,
        "reason": "approval",
        "tool": call.name,
        "call_id": call.id,
        "arguments": args,
    });
    hooks.spawn_notify(
        HookEvent::NeedsInput,
        Some(&call.name),
        "approval",
        ctx.to_string(),
    );
}

/// Fires detached `needs-input` hooks for a pending `ask_user` question.
fn notify_needs_input_question(
    cfg: &TurnConfig,
    chat_id: &str,
    questions: &[super::UserQuestionItem],
) {
    let Some(hooks) = cfg
        .hooks
        .as_ref()
        .filter(|h| h.has_event(HookEvent::NeedsInput))
    else {
        return;
    };
    let texts: Vec<&str> = questions
        .iter()
        .take(8)
        .map(|q| q.question.as_str())
        .collect();
    let ctx = json!({
        "chat": chat_id,
        "reason": "question",
        "tool": "ask_user",
        "questions": texts,
    });
    hooks.spawn_notify(
        HookEvent::NeedsInput,
        Some("ask_user"),
        "question",
        ctx.to_string(),
    );
}

async fn authorize_call(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    cfg: &TurnConfig,
    chat_id: &str,
    call: &ToolCall,
    provider_needs_approval: Option<bool>,
    stopped: &mut watch::Receiver<bool>,
) -> Result<crate::approval::ApprovalOrigin, String> {
    let session_prefixes = sessions.session_allowed_prefixes_for_chat(chat_id);
    let session_tools = sessions.session_allowed_tools_for_chat(chat_id);
    let session_auto = sessions.is_auto_allow_session_for_chat(chat_id);

    let persisted_cwd = (call.name == "bash")
        .then(|| cfg.workspace.persistent_shell_cwd())
        .flatten();
    let default_bash_cwd_owned = persisted_cwd
        .as_deref()
        .and_then(|p| relative_persisted_bash_cwd(p, cfg.workspace.main()));

    let mut human_only_reason: Option<&'static str> = None;
    let decision = match cfg.approval_rules.evaluate_with_default_cwd(
        &call.name,
        &call.arguments,
        cfg.approvals,
        provider_needs_approval,
        &session_prefixes,
        &session_tools,
        session_auto,
        default_bash_cwd_owned.as_deref(),
    ) {
        ApprovalDecision::Allow
            if call.name == "bash"
                && !session_auto
                && (cfg.approvals != ApprovalPolicy::Never
                    || cfg.approval_rules.ask_on_recursive_rm)
                && cfg
                    .approval_rules
                    .bash_command_escapes_workspace_via_symlink_with_default_cwd(
                        &call.arguments,
                        cfg.workspace.main(),
                        persisted_cwd.as_deref(),
                    ) =>
        {
            human_only_reason = Some("symlink escapes workspace");
            ApprovalDecision::Ask
        }
        other => other,
    };

    match decision {
        ApprovalDecision::Allow => {
            // Distinguish session-scoped grants (`[a]` / `[p]`) from base policy auto-allow.
            // When no session overrides are active, the first evaluation already reflects base policy.
            let base_would_ask = if !session_auto
                && session_prefixes.is_empty()
                && session_tools.is_empty()
            {
                false
            } else {
                cfg.approval_rules.evaluate_with_default_cwd(
                    &call.name,
                    &call.arguments,
                    cfg.approvals,
                    provider_needs_approval,
                    &[],
                    &[],
                    false,
                    default_bash_cwd_owned.as_deref(),
                ) == ApprovalDecision::Ask
            };
            Ok(if base_would_ask {
                crate::approval::ApprovalOrigin::SessionRule
            } else {
                crate::approval::ApprovalOrigin::AutoPolicy
            })
        }
        ApprovalDecision::Deny { reason } => {
            sink.emit(HarnessEvent::Notice {
                chat: chat_id.to_string(),
                text: format!("Blocked `{}` by safety rule: {reason}.", call.name),
            });
            Err(format!(
                "Error: Blocked by safety rule ({reason}). Ask the user to run this manually if truly intended."
            ))
        }
        ApprovalDecision::Ask => {
            let bypass_reason = human_only_reason.or_else(|| {
                cfg.approval_rules.requires_human_only_review_in_workspace(
                    &call.name,
                    &call.arguments,
                    default_bash_cwd_owned.as_deref(),
                    cfg.workspace.main(),
                    persisted_cwd.as_deref(),
                )
            });
            if let Some(reason) = bypass_reason {
                if cfg.guardian_endpoint.is_some() {
                    sink.emit(HarnessEvent::Notice {
                        chat: chat_id.to_string(),
                        text: format!(
                            "Bypassed Guardian for `{}` ({reason}); human approval required.",
                            call.name
                        ),
                    });
                }
            } else if let Some(guardian_ep) = &cfg.guardian_endpoint
                && cfg.spend.as_ref().is_some_and(|s| s.is_exhausted())
                && !crate::models::is_local_url(&guardian_ep.completions_url)
            {
                // Spending cap reached: never spend more on an automated review; fail closed
                // to the human prompt instead.
                sink.emit(HarnessEvent::Notice {
                    chat: chat_id.to_string(),
                    text: format!(
                        "Skipped Guardian review of `{}` (session spending cap reached); human approval required.",
                        call.name
                    ),
                });
            } else if let Some(guardian_ep) = &cfg.guardian_endpoint {
                let sandbox_active = cfg.approval_rules.sandbox_enforces_path_rules;
                let (verdict, usage) = tokio::select! {
                    biased;
                    _ = crate::wait_cancelled(stopped) => {
                        return Err(NOT_RUN.to_string());
                    }
                    v = crate::approval::review_tool_call_with_usage(
                        guardian_ep,
                        &call.name,
                        &call.arguments,
                        cfg.workspace.main(),
                        sandbox_active,
                    ) => v,
                };
                if let Some(spend) = cfg.spend.as_ref()
                    && usage.is_some()
                {
                    spend.record_usage(&guardian_ep.model, &guardian_ep.completions_url, usage);
                    emit_budget_notices(spend, sink, chat_id);
                }
                match verdict {
                    crate::approval::GuardianVerdict::Allow { reason } => {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat_id.to_string(),
                            text: format!("Guardian allowed `{}`: {reason}", call.name),
                        });
                        return Ok(crate::approval::ApprovalOrigin::Guardian);
                    }
                    crate::approval::GuardianVerdict::Deny { reason } => {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat_id.to_string(),
                            text: format!("Guardian blocked `{}`: {reason}", call.name),
                        });
                        return Err(format!(
                            "Error: Blocked by Guardian reviewer ({reason}). Ask the user to run this manually if intended."
                        ));
                    }
                    crate::approval::GuardianVerdict::Escalate { reason } => {
                        sink.emit(HarnessEvent::Notice {
                            chat: chat_id.to_string(),
                            text: format!(
                                "Guardian escalated `{}` to user: {reason}",
                                call.name
                            ),
                        });
                    }
                }
            }
            if cfg.non_interactive {
                sink.emit(HarnessEvent::Notice {
                    chat: chat_id.to_string(),
                    text: format!(
                        "Declined `{}` in headless mode (requires approval; pass --approvals never or allow in [permissions]).",
                        call.name
                    ),
                });
                return Err(HEADLESS_DECLINED.to_string());
            }
            if !*stopped.borrow() {
                notify_needs_input_approval(cfg, chat_id, call);
            }
            if sessions.wait_approval(sink, chat_id, call, stopped).await {
                Ok(crate::approval::ApprovalOrigin::ExplicitUser)
            } else if *stopped.borrow() {
                Err(NOT_RUN.to_string())
            } else {
                Err(DECLINED.to_string())
            }
        }
    }
}

async fn execute_readonly_call(
    cfg: &TurnConfig,
    sink: Arc<dyn EventSink>,
    chat_id: &str,
    call: &ToolCall,
    inline_cap: usize,
    stopped: watch::Receiver<bool>,
    secret_masker: Arc<crate::secrets::SecretMasker>,
) -> (bool, String) {
    if *stopped.borrow() {
        return (false, NOT_RUN.to_string());
    }
    let exec_cap = call_exec_inline_cap(cfg, call, inline_cap);
    let hook_stopped = stopped.clone();
    let out = execute_readonly_call_raw(cfg, sink, chat_id, call, exec_cap, stopped, secret_masker)
        .await;
    (
        true,
        apply_rewrite_hooks(cfg, call, out, inline_cap, &hook_stopped).await,
    )
}

async fn execute_readonly_call_raw(
    cfg: &TurnConfig,
    sink: Arc<dyn EventSink>,
    chat_id: &str,
    call: &ToolCall,
    inline_cap: usize,
    stopped: watch::Receiver<bool>,
    secret_masker: Arc<crate::secrets::SecretMasker>,
) -> String {
    if call.name == "subagent"
        && let Some(sub) = &cfg.subagents
    {
        let raw = sub
            .run_with_hooks(
                chat_id.to_string(),
                call.clone(),
                stopped,
                subagent_hooks(cfg),
            )
            .await;
        let out = mask_and_offload_tool_output(
            raw,
            call.id.clone(),
            inline_cap,
            cfg.workspace.main().to_path_buf(),
            &secret_masker,
        )
        .await;
        return out;
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        let mut stopped = stopped;
        let emitter = StreamingOutputEmitter::new(
            sink,
            chat_id.to_string(),
            call.id.clone(),
            &secret_masker,
        );
        let raw = run_extra_tool_with_grace(
            provider.run_with_origin(
                &call.name,
                &call.arguments,
                crate::approval::ApprovalOrigin::AutoPolicy,
                stopped.clone(),
                Some(emitter.callback()),
            ),
            &mut stopped,
        )
        .await;
        drop(emitter);
        let out = mask_and_offload_tool_output(
            raw,
            call.id.clone(),
            inline_cap,
            cfg.workspace.main().to_path_buf(),
            &secret_masker,
        )
        .await;
        return out;
    }
    cfg.workspace
        .run_streaming_for_call_masked(
            &call.id,
            &call.name,
            &call.arguments,
            Some(inline_cap),
            false,
            stopped,
            None,
            Some(&secret_masker),
        )
        .await
}


async fn drain_messages(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    store: &ChatStore,
    chat: &mut Chat,
    rx: &mut mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<usize> {
    let mut batch = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        batch.push(msg);
    }
    let count = batch.len();
    if count > 0 {
        append_batch_and_save(sessions, sink, store, chat, batch).await?;
    }
    Ok(count)
}

async fn check_subagent_worktree_patch(
    cfg: TurnConfig,
    chat: &Chat,
    raw_patch: &str,
) -> anyhow::Result<(TurnConfig, String)> {
    let candidate = std::path::PathBuf::from(raw_patch);
    let ws_main = cfg.workspace.main().to_path_buf();
    let store = cfg.store.clone();
    let project = chat.project.clone();
    let chat_id = chat.id.clone();
    let (canon, is_session_patch) = tokio::task::spawn_blocking(move || {
        let canon = std::fs::canonicalize(&candidate).unwrap_or(candidate);
        let is_session_patch = crate::subagent::is_worktree_patch_file(&canon)
            && (crate::tools::is_offloaded_output_file_for_workspace(&canon, &ws_main)
                || crate::subagent::list_worktree_patches(&store, &project, &chat_id)
                    .iter()
                    .any(|p| {
                        std::fs::canonicalize(&p.patch_path)
                            .unwrap_or_else(|_| p.patch_path.clone())
                            == canon
                    }));
        (canon, is_session_patch)
    })
    .await
    .map_err(|e| anyhow::anyhow!("worktree patch verification task failed: {e}"))?;
    if !is_session_patch {
        return Ok((
            cfg,
            format!("Error: `{raw_patch}` is not a verified worktree patch from this session."),
        ));
    }
    let prepared = match crate::git::prepare_patch_file(
        cfg.workspace.main(),
        &canon,
        Some(cfg.workspace.path_rules()),
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return Ok((cfg, format!("Error: {e:#}"))),
    };
    let out = match crate::git::check_prepared_patch(cfg.workspace.main(), &prepared, true).await {
        Ok(msg) => msg,
        Err(e) => format!("Error: {e:#}"),
    };
    Ok((cfg, out))
}

async fn apply_subagent_worktree_patch(
    mut cfg: TurnConfig,
    chat: &Chat,
    raw_patch: &str,
    cancel: watch::Receiver<bool>,
) -> anyhow::Result<(TurnConfig, String)> {
    let candidate = std::path::PathBuf::from(raw_patch);
    let ws_main = cfg.workspace.main().to_path_buf();
    let store = cfg.store.clone();
    let project = chat.project.clone();
    let chat_id = chat.id.clone();
    let (canon, is_session_patch) = tokio::task::spawn_blocking(move || {
        let canon = std::fs::canonicalize(&candidate).unwrap_or(candidate);
        let is_session_patch = crate::subagent::is_worktree_patch_file(&canon)
            && (crate::tools::is_offloaded_output_file_for_workspace(&canon, &ws_main)
                || crate::subagent::list_worktree_patches(&store, &project, &chat_id)
                    .iter()
                    .any(|p| {
                        std::fs::canonicalize(&p.patch_path)
                            .unwrap_or_else(|_| p.patch_path.clone())
                            == canon
                    }));
        (canon, is_session_patch)
    })
    .await
    .map_err(|e| anyhow::anyhow!("worktree patch verification task failed: {e}"))?;
    if !is_session_patch {
        return Ok((
            cfg,
            format!("Error: `{raw_patch}` is not a verified worktree patch from this session."),
        ));
    }
    let prepared = match crate::git::prepare_patch_file(
        cfg.workspace.main(),
        &canon,
        Some(cfg.workspace.path_rules()),
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return Ok((cfg, format!("Error: {e:#}"))),
    };
    let touched: Vec<String> = prepared.touched_workspace_paths().to_vec();
    if !touched.is_empty() {
        let touched_for_ckpt = touched.clone();
        cfg = tokio::task::spawn_blocking(move || {
            for rel in &touched_for_ckpt {
                cfg.workspace.record_checkpoint_before_write(rel);
            }
            cfg
        })
        .await
        .map_err(|e| anyhow::anyhow!("checkpoint recording task failed: {e}"))?;
    }
    let out = match crate::git::apply_prepared_patch(cfg.workspace.main(), &prepared, true).await {
        Ok(msg) => {
            let mut out = format!("Applied worktree patch `{}` ({msg}).", canon.display());
            if !touched.is_empty() {
                out.push_str(&format!("\nTouched files: {}", touched.join(", ")));
                if !*cancel.borrow()
                    && let Some(hooks) = &cfg.hooks
                    && hooks.has_event(HookEvent::PostEdit)
                    && let Some(diag) = hooks
                        .run_post_edit("subagent", &touched, cancel.clone())
                        .await
                {
                    crate::attachments::append_tool_result_note(&mut out, &diag);
                }
                cfg.workspace.refresh_tracked_paths_async(&touched).await;
            }
            if !*cancel.borrow()
                && let Some(diag) = cfg
                    .workspace
                    .run_post_edit_check_batch(&touched, cancel)
                    .await
            {
                crate::attachments::append_tool_result_note(&mut out, &diag);
            }
            out
        }
        Err(e) => format!("Error: applying worktree patch `{}`: {e:#}", canon.display()),
    };
    Ok((cfg, out))
}

async fn append_and_save(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    store: &ChatStore,
    chat: &mut Chat,
    message: Value,
) -> anyhow::Result<()> {
    if sessions.is_deleted(&chat.id) {
        return Ok(());
    }
    sink.emit(HarnessEvent::Message {
        chat: chat.id.clone(),
        message: message.clone(),
    });
    chat.messages.push(message);
    store.save_async(chat).await
}

async fn drain_and_close_pending(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    store: &ChatStore,
    chat: &mut Chat,
    steer_rx: &mut mpsc::UnboundedReceiver<Value>,
    follow_up_rx: &mut mpsc::UnboundedReceiver<Value>,
) {
    loop {
        let more = sessions.try_finish_or_drain(&chat.id, steer_rx, follow_up_rx);
        if more.is_empty() {
            break;
        }
        if let Err(err) = append_batch_and_save(sessions, sink, store, chat, more).await {
            tracing::warn!(
                chat = %chat.id,
                error = %err,
                "failed saving drained queued messages on early turn exit"
            );
        }
    }
}

async fn append_batch_and_save(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    store: &ChatStore,
    chat: &mut Chat,
    messages: Vec<Value>,
) -> anyhow::Result<()> {
    if messages.is_empty() || sessions.is_deleted(&chat.id) {
        return Ok(());
    }
    for message in messages {
        sink.emit(HarnessEvent::Message {
            chat: chat.id.clone(),
            message: message.clone(),
        });
        chat.messages.push(message);
    }
    store.save_async(chat).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WireProtocol;

    struct NoopSink;
    impl EventSink for NoopSink {
        fn emit(&self, _event: HarnessEvent) {}
    }

    #[test]
    fn attach_tool_result_nudges_skips_doom_guard_when_not_executed() {
        let sink = NoopSink;
        let mut guard = DoomLoopGuard::default();
        let mut soft = false;
        let mut final_nudge = false;

        // Prime `guard` with 3 identical `read` calls -> `total_nudges == 1`.
        let read_call = ToolCall {
            id: "r1".into(),
            name: "read".into(),
            arguments: r#"{"path":"src/lib.rs"}"#.into(),
        };
        for _ in 0..DoomLoopGuard::THRESHOLD {
            let mut out = "fn main() {}".to_string();
            attach_tool_result_nudges(
                &mut guard,
                &sink,
                "chat-1",
                &read_call,
                &mut out,
                true,
                false,
                0,
                20,
                &mut soft,
                &mut final_nudge,
            );
        }
        assert_eq!(guard.total_nudges(), 1);

        // Prime `edit_fail_streaks["src/lib.rs"] == 2` (one failure away from triggering).
        for idx in 1..=2 {
            let edit_call = ToolCall {
                id: format!("e{idx}"),
                name: "edit".into(),
                arguments: format!(r#"{{"path":"src/lib.rs","old_string":"a{idx}","new_string":"b{idx}"}}"#),
            };
            let mut err = "Error: old_string not found".to_string();
            attach_tool_result_nudges(
                &mut guard,
                &sink,
                "chat-1",
                &edit_call,
                &mut err,
                true,
                false,
                0,
                20,
                &mut soft,
                &mut final_nudge,
            );
        }
        assert_eq!(guard.total_nudges(), 1);

        // Non-executed synthetic receipts (DECLINED, NOT_RUN, SKIPPED_STEERED) must NEVER
        // decay `total_nudges` or clear `edit_fail_streaks`.
        let synthetic_cases = [
            ("edit", r#"{"path":"src/lib.rs","old_string":"x","new_string":"y"}"#, DECLINED),
            ("write", r#"{"path":"src/lib.rs","content":"hi"}"#, SKIPPED_STEERED),
            ("bash", r#"{"command":"cargo test"}"#, NOT_RUN),
            ("bash", r#"{"command":"cargo test"}"#, HEADLESS_DECLINED),
        ];
        for (idx, (tool, args, receipt)) in synthetic_cases.into_iter().enumerate() {
            let call = ToolCall {
                id: format!("s{idx}"),
                name: tool.into(),
                arguments: args.into(),
            };
            let mut result = receipt.to_string();
            attach_tool_result_nudges(
                &mut guard,
                &sink,
                "chat-1",
                &call,
                &mut result,
                false,
                false,
                0,
                20,
                &mut soft,
                &mut final_nudge,
            );
            assert_eq!(result, receipt);
            assert_eq!(
                guard.total_nudges(),
                1,
                "non-executed {tool} receipt must not decay total_nudges"
            );
        }

        // The 3rd executed failed `edit` on `src/lib.rs` must immediately trigger the streak nudge,
        // proving `edit_fail_streaks` was preserved across all non-executed receipts.
        let third_edit = ToolCall {
            id: "e3".into(),
            name: "edit".into(),
            arguments: r#"{"path":"src/lib.rs","old_string":"a3","new_string":"b3"}"#.into(),
        };
        let mut third_err = "Error: old_string not found".to_string();
        attach_tool_result_nudges(
            &mut guard,
            &sink,
            "chat-1",
            &third_edit,
            &mut third_err,
            true,
            false,
            0,
            20,
            &mut soft,
            &mut final_nudge,
        );
        assert!(
            third_err.contains("`edit` failed 3× on `src/lib.rs`"),
            "expected preserved edit_fail_streaks to trigger on 3rd failure, got: {third_err}"
        );
        assert_eq!(guard.total_nudges(), 2);
    }

    #[test]
    fn build_bg_compaction_chat_excludes_compacted_history_and_preserves_before_index() {
        let mut chat = Chat::new("proj-1");
        chat.messages = vec![
            json!({"role": "user", "content": "old-0"}),
            json!({"role": "assistant", "content": "old-1"}),
            json!({"role": "user", "content": "old-2"}),
            json!({"role": "assistant", "content": "old-3"}),
            json!({"role": "user", "content": "active-4"}),
            json!({"role": "user", "content": "split-turn-user-5"}),
            json!({"role": "assistant", "content": "split-turn-assistant-6"}),
            json!({"role": "user", "content": "tail-7"}),
            json!({"role": "assistant", "content": "tail-8"}),
            json!({"role": "user", "content": "tail-9"}),
        ];
        chat.set_compaction_with_files(
            4,
            "earlier summary".into(),
            vec!["a.rs".into()],
            vec!["b.rs".into()],
        );

        let plan = context::CompactionPlan {
            split_index: 7,
            is_split_turn: true,
            turn_user_index: Some(5),
            read_files: vec!["a.rs".into(), "c.rs".into()],
            modified_files: vec!["b.rs".into()],
        };
        let budget = ContextBudget::for_window_and_wire(32_000, WireProtocol::OpenAiCompletions);

        // Non-Anthropic wire: slices strictly `start..split_index` (4..7) and rebases indices.
        let (openai_chat, openai_plan) =
            build_bg_compaction_chat(&chat, &plan, WireProtocol::OpenAiCompletions);
        assert_eq!(openai_chat.messages.len(), 3);
        assert_eq!(openai_chat.messages[0]["content"], "active-4");
        assert_eq!(openai_chat.messages[2]["content"], "split-turn-assistant-6");
        assert_eq!(openai_chat.compaction.as_ref().unwrap().before_index, 0);
        assert_eq!(openai_plan.split_index, 3);
        assert_eq!(openai_plan.turn_user_index, Some(1));
        assert_eq!(
            context::build_compaction_prompt_with_scale(&openai_chat, &openai_plan, 32_000, None, 100),
            context::build_compaction_prompt_with_scale(&chat, &plan, 32_000, None, 100),
        );

        // Anthropic wire: excludes compacted `0..4` while retaining active tail `4..10` for cache hits.
        let anthropic_budget =
            ContextBudget::for_window_and_wire(32_000, WireProtocol::AnthropicMessages);
        let (anth_chat, anth_plan) =
            build_bg_compaction_chat(&chat, &plan, WireProtocol::AnthropicMessages);
        assert_eq!(anth_chat.messages.len(), 6);
        assert_eq!(anth_chat.messages[0]["content"], "active-4");
        assert_eq!(anth_chat.messages[5]["content"], "tail-9");
        assert_eq!(anth_chat.compaction.as_ref().unwrap().before_index, 0);
        assert_eq!(anth_plan.split_index, 3);
        assert_eq!(anth_plan.turn_user_index, Some(1));
        assert_eq!(
            context::build_cached_compaction_messages(
                &anth_chat,
                &anth_plan,
                WireProtocol::AnthropicMessages,
                &anthropic_budget,
                None,
            ),
            context::build_cached_compaction_messages(
                &chat,
                &plan,
                WireProtocol::AnthropicMessages,
                &anthropic_budget,
                None,
            ),
        );
        assert_eq!(
            context::build_compaction_prompt_with_scale(&anth_chat, &anth_plan, 32_000, None, 100),
            context::build_compaction_prompt_with_scale(&chat, &plan, 32_000, None, 100),
        );

        // Applying the finished background summary with the ORIGINAL plan keeps `before_index == 7`.
        let _ = budget;
        chat.set_compaction_with_files(
            plan.split_index,
            "new summary".into(),
            plan.read_files.clone(),
            plan.modified_files.clone(),
        );
        assert_eq!(chat.compaction.as_ref().unwrap().before_index, 7);
    }

    #[test]
    fn turn_recovery_state_reset_clears_flags_and_openai_prompt_tokens() {
        let mut guard = DoomLoopGuard::default();
        for _ in 0..DoomLoopGuard::THRESHOLD {
            guard.record("read", r#"{"path":"a"}"#, "ok");
        }
        assert_eq!(guard.total_nudges(), 1);

        let mut recovery = TurnRecoveryState {
            last_reported_prompt_tokens: Some(42_000),
            truncation_recovered: true,
            thinking_only_recovered: true,
            repetition_recovered: true,
            intent_nudges: 1,
            malformed_tool_nudges: 2,
            stop_hook_retries: 2,
            goal_continuations: 0,
            invalid_tool_batches: 2,
            is_first_request_of_prompt: false,
        };
        recovery.reset_on_user_input(WireProtocol::AnthropicMessages, &mut guard);
        assert_eq!(recovery.last_reported_prompt_tokens, Some(42_000));
        assert!(!recovery.truncation_recovered);
        assert!(!recovery.thinking_only_recovered);
        assert!(!recovery.repetition_recovered);
        assert_eq!(recovery.intent_nudges, 0);
        assert_eq!(recovery.malformed_tool_nudges, 0);
        assert_eq!(recovery.stop_hook_retries, 0);
        assert_eq!(recovery.invalid_tool_batches, 0);
        assert!(recovery.is_first_request_of_prompt);
        assert_eq!(guard.total_nudges(), 0);

        recovery.reset_on_user_input(WireProtocol::OpenAiCompletions, &mut guard);
        assert_eq!(recovery.last_reported_prompt_tokens, None);
    }

    #[test]
    fn detect_goal_marker_recognizes_complete_and_blocked_tags() {
        assert_eq!(detect_goal_marker("Working on step 2..."), GoalMarker::None);
        assert_eq!(
            detect_goal_marker("All tests pass.\n<goal_complete>"),
            GoalMarker::Complete
        );
        assert_eq!(
            detect_goal_marker("Done [GOAL_COMPLETE]"),
            GoalMarker::Complete
        );
        assert_eq!(
            detect_goal_marker("Need API token <goal_blocked>"),
            GoalMarker::Blocked
        );
        assert_eq!(
            detect_goal_marker("Blocked even if mentioning <goal_complete>: [GOAL_BLOCKED]"),
            GoalMarker::Blocked
        );
    }

    #[test]
    fn format_resource_meter_emits_compact_append_only_footer() {
        assert_eq!(
            format_resource_meter(0, 24_576, 0, 0, Duration::from_secs(5), None),
            None
        );
        let local = format_resource_meter(
            14_200,
            24_000,
            14_000,
            13_160,
            Duration::from_secs(42),
            None,
        )
        .unwrap();
        assert_eq!(local, "\n[ctx: 14.2k/24.0k (59%) · cache: 94% · 42s]");

        let cloud = format_resource_meter(
            85_000,
            200_000,
            80_000,
            0,
            Duration::from_secs(125),
            Some(0.14),
        )
        .unwrap();
        assert_eq!(cloud, "\n[ctx: 85.0k/200.0k (43%) · 2m05s · $0.14]");
    }
}

