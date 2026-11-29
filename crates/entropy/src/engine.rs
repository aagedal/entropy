//! The harness turn engine: streaming OpenAI-compatible loop, mid-turn steering, approvals,
//! automatic context pruning & compaction, and pluggable sub-agent execution.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};

use crate::approval::{ApprovalDecision, ApprovalRules};
use crate::chat::{Chat, ChatStore, interrupted_tool_receipt};
use crate::context::{self, CompactionPlan, ContextBudget, TokenCalibrator};
use crate::hooks::{HookEvent, HookRunner, PreToolHookOutcome};
use crate::models::ReasoningEffort;
use crate::tools::{
    FileReadTracker, Kind, OutputCallback, ReplayPolicy, ToolProvider, Workspace,
    inline_output_cap, kind, offload_if_large, replay_policy,
};

/// Model replies in one turn before the agent pauses and hands back to the user.
pub const MAX_STEPS: usize = 60;
/// How often streamed reply deltas are flushed to the UI.
const DELTA_EVERY: Duration = Duration::from_millis(50);

const DECLINED: &str =
    "The user declined this call. Ask what they'd like instead, or find another way they'd accept.";
const HEADLESS_DECLINED: &str =
    "Not run: interactive approval is required in headless mode (re-run with `--approvals never` or allow the command in `[permissions].allow_commands`).";
const NOT_RUN: &str = "Not run: the user stopped the agent.";
const SKIPPED_STEERED: &str =
    "Skipped: the user sent a new steering message. Follow their updated instruction.";
const CONTINUE_TRUNCATED: &str =
    "Your previous response was cut off at the token limit. Continue concisely from where you stopped without repeating earlier text.";
const CONTINUE_TRUNCATED_EMPTY: &str =
    "Your previous response hit the token limit before producing a final answer. Provide your concise final answer or next tool call now.";

/// When the harness asks the user before running a tool call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ApprovalPolicy {
    /// Ask before shell commands; file edits run directly.
    #[default]
    Commands,
    /// Ask before shell commands and file edits.
    Everything,
    /// Never ask interactively (guard and sandbox still enforce rules).
    Never,
}

impl ApprovalPolicy {
    pub fn asks(self, tool: &str) -> bool {
        match self {
            Self::Never => false,
            Self::Commands => kind(tool) == Kind::Runs,
            Self::Everything => kind(tool) != Kind::Reads,
        }
    }
}

/// Per-turn (or cumulative session) latency, throughput, token, and estimated cost telemetry.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnMetrics {
    pub steps: usize,
    pub tool_calls: usize,
    pub elapsed_ms: u64,
    pub llm_ms: u64,
    pub tool_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_cost_usd: Option<f64>,
}

impl TurnMetrics {
    /// Average generation throughput (`completion_tokens / llm_seconds`), when known.
    pub fn tokens_per_sec(&self) -> Option<f64> {
        if self.completion_tokens == 0 || self.llm_ms == 0 {
            return None;
        }
        Some((self.completion_tokens as f64) / (self.llm_ms as f64 / 1_000.0))
    }

    /// Percentage of prompt tokens served from cache across this turn/session.
    pub fn cache_hit_percent(&self) -> Option<u64> {
        if self.prompt_tokens > 0 && self.cached_tokens > 0 {
            Some(
                ((self.cached_tokens.min(self.prompt_tokens) as f64 / self.prompt_tokens as f64)
                    * 100.0)
                    .round() as u64,
            )
        } else {
            None
        }
    }

    /// Adds `other` into `self` (used to maintain cumulative session telemetry).
    pub fn accumulate(&mut self, other: &Self) {
        self.steps = self.steps.saturating_add(other.steps);
        self.tool_calls = self.tool_calls.saturating_add(other.tool_calls);
        self.elapsed_ms = self.elapsed_ms.saturating_add(other.elapsed_ms);
        self.llm_ms = self.llm_ms.saturating_add(other.llm_ms);
        self.tool_ms = self.tool_ms.saturating_add(other.tool_ms);
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.completion_tokens = self.completion_tokens.saturating_add(other.completion_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
        self.cache_write_tokens = self.cache_write_tokens.saturating_add(other.cache_write_tokens);
        if let Some(cost) = other.estimated_cost_usd {
            self.estimated_cost_usd = Some(self.estimated_cost_usd.unwrap_or(0.0) + cost);
        }
    }
}

/// Events emitted by the harness during a turn.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessEvent {
    /// A message was appended to the chat.
    Message { chat: String, message: Value },
    /// Live streamed assistant text and reasoning so far.
    Delta { chat: String, content: String, reasoning: String },
    /// Live stdout/stderr chunk from a running tool (such as `bash` or a custom command tool).
    ToolOutput { chat: String, call: String, chunk: String },
    /// A tool call waits for user approval.
    Approval { chat: String, call: String, name: String, arguments: String },
    /// Current context usage for the chat (real server tokens when available, else estimate).
    Usage {
        chat: String,
        used: u64,
        size: u64,
        #[serde(default)]
        prompt: u64,
        #[serde(default)]
        completion: u64,
        #[serde(default)]
        cached: u64,
        #[serde(default)]
        cache_write: u64,
        #[serde(default)]
        estimated: bool,
    },
    /// Per-turn latency, token, and estimated cost breakdown emitted when a turn completes.
    Metrics { chat: String, metrics: TurnMetrics },
    /// Informational status notice (e.g. automatic compaction or mid-turn steering applied).
    Notice { chat: String, text: String },
    /// Turn started or ended.
    State { chat: String, busy: bool, error: Option<String> },
}

/// Receives [`HarnessEvent`]s from the engine.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: HarnessEvent);
}

/// A parsed tool call from the model.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Pluggable sub-agent executor (allows the host app to route read-only research to a
/// secondary lighter model and stream progress into its own UI tracker).
pub trait SubagentHandler: Send + Sync {
    fn tool_definition(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "subagent",
                "description": "Delegate a read-only codebase investigation to an isolated sub-agent and receive a concise summary.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "role": { "type": "string", "description": "Explore, Research, or Review" },
                        "description": { "type": "string", "description": "Short task label" },
                        "prompt": { "type": "string", "description": "Self-contained investigation prompt" }
                    },
                    "required": ["description", "prompt"]
                }
            }
        })
    }

    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>>;
}

/// Endpoint and credentials for one model call (OpenAI Chat Completions, Anthropic Messages,
/// or OpenAI Responses — inferred automatically from `completions_url`).
#[derive(Debug, Clone)]
pub struct ModelEndpoint {
    /// Full request endpoint URL (`/v1/chat/completions`, `/v1/messages`, or `/v1/responses`).
    pub completions_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    /// Optional reasoning/thinking effort override (`Auto` leaves server defaults untouched).
    pub reasoning_effort: ReasoningEffort,
}

impl ModelEndpoint {
    /// Creates an endpoint with default (`Auto`) reasoning effort.
    pub fn new(
        completions_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        context_window: u64,
    ) -> Self {
        Self {
            completions_url: completions_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            context_window,
            reasoning_effort: ReasoningEffort::Auto,
        }
    }

    /// Returns the wire protocol implied by `completions_url`.
    pub fn wire_protocol(&self) -> crate::models::WireProtocol {
        crate::models::WireProtocol::from_endpoint_url(&self.completions_url)
    }
}

struct RunningTurn {
    project: String,
    started_at: Instant,
    stop: watch::Sender<bool>,
    steer_tx: mpsc::UnboundedSender<Value>,
    follow_up_tx: mpsc::UnboundedSender<Value>,
}

struct PendingApprovalEntry {
    chat: String,
    call: ToolCall,
    tx: oneshot::Sender<bool>,
}

/// Manages active turns, cancellation, Pi-style mid-turn steering, queued follow-ups,
/// per-subagent cancellation, and tool approvals (including dynamic session allowlists).
#[derive(Default)]
pub struct SessionManager {
    running: Mutex<HashMap<String, RunningTurn>>,
    deleted: Mutex<HashSet<String>>,
    approvals: Mutex<HashMap<String, PendingApprovalEntry>>,
    subagent_cancels: Mutex<HashMap<String, watch::Sender<bool>>>,
    session_allow_prefixes: Mutex<Vec<String>>,
    session_allow_tools: Mutex<Vec<String>>,
    session_auto_allow: Mutex<bool>,
    file_tracker: Arc<FileReadTracker>,
}

impl SessionManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn busy(&self, chat: &str) -> bool {
        self.running.lock().unwrap().contains_key(chat)
    }

    pub fn busy_since(&self, chat: &str) -> Option<Instant> {
        self.running.lock().unwrap().get(chat).map(|turn| turn.started_at)
    }

    /// Registers a new running turn and returns `(stop_rx, steer_rx, follow_up_rx)`.
    pub fn begin_turn(
        &self,
        chat_id: &str,
        project_id: &str,
    ) -> anyhow::Result<(
        watch::Receiver<bool>,
        mpsc::UnboundedReceiver<Value>,
        mpsc::UnboundedReceiver<Value>,
    )> {
        let (stop, stop_rx) = watch::channel(false);
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        let (follow_up_tx, follow_up_rx) = mpsc::unbounded_channel();
        {
            let mut running = self.running.lock().unwrap();
            if running.contains_key(chat_id) {
                bail!("The agent is still working on this chat.");
            }
            running.insert(
                chat_id.to_string(),
                RunningTurn {
                    project: project_id.to_string(),
                    started_at: Instant::now(),
                    stop,
                    steer_tx,
                    follow_up_tx,
                },
            );
        }
        self.deleted.lock().unwrap().remove(chat_id);
        Ok((stop_rx, steer_rx, follow_up_rx))
    }

    pub fn end_turn(&self, chat_id: &str) {
        self.running.lock().unwrap().remove(chat_id);
        self.deleted.lock().unwrap().remove(chat_id);
    }

    /// Queues a steering user message into an already-running turn (Pi-style steering).
    /// Steering messages are checked between tool calls in a batch and skip remaining unexecuted calls.
    /// Returns `true` if the chat was running and accepted the steering message.
    pub fn steer(&self, chat_id: &str, message: Value) -> bool {
        let running = self.running.lock().unwrap();
        if let Some(turn) = running.get(chat_id) {
            turn.steer_tx.send(message).is_ok()
        } else {
            false
        }
    }

    /// Queues a follow-up user message that is drained ONLY after the current turn finishes
    /// its tool work (`reply.calls.is_empty()`).
    pub fn follow_up(&self, chat_id: &str, message: Value) -> bool {
        let running = self.running.lock().unwrap();
        if let Some(turn) = running.get(chat_id) {
            turn.follow_up_tx.send(message).is_ok()
        } else {
            false
        }
    }

    /// Registers a per-subagent cancel token and returns its receiver.
    pub fn register_subagent_cancel(&self, subagent_id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.subagent_cancels
            .lock()
            .unwrap()
            .insert(subagent_id.to_string(), tx);
        rx
    }

    /// Cancels an individual running sub-agent without stopping the parent turn.
    pub fn cancel_subagent(&self, subagent_id: &str) -> bool {
        if let Some(tx) = self.subagent_cancels.lock().unwrap().get(subagent_id) {
            tx.send(true).is_ok()
        } else {
            false
        }
    }

    /// Unregisters a completed/cancelled sub-agent cancel token.
    pub fn unregister_subagent_cancel(&self, subagent_id: &str) {
        self.subagent_cancels.lock().unwrap().remove(subagent_id);
    }

    pub fn stop(&self, chat: &str) {
        if let Some(turn) = self.running.lock().unwrap().get(chat) {
            let _ = turn.stop.send(true);
        }
    }

    pub fn stop_and_delete(&self, chat: &str) {
        let running = self.running.lock().unwrap();
        if let Some(turn) = running.get(chat) {
            self.deleted.lock().unwrap().insert(chat.to_string());
            let _ = turn.stop.send(true);
        }
    }

    pub fn stop_project(&self, project: &str) {
        let running = self.running.lock().unwrap();
        let mut deleted = self.deleted.lock().unwrap();
        for (chat, turn) in running.iter() {
            if turn.project == project {
                deleted.insert(chat.clone());
                let _ = turn.stop.send(true);
            }
        }
    }

    pub fn stop_all(&self) {
        for turn in self.running.lock().unwrap().values() {
            let _ = turn.stop.send(true);
        }
    }

    pub fn is_deleted(&self, chat: &str) -> bool {
        self.deleted.lock().unwrap().contains(chat)
    }

    pub fn answer(&self, chat: &str, call: &str, allow: bool) {
        if let Some(entry) = self.approvals.lock().unwrap().remove(&format!("{chat}:{call}")) {
            let _ = entry.tx.send(allow);
        }
    }

    /// Returns any tool calls currently awaiting interactive approval for `chat`.
    pub fn pending_approvals(&self, chat: &str) -> Vec<ToolCall> {
        self.approvals
            .lock()
            .unwrap()
            .values()
            .filter(|entry| entry.chat == chat)
            .map(|entry| entry.call.clone())
            .collect()
    }

    /// Grants a session-scoped `bash` command prefix override (e.g. `"cargo fmt"`, `"git add"`).
    /// Takes effect immediately for remaining calls in the current turn and future turns.
    pub fn allow_command_prefix(&self, prefix: impl Into<String>) {
        let prefix = prefix.into().trim().to_string();
        if prefix.is_empty() {
            return;
        }
        let mut guard = self.session_allow_prefixes.lock().unwrap();
        if !guard.contains(&prefix) {
            guard.push(prefix);
        }
    }

    /// Grants a session-scoped override for a specific non-bash tool name (e.g. an MCP/custom tool).
    pub fn allow_tool(&self, tool_name: impl Into<String>) {
        let name = tool_name.into().trim().to_string();
        if name.is_empty() {
            return;
        }
        let mut guard = self.session_allow_tools.lock().unwrap();
        if !guard.contains(&name) {
            guard.push(name);
        }
    }

    /// Enables or disables immediate session-wide auto-allow (e.g. when pressing `[a]` mid-turn).
    /// Hard safety deny rules in [`ApprovalRules`] still apply.
    pub fn set_auto_allow_session(&self, enabled: bool) {
        *self.session_auto_allow.lock().unwrap() = enabled;
    }

    pub fn is_auto_allow_session(&self) -> bool {
        *self.session_auto_allow.lock().unwrap()
    }

    pub fn session_allowed_prefixes(&self) -> Vec<String> {
        self.session_allow_prefixes.lock().unwrap().clone()
    }

    pub fn session_allowed_tools(&self) -> Vec<String> {
        self.session_allow_tools.lock().unwrap().clone()
    }

    /// Clears all session-scoped command prefixes, tool overrides, and session auto-allow.
    pub fn clear_session_approvals(&self) {
        self.session_allow_prefixes.lock().unwrap().clear();
        self.session_allow_tools.lock().unwrap().clear();
        *self.session_auto_allow.lock().unwrap() = false;
    }

    /// Returns the shared session [`FileReadTracker`] for cross-turn stale-file detection.
    pub fn file_tracker(&self) -> Arc<FileReadTracker> {
        self.file_tracker.clone()
    }

    async fn wait_approval(
        &self,
        sink: &dyn EventSink,
        chat: &str,
        call: &ToolCall,
        stopped: &mut watch::Receiver<bool>,
    ) -> bool {
        let (answer, answered) = oneshot::channel();
        let key = format!("{chat}:{}", call.id);
        self.approvals.lock().unwrap().insert(
            key.clone(),
            PendingApprovalEntry {
                chat: chat.to_string(),
                call: call.clone(),
                tx: answer,
            },
        );
        sink.emit(HarnessEvent::Approval {
            chat: chat.to_string(),
            call: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });
        let allowed = tokio::select! {
            answer = answered => answer.unwrap_or(false),
            _ = stopped.wait_for(|s| *s) => false,
        };
        self.approvals.lock().unwrap().remove(&key);
        allowed
    }
}

/// Configuration for running one agent turn.
pub struct TurnConfig {
    pub store: ChatStore,
    pub endpoint: ModelEndpoint,
    pub system_prompt: String,
    pub workspace: Workspace,
    pub approvals: ApprovalPolicy,
    /// Granular command/tool allow & deny rules (default: auto-allow safe read-only commands,
    /// hard-block catastrophic commands).
    pub approval_rules: ApprovalRules,
    /// When true (e.g. headless `-p` CLI runs), calls requiring interactive approval are cleanly
    /// declined with a clear notice instead of waiting indefinitely on a UI response.
    pub non_interactive: bool,
    pub subagents: Option<Arc<dyn SubagentHandler>>,
    /// Additional tool providers (e.g. MCP servers and custom tools from `config.toml`).
    pub extra_tools: Vec<Arc<dyn ToolProvider>>,
    /// Optional lifecycle hooks (`[[hooks]]`: `pre-tool`, `post-edit`, `post-tool`, `post-turn`).
    pub hooks: Option<HookRunner>,
    pub max_steps: usize,
}

/// Detects doom loops when the model repeats the exact same `(tool, args)` 3× in a row
/// (whether failing or returning identical results) and injects a concise nudge.
#[derive(Debug, Default, Clone)]
pub struct DoomLoopGuard {
    last_signature: Option<(String, String)>,
    streak: usize,
}

impl DoomLoopGuard {
    pub const THRESHOLD: usize = 3;

    /// Records a completed tool call and returns a short nudge string if a doom loop triggered.
    pub fn record(&mut self, tool: &str, raw_args: &str, result: &str) -> Option<String> {
        let canonical_args = canonicalize_args(raw_args);
        let sig = (tool.to_string(), canonical_args);
        if self.last_signature.as_ref() == Some(&sig) {
            self.streak += 1;
        } else {
            self.last_signature = Some(sig);
            self.streak = 1;
        }
        if self.streak >= Self::THRESHOLD && self.streak.is_multiple_of(Self::THRESHOLD) {
            let failed = result.starts_with("Error:");
            let kind_note = if failed { "failed" } else { "repeated identically" };
            Some(format!(
                "[Harness notice: `{tool}` with identical arguments {kind_note} {}× in a row. Stop repeating this call — try a different tool/arguments, inspect different context, or explain the blocker to the user.]",
                self.streak
            ))
        } else {
            None
        }
    }
}

fn canonicalize_args(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    serde_json::from_str::<Value>(trimmed)
        .map(|v| v.to_string())
        .unwrap_or_else(|_| trimmed.to_string())
}

/// Returns true when a tool call is purely read-only and never requires interactive approval,
/// making it safe to execute concurrently alongside other read-only calls in the same batch.
fn is_parallel_readonly_call(call: &ToolCall, cfg: &TurnConfig) -> bool {
    if cfg.hooks.as_ref().is_some_and(|h| {
        h.has_event(HookEvent::PreTool) || h.has_event(HookEvent::PostTool)
    }) {
        return false;
    }
    if call.name == "subagent" {
        return cfg.subagents.is_some();
    }
    if matches!(call.name.as_str(), "read" | "glob" | "grep") {
        return !cfg.approvals.asks(&call.name);
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        return !provider.needs_approval(&call.name, ApprovalPolicy::Everything);
    }
    false
}

/// Runs one full agent turn (streaming replies, concurrent read-only tool batches, mid-batch
/// steering, separate follow-up queue, KV-cache-friendly pruning epochs, doom-loop detection,
/// temp-file output offloading, and auto-compacting when approaching the context limit).
pub async fn run_turn(
    sessions: &SessionManager,
    sink: Arc<dyn EventSink>,
    cfg: TurnConfig,
    chat: &mut Chat,
    mut stopped: watch::Receiver<bool>,
    mut steer_rx: mpsc::UnboundedReceiver<Value>,
    mut follow_up_rx: mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<()> {
    let mut tools = cfg.workspace.definitions();
    if let Some(sub) = &cfg.subagents {
        tools.push(sub.tool_definition());
    }
    for provider in &cfg.extra_tools {
        tools.extend(provider.definitions());
    }
    let system = json!({ "role": "system", "content": cfg.system_prompt });
    let client = crate::wire::http_client();
    let wire = cfg.endpoint.wire_protocol();
    let budget = ContextBudget::for_window_and_wire(cfg.endpoint.context_window, wire);
    let inline_cap = inline_output_cap(cfg.endpoint.context_window);
    let mut last_reported_prompt_tokens: Option<u64> = None;
    let mut calibrator = TokenCalibrator::default();
    let mut doom_guard = DoomLoopGuard::default();
    let mut truncation_recovered = false;
    let turn_started = Instant::now();
    let mut total_llm_ms: u64 = 0;
    let mut total_tool_ms: u64 = 0;
    let mut turn_steps: usize = 0;
    let mut turn_tool_calls: usize = 0;
    let mut turn_prompt_tokens: u64 = 0;
    let mut turn_completion_tokens: u64 = 0;
    let mut turn_cached_tokens: u64 = 0;
    let mut turn_cache_write_tokens: u64 = 0;

    // Pi-Durable-style crash recovery: reconcile any orphaned sub-agent statuses and unanswered
    // assistant `tool_calls` left behind by an earlier unexpected process termination.
    // - If dangling calls sit strictly at the tail (resuming an interrupted turn directly),
    //   `ReplayPolicy::Safe` calls are re-executed transparently while `ReplayPolicy::Unsafe`
    //   calls receive explicit interrupted receipts (never blindly replayed).
    // - If dangling calls precede a newer user message, all missing receipts are inserted
    //   in-place right after the interrupted assistant turn so every wire adapter stays valid.
    let orphaned_subagents = cfg.store.reconcile_orphaned_subagents(&chat.project, &chat.id);
    let dangling = chat.dangling_tool_calls();
    if !dangling.is_empty() {
        let all_at_tail = dangling.iter().all(|d| d.at_tail);
        if all_at_tail {
            let mut replayed = 0usize;
            let mut interrupted_unsafe = 0usize;
            let mut interrupted_other = 0usize;
            for item in dangling {
                let policy = replay_policy_for_call(&item.call.name, &cfg);
                let can_replay = policy == ReplayPolicy::Safe
                    && !*stopped.borrow()
                    && !call_needs_approval(&item.call.name, &cfg);
                let content = if can_replay {
                    let call_path = extract_tool_path(&item.call.arguments);
                    if let Some(hooks) = &cfg.hooks
                        && hooks.has_event(HookEvent::PreTool)
                        && let PreToolHookOutcome::Block { reason } = hooks
                            .run_pre_tool(&item.call.name, call_path.as_deref(), stopped.clone())
                            .await
                    {
                        interrupted_other += 1;
                        format!("Error: Blocked by hook ({reason})")
                    } else {
                        replayed += 1;
                        let t0 = Instant::now();
                        let out = execute_readonly_call(
                            &cfg,
                            sink.clone(),
                            &chat.id,
                            &item.call,
                            inline_cap,
                            stopped.clone(),
                        )
                        .await;
                        total_tool_ms += t0.elapsed().as_millis() as u64;
                        out
                    }
                } else {
                    if policy == ReplayPolicy::Unsafe {
                        interrupted_unsafe += 1;
                    } else {
                        interrupted_other += 1;
                    }
                    interrupted_tool_receipt(&item.call.name, policy)
                };
                append_and_save(
                    sessions,
                    sink.as_ref(),
                    &cfg.store,
                    chat,
                    json!({ "role": "tool", "tool_call_id": item.call.id, "content": content }),
                )?;
            }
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
            let report = chat.reconcile_interrupted_with(|name| replay_policy_for_call(name, &cfg));
            if report.repaired_calls > 0 {
                if !sessions.is_deleted(&chat.id) {
                    cfg.store.save(chat)?;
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

    for step in 0..cfg.max_steps {
        if *stopped.borrow() {
            return Ok(());
        }

        // Drain any Pi-style mid-turn steering messages queued before this step.
        drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut steer_rx)?;

        // Build active request history and apply Stage 1 KV-cache-friendly pruning epochs FIRST
        // so already-pruned tool outputs are never double-counted toward Stage 2 compaction.
        let mut active = context::active_messages_for_wire(chat, wire);
        let prune_report = context::apply_pruning_epoch(
            &system,
            &mut active,
            &tools,
            &budget,
            &mut chat.prune_state,
        );
        if prune_report.epoch_triggered {
            // A fresh pruning epoch shrank the outgoing prompt; discard the stale pre-prune server total.
            last_reported_prompt_tokens = None;
            if !sessions.is_deleted(&chat.id) {
                let _ = cfg.store.save(chat);
            }
            tracing::debug!(
                chat = %chat.id,
                epoch = prune_report.epoch,
                newly_pruned = prune_report.newly_pruned,
                "triggered Stage 1 pruning epoch"
            );
        }

        // Stage 2: only auto-compact if context STILL crosses the compaction threshold after Stage 1 pruning.
        let mut raw_sent_est = context::estimate_request_tokens(&system, &active, &tools);
        let mut est_now = calibrator.adjust(raw_sent_est);
        let effective_used = last_reported_prompt_tokens.map_or(est_now, |r| r.max(est_now));

        if effective_used >= budget.compact_threshold()
            && let Some(plan) = context::plan_compaction(chat, budget.keep_recent_tokens, 2)
            && let Ok(summary) =
                run_compaction_summary_with_plan(&client, &cfg.endpoint, chat, &plan, None).await
        {
            chat.set_compaction_with_files(
                plan.split_index,
                summary,
                plan.read_files,
                plan.modified_files,
            );
            if !sessions.is_deleted(&chat.id) {
                cfg.store.save(chat)?;
            }
            active = context::active_messages_for_wire(chat, wire);
            raw_sent_est = context::estimate_request_tokens(&system, &active, &tools);
            est_now = calibrator.adjust(raw_sent_est);
            sink.emit(HarnessEvent::Notice {
                chat: chat.id.clone(),
                text: format!(
                    "Compacted earlier turns to keep context lean (~{}k → ~{}k tokens).",
                    effective_used.div_ceil(1_000),
                    est_now.div_ceil(1_000)
                ),
            });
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

        let llm_started = Instant::now();
        let reply = {
            let mut overflow_recovered = false;
            loop {
                let chat_id_for_delta = chat.id.clone();
                let sink_for_delta = sink.clone();
                let mut emit_delta = |content: &str, reasoning: &str| {
                    sink_for_delta.emit(HarnessEvent::Delta {
                        chat: chat_id_for_delta.clone(),
                        content: content.to_string(),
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
                let result = tokio::select! {
                    r = crate::wire::stream_chat_with_options(
                        &client,
                        &cfg.endpoint,
                        &cfg.system_prompt,
                        &active,
                        &tools,
                        DELTA_EVERY,
                        crate::wire::StreamOptions::default(),
                        Some(&mut emit_delta),
                        Some(&mut emit_retry),
                    ) => r,
                    _ = stopped.wait_for(|s| *s) => return Ok(()),
                };

                match result {
                    Ok(reply) => break reply,
                    Err(err) if !overflow_recovered && crate::wire::is_context_overflow_error(&err) => {
                        overflow_recovered = true;
                        // 1. Try aggressive Stage 1 pruning first (zero LLM calls).
                        let pruned = context::emergency_prune_tool_outputs(
                            &mut active,
                            &mut chat.prune_state,
                        );
                        if pruned > 0 {
                            if !sessions.is_deleted(&chat.id) {
                                let _ = cfg.store.save(chat);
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
                        // 2. Otherwise force an emergency Stage 2 compaction (with deterministic fallback).
                        let emergency_keep = (budget.keep_recent_tokens / 2).max(1_500);
                        if let Some(plan) = context::plan_compaction(chat, emergency_keep, 2) {
                            let summary = match run_compaction_summary_with_plan(
                                &client,
                                &cfg.endpoint,
                                chat,
                                &plan,
                                None,
                            )
                            .await
                            {
                                Ok(s) => s,
                                Err(_) => context::fallback_extractive_summary(chat, plan.split_index),
                            };
                            chat.set_compaction_with_files(
                                plan.split_index,
                                summary,
                                plan.read_files,
                                plan.modified_files,
                            );
                            if !sessions.is_deleted(&chat.id) {
                                let _ = cfg.store.save(chat);
                            }
                            active = context::active_messages_for_wire(chat, wire);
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
                                    "Server context limit hit; compacted earlier turns (~{}k tok) and retrying…",
                                    est_recovered.div_ceil(1_000)
                                ),
                            });
                            continue;
                        }
                        return Err(err);
                    }
                    Err(err) => return Err(err),
                }
            }
        };

        let llm_ms = llm_started.elapsed().as_millis() as u64;
        total_llm_ms += llm_ms;
        turn_steps += 1;
        turn_tool_calls += reply.calls.len();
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
            last_reported_prompt_tokens = Some(usage.total_tokens);
            turn_prompt_tokens = turn_prompt_tokens.saturating_add(usage.prompt_tokens);
            turn_completion_tokens = turn_completion_tokens.saturating_add(usage.completion_tokens);
            turn_cached_tokens = turn_cached_tokens.saturating_add(usage.cached_tokens);
            turn_cache_write_tokens = turn_cache_write_tokens.saturating_add(usage.cache_write_tokens);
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
            last_reported_prompt_tokens = None;
        }

        let mut message = json!({ "role": "assistant", "content": reply.content });
        if !reply.reasoning.is_empty() {
            message["reasoning"] = json!(reply.reasoning);
        }
        if let Some(sig) = &reply.reasoning_signature
            && !sig.is_empty()
        {
            message["reasoning_signature"] = json!(sig);
        }
        if !reply.calls.is_empty() {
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
        append_and_save(sessions, sink.as_ref(), &cfg.store, chat, message)?;

        if reply.calls.is_empty() {
            // Drain any steering message first, then handle single-shot mid-text truncation
            // recovery, then queued follow-ups (only when model finished tool calls).
            if drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut steer_rx)? > 0 {
                continue;
            }
            if reply.is_truncated() && !*stopped.borrow() {
                if !truncation_recovered && step + 1 < cfg.max_steps {
                    truncation_recovered = true;
                    let mut post_active = context::active_messages_for_wire(chat, wire);
                    let mut post_est = calibrator.adjust(context::estimate_request_tokens(
                        &system,
                        &post_active,
                        &tools,
                    ));
                    let used_after = last_reported_prompt_tokens.map_or(post_est, |r| r.max(post_est));
                    let mut freed_note: Option<String> = None;

                    if used_after >= budget.compact_threshold() {
                        let pruned = context::emergency_prune_tool_outputs(
                            &mut post_active,
                            &mut chat.prune_state,
                        );
                        if pruned > 0 {
                            last_reported_prompt_tokens = None;
                            if !sessions.is_deleted(&chat.id) {
                                let _ = cfg.store.save(chat);
                            }
                            post_est = calibrator.adjust(context::estimate_request_tokens(
                                &system,
                                &post_active,
                                &tools,
                            ));
                            freed_note = Some(format!(
                                "pruned {pruned} older tool output{}",
                                if pruned == 1 { "" } else { "s" }
                            ));
                        }
                        if post_est >= budget.compact_threshold() {
                            let emergency_keep = (budget.keep_recent_tokens / 2).max(1_500);
                            if let Some(plan) = context::plan_compaction(chat, emergency_keep, 2) {
                                let summary = match run_compaction_summary_with_plan(
                                    &client,
                                    &cfg.endpoint,
                                    chat,
                                    &plan,
                                    None,
                                )
                                .await
                                {
                                    Ok(s) => s,
                                    Err(_) => {
                                        context::fallback_extractive_summary(chat, plan.split_index)
                                    }
                                };
                                chat.set_compaction_with_files(
                                    plan.split_index,
                                    summary,
                                    plan.read_files,
                                    plan.modified_files,
                                );
                                last_reported_prompt_tokens = None;
                                if !sessions.is_deleted(&chat.id) {
                                    let _ = cfg.store.save(chat);
                                }
                                freed_note = Some("compacted earlier turns".to_string());
                            }
                        }
                    }

                    let notice = match freed_note {
                        Some(note) => format!(
                            "Response hit token limit; {note} and continuing automatically…"
                        ),
                        None => "Response hit token limit; continuing automatically…".to_string(),
                    };
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: notice,
                    });
                    let prompt = if reply.content.trim().is_empty() {
                        CONTINUE_TRUNCATED_EMPTY
                    } else {
                        CONTINUE_TRUNCATED
                    };
                    append_and_save(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        json!({ "role": "user", "content": prompt }),
                    )?;
                    continue;
                } else {
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: "Response reached the token limit again; send a message to continue."
                            .to_string(),
                    });
                }
            }
            if drain_messages(sessions, sink.as_ref(), &cfg.store, chat, &mut follow_up_rx)? > 0 {
                truncation_recovered = false;
                continue;
            }
            if let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PostTurn)
                && !*stopped.borrow()
            {
                for note in hooks.run_post_turn(stopped.clone()).await {
                    sink.emit(HarnessEvent::Notice {
                        chat: chat.id.clone(),
                        text: note.trim().to_string(),
                    });
                }
            }
            let elapsed_ms = turn_started.elapsed().as_millis() as u64;
            let estimated_cost_usd = crate::models::estimate_cost_usd(
                &cfg.endpoint.model,
                &cfg.endpoint.completions_url,
                turn_prompt_tokens,
                turn_completion_tokens,
                turn_cached_tokens,
                turn_cache_write_tokens,
            );
            let metrics = TurnMetrics {
                steps: turn_steps,
                tool_calls: turn_tool_calls,
                elapsed_ms,
                llm_ms: total_llm_ms,
                tool_ms: total_tool_ms,
                prompt_tokens: turn_prompt_tokens,
                completion_tokens: turn_completion_tokens,
                cached_tokens: turn_cached_tokens,
                cache_write_tokens: turn_cache_write_tokens,
                estimated_cost_usd,
            };
            tracing::info!(
                chat = %chat.id,
                phase = "turn_complete",
                steps = metrics.steps,
                elapsed_ms = metrics.elapsed_ms,
                llm_ms = metrics.llm_ms,
                tool_ms = metrics.tool_ms,
                estimated_cost_usd = metrics.estimated_cost_usd,
                "finished turn"
            );
            sink.emit(HarnessEvent::Metrics {
                chat: chat.id.clone(),
                metrics,
            });
            return Ok(());
        }

        // Execute tool calls: contiguous runs of purely read-only calls execute concurrently via
        // `join_all` (preserving deterministic result order); mutating/approval calls execute
        // sequentially. Contiguous `edit`/`write` calls batch their `post-edit` hooks and
        // `post_edit_check` so project-wide checkers run ONCE per edit batch.
        let tool_batch_started = Instant::now();
        let mut pending_steers: Vec<Value> = Vec::new();
        let mut pending_edited_paths: Vec<String> = Vec::new();
        let mut idx = 0usize;
        let total_calls = reply.calls.len();

        while idx < total_calls {
            while let Ok(steer_msg) = steer_rx.try_recv() {
                pending_steers.push(steer_msg);
            }
            if !pending_steers.is_empty() {
                let skipped_count = total_calls - idx;
                for skipped_call in &reply.calls[idx..] {
                    append_and_save(
                        sessions,
                        sink.as_ref(),
                        &cfg.store,
                        chat,
                        json!({
                            "role": "tool",
                            "tool_call_id": skipped_call.id,
                            "content": SKIPPED_STEERED
                        }),
                    )?;
                }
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
                    let futs = slice.iter().map(|call| {
                        let sink = sink.clone();
                        let chat_id = chat_id.clone();
                        let stopped = stopped.clone();
                        let cfg_ref = &cfg;
                        async move {
                            execute_readonly_call(cfg_ref, sink, &chat_id, call, inline_cap, stopped)
                                .await
                        }
                    });
                    let results = join_all(futs).await;
                    for (call, mut result) in slice.iter().zip(results) {
                        if let Some(nudge) = doom_guard.record(&call.name, &call.arguments, &result) {
                            result.push_str("\n\n");
                            result.push_str(&nudge);
                            sink.emit(HarnessEvent::Notice {
                                chat: chat.id.clone(),
                                text: format!("Doom-loop guard nudged model after repeated `{}` calls.", call.name),
                            });
                        }
                        append_and_save(
                            sessions,
                            sink.as_ref(),
                            &cfg.store,
                            chat,
                            json!({ "role": "tool", "tool_call_id": call.id, "content": result }),
                        )?;
                    }
                    idx = run_end;
                    continue;
                }
            }

            let call = &reply.calls[idx];
            let call_path = extract_tool_path(&call.arguments);
            let is_edit_call = matches!(call.name.as_str(), "write" | "edit");
            let next_is_edit = reply
                .calls
                .get(idx + 1)
                .is_some_and(|c| matches!(c.name.as_str(), "write" | "edit"));
            let make_output_cb = || -> OutputCallback {
                let sink = sink.clone();
                let chat_id = chat.id.clone();
                let call_id = call.id.clone();
                Arc::new(move |chunk: &str| {
                    if !chunk.is_empty() {
                        sink.emit(HarnessEvent::ToolOutput {
                            chat: chat_id.clone(),
                            call: call_id.clone(),
                            chunk: chunk.to_string(),
                        });
                    }
                })
            };

            let mut executed = false;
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
            } else if let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PreTool)
                && let PreToolHookOutcome::Block { reason } = hooks
                    .run_pre_tool(&call.name, call_path.as_deref(), stopped.clone())
                    .await
            {
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!("Hook blocked `{}`: {reason}", call.name),
                });
                format!("Error: Blocked by hook ({reason})")
            } else if call.name == "subagent"
                && let Some(sub) = &cfg.subagents
            {
                executed = true;
                let raw = sub.run(chat.id.clone(), call.clone(), stopped.clone()).await;
                offload_if_large(&raw, &call.id, inline_cap)
            } else if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
                match authorize_call(
                    sessions,
                    sink.as_ref(),
                    &cfg,
                    &chat.id,
                    call,
                    Some(provider.needs_approval(&call.name, cfg.approvals)),
                    &mut stopped,
                )
                .await
                {
                    Ok(()) => {
                        executed = true;
                        let raw = provider
                            .run(&call.name, &call.arguments, stopped.clone(), Some(make_output_cb()))
                            .await;
                        offload_if_large(&raw, &call.id, inline_cap)
                    }
                    Err(msg) => msg,
                }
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
                    Ok(()) => {
                        executed = true;
                        cfg.workspace
                            .run_streaming_for_call_opts(
                                &call.id,
                                &call.name,
                                &call.arguments,
                                Some(inline_cap),
                                is_edit_call,
                                stopped.clone(),
                                Some(make_output_cb()),
                            )
                            .await
                    }
                    Err(msg) => msg,
                }
            };

            // Track successful edits in this contiguous run so post-edit hooks and `post_edit_check`
            // execute once when the edit batch completes.
            if executed && is_edit_call && !result.starts_with("Error:") {
                let p = call_path.clone().unwrap_or_default();
                if !pending_edited_paths.contains(&p) {
                    pending_edited_paths.push(p);
                }
            }

            if !next_is_edit && !pending_edited_paths.is_empty() && !*stopped.borrow() {
                if let Some(hooks) = &cfg.hooks
                    && hooks.has_event(HookEvent::PostEdit)
                {
                    if let Some(diag) = hooks
                        .run_post_edit(&call.name, &pending_edited_paths, stopped.clone())
                        .await
                    {
                        result.push_str(&diag);
                    }
                    // Refresh tracked file stamps in case a `post-edit` auto-formatter modified disk.
                    cfg.workspace.refresh_tracked_paths(&pending_edited_paths);
                }
                if let Some(diag) = cfg
                    .workspace
                    .run_post_edit_check_batch(&pending_edited_paths, stopped.clone())
                    .await
                {
                    result.push_str(&diag);
                }
                pending_edited_paths.clear();
            }

            if executed
                && !*stopped.borrow()
                && let Some(hooks) = &cfg.hooks
                && hooks.has_event(HookEvent::PostTool)
                && let Some(diag) = hooks
                    .run_post_tool(&call.name, call_path.as_deref(), stopped.clone())
                    .await
            {
                result.push_str(&diag);
            }

            if let Some(nudge) = doom_guard.record(&call.name, &call.arguments, &result) {
                result.push_str("\n\n");
                result.push_str(&nudge);
                sink.emit(HarnessEvent::Notice {
                    chat: chat.id.clone(),
                    text: format!("Doom-loop guard nudged model after repeated `{}` calls.", call.name),
                });
            }

            append_and_save(
                sessions,
                sink.as_ref(),
                &cfg.store,
                chat,
                json!({ "role": "tool", "tool_call_id": call.id, "content": result }),
            )?;
            idx += 1;
        }

        // Persist any mid-batch steering messages immediately after the tool results.
        for steer_msg in pending_steers {
            append_and_save(sessions, sink.as_ref(), &cfg.store, chat, steer_msg)?;
        }
        let batch_ms = tool_batch_started.elapsed().as_millis() as u64;
        total_tool_ms += batch_ms;
        tracing::debug!(
            chat = %chat.id,
            phase = "tool_batch",
            step,
            tool_calls = total_calls,
            tool_ms = batch_ms,
            "completed tool batch"
        );
    }

    bail!("The agent took {} steps without finishing; send a message to let it continue.", cfg.max_steps)
}

fn replay_policy_for_call(name: &str, cfg: &TurnConfig) -> ReplayPolicy {
    if name == "subagent" && cfg.subagents.is_some() {
        return ReplayPolicy::Safe;
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(name)) {
        return provider.replay_policy(name);
    }
    replay_policy(name)
}

fn call_needs_approval(name: &str, cfg: &TurnConfig) -> bool {
    if name == "subagent" && cfg.subagents.is_some() {
        return false;
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(name)) {
        return provider.needs_approval(name, cfg.approvals);
    }
    cfg.approvals.asks(name)
}

fn extract_tool_path(raw_args: &str) -> Option<String> {
    serde_json::from_str::<Value>(raw_args)
        .ok()
        .and_then(|v| v.get("path").and_then(Value::as_str).map(str::to_string))
}

async fn authorize_call(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    cfg: &TurnConfig,
    chat_id: &str,
    call: &ToolCall,
    provider_needs_approval: Option<bool>,
    stopped: &mut watch::Receiver<bool>,
) -> Result<(), String> {
    let session_prefixes = sessions.session_allowed_prefixes();
    let session_tools = sessions.session_allowed_tools();
    let session_auto = sessions.is_auto_allow_session();

    match cfg.approval_rules.evaluate(
        &call.name,
        &call.arguments,
        cfg.approvals,
        provider_needs_approval,
        &session_prefixes,
        &session_tools,
        session_auto,
    ) {
        ApprovalDecision::Allow => Ok(()),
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
            if sessions.wait_approval(sink, chat_id, call, stopped).await {
                Ok(())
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
) -> String {
    if *stopped.borrow() {
        return NOT_RUN.to_string();
    }
    if call.name == "subagent"
        && let Some(sub) = &cfg.subagents
    {
        let raw = sub.run(chat_id.to_string(), call.clone(), stopped).await;
        return offload_if_large(&raw, &call.id, inline_cap);
    }
    if let Some(provider) = cfg.extra_tools.iter().find(|p| p.handles(&call.name)) {
        let cb_sink = sink.clone();
        let cb_chat = chat_id.to_string();
        let cb_call = call.id.clone();
        let cb: OutputCallback = Arc::new(move |chunk: &str| {
            if !chunk.is_empty() {
                cb_sink.emit(HarnessEvent::ToolOutput {
                    chat: cb_chat.clone(),
                    call: cb_call.clone(),
                    chunk: chunk.to_string(),
                });
            }
        });
        let raw = provider
            .run(&call.name, &call.arguments, stopped, Some(cb))
            .await;
        return offload_if_large(&raw, &call.id, inline_cap);
    }
    cfg.workspace
        .run_streaming_for_call(&call.id, &call.name, &call.arguments, Some(inline_cap), stopped, None)
        .await
}

/// Runs an explicit manual compaction (e.g. from `/compact`) on an idle chat.
pub async fn compact_chat(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    keep_recent_messages: usize,
) -> anyhow::Result<Option<String>> {
    compact_chat_with_focus(store, endpoint, chat, keep_recent_messages, None).await
}

/// Runs an explicit manual compaction with optional user focus instructions (`/compact <focus>`),
/// using token-budgeted split-turn planning and cumulative read/modified file tracking.
pub async fn compact_chat_with_focus(
    store: &ChatStore,
    endpoint: &ModelEndpoint,
    chat: &mut Chat,
    keep_recent_messages: usize,
    focus_instructions: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let budget = ContextBudget::for_window_and_wire(endpoint.context_window, endpoint.wire_protocol());
    let Some(plan) = context::plan_compaction(
        chat,
        budget.keep_recent_tokens,
        keep_recent_messages.max(2),
    ) else {
        return Ok(None);
    };
    let client = crate::wire::http_client();
    let summary =
        run_compaction_summary_with_plan(&client, endpoint, chat, &plan, focus_instructions).await?;
    chat.set_compaction_with_files(
        plan.split_index,
        summary.clone(),
        plan.read_files,
        plan.modified_files,
    );
    store.save(chat)?;
    Ok(Some(summary))
}

async fn run_compaction_summary_with_plan(
    client: &reqwest::Client,
    endpoint: &ModelEndpoint,
    chat: &Chat,
    plan: &CompactionPlan,
    focus_instructions: Option<&str>,
) -> anyhow::Result<String> {
    let prompt_msgs = context::build_compaction_prompt_with_options(
        chat,
        plan,
        endpoint.context_window,
        focus_instructions,
    );
    let system_prompt = prompt_msgs
        .first()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let user_prompt = prompt_msgs
        .get(1)
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let summary = crate::wire::complete_text(client, endpoint, system_prompt, user_prompt, 1024, None)
        .await
        .context("compaction summary request failed")?;
    anyhow::ensure!(!summary.is_empty(), "empty compaction summary");
    Ok(summary)
}

fn drain_messages(
    sessions: &SessionManager,
    sink: &dyn EventSink,
    store: &ChatStore,
    chat: &mut Chat,
    rx: &mut mpsc::UnboundedReceiver<Value>,
) -> anyhow::Result<usize> {
    let mut count = 0;
    while let Ok(msg) = rx.try_recv() {
        append_and_save(sessions, sink, store, chat, msg)?;
        count += 1;
    }
    Ok(count)
}

fn append_and_save(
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
    store.save(chat)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    /// Prompt tokens served from provider prompt cache (`cached_tokens` / `cache_read_input_tokens`)
    /// or local KV cache (`llama-server` `timings.cache_n`).
    pub cached_tokens: u64,
    /// Prompt tokens written into provider prompt cache (e.g. Anthropic `cache_creation_input_tokens`).
    pub cache_write_tokens: u64,
}

impl TokenUsage {
    /// Percentage of prompt tokens served from cache, when both prompt and cached tokens are known.
    pub fn cache_hit_percent(&self) -> Option<u64> {
        if self.prompt_tokens > 0 && self.cached_tokens > 0 {
            Some(((self.cached_tokens.min(self.prompt_tokens) as f64 / self.prompt_tokens as f64) * 100.0).round() as u64)
        } else {
            None
        }
    }
}

/// Normalized reason a model stopped generating a streamed reply across wire protocols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Normal end of turn (`"stop"`, `"end_turn"`, `"stop_sequence"`, `"completed"`).
    Stop,
    /// Model paused to invoke tool calls (`"tool_calls"`, `"tool_use"`, `"function_call"`).
    ToolCalls,
    /// Output or context token limit reached (`"length"`, `"max_tokens"`, `"max_output_tokens"`).
    Length,
    /// Provider-specific or unrecognized stop reason (e.g. `"content_filter"`, `"refusal"`).
    Other(String),
}

impl StopReason {
    pub fn is_length(&self) -> bool {
        matches!(self, Self::Length)
    }

    pub fn from_openai_finish_reason(raw: &str) -> Self {
        match raw {
            "stop" => Self::Stop,
            "tool_calls" | "function_call" => Self::ToolCalls,
            "length" => Self::Length,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn from_anthropic_stop_reason(raw: &str) -> Self {
        match raw {
            "end_turn" | "stop_sequence" => Self::Stop,
            "tool_use" => Self::ToolCalls,
            "max_tokens" | "model_context_window_exceeded" => Self::Length,
            other => Self::Other(other.to_string()),
        }
    }

    pub fn from_responses_status(
        status: Option<&str>,
        incomplete_reason: Option<&str>,
        has_calls: bool,
    ) -> Option<Self> {
        if matches!(incomplete_reason, Some("max_output_tokens" | "length")) {
            return Some(Self::Length);
        }
        match status {
            Some("incomplete") => Some(match incomplete_reason {
                Some(r) if !r.is_empty() => Self::Other(r.to_string()),
                _ => Self::Length,
            }),
            Some("completed") => Some(if has_calls {
                Self::ToolCalls
            } else {
                Self::Stop
            }),
            Some(other) if !other.is_empty() => Some(Self::Other(other.to_string())),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
pub struct StreamReply {
    pub content: String,
    pub reasoning: String,
    /// Optional cryptographic signature for Anthropic `thinking` blocks (required for multi-step tool turns).
    pub reasoning_signature: Option<String>,
    pub calls: Vec<ToolCall>,
    pub usage: Option<TokenUsage>,
    /// Normalized stop/finish reason reported by the wire adapter (`Stop`, `ToolCalls`, `Length`, `Other`).
    pub stop_reason: Option<StopReason>,
}

impl StreamReply {
    /// Returns true when the server reported output or context truncation (`StopReason::Length`).
    pub fn is_truncated(&self) -> bool {
        self.stop_reason.as_ref().is_some_and(StopReason::is_length)
    }
}

fn is_valid_json_object(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && serde_json::from_str::<Value>(trimmed).is_ok_and(|v| v.is_object())
}

fn is_truncated_tool_call(reply: &StreamReply, call: &ToolCall) -> bool {
    reply.is_truncated() && !is_valid_json_object(&call.arguments)
}

/// Finds the first `\n\n` or `\r\n\r\n` boundary in a raw byte buffer so multi-byte UTF-8
/// characters split across HTTP chunks are never decoded mid-sequence.
pub fn find_sse_event_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] == b'\n' && buf[i + 1] == b'\n' {
            return Some((i, i + 2));
        }
        if i + 3 < buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, i + 4));
        }
        i += 1;
    }
    None
}

pub fn consume_sse_event(
    raw: &[u8],
    reply: &mut StreamReply,
    calls: &mut Vec<ToolCall>,
) -> anyhow::Result<()> {
    let event = String::from_utf8_lossy(raw);
    for data in event.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim) {
        if data == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(error) = value.get("error") {
            bail!(
                "the model server said: {}",
                error["message"].as_str().unwrap_or("an error")
            );
        }
        if let Some(usage) = value.get("usage").and_then(Value::as_object) {
            let prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            let completion_tokens = usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .or_else(|| {
                    value
                        .get("timings")
                        .and_then(|t| t.get("cache_n"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or_else(|| reply.usage.map_or(0, |u| u.cached_tokens));
            let total_tokens = usage
                .get("total_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(prompt_tokens + completion_tokens);
            if total_tokens > 0 {
                reply.usage = Some(TokenUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    cached_tokens,
                    cache_write_tokens: 0,
                });
            }
        } else if let Some(cache_n) = value
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(Value::as_u64)
            && cache_n > 0
        {
            if let Some(u) = reply.usage.as_mut() {
                u.cached_tokens = cache_n;
            } else {
                let prompt_n = value
                    .get("timings")
                    .and_then(|t| t.get("prompt_n"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let pred_n = value
                    .get("timings")
                    .and_then(|t| t.get("predicted_n"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let prompt_tokens = cache_n + prompt_n;
                if prompt_tokens + pred_n > 0 {
                    reply.usage = Some(TokenUsage {
                        prompt_tokens,
                        completion_tokens: pred_n,
                        total_tokens: prompt_tokens + pred_n,
                        cached_tokens: cache_n,
                        cache_write_tokens: 0,
                    });
                }
            }
        }
        if let Some(choices) = value.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(reason) = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    reply.stop_reason = Some(StopReason::from_openai_finish_reason(reason));
                }
            }
        }
        read_delta(&value["choices"][0]["delta"], reply, calls);
    }
    Ok(())
}

pub fn read_delta(delta: &Value, reply: &mut StreamReply, calls: &mut Vec<ToolCall>) {
    if let Some(text) = delta["content"].as_str() {
        reply.content.push_str(text);
    }
    if let Some(text) = delta["reasoning_content"]
        .as_str()
        .or_else(|| delta["reasoning"].as_str())
    {
        reply.reasoning.push_str(text);
    }
    for part in delta["tool_calls"].as_array().into_iter().flatten() {
        let index = part["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
        if calls.len() <= index {
            calls.resize(index + 1, ToolCall::default());
        }
        let call = &mut calls[index];
        if let Some(id) = part["id"].as_str() {
            call.id = id.to_string();
        }
        if let Some(name) = part["function"]["name"].as_str() {
            call.name.push_str(name);
        }
        if let Some(arguments) = part["function"]["arguments"].as_str() {
            call.arguments.push_str(arguments);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_streamed_tool_calls_and_usage() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        for delta in [
            json!({"reasoning_content": "Look first."}),
            json!({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read", "arguments": "{\"pa"}}]}),
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"x\"}"}}]}),
            json!({"tool_calls": [{"index": 1, "id": "b", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"content": "Done."}),
        ] {
            read_delta(&delta, &mut reply, &mut calls);
        }
        assert_eq!((reply.content.as_str(), reply.reasoning.as_str()), ("Done.", "Look first."));
        assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("read", "{\"path\": \"x\"}"));
        assert_eq!(calls[1].id, "b");

        let usage_event = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":300,\"total_tokens\":1500}}";
        consume_sse_event(usage_event, &mut reply, &mut calls).unwrap();
        assert_eq!(reply.usage.unwrap().total_tokens, 1500);
    }

    #[test]
    fn steering_and_follow_up_deliver_messages_into_running_turn() {
        let mgr = SessionManager::new();
        assert!(!mgr.steer("c1", json!({"role": "user", "content": "nope"})));
        assert!(!mgr.follow_up("c1", json!({"role": "user", "content": "nope"})));
        let (_stop, mut steer_rx, mut follow_up_rx) = mgr.begin_turn("c1", "p1").unwrap();
        assert!(mgr.steer("c1", json!({"role": "user", "content": "focus on tests"})));
        assert!(mgr.follow_up("c1", json!({"role": "user", "content": "then format"})));
        let msg = steer_rx.try_recv().unwrap();
        assert_eq!(msg["content"], "focus on tests");
        let fu = follow_up_rx.try_recv().unwrap();
        assert_eq!(fu["content"], "then format");

        // Per-subagent cancel token fires independently.
        let sub_rx = mgr.register_subagent_cancel("sub_1");
        assert!(!*sub_rx.borrow());
        assert!(mgr.cancel_subagent("sub_1"));
        assert!(*sub_rx.borrow());
        mgr.unregister_subagent_cancel("sub_1");
        assert!(!mgr.cancel_subagent("sub_1"));

        mgr.end_turn("c1");
    }

    #[test]
    fn doom_loop_guard_nudges_on_third_identical_call() {
        let mut guard = DoomLoopGuard::default();
        assert!(guard.record("edit", r#"{"path": "a.rs"}"#, "Error: miss").is_none());
        assert!(guard.record("edit", r#"{"path":"a.rs"}"#, "Error: miss").is_none());
        let nudge = guard.record("edit", r#"{"path":"a.rs"}"#, "Error: miss");
        assert!(nudge.is_some());
        assert!(nudge.unwrap().contains("3× in a row"));
        // Changing args resets streak.
        assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_none());
        assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_none());
        assert!(guard.record("edit", r#"{"path":"b.rs"}"#, "ok").is_some());
    }

    struct NoopSink;
    impl EventSink for NoopSink {
        fn emit(&self, _event: HarnessEvent) {}
    }

    struct SlowSubagent {
        active: Arc<std::sync::atomic::AtomicUsize>,
        peak: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl SubagentHandler for SlowSubagent {
        fn run(
            &self,
            _chat_id: String,
            call: ToolCall,
            _cancel: watch::Receiver<bool>,
        ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
            Box::pin(async move {
                let cur = self.active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                self.peak.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(60)).await;
                self.active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                format!("sub-result:{}", call.id)
            })
        }
    }

    async fn spawn_engine_mock_sse(responses: Vec<String>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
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
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse_body.len(),
                    sse_body
                );
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}/v1/chat/completions")
    }

    #[tokio::test]
    async fn readonly_batch_executes_concurrently_in_deterministic_order() {
        let dir = std::env::temp_dir().join(format!("entropy-par-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();

        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"description\\\":\\\"s1\\\",\\\"prompt\\\":\\\"p1\\\"}\"}},",
            "{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}},",
            "{\"index\":2,\"id\":\"c3\",\"function\":{\"name\":\"subagent\",\"arguments\":\"{\\\"description\\\":\\\"s2\\\",\\\"prompt\\\":\\\"p2\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"All done.\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let url = spawn_engine_mock_sse(vec![step1, step2]).await;

        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sub = Arc::new(SlowSubagent {
            active: active.clone(),
            peak: peak.clone(),
        });

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "check"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: false,
            subagents: Some(sub),
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 10,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        // Both subagents ran concurrently!
        assert!(peak.load(std::sync::atomic::Ordering::SeqCst) >= 2);
        // Tool responses preserved exact deterministic call order: c1, c2, c3.
        let tool_ids: Vec<&str> = chat
            .messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .filter_map(|m| m["tool_call_id"].as_str())
            .collect();
        assert_eq!(tool_ids, vec!["c1", "c2", "c3"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mid_batch_steer_skips_remaining_calls_and_followup_waits_for_empty_calls() {
        let dir = std::env::temp_dir().join(format!("entropy-steer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f.txt"), "hello\n").unwrap();

        // Step 1 issues two mutating write calls; steer is injected right before batch starts
        // so both calls are skipped, and follow-up waits until step 2 finishes with empty calls!
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"w1\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"one.txt\\\",\\\"content\\\":\\\"1\\\"}\"}},",
            "{\"index\":1,\"id\":\"w2\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"path\\\":\\\"two.txt\\\",\\\"content\\\":\\\"2\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Acknowledged steer.\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"Handled follow-up.\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "write two files"}));
        store.save(&mut chat).unwrap();

        let sessions = Arc::new(SessionManager::new());
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        // Queue a follow-up right away; it must NOT fire until reply.calls is empty!
        sessions.follow_up(&chat.id, json!({"role": "user", "content": "follow up task"}));

        // Use a custom tool provider that triggers a steer on call #1 so call #2 is skipped mid-batch!
        struct SteerInjectingTool {
            sessions: Arc<SessionManager>,
            chat_id: String,
        }
        impl ToolProvider for SteerInjectingTool {
            fn definitions(&self) -> Vec<Value> {
                vec![]
            }
            fn handles(&self, name: &str) -> bool {
                name == "write"
            }
            fn needs_approval(&self, _name: &str, policy: ApprovalPolicy) -> bool {
                policy != ApprovalPolicy::Never
            }
            fn run(
                &self,
                _name: &str,
                arguments: &str,
                _cancel: watch::Receiver<bool>,
                _on_output: Option<OutputCallback>,
            ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
                let args = arguments.to_string();
                Box::pin(async move {
                    if args.contains("one.txt") {
                        self.sessions.steer(
                            &self.chat_id,
                            json!({"role": "user", "content": "stop writing, pivot now"}),
                        );
                    }
                    format!("ran:{args}")
                })
            }
        }

        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: false,
            subagents: None,
            extra_tools: vec![Arc::new(SteerInjectingTool {
                sessions: sessions.clone(),
                chat_id: chat.id.clone(),
            })],
            hooks: None,
            max_steps: 10,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        // Call w1 ran, call w2 was skipped due to mid-batch steer!
        let w1 = chat.messages.iter().find(|m| m["tool_call_id"] == "w1").unwrap();
        let w2 = chat.messages.iter().find(|m| m["tool_call_id"] == "w2").unwrap();
        assert!(w1["content"].as_str().unwrap().starts_with("ran:"));
        assert!(w2["content"].as_str().unwrap().contains("Skipped: the user sent a new steering message"));

        // Follow-up appeared AFTER "Acknowledged steer." and was answered with "Handled follow-up."
        let idx_ack = chat
            .messages
            .iter()
            .position(|m| m["content"] == "Acknowledged steer.")
            .unwrap();
        let idx_fu = chat
            .messages
            .iter()
            .position(|m| m["content"] == "follow up task")
            .unwrap();
        let idx_fu_reply = chat
            .messages
            .iter()
            .position(|m| m["content"] == "Handled follow-up.")
            .unwrap();
        assert!(idx_ack < idx_fu && idx_fu < idx_fu_reply);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn approval_policy_matches_tool_kinds() {
        assert!(ApprovalPolicy::Commands.asks("bash") && !ApprovalPolicy::Commands.asks("edit"));
        assert!(ApprovalPolicy::Everything.asks("write") && !ApprovalPolicy::Everything.asks("grep"));
        assert!(!ApprovalPolicy::Never.asks("bash"));
    }

    #[test]
    fn sse_byte_buffer_preserves_split_utf8() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let stream = "data: {\"choices\":[{\"delta\":{\"content\":\"café — done\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}";
        let mut buffer = Vec::new();
        for chunk in stream.as_bytes().chunks(3) {
            buffer.extend_from_slice(chunk);
            while let Some((start, end)) = find_sse_event_end(&buffer) {
                let event: Vec<u8> = buffer.drain(..end).collect();
                consume_sse_event(&event[..start], &mut reply, &mut calls).unwrap();
            }
        }
        if !buffer.is_empty() {
            consume_sse_event(&buffer, &mut reply, &mut calls).unwrap();
        }
        assert_eq!(reply.content, "café — done!");
    }

    #[test]
    fn captures_cached_tokens_from_openai_and_llamacpp_timings() {
        let mut reply = StreamReply::default();
        let mut calls = Vec::new();
        let openai_ev = br#"data: {"choices":[],"usage":{"prompt_tokens":2000,"completion_tokens":100,"total_tokens":2100,"prompt_tokens_details":{"cached_tokens":1600}}}"#;
        consume_sse_event(openai_ev, &mut reply, &mut calls).unwrap();
        let u = reply.usage.unwrap();
        assert_eq!(u.cached_tokens, 1600);
        assert_eq!(u.cache_hit_percent(), Some(80));

        let mut llama_reply = StreamReply::default();
        let llama_ev = br#"data: {"choices":[],"timings":{"cache_n":900,"prompt_n":100,"predicted_n":40}}"#;
        consume_sse_event(llama_ev, &mut llama_reply, &mut calls).unwrap();
        let lu = llama_reply.usage.unwrap();
        assert_eq!(lu.prompt_tokens, 1000);
        assert_eq!(lu.cached_tokens, 900);
        assert_eq!(lu.cache_hit_percent(), Some(90));
    }

    #[tokio::test]
    async fn recovers_from_server_context_overflow_and_persists_prune_state() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = std::env::temp_dir().join(format!("entropy-overflow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_bodies = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_clone = captured_bodies.clone();
        tokio::spawn(async move {
            for attempt in 0..2 {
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
                if let Some(end) = header_end {
                    let body = String::from_utf8_lossy(&raw[end..]).into_owned();
                    captured_clone.lock().unwrap().push(body);
                }
                let http = if attempt == 0 {
                    let body = r#"{"error":{"message":"request exceeds the available context size (n_ctx=8192)"}}"#;
                    format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered after pruning.\"}}]}\n\ndata: [DONE]\n\n";
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": "big line\n".repeat(400)}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "t2", "content": "recent small"}),
            json!({"role": "user", "content": "continue"}),
        ];
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store: store.clone(),
            endpoint: ModelEndpoint::new(
                format!("http://{addr}/v1/chat/completions"),
                "",
                "local",
                65_536,
            ),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: false,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 5,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        assert_eq!(
            chat.messages.last().unwrap()["content"].as_str(),
            Some("Recovered after pruning.")
        );
        // PruneState persisted on `chat` and on disk so the next turn reuses the pruned prefix!
        assert_eq!(chat.prune_state.pruned_count(), 1);
        let reloaded = store.load("p1", &chat.id).unwrap();
        assert_eq!(reloaded.prune_state.pruned_count(), 1);
        assert_eq!(reloaded.prune_state.epoch, 1);

        let bodies = captured_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[1].contains("Earlier tool output pruned"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn headless_mode_auto_allows_safe_commands_declines_prompted_and_blocks_dangerous() {
        let dir = std::env::temp_dir().join(format!("entropy-headless-auth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"b1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo safe_ok\\\"}\"}},",
            "{\"index\":1,\"id\":\"b2\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"touch should_not_exist.txt\\\"}\"}},",
            "{\"index\":2,\"id\":\"b3\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf /\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Finished.\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let url = spawn_engine_mock_sse(vec![step1, step2]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "run checks"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let runner = Arc::new(crate::tools::LocalShellRunner::new(&dir));
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            Some(runner),
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Commands,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 5,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        let b1 = chat.messages.iter().find(|m| m["tool_call_id"] == "b1").unwrap()["content"].as_str().unwrap();
        let b2 = chat.messages.iter().find(|m| m["tool_call_id"] == "b2").unwrap()["content"].as_str().unwrap();
        let b3 = chat.messages.iter().find(|m| m["tool_call_id"] == "b3").unwrap()["content"].as_str().unwrap();
        assert!(b1.contains("safe_ok"), "expected safe command to run, got: {b1}");
        assert!(b2.contains("interactive approval is required in headless mode"), "got: {b2}");
        assert!(b3.contains("Blocked by safety rule"), "got: {b3}");
        assert!(!dir.join("should_not_exist.txt").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn batches_post_edit_check_across_contiguous_edits_and_runs_lifecycle_hooks() {
        let dir = std::env::temp_dir().join(format!("entropy-batch-hooks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "a1\n").unwrap();
        std::fs::write(dir.join("b.txt"), "b1\n").unwrap();
        let check_log = dir.join("check_runs.txt");
        let turn_log = dir.join("turn_done.txt");

        // Step 1 issues TWO contiguous edits (`a.txt` and `b.txt`) + one blocked `bash` call.
        // Step 2 edits `a.txt` again AFTER the `post-edit` formatter hook modified it (verifying
        // `refresh_tracked_paths` prevents false stale-file errors!).
        let step1 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"e1\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"a1\\\",\\\"new_string\\\":\\\"a2\\\"}\"}},",
            "{\"index\":1,\"id\":\"e2\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"b.txt\\\",\\\"old_string\\\":\\\"b1\\\",\\\"new_string\\\":\\\"b2\\\"}\"}},",
            "{\"index\":2,\"id\":\"x1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo blocked\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step2 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
            "{\"index\":0,\"id\":\"e3\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"formatted\\\",\\\"new_string\\\":\\\"final\\\"}\"}}",
            "]}}]}\n\ndata: [DONE]\n\n"
        )
        .to_string();
        let step3 = "data: {\"choices\":[{\"delta\":{\"content\":\"All edits verified.\"}}]}\n\ndata: [DONE]\n\n".to_string();
        let url = spawn_engine_mock_sse(vec![step1, step2, step3]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages.push(json!({"role": "user", "content": "edit two files"}));
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let runner: Arc<dyn crate::tools::CommandRunner> = Arc::new(crate::tools::LocalShellRunner::new(&dir));
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            Some(runner.clone()),
            true,
        )
        .unwrap()
        .with_read_tracker(sessions.file_tracker())
        .with_post_edit_check(
            format!("echo check >> '{}'", check_log.display()),
            Duration::from_secs(5),
        );

        let hooks = HookRunner::new(
            vec![
                crate::hooks::HookConfig {
                    event: HookEvent::PreTool,
                    command: "echo 'no bash allowed' && exit 1".into(),
                    tools: vec!["bash".into()],
                    timeout_secs: Some(5),
                    enabled: true,
                },
                // Auto-formatter simulation: appends `formatted` to edited file.
                crate::hooks::HookConfig {
                    event: HookEvent::PostEdit,
                    command: "echo formatted >> {{path}}".into(),
                    tools: Vec::new(),
                    timeout_secs: Some(5),
                    enabled: true,
                },
                crate::hooks::HookConfig {
                    event: HookEvent::PostTurn,
                    command: format!("echo done > '{}'", turn_log.display()),
                    tools: Vec::new(),
                    timeout_secs: Some(5),
                    enabled: true,
                },
            ],
            runner,
        );

        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "test", 32_768),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: Some(hooks),
            max_steps: 5,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        // `post_edit_check` ran ONCE for the 2-edit batch in step 1, and ONCE for step 2 = 2 total (not 3!).
        let checks = std::fs::read_to_string(&check_log).unwrap();
        assert_eq!(checks.lines().count(), 2, "expected 2 batched checks, got:\n{checks}");

        // `pre-tool` hook blocked `bash`.
        let x1 = chat.messages.iter().find(|m| m["tool_call_id"] == "x1").unwrap()["content"].as_str().unwrap();
        assert!(x1.contains("Blocked by hook") && x1.contains("no bash allowed"), "got: {x1}");

        // Step 2 edit succeeded on `a.txt` right after `post-edit` formatter mutated it!
        let e3 = chat.messages.iter().find(|m| m["tool_call_id"] == "e3").unwrap()["content"].as_str().unwrap();
        assert!(e3.starts_with("Edited a.txt"), "expected edit after formatter to succeed, got: {e3}");

        // `post-turn` hook ran when the turn finished.
        assert_eq!(std::fs::read_to_string(&turn_log).unwrap().trim(), "done");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn auto_compaction_resets_stale_reported_tokens_and_tracks_files() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = std::env::temp_dir().join(format!("entropy-compact-reset-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(dir.join("b.txt"), "beta\n").unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let compaction_calls = Arc::new(AtomicUsize::new(0));
        let compaction_calls_srv = compaction_calls.clone();

        tokio::spawn(async move {
            let mut stream_step = 0usize;
            loop {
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
                let body_str = header_end
                    .map(|e| String::from_utf8_lossy(&raw[e..]).to_string())
                    .unwrap_or_default();
                let req_json: Value = serde_json::from_str(&body_str).unwrap_or_default();
                let is_stream = req_json["stream"].as_bool().unwrap_or(false);

                let http = if !is_stream {
                    compaction_calls_srv.fetch_add(1, Ordering::SeqCst);
                    let json_body = r#"{"choices":[{"message":{"content":"Compacted summary of earlier work."}}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    )
                } else {
                    stream_step += 1;
                    let sse = match stream_step {
                        1 => concat!(
                            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
                            "{\"index\":0,\"id\":\"r1\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}",
                            "]}}]}\n\n",
                            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6600,\"completion_tokens\":200,\"total_tokens\":6800}}\n\n",
                            "data: [DONE]\n\n"
                        ),
                        2 => concat!(
                            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[",
                            "{\"index\":0,\"id\":\"r2\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"b.txt\\\"}\"}}",
                            "]}}]}\n\n",
                            "data: [DONE]\n\n"
                        ),
                        _ => "data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n",
                    };
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    )
                };
                let _ = sock.write_all(http.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "Inspect notes and edit app.rs"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "h1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"notes.txt"}"#}},
                    {"id": "h2", "type": "function", "function": {"name": "edit", "arguments": r#"{"path":"app.rs","old_text":"a","new_text":"b"}"#}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "h1", "content": "notes content"}),
            json!({"role": "tool", "tool_call_id": "h2", "content": "Edited app.rs"}),
            json!({"role": "assistant", "content": "Updated app.rs."}),
            json!({"role": "user", "content": "Now inspect a.txt and b.txt"}),
        ];
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            false,
        )
        .unwrap();

        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(
                format!("http://{addr}/v1/chat/completions"),
                "",
                "local-12b",
                8_000,
            ),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 5,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        assert_eq!(
            compaction_calls.load(Ordering::SeqCst),
            1,
            "expected exactly 1 compaction (stale reported tokens must be cleared after compacting)"
        );
        let comp = chat.compaction.as_ref().expect("expected compaction checkpoint");
        assert_eq!(comp.modified_files, vec!["app.rs"]);
        assert_eq!(comp.read_files, vec!["notes.txt"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn captures_openai_finish_reason_variants_and_preserves_across_usage_chunk() {
        for (raw, expected) in [
            ("stop", StopReason::Stop),
            ("tool_calls", StopReason::ToolCalls),
            ("length", StopReason::Length),
            ("content_filter", StopReason::Other("content_filter".into())),
        ] {
            let mut reply = StreamReply::default();
            let mut calls = Vec::new();
            let finish_ev = format!(
                r#"data: {{"choices":[{{"index":0,"delta":{{}},"finish_reason":"{raw}"}}]}}"#
            );
            consume_sse_event(finish_ev.as_bytes(), &mut reply, &mut calls).unwrap();
            assert_eq!(reply.stop_reason, Some(expected.clone()));
            // Trailing usage chunk with empty choices must not clear stop_reason.
            consume_sse_event(
                br#"data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}}"#,
                &mut reply,
                &mut calls,
            )
            .unwrap();
            assert_eq!(reply.stop_reason, Some(expected));
        }
    }

    async fn spawn_engine_mock_sse_at(
        path: &str,
        responses: Vec<String>,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_srv = captured.clone();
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
                if let Some(end) = header_end {
                    captured_srv
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&raw[end..]).into_owned());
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
        (format!("http://{addr}{path}"), captured)
    }

    #[tokio::test]
    async fn recovers_from_truncated_tool_call_across_all_three_wire_formats() {
        let cases: Vec<(&str, &str, Vec<String>)> = vec![
            (
                "openai",
                "/v1/chat/completions",
                vec![
                    concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
                        "{\"index\":0,\"id\":\"e_trunc\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"cut off\"}}",
                        "]},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
                        "{\"index\":0,\"id\":\"e_ok\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}",
                        "]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
                    )
                    .to_string(),
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Patched a.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
                ],
            ),
            (
                "anthropic",
                "/v1/messages",
                vec![
                    concat!(
                        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":50}}}\n\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_trunc\",\"name\":\"edit\",\"input\":{}}}\n\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"new_string\\\":\\\"cut\"}}\n\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":200}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":90}}}\n\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_ok\",\"name\":\"edit\",\"input\":{}}}\n\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}\n\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":40}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":120}}}\n\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Patched a.txt.\"}}\n\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":10}}\n\n"
                    )
                    .to_string(),
                ],
            ),
            (
                "responses",
                "/v1/responses",
                vec![
                    concat!(
                        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"fc_trunc\",\"name\":\"edit\",\"arguments\":\"\"}}\n\n",
                        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"new_string\\\":\\\"cut\"}\n\n",
                        "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":60,\"output_tokens\":180,\"total_tokens\":240}}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"fc_ok\",\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\",\\\"old_string\\\":\\\"hello\\\",\\\"new_string\\\":\\\"world\\\"}\"}}\n\n",
                        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":100,\"output_tokens\":40,\"total_tokens\":140}}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Patched a.txt.\"}\n\n",
                        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":130,\"output_tokens\":12,\"total_tokens\":142}}}\n\n"
                    )
                    .to_string(),
                ],
            ),
        ];

        for (label, path, responses) in cases {
            let dir = std::env::temp_dir().join(format!(
                "entropy-trunc-tool-{label}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("a.txt"), "hello\n").unwrap();

            let (url, captured) = spawn_engine_mock_sse_at(path, responses).await;
            let store = ChatStore::at(dir.join("chats"));
            let mut chat = Chat::new("p1");
            chat.messages.push(json!({"role": "user", "content": "patch a.txt"}));
            store.save(&mut chat).unwrap();

            let sessions = SessionManager::new();
            let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
            let ws = Workspace::new(
                &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
                None,
                true,
            )
            .unwrap();
            let cfg = TurnConfig {
                store,
                endpoint: ModelEndpoint::new(url, "", "test-model", 32_768),
                system_prompt: "sys".into(),
                workspace: ws,
                approvals: ApprovalPolicy::Never,
                approval_rules: ApprovalRules::default(),
                non_interactive: true,
                subagents: None,
                extra_tools: Vec::new(),
                hooks: None,
                max_steps: 6,
            };

            run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
                .await
                .unwrap();
            sessions.end_turn(&chat.id);

            let tool_msgs: Vec<&str> = chat
                .messages
                .iter()
                .filter(|m| m["role"] == "tool")
                .filter_map(|m| m["content"].as_str())
                .collect();
            assert_eq!(tool_msgs.len(), 2, "{label}: expected 2 tool messages");
            assert!(
                tool_msgs[0].contains("truncated") && tool_msgs[0].contains("smaller edit"),
                "{label}: expected truncation guidance, got: {}",
                tool_msgs[0]
            );
            assert!(
                tool_msgs[1].starts_with("Edited a.txt"),
                "{label}: expected retry edit to succeed, got: {}",
                tool_msgs[1]
            );
            assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "world\n");
            assert_eq!(
                chat.messages.last().unwrap()["content"].as_str(),
                Some("Patched a.txt.")
            );

            // Second outgoing request must carry the synthetic truncation error and valid JSON arguments.
            let bodies = captured.lock().unwrap();
            assert_eq!(bodies.len(), 3, "{label}: expected 3 LLM requests");
            assert!(bodies[1].contains("truncated"), "{label}: retry request missing synthetic error");
            assert!(
                !bodies[1].contains("cut off"),
                "{label}: truncated raw JSON must be sanitized in outgoing history"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test]
    async fn recovers_from_truncated_mid_text_once_across_wire_formats_and_prunes_near_ceiling() {
        // Part 1: Verify single-shot continuation across OpenAI, Anthropic, and Responses,
        // even if the continuation itself ALSO hits StopReason::Length (must stop after 1 recovery).
        let wire_cases: Vec<(&str, &str, Vec<String>)> = vec![
            (
                "openai",
                "/v1/chat/completions",
                vec![
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"First half of answer...\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n".to_string(),
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Second half still long...\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n".to_string(),
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Should not be requested\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string(),
                ],
            ),
            (
                "anthropic",
                "/v1/messages",
                vec![
                    concat!(
                        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":50}}}\n\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Part 1.\"}}\n\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":100}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":80}}}\n\n",
                        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Part 2.\"}}\n\n",
                        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":40}}\n\n"
                    )
                    .to_string(),
                ],
            ),
            (
                "responses",
                "/v1/responses",
                vec![
                    concat!(
                        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Part 1.\"}\n\n",
                        "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":50,\"output_tokens\":100,\"total_tokens\":150}}}\n\n"
                    )
                    .to_string(),
                    concat!(
                        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Part 2.\"}\n\n",
                        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":80,\"output_tokens\":40,\"total_tokens\":120}}}\n\n"
                    )
                    .to_string(),
                ],
            ),
        ];

        for (label, path, responses) in wire_cases {
            let dir = std::env::temp_dir().join(format!(
                "entropy-trunc-text-{label}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let (url, captured) = spawn_engine_mock_sse_at(path, responses).await;
            let store = ChatStore::at(dir.join("chats"));
            let mut chat = Chat::new("p1");
            chat.messages.push(json!({"role": "user", "content": "explain architecture"}));
            store.save(&mut chat).unwrap();

            let sessions = SessionManager::new();
            let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
            let ws = Workspace::new(
                &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
                None,
                true,
            )
            .unwrap();
            let cfg = TurnConfig {
                store,
                endpoint: ModelEndpoint::new(url, "", "test-model", 32_768),
                system_prompt: "sys".into(),
                workspace: ws,
                approvals: ApprovalPolicy::Never,
                approval_rules: ApprovalRules::default(),
                non_interactive: true,
                subagents: None,
                extra_tools: Vec::new(),
                hooks: None,
                max_steps: 6,
            };

            run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
                .await
                .unwrap();
            sessions.end_turn(&chat.id);

            let bodies = captured.lock().unwrap();
            assert_eq!(bodies.len(), 2, "{label}: expected exactly 2 requests (at most 1 continuation)");
            assert!(
                bodies[1].contains("cut off at the token limit"),
                "{label}: expected continuation prompt in request #2"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Part 2: When near the context ceiling on mid-text truncation, emergency prune runs
        // BEFORE sending the continuation request.
        let dir = std::env::temp_dir().join(format!(
            "entropy-trunc-ceiling-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let step1 = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Halfway through...\"},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":6000,\"completion_tokens\":800,\"total_tokens\":6800}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        let step2 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Finished cleanly.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
        let (url, captured) =
            spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1, step2]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        chat.messages = vec![
            json!({"role": "user", "content": "inspect"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"big.rs"}"#}}]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": "big line\n".repeat(400)}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"small.rs"}"#}}]}),
            json!({"role": "tool", "tool_call_id": "t2", "content": "recent small"}),
            json!({"role": "user", "content": "summarize everything"}),
        ];
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            false,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "local-12b", 8_000),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 5,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        assert!(
            chat.prune_state.pruned_count() >= 1,
            "expected emergency prune before continuation when near context ceiling"
        );
        assert_eq!(
            chat.messages.last().unwrap()["content"].as_str(),
            Some("Finished cleanly.")
        );
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[1].contains("Earlier tool output pruned"));
        assert!(bodies[1].contains("cut off at the token limit"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_turn_replays_safe_tail_calls_and_marks_unsafe_calls_interrupted() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-tail-recovery-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hello.txt"), "hello durable world\n").unwrap();

        let bash_marker = dir.join("bash-should-not-run.txt");
        let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Resumed cleanly after reading hello.txt.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
        let (url, captured) =
            spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        // Simulate a crash right after the model requested both a Safe (`read`) and Unsafe (`bash`) call.
        chat.messages = vec![
            json!({"role": "user", "content": "read hello.txt and run a command"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": { "name": "read", "arguments": r#"{"path":"hello.txt"}"# }
                    },
                    {
                        "id": "call_bash",
                        "type": "function",
                        "function": { "name": "bash", "arguments": format!(r#"{{"command":"touch {}"}}"#, bash_marker.display()) }
                    }
                ]
            }),
        ];
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let runner = Arc::new(crate::tools::LocalShellRunner::new(&dir));
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            Some(runner),
            true,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "local-12b", 16_384),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 4,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        // `read` was replayed automatically; `bash` was NEVER re-executed!
        assert!(!bash_marker.exists(), "unsafe bash call must not be replayed on recovery");
        assert!(chat.dangling_tool_calls().is_empty());
        assert_eq!(chat.messages[2]["tool_call_id"], "call_read");
        assert!(chat.messages[2]["content"].as_str().unwrap().contains("hello durable world"));
        assert_eq!(chat.messages[3]["tool_call_id"], "call_bash");
        assert!(chat.messages[3]["content"].as_str().unwrap().contains("may have partially executed"));
        assert_eq!(
            chat.messages.last().unwrap()["content"].as_str(),
            Some("Resumed cleanly after reading hello.txt.")
        );
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].contains("hello durable world"));
        assert!(bodies[0].contains("may have partially executed"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_turn_reconciles_historical_dangling_calls_before_new_user_prompt() {
        let dir = std::env::temp_dir().join(format!(
            "entropy-history-recovery-{}-{}",
            std::process::id(),
            crate::chat::now()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let step1 = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Got it, moving on.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string();
        let (url, captured) =
            spawn_engine_mock_sse_at("/v1/chat/completions", vec![step1]).await;

        let store = ChatStore::at(dir.join("chats"));
        let mut chat = Chat::new("p1");
        // Crash happened mid-edit, then user opened the session and sent a new prompt.
        chat.messages = vec![
            json!({"role": "user", "content": "edit a.rs"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_edit", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
                ]
            }),
            json!({"role": "user", "content": "never mind, just summarize"}),
        ];
        store.save(&mut chat).unwrap();

        let sessions = SessionManager::new();
        let (stopped, steer_rx, follow_up_rx) = sessions.begin_turn(&chat.id, "p1").unwrap();
        let ws = Workspace::new(
            &[crate::tools::WorkspaceFolder { path: dir.clone(), writable: true }],
            None,
            false,
        )
        .unwrap();
        let cfg = TurnConfig {
            store,
            endpoint: ModelEndpoint::new(url, "", "local-12b", 16_384),
            system_prompt: "sys".into(),
            workspace: ws,
            approvals: ApprovalPolicy::Never,
            approval_rules: ApprovalRules::default(),
            non_interactive: true,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            max_steps: 4,
        };

        run_turn(&sessions, Arc::new(NoopSink), cfg, &mut chat, stopped, steer_rx, follow_up_rx)
            .await
            .unwrap();
        sessions.end_turn(&chat.id);

        assert!(chat.dangling_tool_calls().is_empty());
        assert_eq!(chat.messages[2]["role"], "tool");
        assert_eq!(chat.messages[2]["tool_call_id"], "call_edit");
        assert_eq!(chat.messages[3]["role"], "user");
        assert_eq!(chat.messages[4]["content"].as_str(), Some("Got it, moving on."));
        let bodies = captured.lock().unwrap();
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].contains("call_edit"));
        assert!(bodies[0].contains("may have partially executed"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn turn_metrics_accumulates_throughput_cache_and_cost() {
        let m1 = TurnMetrics {
            steps: 2,
            tool_calls: 1,
            elapsed_ms: 2_500,
            llm_ms: 2_000,
            tool_ms: 500,
            prompt_tokens: 4_000,
            completion_tokens: 100,
            cached_tokens: 3_000,
            cache_write_tokens: 0,
            estimated_cost_usd: Some(0.012),
        };
        assert!((m1.tokens_per_sec().unwrap() - 50.0).abs() < 1e-6);
        assert_eq!(m1.cache_hit_percent(), Some(75));

        let mut session = TurnMetrics::default();
        session.accumulate(&m1);
        session.accumulate(&TurnMetrics {
            steps: 1,
            tool_calls: 0,
            elapsed_ms: 1_000,
            llm_ms: 1_000,
            tool_ms: 0,
            prompt_tokens: 6_000,
            completion_tokens: 200,
            cached_tokens: 5_000,
            cache_write_tokens: 0,
            estimated_cost_usd: Some(0.008),
        });
        assert_eq!(session.steps, 3);
        assert_eq!(session.llm_ms, 3_000);
        assert_eq!(session.tool_ms, 500);
        assert_eq!(session.cache_hit_percent(), Some(80));
        assert!((session.tokens_per_sec().unwrap() - 100.0).abs() < 1e-6);
        assert!((session.estimated_cost_usd.unwrap() - 0.020).abs() < 1e-6);
    }
}
