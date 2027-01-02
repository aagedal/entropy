//! The harness turn engine: streaming OpenAI-compatible loop, mid-turn steering, approvals,
//! automatic context pruning & compaction, and pluggable sub-agent execution.

mod compact;
mod prefix;
mod session;
pub(crate) mod sse;
mod turn;
mod verify;
#[cfg(test)]
mod tests;

pub use compact::{
    HandoffResult, compact_chat, compact_chat_before, compact_chat_with_config,
    estimate_compaction_usage,
    compact_chat_with_focus, handoff_chat, normalize_side_chat_history, side_chat_reply,
    side_chat_reply_with_masker, side_chat_reply_with_usage,
};
pub use prefix::{
    PrefixChange, PrefixFingerprint, REPROCESS_WARN_MIN_TOKENS, ReprocessNotice,
    is_reprocess_notice, reprocess_notice,
};
pub use session::SessionManager;
pub use sse::{
    StopReason, StreamReply, TokenUsage, consume_sse_event, find_sse_event_end,
    normalize_inline_thinking, read_delta,
};
pub(crate) use turn::{SeenCallIds, recovery_effort_override};
pub use turn::run_turn;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::approval::ApprovalRules;
use crate::chat::ChatStore;
use crate::config::CompactionConfig;
use crate::hooks::HookRunner;
use crate::models::{ReasoningEffort, ReasoningSummary};
use crate::tools::{Kind, ToolProvider, Workspace, kind};

/// Model replies in one turn before the agent pauses and hands back to the user.
pub const MAX_STEPS: usize = 100;
/// Elevated step ceiling automatically granted while autonomous `/goal` mode is active.
pub const GOAL_MAX_STEPS: usize = 250;
/// How often streamed reply deltas are flushed to the UI.
pub(super) const DELTA_EVERY: Duration = Duration::from_millis(50);

pub(super) const DECLINED: &str =
    "The user declined this call. Ask what they'd like instead, or find another way they'd accept.";
pub(super) const HEADLESS_DECLINED: &str =
    "Not run: interactive approval is required in headless mode (re-run with `--approvals never` or allow the command in `[permissions].allow_commands`).";
pub(super) const NOT_RUN: &str = "Not run: the user stopped the agent.";
pub(super) const SKIPPED_STEERED: &str =
    "Skipped: the user sent a new steering message. Follow their updated instruction.";
pub(super) const CONTINUE_TRUNCATED: &str =
    "Your previous response was cut off at the token limit. Continue concisely from where you stopped without repeating earlier text.";
pub(super) const CONTINUE_TRUNCATED_EMPTY: &str =
    "Your previous response hit the token limit before producing a final answer. Provide your concise final answer or next tool call now.";
pub(super) const CONTINUE_CUT_THOUGHT: &str =
    "Your previous response hit the token limit while thinking before producing a final answer or tool call. Do not repeat your reasoning — output your concise final answer or invoke the next tool call directly now.";
pub(super) const INTENT_WITHOUT_ACTION_NUDGE: &str =
    "You stated your next action without invoking a tool. Call the needed tool directly now, or provide your final answer if no tool call is required.";
pub(crate) const MALFORMED_TOOL_CALL_NUDGE: &str =
    "Your previous message wrote a tool call as plain text (or with malformed syntax) instead of invoking it. Call the tool directly using structured tool calling with valid JSON arguments now.";
/// Sent before the tools-off loop-breaker round (tool calling is disabled for the reply).
pub(super) const LOOP_BREAKER_SUMMARY_PROMPT: &str =
    "Your tool calls keep looping or failing, so tools are disabled for this reply. Summarize what you completed, what is blocking you, and what guidance you need to continue.";


/// Sent when a tools-off reply (final step or loop breaker) was a tool call written as text.
pub(super) const TOOLS_OFF_RETRY_PROMPT: &str =
    "Tools are disabled for this reply, so that tool call was not run. Do not write tool calls. In plain text, summarize what you completed, what remains, and the next steps.";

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
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "commands" | "cmd" => Some(Self::Commands),
            "everything" | "all" => Some(Self::Everything),
            "never" | "auto" | "yolo" => Some(Self::Never),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Commands => "commands",
            Self::Everything => "everything",
            Self::Never => "never",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Commands => "ask:cmd",
            Self::Everything => "ask:all",
            Self::Never => "auto",
        }
    }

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

/// A single structured multiple-choice clarification question emitted by the built-in `ask_user` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserQuestionItem {
    pub question: String,
    pub options: Vec<String>,
    #[serde(default)]
    pub multi_select: bool,
}

/// User's structured answer to one [`UserQuestionItem`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserQuestionAnswer {
    pub question: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom: Option<String>,
}

/// A pending `ask_user` interactive clarification request currently awaiting user input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingUserQuestion {
    pub chat: String,
    pub request_id: String,
    pub questions: Vec<UserQuestionItem>,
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
    /// The agent paused to ask the user 1–4 structured multiple-choice clarification questions.
    UserQuestion {
        chat: String,
        request_id: String,
        questions: Vec<UserQuestionItem>,
    },
    /// A pending `ask_user` question was answered, skipped, or cancelled (keeps multi-view UIs in sync).
    UserQuestionResolved { chat: String, request_id: String },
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
    /// Shared task checklist updated by the `tasks` tool.
    Tasks { chat: String, tasks: Vec<crate::chat::TaskItem> },
    /// Turn started or ended.
    State { chat: String, busy: bool, error: Option<String> },
}

/// Built-in schema for the interactive `ask_user` structured clarification tool.
pub fn ask_user_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask 1–4 multiple-choice questions when a user decision materially changes the result. Put the recommended option first prefixed with `(Recommended) `.",
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": { "type": "string" },
                                "options": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 6,
                                    "items": { "type": "string" }
                                },
                                "multi_select": { "type": "boolean" }
                            },
                            "required": ["question", "options"]
                        }
                    }
                },
                "required": ["questions"]
            }
        }
    })
}

/// Parses and validates `ask_user` tool JSON arguments (applying deterministic argument repair).
pub(crate) fn parse_ask_user_questions(arguments: &str) -> Result<Vec<UserQuestionItem>, String> {
    const MAX_QUESTIONS: usize = 4;
    const MAX_OPTIONS: usize = 6;
    const MAX_QUESTION_CHARS: usize = 320;
    const MAX_OPTION_CHARS: usize = 160;

    let repaired = crate::wire::repair_tool_arguments(arguments);
    let parsed: Value = serde_json::from_str(&repaired)
        .map_err(|e| format!("Error: invalid `ask_user` JSON arguments: {e}"))?;
    let Some(raw_questions) = parsed.get("questions").and_then(Value::as_array) else {
        return Err(
            "Error: `ask_user` requires a `questions` array with 1–4 items, each having `question` and `options`."
                .into(),
        );
    };

    let mut out = Vec::with_capacity(raw_questions.len().min(MAX_QUESTIONS));
    for item in raw_questions.iter().take(MAX_QUESTIONS) {
        let Some(raw_q) = item.get("question").and_then(Value::as_str) else {
            continue;
        };
        let question: String = raw_q
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(MAX_QUESTION_CHARS)
            .collect();
        if question.is_empty() {
            continue;
        }
        let Some(raw_opts) = item.get("options").and_then(Value::as_array) else {
            continue;
        };
        let mut options = Vec::with_capacity(raw_opts.len().min(MAX_OPTIONS));
        for opt in raw_opts.iter().take(MAX_OPTIONS) {
            let Some(raw_o) = opt.as_str() else {
                continue;
            };
            let clean: String = raw_o
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(MAX_OPTION_CHARS)
                .collect();
            if !clean.is_empty() && !options.contains(&clean) {
                options.push(clean);
            }
        }
        if options.is_empty() {
            continue;
        }
        let multi_select = item
            .get("multi_select")
            .or_else(|| item.get("is_multi_select"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(UserQuestionItem {
            question,
            options,
            multi_select,
        });
    }

    if out.is_empty() {
        return Err(
            "Error: `ask_user` requires at least one non-empty question with options.".into(),
        );
    }
    Ok(out)
}

/// Built-in schema for the lightweight `tasks` checklist tool.
pub fn tasks_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "tasks",
            "description": "Session checklist: `items` (replace), `update`, `remove`, `clear`, or `{}` to view.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "title": { "type": "string" },
                                "status": { "type": "string", "enum": ["pending", "in_progress", "done", "blocked"] }
                            },
                            "required": ["title", "status"]
                        }
                    },
                    "update": {
                        "type": "array",
                        "items": { "type": "object" }
                    },
                    "remove": {
                        "type": "array",
                        "items": { "type": "string" }
                    },
                    "clear": { "type": "boolean" }
                }
            }
        }
    })
}

/// Executes the built-in `tasks` checklist tool against `chat` and emits [`HarnessEvent::Tasks`].
pub(crate) fn run_tasks_tool(
    chat: &mut crate::chat::Chat,
    arguments: &str,
    sink: &dyn EventSink,
) -> String {
    const MAX_TASKS: usize = 32;
    const MAX_TITLE_CHARS: usize = 160;

    let repaired = crate::wire::repair_tool_arguments(arguments);
    let parsed: Value = match serde_json::from_str(&repaired) {
        Ok(v) => v,
        Err(_) if arguments.trim().is_empty() => json!({}),
        Err(e) => return format!("Error: invalid `tasks` arguments: {e}"),
    };

    if parsed.get("clear").and_then(Value::as_bool) == Some(true) {
        chat.tasks.clear();
        sink.emit(HarnessEvent::Tasks {
            chat: chat.id.clone(),
            tasks: Vec::new(),
        });
        return "Cleared task list.".into();
    }

    let has_nonempty_update = parsed
        .get("update")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_items = parsed
        .get("items")
        .and_then(Value::as_array)
        .is_some();

    if let Some(removes) = parsed
        .get("remove")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let remove_ids: std::collections::HashSet<String> = removes
            .iter()
            .filter_map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
            })
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        chat.tasks.retain(|t| !remove_ids.contains(&t.id));
        if !has_nonempty_update && !has_items {
            sink.emit(HarnessEvent::Tasks {
                chat: chat.id.clone(),
                tasks: chat.tasks.clone(),
            });
            return crate::chat::format_task_list(&chat.tasks);
        }
    }

    if let Some(updates) = parsed
        .get("update")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let mut unknown_ids = Vec::new();
        for upd in updates {
            let id_opt = upd
                .get("id")
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let title_opt = upd
                .get("title")
                .and_then(Value::as_str)
                .map(|raw| {
                    raw.split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(MAX_TITLE_CHARS)
                        .collect::<String>()
                })
                .filter(|s| !s.is_empty());
            let status_opt: Option<crate::chat::TaskStatus> = upd
                .get("status")
                .and_then(|v| serde_json::from_value(v.clone()).ok());

            if let Some(id) = id_opt {
                if let Some(existing) = chat.tasks.iter_mut().find(|t| t.id == id) {
                    if let Some(t) = title_opt {
                        existing.title = t;
                    }
                    if let Some(s) = status_opt {
                        existing.status = s;
                    }
                } else if let Some(title) = title_opt
                    && chat.tasks.len() < MAX_TASKS
                {
                    chat.tasks.push(crate::chat::TaskItem {
                        id,
                        title,
                        status: status_opt.unwrap_or(crate::chat::TaskStatus::Pending),
                    });
                } else {
                    unknown_ids.push(id);
                }
            } else if let Some(title) = title_opt
                && chat.tasks.len() < MAX_TASKS
            {
                let mut candidate = chat
                    .tasks
                    .iter()
                    .filter_map(|t| t.id.parse::<usize>().ok())
                    .max()
                    .and_then(|n| n.checked_add(1))
                    .unwrap_or(1);
                for _ in 0..=MAX_TASKS {
                    if !chat.tasks.iter().any(|t| t.id == candidate.to_string()) {
                        break;
                    }
                    candidate = candidate.checked_add(1).unwrap_or(1);
                }
                chat.tasks.push(crate::chat::TaskItem {
                    id: candidate.to_string(),
                    title,
                    status: status_opt.unwrap_or(crate::chat::TaskStatus::Pending),
                });
            }
        }
        sink.emit(HarnessEvent::Tasks {
            chat: chat.id.clone(),
            tasks: chat.tasks.clone(),
        });
        let mut out = crate::chat::format_task_list(&chat.tasks);
        if !unknown_ids.is_empty() {
            out.push_str(&format!(
                "\n(Note: ignored unknown task id(s) without `title`: {})",
                unknown_ids.join(", ")
            ));
        }
        return out;
    }

    let Some(items_val) = parsed.get("items") else {
        return crate::chat::format_task_list(&chat.tasks);
    };
    let Some(arr) = items_val.as_array() else {
        return "Error: `items` must be an array of `{title, status}` objects.".into();
    };

    let mut parsed_items: Vec<(Option<String>, String, crate::chat::TaskStatus)> =
        Vec::with_capacity(arr.len().min(MAX_TASKS));
    let mut reserved_ids = std::collections::HashSet::new();
    for item in arr.iter().take(MAX_TASKS) {
        let Some(raw_title) = item.get("title").and_then(Value::as_str) else {
            continue;
        };
        let clean_title: String = raw_title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(MAX_TITLE_CHARS)
            .collect();
        if clean_title.is_empty() {
            continue;
        }
        let status: crate::chat::TaskStatus = item
            .get("status")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or(crate::chat::TaskStatus::Pending);
        let explicit_id = item.get("id").and_then(|v| {
            v.as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| v.as_u64().map(|n| n.to_string()))
        });
        if let Some(ref eid) = explicit_id {
            reserved_ids.insert(eid.clone());
        }
        parsed_items.push((explicit_id, clean_title, status));
    }

    let mut next_tasks = Vec::with_capacity(parsed_items.len());
    let mut used_ids = std::collections::HashSet::with_capacity(parsed_items.len());
    let mut next_auto_id = 1usize;
    for (explicit_id, title, status) in parsed_items {
        let id = match explicit_id {
            Some(eid) if used_ids.insert(eid.clone()) => eid,
            _ => loop {
                let cand = next_auto_id.to_string();
                next_auto_id += 1;
                if !reserved_ids.contains(&cand) && used_ids.insert(cand.clone()) {
                    break cand;
                }
            },
        };
        next_tasks.push(crate::chat::TaskItem { id, title, status });
    }

    chat.tasks = next_tasks;
    sink.emit(HarnessEvent::Tasks {
        chat: chat.id.clone(),
        tasks: chat.tasks.clone(),
    });
    crate::chat::format_task_list(&chat.tasks)
}

/// Receives [`HarnessEvent`]s from the engine.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: HarnessEvent);

    /// Whether this sink consumes high-frequency streaming [`HarnessEvent::Delta`] snapshots.
    /// Returning `false` (e.g. headless/batch sinks) lets the engine skip periodic full-buffer
    /// visibility scans and string clones during streaming.
    fn wants_deltas(&self) -> bool {
        true
    }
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
                "description": "Delegate a task to an isolated sub-agent, resume one, or apply a worktree patch.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "role": { "type": "string" },
                        "description": { "type": "string" },
                        "prompt": { "type": "string" },
                        "mode": { "type": "string", "enum": ["read_only", "verify", "worktree"] },
                        "resume": { "type": "string", "description": "Prior id" },
                        "max_steps": { "type": "integer" },
                        "apply_patch": { "type": "string", "description": "Patch path" }
                    },
                    "required": []
                }
            }
        })
    }

    /// Returns `true` when multiple read-only sub-agent calls in a single batch should execute
    /// sequentially rather than concurrently (e.g. local single-GPU `llama-server` endpoints that
    /// share `SUBAGENT_CACHE_SLOT` and would otherwise thrash each other's KV cache).
    fn prefers_sequential(&self) -> bool {
        false
    }

    /// Maximum number of sub-agents allowed to run concurrently in a single parent step.
    fn max_concurrency(&self) -> usize {
        if self.prefers_sequential() { 1 } else { 4 }
    }

    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>>;

    /// Like [`Self::run`], additionally firing detached `subagent-stop` lifecycle hooks when the
    /// sub-agent finishes. The default implementation fires once `run` returns (deriving
    /// role/mode from the call arguments); handlers with background workers override it so the
    /// hook fires when the worker actually finishes.
    fn run_with_hooks(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
        hooks: Option<HookRunner>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>> {
        Box::pin(async move {
            let probe = cancel.clone();
            let out = self.run(chat_id, call.clone(), cancel).await;
            if let Some(hooks) = hooks {
                let req = crate::subagent::SubagentRequest::from_call(&call).ok();
                let role = req.as_ref().map_or("subagent", |r| r.role.as_str());
                let mode = req.as_ref().map_or("read_only", |r| r.mode.label());
                let outcome = crate::hooks::subagent_outcome(&out, *probe.borrow());
                let ctx =
                    crate::hooks::subagent_stop_context(&call.id, role, mode, outcome, false, &out);
                hooks.spawn_notify(
                    crate::hooks::HookEvent::SubagentStop,
                    Some(role),
                    outcome,
                    ctx,
                );
            }
            out
        })
    }
}

/// Endpoint and credentials for one model call (OpenAI Chat Completions, Anthropic Messages,
/// OpenAI Responses, or Google GenAI — explicit `wire` takes precedence over URL inference).
#[derive(Clone)]
pub struct ModelEndpoint {
    /// Full request endpoint URL (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, or Gemini base).
    pub completions_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    /// Optional reasoning/thinking effort override (`Auto` leaves server defaults untouched).
    pub reasoning_effort: ReasoningEffort,
    /// Optional reasoning effort override applied only to the first inference request of a user
    /// prompt (e.g. `High` for initial planning/diagnosis, while subsequent tool-followup steps
    /// use `reasoning_effort`).
    pub first_step_effort: Option<ReasoningEffort>,
    /// Optional reasoning summary verbosity for OpenAI Responses API (`Auto`, `Concise`, `Detailed`, `None`).
    pub reasoning_summary: ReasoningSummary,
    /// Optional output verbosity (`Auto`, `Low`, `Medium`, `High`) for OpenAI Responses `text.verbosity`.
    pub text_verbosity: crate::models::TextVerbosity,
    /// Optional explicit wire protocol override (prevents proxied/custom URLs from falling back
    /// to URL-heuristic misclassification, e.g. proxied `GoogleGenAi` endpoints).
    pub wire: Option<crate::models::WireProtocol>,
    /// Optional SSE idle timeout override in seconds (`0` disables the idle timeout; defaults to
    /// 300s, 600s for DeepSeek/Gemini or local `>=250k` windows, and 900s for local `>=500k`).
    pub stream_idle_timeout_secs: Option<u64>,
    /// Optional sampling parameters (`temperature`, `top_p`) and provider-specific `extra_body` fields.
    pub request_overrides: crate::models::RequestOverrides,
}

impl std::fmt::Debug for ModelEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelEndpoint")
            .field("completions_url", &self.completions_url)
            .field(
                "api_key",
                &if self.api_key.trim().is_empty() {
                    ""
                } else {
                    "[REDACTED]"
                },
            )
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("first_step_effort", &self.first_step_effort)
            .field("reasoning_summary", &self.reasoning_summary)
            .field("text_verbosity", &self.text_verbosity)
            .field("wire", &self.wire)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("request_overrides", &self.request_overrides)
            .finish()
    }
}

impl ModelEndpoint {
    /// Creates an endpoint with default (`Auto`) reasoning effort and summary.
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
            first_step_effort: None,
            reasoning_summary: ReasoningSummary::Auto,
            text_verbosity: crate::models::TextVerbosity::Auto,
            wire: None,
            stream_idle_timeout_secs: None,
            request_overrides: crate::models::RequestOverrides::default(),
        }
    }

    /// Returns the explicit wire protocol if set, otherwise infers it from `completions_url`.
    pub fn wire_protocol(&self) -> crate::models::WireProtocol {
        self.wire
            .unwrap_or_else(|| crate::models::WireProtocol::from_endpoint_url(&self.completions_url))
    }

    /// Sets the output verbosity preference (`Auto`, `Low`, `Medium`, `High`).
    pub fn with_text_verbosity(mut self, verbosity: crate::models::TextVerbosity) -> Self {
        self.text_verbosity = verbosity;
        self
    }

    /// Sets an explicit wire protocol override on this endpoint.
    pub fn with_wire_protocol(mut self, wire: crate::models::WireProtocol) -> Self {
        self.wire = Some(wire);
        self
    }

    /// Sets an explicit reasoning/thinking effort override on this endpoint.
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// Sets an optional reasoning effort override for the first inference step of a turn.
    pub fn with_first_step_effort(mut self, effort: ReasoningEffort) -> Self {
        self.first_step_effort = Some(effort);
        self
    }

    /// Sets an explicit reasoning summary verbosity for OpenAI Responses API.
    pub fn with_reasoning_summary(mut self, summary: ReasoningSummary) -> Self {
        self.reasoning_summary = summary;
        self
    }

    /// Sets an explicit SSE idle timeout override in seconds (`0` disables the idle timeout;
    /// non-zero values are clamped to at least 10 seconds).
    pub fn with_stream_idle_timeout_secs(mut self, secs: u64) -> Self {
        self.stream_idle_timeout_secs = Some(if secs == 0 { 0 } else { secs.max(10) });
        self
    }

    /// Sets optional sampling (`temperature`, `top_p`) and `extra_body` overrides on this endpoint.
    pub fn with_request_overrides(mut self, overrides: crate::models::RequestOverrides) -> Self {
        self.request_overrides = overrides;
        self
    }

    /// Returns the effective SSE idle timeout for this endpoint (`Duration::ZERO` means disabled).
    ///
    /// Scales automatically for large-context local endpoints (`>= 250k` -> 600s, `>= 500k` -> 900s)
    /// where long RAM-offloaded prefills can take several minutes before emitting the first token.
    pub fn effective_idle_timeout(&self) -> Duration {
        if let Some(secs) = self.stream_idle_timeout_secs {
            return if secs == 0 {
                Duration::ZERO
            } else {
                Duration::from_secs(secs.max(10))
            };
        }
        let base = crate::models::default_stream_idle_timeout(&self.completions_url, &self.model);
        if crate::models::is_local_url(&self.completions_url) {
            if self.context_window >= 500_000 {
                return base.max(Duration::from_secs(900));
            }
            if self.context_window >= 250_000 {
                return base.max(Duration::from_secs(600));
            }
        }
        base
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
    /// Optional lifecycle hooks (`[[hooks]]`; see [`crate::hooks`] for the supported events).
    pub hooks: Option<HookRunner>,
    /// Context compaction buffer and background pre-compaction settings.
    pub compaction: CompactionConfig,
    /// Minimal context (bash-only) mode: suppresses `tasks`, `subagent`, and extra tools so only
    /// `workspace.definitions()` (`bash`) is exposed, and enforces destructive + recursive `rm` guards.
    pub minimal_context: bool,
    /// Append a compact one-line `[ctx: ...]` resource meter to the final tool result of each step
    /// (`true` by default; zero KV-cache penalty because prior messages are never mutated).
    pub resource_meter: bool,
    /// Enable the built-in interactive `tasks` checklist tool (`true` by default for interactive
    /// turns; automatically suppressed in `minimal_context` and `non_interactive` turns).
    pub tasks_enabled: bool,
    /// Enable the built-in interactive `ask_user` structured clarification tool (`false` by
    /// default for zero schema overhead when a host does not render interactive question cards;
    /// automatically suppressed in `minimal_context` and `non_interactive` turns).
    pub ask_user: bool,
    /// Optional AI Guardian reviewer endpoint (`approvals_reviewer = "guardian"`). When set,
    /// borderline `ApprovalDecision::Ask` calls are evaluated before prompting the user, failing
    /// closed to human approval on uncertainty or error. Hardcoded denies always run first.
    pub guardian_endpoint: Option<ModelEndpoint>,
    /// Lightweight single-turn persistent mode (`/persistent` / `--persistent`): keeps iterating
    /// to verify file edits with real build/test checks before stopping.
    pub persistent: bool,
    pub max_steps: usize,
    /// Optional shared session spending tracker (`[budget]` / `--max-cost`). Every priced model
    /// request is recorded; once the cap is reached the turn stops at the next step boundary.
    pub spend: Option<Arc<crate::budget::SpendTracker>>,
}

impl TurnConfig {
    /// Creates a [`TurnConfig`] with sensible embedder defaults:
    /// `ApprovalPolicy::Commands`, default [`ApprovalRules`], interactive approvals,
    /// no extra tools/hooks/sub-agents, and [`MAX_STEPS`].
    pub fn new(
        store: ChatStore,
        endpoint: ModelEndpoint,
        system_prompt: impl Into<String>,
        workspace: Workspace,
    ) -> Self {
        Self {
            store,
            endpoint,
            system_prompt: system_prompt.into(),
            workspace,
            approvals: ApprovalPolicy::default(),
            approval_rules: ApprovalRules::default(),
            non_interactive: false,
            subagents: None,
            extra_tools: Vec::new(),
            hooks: None,
            compaction: CompactionConfig::default(),
            minimal_context: false,
            resource_meter: true,
            tasks_enabled: true,
            ask_user: false,
            guardian_endpoint: None,
            persistent: false,
            max_steps: MAX_STEPS,
            spend: None,
        }
    }

    /// Attaches a shared session [`crate::budget::SpendTracker`] enforcing a spending cap.
    pub fn with_spend_tracker(mut self, spend: Option<Arc<crate::budget::SpendTracker>>) -> Self {
        self.spend = spend;
        self
    }

    pub fn with_guardian_endpoint(mut self, endpoint: Option<ModelEndpoint>) -> Self {
        self.guardian_endpoint = endpoint;
        self
    }

    pub fn with_persistent(mut self, enabled: bool) -> Self {
        self.persistent = enabled;
        self
    }

    pub fn with_resource_meter(mut self, enabled: bool) -> Self {
        self.resource_meter = enabled;
        self
    }

    pub fn with_tasks_enabled(mut self, enabled: bool) -> Self {
        self.tasks_enabled = enabled;
        self
    }

    pub fn with_ask_user(mut self, enabled: bool) -> Self {
        self.ask_user = enabled;
        self
    }

    pub fn with_approvals(mut self, approvals: ApprovalPolicy) -> Self {
        self.approvals = approvals;
        self
    }

    pub fn with_approval_rules(mut self, rules: ApprovalRules) -> Self {
        self.approval_rules = rules;
        self
    }

    pub fn with_non_interactive(mut self, non_interactive: bool) -> Self {
        self.non_interactive = non_interactive;
        self
    }

    pub fn with_subagents(mut self, handler: Arc<dyn SubagentHandler>) -> Self {
        self.subagents = Some(handler);
        self
    }

    pub fn with_extra_tool(mut self, provider: Arc<dyn ToolProvider>) -> Self {
        self.extra_tools.push(provider);
        self
    }

    pub fn with_extra_tools(mut self, providers: Vec<Arc<dyn ToolProvider>>) -> Self {
        self.extra_tools.extend(providers);
        self
    }

    pub fn with_hooks(mut self, hooks: HookRunner) -> Self {
        self.hooks = Some(hooks);
        self
    }

    pub fn with_compaction(mut self, compaction: CompactionConfig) -> Self {
        self.compaction = compaction;
        self
    }

    pub fn with_minimal_context(mut self, minimal_context: bool) -> Self {
        self.minimal_context = minimal_context;
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps.max(1);
        self
    }

    /// Builds the exact OpenAI tool schema list offered to the model for this turn.
    ///
    /// In `minimal_context` (bash-only) mode, only `workspace.definitions()` is returned.
    /// Otherwise includes the interactive `tasks` checklist tool in both Build and Plan modes,
    /// while omitting it in headless (`non_interactive`) runs so scripts don't burn steps on an
    /// invisible checklist.
    pub fn tool_definitions(&self) -> Vec<Value> {
        let mut tools = self.workspace.definitions();
        if self.minimal_context {
            return tools;
        }
        if !self.non_interactive {
            if self.tasks_enabled {
                tools.push(tasks_tool_definition());
            }
            if self.ask_user {
                tools.push(ask_user_tool_definition());
            }
        }
        if let Some(sub) = &self.subagents {
            tools.push(sub.tool_definition());
        }
        for provider in &self.extra_tools {
            tools.extend(provider.definitions());
        }
        tools
    }
}

/// Detects doom loops when the model:
/// 1. Repeats the exact same `(tool, args)` 3× in a row;
/// 2. Gets stuck in a 2- or 3-step ping-pong cycle (`A → B → A → B → A → B` or `A → B → C` × 3);
/// 3. Fails `edit` 3× on the same file without succeeding (even with varying `old_string`/`new_string`);
/// 4. Hits the same normalized error signature 3× across `bash` runs (even with edits/varying flags
///    in between) or consecutively on the same tool.
///
/// Injects a concise corrective nudge when triggered.
#[derive(Debug, Default, Clone)]
pub struct DoomLoopGuard {
    last_signature: Option<(String, String)>,
    streak: usize,
    recent: std::collections::VecDeque<(String, String)>,
    cycle_cooldown: usize,
    edit_fail_streaks: std::collections::HashMap<String, usize>,
    last_bash_error_sig: Option<String>,
    bash_error_streak: usize,
    last_consec_error: Option<(String, String)>,
    consec_error_streak: usize,
    total_nudges: usize,
}

impl DoomLoopGuard {
    pub const THRESHOLD: usize = 3;
    /// Maximum nudges in a single turn before pausing cleanly so the user can steer.
    pub const CIRCUIT_BREAKER_NUDGES: usize = 5;
    const CYCLE_WINDOW: usize = 12;

    /// Total number of doom-loop nudges emitted so far in this turn.
    pub fn total_nudges(&self) -> usize {
        self.total_nudges
    }

    /// Resets turn-scoped nudge and cycle counters (e.g. after user mid-turn steering).
    pub fn reset_nudges(&mut self) {
        self.total_nudges = 0;
        self.streak = 0;
        self.last_signature = None;
        self.bash_error_streak = 0;
        self.last_bash_error_sig = None;
        self.consec_error_streak = 0;
        self.last_consec_error = None;
        self.recent.clear();
        self.cycle_cooldown = 0;
        self.edit_fail_streaks.clear();
    }

    /// Records a completed tool call and returns a short nudge string if a doom loop triggered.
    pub fn record(&mut self, tool: &str, raw_args: &str, result: &str) -> Option<String> {
        let nudge = self.record_inner(tool, raw_args, result);
        if nudge.is_some() {
            self.total_nudges = self.total_nudges.saturating_add(1);
        } else if self.total_nudges > 0
            && ((matches!(tool, "edit" | "write") && !result.starts_with("Error:"))
                || (tool == "bash" && extract_normalized_error_signature(tool, result).is_none()))
        {
            // Genuine forward progress (a clean edit/write or passing command) decays prior
            // stall count so long multi-phase refactors don't falsely trip the circuit breaker.
            self.total_nudges = self.total_nudges.saturating_sub(1);
        }
        nudge
    }

    fn record_inner(&mut self, tool: &str, raw_args: &str, result: &str) -> Option<String> {
        let canonical_args = canonicalize_args(raw_args);
        let sig = (tool.to_string(), canonical_args);
        if self.last_signature.as_ref() == Some(&sig) {
            self.streak += 1;
        } else {
            self.last_signature = Some(sig.clone());
            self.streak = 1;
        }
        self.recent.push_back(sig);
        while self.recent.len() > Self::CYCLE_WINDOW {
            self.recent.pop_front();
        }
        self.cycle_cooldown = self.cycle_cooldown.saturating_sub(1);

        // Track per-file `edit` failure streaks (cleared on any successful `edit`/`write` to that path).
        let mut edit_fail_hit: Option<(String, usize)> = None;
        if matches!(tool, "edit" | "write")
            && let Some(path) = extract_normalized_path(raw_args)
        {
            if tool == "edit" && result.starts_with("Error:") {
                let count = self.edit_fail_streaks.entry(path.clone()).or_insert(0);
                *count += 1;
                if *count >= Self::THRESHOLD && (*count).is_multiple_of(Self::THRESHOLD) {
                    edit_fail_hit = Some((path, *count));
                }
            } else if !result.starts_with("Error:") {
                self.edit_fail_streaks.remove(&path);
            }
        }

        // Track repeated normalized `bash` error signatures across edit/test cycles.
        let mut bash_err_hit: Option<(String, usize)> = None;
        if tool == "bash" {
            if let Some(err_sig) = extract_normalized_error_signature(tool, result) {
                if self.last_bash_error_sig.as_deref() == Some(err_sig.as_str()) {
                    self.bash_error_streak += 1;
                } else {
                    self.last_bash_error_sig = Some(err_sig.clone());
                    self.bash_error_streak = 1;
                }
                if self.bash_error_streak >= Self::THRESHOLD
                    && self.bash_error_streak.is_multiple_of(Self::THRESHOLD)
                {
                    bash_err_hit = Some((err_sig, self.bash_error_streak));
                }
            } else {
                self.last_bash_error_sig = None;
                self.bash_error_streak = 0;
            }
        }

        // Track consecutive identical normalized errors from the same non-`bash` tool with varying args.
        let mut consec_err_hit: Option<(String, usize)> = None;
        if tool != "bash" {
            if let Some(err_sig) = extract_normalized_error_signature(tool, result) {
                let key = (tool.to_string(), err_sig.clone());
                if self.last_consec_error.as_ref() == Some(&key) {
                    self.consec_error_streak += 1;
                } else {
                    self.last_consec_error = Some(key);
                    self.consec_error_streak = 1;
                }
                if self.consec_error_streak >= Self::THRESHOLD
                    && self.consec_error_streak.is_multiple_of(Self::THRESHOLD)
                {
                    consec_err_hit = Some((err_sig, self.consec_error_streak));
                }
            } else {
                self.last_consec_error = None;
                self.consec_error_streak = 0;
            }
        } else {
            self.last_consec_error = None;
            self.consec_error_streak = 0;
        }

        // 1. Exact identical `(tool, args)` repeat.
        if self.streak >= Self::THRESHOLD && self.streak.is_multiple_of(Self::THRESHOLD) {
            let failed = result.starts_with("Error:");
            let kind_note = if failed { "failed" } else { "repeated identically" };
            return Some(format!(
                "[Harness notice: `{tool}` with identical arguments {kind_note} {}× in a row. Stop repeating this call — try a different tool/arguments, inspect different context, or explain the blocker to the user.]",
                self.streak
            ));
        }

        // 2. 2- or 3-step ping-pong cycle with identical arguments.
        if self.cycle_cooldown == 0 {
            for period in [2usize, 3usize] {
                let needed = period * Self::THRESHOLD;
                if self.recent.len() < needed {
                    continue;
                }
                let start = self.recent.len() - needed;
                let tail = &self.recent;
                // Must have at least 2 distinct calls within the cycle (1-step repeats are handled above).
                let all_same = (1..period).all(|k| tail[start + k] == tail[start]);
                if all_same {
                    continue;
                }
                let is_cycle = (period..needed).all(|i| tail[start + i] == tail[start + (i % period)]);
                if is_cycle {
                    self.cycle_cooldown = period * 2;
                    let cycle_names: Vec<&str> = (0..period)
                        .map(|k| tail[start + k].0.as_str())
                        .collect();
                    return Some(format!(
                        "[Harness notice: Detected a repeating {period}-call cycle ({}) {}× in a row with identical arguments. Stop cycling — change approach, inspect different context, or explain the blocker to the user.]",
                        cycle_names.join(" → "),
                        Self::THRESHOLD,
                    ));
                }
            }
        }

        // 3. Per-file `edit` failure streak (varying `old_string`/`new_string`).
        if let Some((path, count)) = edit_fail_hit {
            return Some(format!(
                "[Harness notice: `edit` failed {count}× on `{path}` without succeeding. Re-read the target region of `{path}` with `read` (use `force: true` if needed) to verify exact lines/indentation, or use `write` for a larger rewrite.]"
            ));
        }

        // 4. Repeated normalized error signature from `bash` (across edits/flags) or consecutive same-tool failures.
        if let Some((err_sig, count)) = bash_err_hit {
            return Some(format!(
                "[Harness notice: `bash` hit the same error {count}× in a row (`{err_sig}`). Stop making minor tweaks — re-read the failing code and root cause, try a different approach, or explain the blocker to the user.]"
            ));
        }
        if let Some((err_sig, count)) = consec_err_hit {
            return Some(format!(
                "[Harness notice: `{tool}` returned the same error {count}× in a row (`{err_sig}`). Stop retrying similar arguments — inspect different context, change strategy, or explain the blocker to the user.]"
            ));
        }
        None
    }
}

fn sort_json_value_keys(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_value_keys(v)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                sorted.insert(k, v);
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_json_value_keys).collect()),
        other => other,
    }
}

fn canonicalize_args(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    serde_json::from_str::<Value>(trimmed)
        .map(|v| sort_json_value_keys(v).to_string())
        .unwrap_or_else(|_| trimmed.to_string())
}

fn extract_normalized_path(raw_args: &str) -> Option<String> {
    let parsed = crate::wire::parse_tool_args_object(raw_args)?;
    let raw = parsed.get("path").and_then(Value::as_str)?.trim();
    if raw.is_empty() {
        return None;
    }
    let slash = raw.replace('\\', "/");
    Some(slash.strip_prefix("./").unwrap_or(&slash).to_string())
}

/// Normalizes a tool failure into a short diagnostic signature (stripping volatile line/column
/// numbers and whitespace variations) so repeated identical failures are detected even when
/// command flags or line numbers shift slightly.
fn extract_normalized_error_signature(tool: &str, result: &str) -> Option<String> {
    let trimmed = result.trim();
    if trimmed.is_empty() {
        return None;
    }
    if tool != "bash" {
        if !trimmed.starts_with("Error:") {
            return None;
        }
        let first = trimmed.lines().next().unwrap_or(trimmed).trim();
        return normalize_error_line(first);
    }

    // For `bash`, treat non-zero exit codes, signal kills, timeouts, or explicit `Error:` results
    // as failures.
    let is_failure =
        trimmed.starts_with("Error:") || crate::tools::bash_output_has_failure_footer(trimmed);
    if !is_failure {
        return None;
    }

    // Prefer high-specificity compiler/test/runtime diagnostic lines before falling back to
    // generic `failed` matches (skipping passing summaries such as `0 failed` / `test result: ok.`).
    const SPECIFIC_MARKERS: &[&str] = &[
        "error[",
        "error:",
        "fatal:",
        "assertionerror",
        "assertion failed",
        "panicked at",
        "undefined reference",
        "cannot find",
        "no such file",
        "command not found",
        "syntaxerror",
        "typeerror",
        "nameerror",
        "importerror",
        "modulenotfounderror",
    ];
    let mut generic_failed: Option<String> = None;
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with("(exit code ") {
            continue;
        }
        let lower = l.to_ascii_lowercase();
        if SPECIFIC_MARKERS.iter().any(|m| lower.contains(m))
            && let Some(sig) = normalize_error_line(l)
        {
            return Some(sig);
        }
        if generic_failed.is_none()
            && lower.contains("failed")
            && !lower.contains("0 failed")
            && !lower.starts_with("test result: ok.")
        {
            generic_failed = normalize_error_line(l);
        }
    }
    if let Some(sig) = generic_failed {
        return Some(sig);
    }
    let fallback = trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    normalize_error_line(fallback)
}

fn normalize_error_line(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    // Collapse standalone numeric runs and line/col coordinates (`src/lib.rs:42:10` -> `src/lib.rs:#:#`,
    // `after 120 s` -> `after # s`) while preserving identifier/error-code digits (`e0308`, `ts2322`,
    // `test_1`) so distinct compiler errors or sequential test fixes aren't conflated.
    let chars: Vec<char> = lower.chars().collect();
    let mut out = String::with_capacity(lower.len().min(120));
    let mut i = 0usize;
    let mut last_space = false;
    while i < chars.len() && out.len() < 120 {
        let ch = chars[i];
        if ch.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let prev = start.checked_sub(1).and_then(|p| chars.get(p)).copied();
            let attached_to_ident = prev.is_some_and(|p| p.is_ascii_alphabetic() || p == '_');
            if attached_to_ident {
                for &d in &chars[start..i] {
                    if out.len() >= 120 {
                        break;
                    }
                    out.push(d);
                }
            } else {
                out.push('#');
            }
            last_space = false;
        } else if ch.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
            i += 1;
        } else {
            last_space = false;
            out.push(ch);
            i += 1;
        }
    }
    let cleaned = out.trim().to_string();
    (!cleaned.is_empty()).then_some(cleaned)
}

/// Returns `true` when a short assistant reply with zero tool calls narrates an immediate
/// intention to inspect, search, edit, or run a command (e.g. *"Let me inspect `src/main.rs`
/// first."* or *"I'll run the tests now."*) rather than delivering a final answer, summary, or
/// asking the user a question.
pub fn is_short_intent_without_action(content: &str) -> bool {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.chars().count() > 280
        || trimmed.lines().filter(|l| !l.trim().is_empty()).count() > 4
        || trimmed.contains("```")
    {
        return false;
    }
    if trimmed.ends_with('?') || trimmed.lines().any(|l| l.trim_end().ends_with('?')) {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    const QUESTION_OR_OFFER_PHRASES: &[&str] = &[
        "let me know",
        "would you like",
        "do you want",
        "should i ",
        "shall i ",
        "could you",
        "can you ",
        "please confirm",
        "please clarify",
        "if you want",
        "if you'd like",
        "if you would like",
        "when you're ready",
        "once you confirm",
        "wait for your",
        "waiting for your",
        "happy to ",
        "feel free",
        "which one",
        "what would you",
    ];
    if QUESTION_OR_OFFER_PHRASES.iter().any(|p| lower.contains(p)) {
        return false;
    }

    const NON_INTENT_PREFIXES: &[&str] = &[
        "done",
        "all done",
        "completed",
        "finished",
        "fixed",
        "updated",
        "patched",
        "created",
        "removed",
        "deleted",
        "summary",
        "in summary",
        "here is",
        "here's",
        "here are",
        "the answer",
        "the issue",
        "the error",
        "the bug",
        "the problem",
        "yes,",
        "yes.",
        "no,",
        "no.",
        "sorry",
        "i cannot",
        "i can't",
        "unable to",
        "nothing to",
        "no changes",
        "everything looks",
        "everything is",
        "all tests pass",
        "tests pass",
        "already ",
        "i have ",
        "i've ",
        "acknowledged",
        "handled ",
        "resumed ",
    ];
    if NON_INTENT_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return false;
    }

    let body = strip_conversational_prefix(&lower);

    const GERUND_ACTION_PREFIXES: &[&str] = &[
        "checking ",
        "inspecting ",
        "reading ",
        "searching ",
        "looking at ",
        "looking into ",
        "looking for ",
        "running ",
        "executing ",
        "opening ",
        "exploring ",
        "scanning ",
        "editing ",
        "updating ",
        "patching ",
        "grepping ",
        "finding ",
        "listing ",
        "verifying ",
        "testing ",
    ];
    if GERUND_ACTION_PREFIXES.iter().any(|p| body.starts_with(p)) {
        return true;
    }

    const PROSPECTIVE_MARKERS: &[&str] = &[
        "let me ",
        "let's ",
        "i'll ",
        "i will ",
        "i'm going to ",
        "i am going to ",
        "i'm about to ",
        "i am about to ",
        "going to ",
        "starting by ",
    ];
    const ACTION_VERBS: &[&str] = &[
        "inspect",
        "read",
        "check",
        "look",
        "examine",
        "review",
        "open",
        "view",
        "list",
        "find",
        "search",
        "grep",
        "glob",
        "locate",
        "scan",
        "explore",
        "trace",
        "investigate",
        "verify",
        "test",
        "run",
        "execute",
        "build",
        "compile",
        "edit",
        "update",
        "modify",
        "patch",
        "change",
        "write",
        "create",
        "add",
        "fix",
        "refactor",
        "apply",
        "implement",
        "delete",
        "remove",
        "fetch",
        "query",
        "analyze",
        "analyse",
        "audit",
        "debug",
        "diagnose",
        "diff",
        "compare",
    ];
    let has_prospective = PROSPECTIVE_MARKERS
        .iter()
        .any(|m| contains_phrase_at_word_start(body, m));
    has_prospective && ACTION_VERBS.iter().any(|v| contains_ascii_word(body, v))
}

fn strip_conversational_prefix(lower: &str) -> &str {
    const FILLERS: &[&str] = &[
        "sure, ",
        "sure. ",
        "sure! ",
        "ok, ",
        "ok. ",
        "okay, ",
        "okay. ",
        "alright, ",
        "alright. ",
        "got it, ",
        "got it. ",
        "first, ",
        "next, ",
        "now, ",
        "now ",
        "first ",
        "next ",
    ];
    let mut s = lower.trim_start();
    for _ in 0..2 {
        let mut stripped = false;
        for f in FILLERS {
            if let Some(rest) = s.strip_prefix(f) {
                s = rest.trim_start();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    s
}

fn contains_phrase_at_word_start(haystack: &str, phrase: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(phrase) {
        let pos = start + rel;
        let prev_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if prev_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn contains_ascii_word(haystack: &str, word: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(word) {
        let pos = start + rel;
        let end = pos + word.len();
        let prev_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let next_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if prev_ok && next_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Extracts offered tool names from OpenAI/Anthropic/Responses tool definition JSON values.
pub(crate) fn offered_tool_names(tools: &[Value]) -> Vec<&str> {
    tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| t.get("name").and_then(Value::as_str))
        })
        .collect()
}

/// Returns `true` when an assistant reply with zero parsed tool calls appears to contain a leaked,
/// unparsed, or malformed plain-text tool invocation (e.g. unclosed `<tool_call>`, `<function=bash>`,
/// `<|tool_call|>`, `[TOOL_CALLS]`, or a bare/fenced JSON tool-call envelope missing closing braces).
///
/// Designed to avoid false positives on prose explaining tool syntax: inline backticked mentions
/// like `` `<tool_call>` `` are ignored, and JSON envelopes only match when surrounding prose is
/// brief and the JSON names one of the offered `tool_names`.
pub fn contains_unparsed_tool_call(content: &str, tool_names: &[&str]) -> bool {
    let trimmed = content.trim();
    if trimmed.is_empty() || tool_names.is_empty() {
        return false;
    }

    // 1. Check explicit tool-call markup/control tokens on non-fenced, non-inline-backticked lines.
    let lower = trimmed.to_ascii_lowercase();
    let mut lower_tool_names: Option<Vec<String>> = None;
    let mut in_code_fence = false;
    let mut fence_char = '`';
    let mut fence_len = 0usize;
    for line in lower.lines() {
        let raw_trimmed = line.trim();
        if let Some(ch) = raw_trimmed.chars().next().filter(|&c| c == '`' || c == '~') {
            let count = raw_trimmed.chars().take_while(|&c| c == ch).count();
            if count >= 3 {
                if !in_code_fence {
                    if ch == '~' || !raw_trimmed[count..].contains('`') {
                        in_code_fence = true;
                        fence_char = ch;
                        fence_len = count;
                        continue;
                    }
                } else if ch == fence_char
                    && count >= fence_len
                    && raw_trimmed[count..].trim().is_empty()
                {
                    in_code_fence = false;
                    continue;
                }
            }
        }
        if in_code_fence {
            continue;
        }
        let stripped = strip_inline_backticks(line);
        let l = stripped.trim();
        if l.is_empty() {
            continue;
        }
        // Leading markup/control tags emitted by Qwen, DeepSeek, Llama, Mistral, Hermes, or vLLM/SGLang parsers.
        const MARKUP_PREFIXES: &[&str] = &[
            "<tool_call>",
            "<tool_call ",
            "<function_call>",
            "<function_call ",
            "<|tool_call|>",
            "<|tool_calls_section_begin|>",
            "<|call|>",
            "<|content_invoke_tool_json|>",
            "[tool_calls]",
        ];
        if MARKUP_PREFIXES.iter().any(|p| l.starts_with(p)) {
            return true;
        }
        // Unclosed `<tool_call>{...` or `<tool_call>` followed by JSON / parameter markup anywhere on the line.
        if let Some(idx) = l.find("<tool_call>") {
            let after = l[idx + "<tool_call>".len()..].trim_start();
            if after.is_empty() || after.starts_with('{') || after.starts_with('<') || after.starts_with('[') {
                return true;
            }
        }
        if let Some(idx) = l.find("<function_call>") {
            let after = l[idx + "<function_call>".len()..].trim_start();
            if after.is_empty() || after.starts_with('{') || after.starts_with('<') {
                return true;
            }
        }
        // `<function=tool_name>` or `<invoke name="tool_name">` matching an offered tool.
        // Fast-path skip when neither marker appears on the line to avoid per-line tool scans.
        let has_fn = l.contains("<function=");
        let has_invoke = l.contains("<invoke ");
        if has_fn || has_invoke {
            let names = lower_tool_names
                .get_or_insert_with(|| tool_names.iter().map(|n| n.to_ascii_lowercase()).collect());
            if has_fn {
                let mut search_from = 0usize;
                while let Some(rel) = l[search_from..].find("<function=") {
                    let after_eq = &l[search_from + rel + "<function=".len()..];
                    for name in names.iter() {
                        if let Some(after) = after_eq.strip_prefix(name.as_str())
                            && (after.is_empty() || after.starts_with('>') || after.starts_with(' '))
                        {
                            return true;
                        }
                    }
                    search_from += rel + "<function=".len();
                }
            }
            if has_invoke {
                let mut search_from = 0usize;
                while let Some(rel) = l[search_from..].find("<invoke name=") {
                    let after_eq = &l[search_from + rel + "<invoke name=".len()..];
                    if let Some(&quote) = after_eq.as_bytes().first()
                        && (quote == b'"' || quote == b'\'')
                    {
                        let rest = &after_eq[1..];
                        let q = quote as char;
                        for name in names.iter() {
                            if let Some(after) = rest.strip_prefix(name.as_str())
                                && after.starts_with(q)
                            {
                                return true;
                            }
                        }
                    }
                    search_from += rel + "<invoke name=".len();
                }
            }
        }
    }

    // 2. Check bare or fenced JSON tool-call envelope (including truncated JSON missing closing braces)
    //    when surrounding non-code prose is short (so documentation/tutorial replies never misfire).
    let (prose_chars, json_candidates) = split_prose_and_json_candidates(trimmed);
    if prose_chars > 240 {
        return false;
    }
    for candidate in json_candidates {
        let cand_trimmed = candidate.trim();
        if !(cand_trimmed.starts_with('{') || cand_trimmed.starts_with('[')) {
            continue;
        }
        if looks_like_tool_call_json(cand_trimmed, tool_names) {
            return true;
        }
    }

    false
}

/// Removes CommonMark inline backtick code spans (single and multi-backtick, e.g.
/// `` `<tool_call>` `` or `` `` `<tool_call>` `` ``) from a single line so prose discussing
/// tag names does not trigger leaked-markup detection.
pub(super) fn strip_inline_backticks(line: &str) -> std::borrow::Cow<'_, str> {
    let bytes = line.as_bytes();
    if !bytes.contains(&b'`') {
        return std::borrow::Cow::Borrowed(line);
    }
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut failed_lengths = std::collections::HashSet::new();
    let mut i = 0usize;
    let mut text_start = 0usize;

    while i < len {
        if bytes[i] != b'`' {
            i += 1;
            continue;
        }
        let open_start = i;
        while i < len && bytes[i] == b'`' {
            i += 1;
        }
        let tick_count = i - open_start;
        if failed_lengths.contains(&tick_count) {
            continue;
        }
        let mut scan = i;
        let mut closed = None;
        while scan < len {
            if bytes[scan] == b'`' {
                let close_start = scan;
                while scan < len && bytes[scan] == b'`' {
                    scan += 1;
                }
                if scan - close_start == tick_count {
                    closed = Some(scan);
                    break;
                }
            } else {
                scan += 1;
            }
        }
        if let Some(close_end) = closed {
            out.push_str(&line[text_start..open_start]);
            i = close_end;
            text_start = close_end;
        } else {
            failed_lengths.insert(tick_count);
        }
        // Unmatched backtick run: leave it in `line[text_start..]` as literal text.
    }
    out.push_str(&line[text_start..]);
    std::borrow::Cow::Owned(out)
}

/// Splits a reply into `(non_code_prose_char_count, json_block_candidates)`.
fn split_prose_and_json_candidates(text: &str) -> (usize, Vec<String>) {
    let mut prose_chars = 0usize;
    let mut candidates: Vec<String> = Vec::new();
    let mut fence_marker: Option<(char, usize)> = None;
    let mut current_fence = String::new();
    let mut bare_json = String::new();
    let mut capturing_bare = false;
    let mut bare_depth: isize = 0;
    let mut bare_in_string = false;
    let mut bare_escaped = false;

    let update_json_balance = |line: &str, depth: &mut isize, in_str: &mut bool, esc: &mut bool| {
        for ch in line.chars() {
            if *esc {
                *esc = false;
                continue;
            }
            if *in_str {
                match ch {
                    '\\' => *esc = true,
                    '"' => *in_str = false,
                    _ => {}
                }
                continue;
            }
            match ch {
                '"' => *in_str = true,
                '{' | '[' => *depth += 1,
                '}' | ']' => *depth -= 1,
                _ => {}
            }
        }
    };

    for line in text.lines() {
        let trimmed = line.trim();
        let first_ch = trimmed.chars().next();
        if matches!(first_ch, Some('`' | '~')) {
            let ch = first_ch.unwrap();
            let count = trimmed.chars().take_while(|&c| c == ch).count();
            if count >= 3 {
                match fence_marker {
                    None if ch == '~' || !trimmed[count..].contains('`') => {
                        if capturing_bare && !bare_json.trim().is_empty() {
                            candidates.push(std::mem::take(&mut bare_json));
                            capturing_bare = false;
                            bare_depth = 0;
                            bare_in_string = false;
                            bare_escaped = false;
                        }
                        fence_marker = Some((ch, count));
                        current_fence.clear();
                        continue;
                    }
                    Some((open_ch, open_count))
                        if open_ch == ch
                            && count >= open_count
                            && trimmed[count..].trim().is_empty() =>
                    {
                        fence_marker = None;
                        if !current_fence.trim().is_empty() {
                            candidates.push(std::mem::take(&mut current_fence));
                        }
                        continue;
                    }
                    _ => {}
                }
            }
        }
        if fence_marker.is_some() {
            current_fence.push_str(line);
            current_fence.push('\n');
            continue;
        }
        if capturing_bare {
            bare_json.push_str(line);
            bare_json.push('\n');
            update_json_balance(line, &mut bare_depth, &mut bare_in_string, &mut bare_escaped);
            if bare_depth <= 0 && !bare_in_string {
                candidates.push(std::mem::take(&mut bare_json));
                capturing_bare = false;
                bare_depth = 0;
                bare_in_string = false;
                bare_escaped = false;
            }
        } else if trimmed.starts_with('{')
            || (trimmed.starts_with('[') && looks_like_json_array_start(trimmed))
        {
            capturing_bare = true;
            bare_depth = 0;
            bare_in_string = false;
            bare_escaped = false;
            bare_json.push_str(line);
            bare_json.push('\n');
            update_json_balance(line, &mut bare_depth, &mut bare_in_string, &mut bare_escaped);
            if bare_depth <= 0 && !bare_in_string {
                candidates.push(std::mem::take(&mut bare_json));
                capturing_bare = false;
                bare_depth = 0;
                bare_in_string = false;
                bare_escaped = false;
            }
        } else if !trimmed.is_empty() {
            prose_chars += trimmed.chars().count();
        }
    }
    if fence_marker.is_some() && !current_fence.trim().is_empty() {
        candidates.push(current_fence);
    }
    if capturing_bare && !bare_json.trim().is_empty() {
        candidates.push(bare_json);
    }
    (prose_chars, candidates)
}

/// Distinguishes bare JSON arrays (`[{...`, `[`, `["...`) from markdown links (`[foo](bar)`) or
/// prose bracket tags (`[Note] ...`) so prose lines aren't swallowed into bare JSON candidates.
fn looks_like_json_array_start(trimmed: &str) -> bool {
    let rest = trimmed.strip_prefix('[').unwrap_or("").trim_start();
    rest.is_empty() || rest.starts_with('{') || rest.starts_with('[') || rest.starts_with('"')
}

/// Returns `true` when `raw` looks like a JSON tool-call object (complete or truncated) naming
/// one of `tool_names` and carrying an argument-like field.
fn looks_like_tool_call_json(raw: &str, tool_names: &[&str]) -> bool {
    let lower = raw.to_ascii_lowercase();
    let has_args_key = [
        "\"arguments\"",
        "\"parameters\"",
        "\"args\"",
        "\"input\"",
        "\"command\"",
        "\"old_string\"",
    ]
    .iter()
    .any(|k| lower.contains(k));
    if !has_args_key {
        return false;
    }

    // Check `"name" : "<tool>"`, `"tool" : "<tool>"`, or `"function" : "<tool>"`
    // (tolerant of truncated JSON that fails `serde_json::from_str`).
    for key in ["\"name\"", "\"tool\"", "\"function\""] {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(key) {
            let after_key = &lower[search_from + rel + key.len()..];
            let after_ws = after_key.trim_start();
            if let Some(after_colon) = after_ws.strip_prefix(':') {
                let after_colon_ws = after_colon.trim_start();
                if let Some(after_quote) = after_colon_ws.strip_prefix('"') {
                    for name in tool_names {
                        let name_lower = name.to_ascii_lowercase();
                        if after_quote
                            .strip_prefix(&name_lower)
                            .is_some_and(|rest| rest.starts_with('"'))
                        {
                            return true;
                        }
                    }
                }
            }
            search_from += rel + key.len();
        }
    }
    false
}

#[cfg(test)]
mod unparsed_tool_call_tests {
    use super::*;

    #[test]
    fn strip_inline_backticks_handles_commonmark_multi_backtick_spans() {
        let tools = &["read", "edit", "bash"];

        // Multi-backtick inline spans wrapping tags or inner single backticks must not false-positive.
        assert!(!contains_unparsed_tool_call(
            "Avoid emitting `` `<tool_call>` `` or ``<tool_call>`` in prose.",
            tools
        ));
        assert!(!contains_unparsed_tool_call(
            "Wrap `` `<tool_call> `` or ```<function=read>``` in backticks when documenting.",
            tools
        ));
        // An unrelated unmatched trailing backtick must not undo an earlier valid inline span.
        assert!(!contains_unparsed_tool_call(
            "Never emit `<tool_call>` when discussing `unclosed backticks.",
            tools
        ));

        // Real unquoted tool calls are still caught, including mixed-case and multiple markers.
        assert!(contains_unparsed_tool_call(
            "<function=read>\n<parameter=path>Cargo.toml</parameter>",
            tools
        ));
        assert!(contains_unparsed_tool_call(
            "<FUNCTION=Read>",
            tools
        ));
        assert!(contains_unparsed_tool_call(
            "<function=unknown> <function=bash>",
            tools
        ));
        assert!(contains_unparsed_tool_call(
            "<invoke name=\"read\"><parameter name=\"path\">src/lib.rs</parameter></invoke>",
            tools
        ));
        assert!(contains_unparsed_tool_call(
            "<invoke name='bash'><parameter name='command'>ls</parameter></invoke>",
            tools
        ));
        // An unmatched backtick before a real tool call must not hide the tool call.
        assert!(contains_unparsed_tool_call(
            "stray ` before <function=read>",
            tools
        ));
    }
}

