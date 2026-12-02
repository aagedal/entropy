//! The harness turn engine: streaming OpenAI-compatible loop, mid-turn steering, approvals,
//! automatic context pruning & compaction, and pluggable sub-agent execution.

mod compact;
mod session;
pub(crate) mod sse;
mod turn;
#[cfg(test)]
mod tests;

pub use compact::{compact_chat, compact_chat_with_focus};
pub use session::SessionManager;
pub use sse::{
    StopReason, StreamReply, TokenUsage, consume_sse_event, find_sse_event_end, read_delta,
};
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
use crate::hooks::HookRunner;
use crate::models::ReasoningEffort;
use crate::tools::{Kind, ToolProvider, Workspace, kind};

/// Model replies in one turn before the agent pauses and hands back to the user.
pub const MAX_STEPS: usize = 60;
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
                "description": "Delegate a self-contained task to an isolated sub-agent and receive a concise summary.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "role": { "type": "string", "description": "Explore, Research, Review, Verify, or Implement" },
                        "description": { "type": "string", "description": "Short task label" },
                        "prompt": { "type": "string", "description": "Self-contained task prompt" },
                        "mode": { "type": "string", "enum": ["read_only", "verify", "worktree"], "description": "Default read_only; verify adds bash; worktree edits in isolated git worktree" }
                    },
                    "required": ["description", "prompt"]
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

    fn run(
        &self,
        chat_id: String,
        call: ToolCall,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = String> + Send + '_>>;
}

/// Endpoint and credentials for one model call (OpenAI Chat Completions, Anthropic Messages,
/// OpenAI Responses, or Google GenAI — explicit `wire` takes precedence over URL inference).
#[derive(Debug, Clone)]
pub struct ModelEndpoint {
    /// Full request endpoint URL (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, or Gemini base).
    pub completions_url: String,
    pub api_key: String,
    pub model: String,
    pub context_window: u64,
    /// Optional reasoning/thinking effort override (`Auto` leaves server defaults untouched).
    pub reasoning_effort: ReasoningEffort,
    /// Optional explicit wire protocol override (prevents proxied/custom URLs from falling back
    /// to URL-heuristic misclassification, e.g. proxied `GoogleGenAi` endpoints).
    pub wire: Option<crate::models::WireProtocol>,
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
            wire: None,
        }
    }

    /// Returns the explicit wire protocol if set, otherwise infers it from `completions_url`.
    pub fn wire_protocol(&self) -> crate::models::WireProtocol {
        self.wire
            .unwrap_or_else(|| crate::models::WireProtocol::from_endpoint_url(&self.completions_url))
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
            max_steps: MAX_STEPS,
        }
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

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps.max(1);
        self
    }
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

