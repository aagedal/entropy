//! **Entropy** — a lean, standalone coding agent harness tuned for local models.
//!
//! Zero dependencies on UI frameworks, model servers, or OS-specific sandboxes:
//! - [`prompt`]: ~250-token system prompt with `AGENTS.md` / `CLAUDE.md` and `.entropy/SYSTEM.md` overrides.
//! - [`tools`] & [`edit`]: 6 focused tools (`read`, `glob`, `grep`, `write`, `edit`, `bash`) with
//!   forgiving multi-strategy edit matching, atomic multi-hunk edits, closest-snippet hints,
//!   concise unified diffs, and pluggable [`tools::CommandRunner`] execution.
//! - [`context`]: Live token estimation, stale tool-output pruning, and structured conversation compaction.
//! - [`chat`]: Persistent JSON transcripts with non-destructive compaction checkpoints and chat branching (`fork`).
//! - [`engine`]: Streaming OpenAI-compatible turn loop with mid-turn steering (`steer`),
//!   interactive tool approvals, and pluggable read-only sub-agents.

pub mod approval;
pub mod attachments;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod context;
pub mod edit;
pub mod engine;
pub mod files;
pub mod git;
pub mod hooks;
pub mod mcp;
pub mod models;
pub mod prompt;
pub mod sandbox;
pub mod skills;
pub mod subagent;
pub mod tools;
pub mod wire;

pub use approval::{
    ApprovalDecision, ApprovalRules, extract_bash_command, has_shell_metacharacters,
    matches_command_prefix, suggest_command_prefix,
};
pub use attachments::{ImageAttachment, MAX_IMAGES_PER_MESSAGE, build_user_message};
pub use chat::{
    Chat, ChatStore, ChatSummary, Compaction, SubagentMeta, project_id_for_path,
    user_message_title_source,
};
pub use checkpoint::{CheckpointRecorder, RestoreReport, TurnCheckpoint};
pub use config::{
    CustomToolConfig, EntropyConfig, McpServerConfig, ProfileConfig, ResolvedEndpointConfig,
    SubagentConfig,
};
pub use context::{CompactionPlan, ContextBudget, PruneReport, PruneState, TokenCalibrator};
pub use edit::{EditOutcome, EditSpec, MatchStrategy, apply_edit, apply_multi_edit, unified_diff};
pub use engine::{
    ApprovalPolicy, DoomLoopGuard, EventSink, HarnessEvent, MAX_STEPS, ModelEndpoint,
    SessionManager, StopReason, StreamReply, SubagentHandler, TokenUsage, ToolCall, TurnConfig,
    compact_chat, compact_chat_with_focus, run_turn,
};
pub use git::{CommitResult, GitSummary, PrDraft, PullRequestInfo, PushResult};
pub use hooks::{
    HookConfig, HookEvent, HookRunner, PreToolHookOutcome, detect_post_edit_check,
    resolve_post_edit_check,
};
pub use mcp::{LAZY_MCP_THRESHOLD, McpManager, McpServerStatus, McpToolInfo};
pub use models::{
    BUILTIN_PROVIDERS, ModelInfo, ProviderPreset, ReasoningEffort, WireProtocol, completions_url,
    endpoint_url, fetch_models, find_provider_by_url, find_provider_preset, infer_context_window,
    normalize_base_url,
};
pub use prompt::PromptConfig;
pub use sandbox::{SandboxMode, SandboxedShellRunner};
pub use skills::{Skill, SkillScope};
pub use subagent::{
    DefaultSubagentHandler, MAX_SUBAGENT_STEPS, SubagentEvent, SubagentObserver,
    SubagentPersistence, SubagentRequest, run_subagent_loop, run_subagent_loop_with_options,
};
pub use wire::{
    DEFAULT_STREAM_IDLE_TIMEOUT, StreamOptions, http_client, is_context_overflow_error,
    repair_tool_arguments,
};
pub use tools::{
    CommandOutput, CommandRunner, CustomToolRegistry, FileReadTracker, Kind, LocalShellRunner,
    OutputCallback, PathMapper, PostEditChecker, ToolProvider, Workspace, WorkspaceFolder, clip,
    clip_inline, inline_output_cap, kind, offload_if_large, run_process, run_process_streaming,
};
