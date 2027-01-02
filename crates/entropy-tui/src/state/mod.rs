//! TUI application state, multi-line composer, overlays, and slash-command controller.

pub(crate) mod activity;
mod app_overlays;
mod caches;
mod commands;
mod composer;
mod copy;
mod events;
mod helpers;
mod palette;
mod settings;
mod threads;
mod tools_inspect;
mod tree;
mod types;
#[cfg(test)]
mod tests;

pub use caches::{
    AgentDetailCache, AtSuggestCache, CommandDetailCache, CopyFilterCache, DiffOverlayCache,
    HistorySearchCache, PrefixSegment, SessionTreeCache, SkillDetailCache, SlashSuggestCache,
    StatusBreakdownKey, StreamingRenderCache, StreamingThinkingCache, TranscriptCache,
    TranscriptLayoutKey, TranscriptPrefixKey,
};
pub use commands::ContextBreakdown;
pub use composer::Composer;
pub(crate) use composer::has_special_at_mentions;
pub use copy::{
    CopyFilterTab, CopyItem, CopyItemKind, default_copy_tab, filtered_copy_indices,
    filtered_copy_items,
};
#[cfg(test)]
pub use copy::extract_fenced_code_blocks;
pub use settings::SettingsOverlayState;
pub use helpers::{approval_label, fmt_duration_ms, parse_context_window_arg, truncate_inline};
pub(crate) use helpers::{
    canonicalize_workspace_path, mutate_global_config_file, parse_mcp_command_line,
};
#[cfg(test)]
pub use palette::PALETTE_MRU_CAP;
pub use palette::{CommandPaletteState, PaletteEntry, PaletteKind, PaletteTarget};
pub use threads::{BackgroundThread, ThreadStatus};
pub(crate) use threads::{
    absorb_withdrawn_follow_ups, ensure_title_from_prompt, restore_queued_prompt_to_bg_draft,
};
pub use tools_inspect::{
    ParsedToolInstructions, ToolInspectState, extract_schema_params, extract_tool_instructions,
};
pub use tree::{build_session_tree, filtered_models, filtered_providers};
pub(crate) use types::{merge_queued_prompts, pop_consumed_queued_item};
pub use types::{
    ActiveSubagent, AgentDetailView, ApplyEventOutcome, BashCommandStatus, CliConfigOverrides,
    CommandAction, CommandDetailView, CommandViewItem, CommitSplitLaunch, CommitSplitPending,
    MainAgentActivity,
    McpAddForm, McpOverlayState, McpServerDetailView, NoticeEntry, Overlay, PendingApproval,
    PendingQuestionState, PendingWorkspaceTrust, ProviderApiKeyPrompt, ProviderOption,
    ProviderTarget, QueuedPrompt, QueuedTurnItem, RewindTurn, ScreenSelection, SelectionMode,
    SelectionPoint, SlashSuggestion, StatsCostPrompt, StatsTab, SubagentStep, ThreadConfirmAction, ToastKind,
    ToolSaveTarget, ToolVisibility, TrackedBashCommand, TranscriptCopyMode, TranscriptRowAction,
    TranscriptSearch, TranscriptSelection, TranscriptVerbosity, TuiEvent, TuiEventSink, TuiSubagentObserver,
    UpdateProgressState, VimVisualKind, WorkspaceCapabilities, WorktreeSessionEntry,
    compute_approval_diff_preview_with_rules, compute_approval_full_preview_with_rules,
};
#[cfg(test)]
pub use types::{DeltaCoalescer, compute_approval_diff_preview, compute_approval_full_preview};

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use entropy::{
    ApprovalPolicy, Chat, ChatStore, EntropyConfig, GitSummary, ImageAttachment, LspManager,
    MAX_IMAGES_PER_MESSAGE, McpManager, McpServerStatus, SandboxMode, SessionManager,
    SessionWorktreeInfo, Skill, TokenUsage, TurnCheckpoint, TurnMetrics, WorkspaceTrustStatus,
    WorkspaceTrustStore, skills,
};
#[cfg(test)]
use entropy::{ChatSummary, HarnessEvent, ModelInfo, SubagentEvent, WireProtocol};
use ratatui::layout::Rect;
#[cfg(test)]
use ratatui::text::Line;

use crate::connect::Connection;
#[cfg(test)]
use crate::connect::ConnectionSpec;
use helpers::{extract_subagent_steps_from_chat, update_streaming_field};

/// Maximum number of per-turn file checkpoints kept in memory (matches persisted cap in `ChatStore`).
pub(crate) const MAX_PERSISTED_CHECKPOINTS: usize = 50;
/// Maximum byte length of tool output retained per sub-agent step in TUI memory.
pub(crate) const MAX_SUBAGENT_STEP_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum number of inline ephemeral notices retained in memory.
pub(crate) const MAX_NOTICES: usize = 500;
/// Upper bounds on cached rendered transcript messages/lines before far-offscreen messages are evicted.
pub(crate) const MAX_CACHED_TRANSCRIPT_MESSAGES: usize = 2_000;
pub(crate) const MAX_CACHED_TRANSCRIPT_LINES: usize = 100_000;

/// Complete state of the Entropy TUI.
/// Per-connection persistence intent captured when a `Connect` action is dispatched so
/// background-thread completions apply their own pin/save intent and never leak across threads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ConnectPersistIntent {
    pub pin: bool,
    pub persist_provider: bool,
    pub persist_api_key: bool,
}

impl ConnectPersistIntent {
    pub(crate) fn any(self) -> bool {
        self.pin || self.persist_provider || self.persist_api_key
    }
}

pub struct AppState {
    pub workspace_root: PathBuf,
    /// Previous workspace directory before the most recent `/cd`, enabling `/cd -`.
    pub previous_workspace_root: Option<PathBuf>,
    /// Monotonic generation bumped on every `/cd` workspace switch so stale async git/file/skill
    /// probes from the previous directory are discarded.
    pub workspace_seq: u64,
    pub project_name: String,
    pub project_id: String,
    pub store: ChatStore,
    pub sessions: Arc<SessionManager>,
    /// Live subprocess runtime for external CLI harnesses (ACP v1, Claude Code CLI, Codex CLI).
    pub external_harness: Arc<crate::harness::ExternalHarnessRuntime>,
    pub connection: Connection,
    pub config: EntropyConfig,
    pub workspace_trust: WorkspaceTrustStatus,
    pub pending_trust: Option<Box<PendingWorkspaceTrust>>,
    pub cli_overrides: CliConfigOverrides,
    pub cli_trust_workspace: bool,
    pub capabilities: WorkspaceCapabilities,
    pub build_capabilities: WorkspaceCapabilities,
    pub plan_mode: bool,
    /// Lightweight single-turn persistent mode (`/persistent`): nudges verification checks
    /// after file edits before finishing a turn.
    pub persistent_mode: bool,
    /// Staged memory/skill suggestions awaiting explicit user review (`/memory review`).
    pub pending_reviews: entropy::PendingReviewQueue,
    /// Effective keybindings: `NAMED_ACTIONS` defaults overlaid with user `[keybindings]`.
    pub keymap: crate::input::Keymap,
    /// Opt-in modal Vim editing inside the prompt composer (`/vim` or `vim_composer = true`).
    pub vim_composer_enabled: bool,
    /// True when modal Vim composer is currently in Normal mode (false = Insert mode).
    pub composer_vim_normal: bool,
    /// Pending `d` operator in Vim composer Normal mode (for `dd` / `dw`).
    pub composer_vim_pending_d: bool,
    /// Screen-reader / accessible TUI mode (`--accessible` or `screen_reader = "on"`).
    pub accessible_mode: bool,
    /// Show live Changed-Files Git panel in the docked right-hand sidebar (`/sidebar files`).
    pub files_sidebar_enabled: bool,
    /// Cached `git status --short` lines for the live Changed-Files sidebar panel.
    pub git_changed_files: Vec<String>,
    /// Optional remote SSH workspace target (`--ssh user@host:/path`).
    pub ssh_target: Option<entropy::SshTarget>,
    /// Minimal context (bash-only) mode: exposes only `bash` and turns off interactive approvals
    /// while keeping catastrophic + non-`/tmp` recursive `rm` safety guards active.
    pub minimal_context: bool,
    /// Records an explicit interactive `/minimal on|off` toggle so background `Connected` events
    /// do not silently revert the user's choice when no profile explicitly overrides it.
    pub minimal_context_user_override: Option<bool>,
    /// Tracks whether `minimal_context` was active before entering Plan mode so exiting Plan mode
    /// cleanly restores it.
    pub was_minimal_before_plan: bool,
    /// Active granular tool selection (`ToolSet`), synced with presets, per-profile/per-model
    /// config overrides, and the interactive `/tools` overlay.
    pub toolset: entropy::ToolSet,
    /// True once the user explicitly applies a toolset in this session via `/tools` or `/minimal`.
    pub toolset_user_override: bool,
    /// Prior non-minimal toolset restored when leaving `Minimal` mode.
    pub saved_toolset_before_minimal: Option<entropy::ToolSet>,
    /// Approval policy active before entering minimal context mode, restored when exiting it.
    pub saved_approvals_before_minimal: Option<ApprovalPolicy>,
    /// Prefix the user was warned about (model/tools/prompt change that reprocesses the whole
    /// conversation); sending again with the same would-be prefix confirms it.
    pub pending_reprocess_confirm: Option<entropy::PrefixFingerprint>,
    pub approvals: ApprovalPolicy,
    pub sandbox: SandboxMode,
    pub skills: Vec<Skill>,
    pub workspace_files: Vec<String>,
    /// Monotonic generation bumped whenever `workspace_files` is replaced/mutated.
    pub workspace_files_gen: u64,
    pub git: Option<GitSummary>,
    pub mcp_manager: Option<Arc<McpManager>>,
    /// Non-blocking placeholder provider while MCP servers connect in the background.
    pub mcp_pending: Option<Arc<entropy::PendingMcpProvider>>,
    pub mcp_statuses: Vec<McpServerStatus>,

    pub chat: Chat,
    /// Ordered IDs of all open threads in this workspace (always includes `self.chat.id`).
    pub open_thread_order: Vec<String>,
    /// Parked live state of open background threads (keyed by `chat.id`, excluding active `self.chat.id`).
    pub background_threads: HashMap<String, BackgroundThread>,
    /// Monotonic global turn ID counter shared across all open threads.
    pub next_turn_id: u64,
    /// Monotonic global compaction/handoff sequence counter shared across all open threads.
    pub next_compact_seq: u64,
    pub notices: Vec<NoticeEntry>,
    /// Monotonic generation bumped whenever `notices` is pushed, cleared, or modified.
    pub notices_gen: u64,
    pub busy: bool,
    /// Whether the foreground chat's most recent turn ended with an error (terminal attention
    /// signals report it as `error` until seen).
    pub last_turn_failed: bool,
    pub active_turn_id: u64,
    /// Tracks whether the active turn invoked any non-read-only tool (used to skip unnecessary
    /// post-turn full workspace file re-indexing on pure Q&A / read-only turns).
    pub turn_may_have_mutated_files: bool,
    /// Snapshot of `turn_may_have_mutated_files` captured when the last turn finished.
    pub last_turn_may_have_mutated_files: bool,
    /// Tracks whether the active turn spawned or interacted with any subagent (used to skip
    /// scanning the project chat directory on `TurnFinished` when no subagents ran).
    pub turn_used_subagent: bool,
    pub max_steps: usize,
    pub turn_started_at: Option<Instant>,
    /// Start instant of the current assistant streaming step (reset on every new step so multi-step live `tok/s` stays accurate).
    pub step_started_at: Option<Instant>,
    pub queued_prompt: Option<QueuedPrompt>,
    /// Queued `/compact [focus]` entered while a turn is running; runs automatically as soon as
    /// the current turn finishes (prior to flushing any queued follow-up prompt).
    pub queued_compact: Option<Option<String>>,
    /// Chat id whose `/commit split` working-tree snapshot is being taken in the background.
    pub commit_split_starting: Option<String>,
    /// Snapshot taken; the main loop launches the split turn next.
    pub commit_split_launch: Option<CommitSplitLaunch>,
    /// In-flight `/commit split` turn awaiting verification against its working-tree snapshot.
    /// Keyed by its `chat_id`/`turn_id` (matched on `TurnFinished` even while that thread is
    /// parked); only one split may be in flight across all threads.
    pub commit_split_pending: Option<CommitSplitPending>,
    /// Finished `/commit split` turn whose verification the main loop should spawn next.
    pub commit_split_verify: Option<CommitSplitPending>,
    /// Chat id whose `/commit split` verification is running; queued work for that thread is
    /// held until it finishes so follow-ups cannot edit files before the check.
    pub commit_split_verifying: Option<String>,
    /// Set by "send now" (`Ctrl+Enter` / `Ctrl+X`): when the stopped turn finishes, any queued
    /// follow-ups withdrawn from the engine are merged into `queued_prompt` (or restored to the
    /// composer if that was cancelled meanwhile).
    pub send_now_armed: bool,
    /// Visible mid-turn queued steers and follow-ups (with follow-up payloads for "send now")
    /// shown in a persistent strip while busy.
    pub queued_turn_items: Vec<QueuedTurnItem>,
    pub streaming_content: String,
    /// Monotonic generation bumped whenever `streaming_content` changes via `set_streaming_delta` / `clear_streaming`.
    pub streaming_content_gen: u64,
    /// Monotonic epoch bumped only when `streaming_content` is reset/cleared/diverged (not on append).
    pub streaming_content_epoch: u64,
    pub streaming_reasoning: String,
    /// Monotonic generation bumped whenever `streaming_reasoning` changes via `set_streaming_delta` / `clear_streaming`.
    pub streaming_reasoning_gen: u64,
    /// Monotonic epoch bumped only when `streaming_reasoning` is reset/cleared/diverged (not on append).
    pub streaming_reasoning_epoch: u64,
    pub live_tool_outputs: HashMap<String, String>,
    /// Monotonic generation bumped on every live tool output update/clear (handles 16 KiB rolling cap).
    pub live_tool_output_gen: u64,
    /// Per-tool start timestamp and completed elapsed duration (ms) for duration badges on tool cards.
    pub tool_started_at: HashMap<String, Instant>,
    pub tool_durations_ms: HashMap<String, u64>,
    pub usage_used: u64,
    pub usage_size: u64,
    pub usage_cached: u64,
    pub usage_cache_write: u64,
    pub last_turn_metrics: Option<TurnMetrics>,
    pub session_metrics: TurnMetrics,
    pub session_turns: usize,
    /// Cumulative token usage rolled up from all sub-agents in this session.
    pub subagent_usage: TokenUsage,
    /// Cumulative estimated cloud USD cost rolled up from sub-agents in this session.
    pub subagent_cost_usd: Option<f64>,
    /// Process-wide spending tracker shared by main turns, background threads, sub-agents, and
    /// external harness turns (`[budget]` / `--max-cost` / `/budget`).
    pub spend: Arc<entropy::SpendTracker>,
    /// `/budget` runtime override of the configured cap (`Some(None)` = explicitly off).
    pub budget_override: Option<Option<f64>>,
    /// Whether session-scoped persistent shell (`cwd`/env persistence) is active.
    pub persistent_shell: bool,
    /// Session-scoped persistent shell runner preserving `cwd`/env across turns.
    pub persistent_runner: Option<(SandboxMode, Arc<entropy::PersistentShellRunner>)>,
    /// Optional git worktree metadata when launched via `-w` / `--worktree`.
    pub worktree_info: Option<SessionWorktreeInfo>,
    /// Timestamp of the last completed LLM response (used for opt-in idle prompt-cache warming).
    pub last_llm_activity: Option<Instant>,
    /// Number of idle cache-warm pings sent since the last user turn (capped to avoid runaway AFK cost).
    pub idle_warm_count: u8,
    pub cache_warm_in_flight: bool,
    pub warm_seq: u64,
    pub pending_approval: Option<PendingApproval>,
    /// Inline denial-feedback draft entered via `[f]` while `pending_approval` remains paused.
    pub approval_feedback: Option<String>,
    /// Interactive `ask_user` structured clarification card currently awaiting user input.
    pub pending_question: Option<PendingQuestionState>,
    /// Session ID armed for two-step `Ctrl+D` delete confirmation in `Overlay::Sessions`.
    pub confirm_delete_session: Option<String>,
    /// Optional explicit busy phase label (e.g. `"compacting…"`) shown instead of generic `"thinking…"`.
    pub busy_label: Option<String>,
    /// Short-lived status toast shown in the footer instead of cluttering the permanent transcript.
    pub toast: Option<(String, ToastKind, Instant)>,
    /// Active in-transcript search (`Ctrl+F`), highlighted in the viewport.
    pub transcript_search: Option<TranscriptSearch>,
    /// Cached rendered line count + match lines computed during draw for `Ctrl+F` jumping.
    pub transcript_search_matches: RefCell<Vec<usize>>,
    pub pending_images: Vec<ImageAttachment>,
    pub active_subagents: HashMap<String, ActiveSubagent>,
    pub subagent_order: Vec<String>,
    /// Tracked foreground `bash` commands in this session (keyed by `tool_call_id`).
    pub bash_commands: HashMap<String, TrackedBashCommand>,
    /// Insertion order of `bash_commands` keys (capped to retain recent session commands).
    pub bash_command_order: Vec<String>,
    /// Monotonic counter ordering tracked bash commands for deterministic newest-first display.
    pub bash_command_seq: u64,
    pub checkpoints: Vec<TurnCheckpoint>,
    pub redo_checkpoints: Vec<TurnCheckpoint>,
    pub post_edit_check: Option<String>,
    pub lsp_manager: Option<Arc<LspManager>>,

    pub composer: Composer,
    pub slash_selected: usize,
    pub slash_navigated: bool,
    pub slash_dismissed: bool,
    pub at_selected: usize,
    pub at_dismissed: bool,
    pub overlay: Option<Overlay>,
    pub show_thinking: bool,
    pub expand_tools: bool,
    /// Collapse consecutive tool calls within a turn into one expandable activity row
    /// (`transcript_verbosity = "grouped"`). Only effective while `expand_tools` is off.
    pub group_tool_activity: bool,
    /// Start message indices of grouped tool-activity rows the user expanded in place.
    pub expanded_activity_groups: HashSet<usize>,
    pub tool_visibility: ToolVisibility,
    /// User-message indices of completed multi-step turns whose intermediate work is folded.
    pub folded_turns: HashSet<usize>,
    /// Individual tool call IDs toggled expanded in-place (e.g. inside stacked read-only groups).
    pub expanded_tool_calls: HashSet<String>,
    /// Monotonic generation bumped whenever `folded_turns` or `expanded_tool_calls` changes.
    pub fold_state_gen: u64,
    /// Clickable transcript screen rows populated each frame by `draw_transcript`.
    pub transcript_hit_rows: RefCell<Vec<(u16, TranscriptRowAction)>>,
    /// Plain-text snapshot of the currently visible transcript lines `(scroll_top, lines)`
    /// populated by `draw_transcript` so Vim copy mode & Ctrl+click avoid rebuilding segments.
    pub visible_plain_lines: RefCell<(usize, Vec<String>)>,
    /// When true, collapses the right-hand docked Sub-agents / Commands sidebars on wide terminals
    /// (falling back to compact status pills until toggled back with `F7` or `/sidebar`).
    pub sidebar_hidden: bool,
    /// Recently run command-palette entry keys for this session, most recent first.
    pub palette_mru: Vec<String>,
    /// Single-slot composer prompt stash (`/stash` to save/pop a draft without losing it).
    pub prompt_stash: Option<String>,
    pub inline_mode: bool,
    pub raw_mode: bool,
    pub emitted_message_count: usize,
    pub transcript_cache: RefCell<TranscriptCache>,
    pub diff_cache: RefCell<DiffOverlayCache>,
    pub agent_detail_cache: RefCell<AgentDetailCache>,
    pub command_detail_cache: RefCell<CommandDetailCache>,
    pub skill_detail_cache: RefCell<SkillDetailCache>,
    pub diff_overlay_seq: u64,
    pub at_suggest_cache: RefCell<AtSuggestCache>,
    pub slash_suggest_cache: RefCell<SlashSuggestCache>,
    pub session_tree_cache: RefCell<SessionTreeCache>,
    pub history_search_cache: RefCell<HistorySearchCache>,
    pub copy_filter_cache: RefCell<CopyFilterCache>,
    pub status_breakdown_cache: RefCell<Option<(StatusBreakdownKey, ContextBreakdown)>>,
    pub search_seq: u64,
    pub search_cancel_gen: Arc<AtomicU64>,
    pub connect_seq: u64,
    pub(crate) broadcast_connect_seq: Option<u64>,
    pub models_seq: u64,
    pub(crate) thread_connect_seq: HashMap<String, u64>,
    pub(crate) thread_models_seq: HashMap<String, u64>,
    pub(crate) pending_connect_persist: HashMap<u64, ConnectPersistIntent>,
    pub endpoint_probe_seq: u64,
    pub mcp_seq: u64,
    pub compact_seq: u64,
    /// When true, the next matching `TuiEvent::Connected` will pin the resolved connection to `.entropy/config.toml`.
    pub pin_after_connect: bool,
    /// When true, the next matching `TuiEvent::Connected` will persist the resolved provider choice to `~/.config/entropy/config.toml`.
    pub persist_after_connect: bool,
    /// When true (explicit user opt-in in the `/provider` API key dialog), also save the entered
    /// API key to private global `~/.config/entropy/config.toml` (`0600`) once the connection succeeds.
    pub persist_api_key_after_connect: bool,
    pub scroll_from_bottom: usize,
    /// Anchored `scroll_top` line index when `!auto_follow` so streaming never shifts the viewport.
    pub scroll_top_anchor: Cell<Option<usize>>,
    pub max_scroll: Cell<usize>,
    pub overlay_max_scroll: Cell<usize>,
    pub overlay_scroll: usize,
    pub composer_width: Cell<usize>,
    /// Last rendered inner transcript viewport rect (excluding top border), used for mouse hit-testing.
    pub transcript_viewport: Cell<Rect>,
    /// Last rendered docked right-hand Sub-agents sidebar rect (empty when hidden/narrow).
    pub subagent_sidebar_rect: Cell<Rect>,
    /// Row hit regions `(y_start, y_end_exclusive, subagent_order_idx)` inside `subagent_sidebar_rect`.
    pub subagent_sidebar_rows: RefCell<Vec<(u16, u16, usize)>>,
    /// Last rendered narrow-screen compact sub-agent pill rect (empty when docked sidebar or none).
    pub subagent_pill_rect: Cell<Rect>,
    /// Last rendered docked right-hand Commands sidebar rect (empty when hidden/narrow).
    pub command_sidebar_rect: Cell<Rect>,
    /// Row hit regions `(y_start, y_end_exclusive, command_item_id)` inside `command_sidebar_rect`.
    pub command_sidebar_rows: RefCell<Vec<(u16, u16, String)>>,
    /// Last rendered narrow-screen compact ongoing-commands pill rect.
    pub command_pill_rect: Cell<Rect>,
    /// Last rendered multi-thread status bar rect right above the prompt input (empty when single thread).
    pub threads_strip_rect: Cell<Rect>,
    /// Usable display columns inside `transcript_viewport` (excluding right scrollbar column if active).
    pub transcript_text_width: Cell<u16>,
    /// Layout width passed to `TranscriptLayoutKey` on the last transcript draw.
    pub transcript_render_width: Cell<usize>,
    /// First visible absolute line index rendered on the last transcript draw.
    pub transcript_scroll_top: Cell<usize>,
    /// Total rendered transcript lines on the last transcript draw.
    pub transcript_total_lines: Cell<usize>,
    /// Sorted 0-based rendered starting lines of every `"user"` message in the current transcript,
    /// populated by `draw_transcript` for O(log U) next/previous user-message jumps.
    pub transcript_user_message_lines: RefCell<Vec<usize>>,
    /// Generation tracker so `draw_transcript` only syncs `transcript_user_message_lines` when changed.
    pub transcript_user_lines_gen: Cell<u64>,
    /// Active mouse text selection inside the transcript (when no modal overlay is active).
    pub transcript_selection: Option<TranscriptSelection>,
    /// Active keyboard-only Vim transcript navigation / visual-selection copy mode (`Alt+V` / `F8` / `/select`).
    pub transcript_copy_mode: Option<TranscriptCopyMode>,
    /// Active screen-coordinate mouse selection (when a modal overlay is open).
    pub screen_selection: Option<ScreenSelection>,
    /// Tracks consecutive left clicks `(time, col, row, count)` for double/triple-click selection.
    pub last_mouse_click: Option<(Instant, u16, u16, u8)>,
    pub auto_follow: bool,
    pub tick: u64,
    /// Remaining frames for the one-shot 3D Braille welcome animation (`0` = paused).
    /// Runs once on launch (`LOOP_TICKS` frames) and pauses cleanly on the ordered 3D `"E"`
    /// frame until explicitly replayed with `/entropy` (or looped via `/entropy loop`).
    pub welcome_anim_remaining: usize,
    /// Temporary session pause set by `/entropy stop` even when `/entropy loop` is enabled.
    pub welcome_anim_paused: bool,
    pub should_quit: bool,
    pub last_ctrl_c_at: Option<Instant>,
    pub last_esc_at: Option<Instant>,
    /// Latest available release discovered by background or manual `/update check`.
    pub update_available: Option<entropy::UpdateCheckResult>,
    /// True while a `/update` check or download/install is already in progress.
    pub update_in_progress: bool,
    /// Live phase & byte progress for an in-flight `/update` operation (rendered as an inline bar).
    pub update_progress: Option<UpdateProgressState>,
    /// Deferred `/tools` save target carried across `Overlay::MinimalConfirm` so Minimal mode
    /// is never persisted to disk until the user explicitly confirms.
    pub pending_minimal_save: Option<ToolSaveTarget>,
}

impl AppState {
    pub fn new(
        workspace_root: PathBuf,
        store: ChatStore,
        connection: Connection,
        config: EntropyConfig,
        approvals: ApprovalPolicy,
        capabilities: WorkspaceCapabilities,
        initial_chat: Chat,
    ) -> Self {
        let project_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_string();
        let project_id = initial_chat.project.clone();
        let usage_size = connection.context_window;
        let spend = Arc::new(entropy::SpendTracker::from_config(&config));
        let show_thinking = config.show_thinking.unwrap_or(false);
        let verbosity = TranscriptVerbosity::from_config(
            config.transcript_verbosity.as_deref(),
            config.expand_tools,
        );
        let expand_tools = verbosity == TranscriptVerbosity::Verbose;
        let group_tool_activity = verbosity == TranscriptVerbosity::Grouped;
        let post_edit_check = config
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());
        let sandbox = config.sandbox_mode().unwrap_or(SandboxMode::Off);
        let persistent_shell = config.persistent_shell.unwrap_or(false);
        let plan_mode = !capabilities.edits && !capabilities.bash;
        let initial_toolset = config.effective_toolset(
            connection.profile.as_deref(),
            (!connection.model.is_empty()).then_some(connection.model.as_str()),
        );
        let minimal_context =
            initial_toolset.is_bash_only() && capabilities.bash && capabilities.edits && !plan_mode;
        let toolset = if minimal_context {
            entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal)
        } else if plan_mode {
            initial_toolset.for_plan_mode()
        } else {
            initial_toolset
        };

        let mut notices = Vec::new();
        if let Some(warn) = &connection.startup_warning {
            notices.push(NoticeEntry {
                after_message: initial_chat.messages.len(),
                is_error: !connection.reachable,
                text: warn.clone(),
            });
        }

        let has_existing_messages = !initial_chat.messages.is_empty();
        let initial_chat_id = initial_chat.id.clone();
        // Workspace starts untrusted (`NoProjectConfig`, `cli_trust_workspace = false`);
        // `rebuild_lsp_manager()` enables LSP once workspace trust is applied via
        // `with_workspace_trust`, `with_cli_launch_flags`, or `/trust`.
        let lsp_manager = None;
        let keymap = crate::input::Keymap::from_config(&config.keybindings);
        for warn in &keymap.warnings {
            notices.push(NoticeEntry {
                after_message: initial_chat.messages.len(),
                is_error: true,
                text: warn.clone(),
            });
        }
        let vim_composer_enabled = config.vim_composer_enabled();
        let accessible_mode = config.screen_reader_enabled();
        let files_sidebar_enabled = config.show_files_sidebar_enabled();

        let mut state = Self {
            workspace_root,
            previous_workspace_root: None,
            workspace_seq: 0,
            project_name,
            project_id,
            store,
            sessions: Arc::new(SessionManager::new()),
            external_harness: Arc::new(crate::harness::ExternalHarnessRuntime::new()),
            connection,
            config,
            workspace_trust: WorkspaceTrustStatus::NoProjectConfig,
            pending_trust: None,
            cli_overrides: CliConfigOverrides::default(),
            cli_trust_workspace: false,
            capabilities,
            build_capabilities: capabilities,
            plan_mode,
            persistent_mode: false,
            pending_reviews: entropy::PendingReviewQueue::default(),
            keymap,
            vim_composer_enabled,
            composer_vim_normal: false,
            composer_vim_pending_d: false,
            accessible_mode,
            files_sidebar_enabled,
            git_changed_files: Vec::new(),
            ssh_target: None,
            minimal_context,
            minimal_context_user_override: None,
            was_minimal_before_plan: false,
            toolset,
            toolset_user_override: false,
            saved_toolset_before_minimal: None,
            saved_approvals_before_minimal: None,
            pending_reprocess_confirm: None,
            approvals,
            sandbox,
            // Skills are discovered asynchronously in the background after first render so TUI launch is instant.
            skills: Vec::new(),
            workspace_files: Vec::new(),
            workspace_files_gen: 0,
            git: None,
            mcp_manager: None,
            mcp_pending: None,
            mcp_statuses: Vec::new(),
            chat: initial_chat,
            open_thread_order: vec![initial_chat_id],
            background_threads: HashMap::new(),
            next_turn_id: 0,
            next_compact_seq: 0,
            notices,
            notices_gen: 0,
            busy: false,
            last_turn_failed: false,
            active_turn_id: 0,
            turn_may_have_mutated_files: false,
            last_turn_may_have_mutated_files: false,
            turn_used_subagent: false,
            max_steps: entropy::MAX_STEPS,
            turn_started_at: None,
            step_started_at: None,
            queued_prompt: None,
            queued_compact: None,
            commit_split_starting: None,
            commit_split_launch: None,
            commit_split_pending: None,
            commit_split_verify: None,
            commit_split_verifying: None,
            send_now_armed: false,
            queued_turn_items: Vec::new(),
            streaming_content: String::new(),
            streaming_content_gen: 0,
            streaming_content_epoch: 0,
            streaming_reasoning: String::new(),
            streaming_reasoning_gen: 0,
            streaming_reasoning_epoch: 0,
            live_tool_outputs: HashMap::new(),
            live_tool_output_gen: 0,
            tool_started_at: HashMap::new(),
            tool_durations_ms: HashMap::new(),
            usage_used: 0,
            usage_size,
            usage_cached: 0,
            usage_cache_write: 0,
            last_turn_metrics: None,
            session_metrics: TurnMetrics::default(),
            session_turns: 0,
            subagent_usage: TokenUsage::default(),
            subagent_cost_usd: None,
            spend,
            budget_override: None,
            persistent_shell,
            persistent_runner: None,
            worktree_info: None,
            last_llm_activity: None,
            idle_warm_count: 0,
            cache_warm_in_flight: false,
            warm_seq: 0,
            pending_approval: None,
            approval_feedback: None,
            pending_question: None,
            confirm_delete_session: None,
            busy_label: None,
            toast: None,
            transcript_search: None,
            transcript_search_matches: RefCell::new(Vec::new()),
            pending_images: Vec::new(),
            active_subagents: HashMap::new(),
            subagent_order: Vec::new(),
            bash_commands: HashMap::new(),
            bash_command_order: Vec::new(),
            bash_command_seq: 0,
            checkpoints: Vec::new(),
            redo_checkpoints: Vec::new(),
            post_edit_check,
            lsp_manager,
            composer: Composer::default(),
            slash_selected: 0,
            slash_navigated: false,
            slash_dismissed: false,
            at_selected: 0,
            at_dismissed: false,
            overlay: None,
            pending_minimal_save: None,
            show_thinking,
            expand_tools,
            group_tool_activity,
            expanded_activity_groups: HashSet::new(),
            tool_visibility: ToolVisibility::ShowAll,
            folded_turns: HashSet::new(),
            expanded_tool_calls: HashSet::new(),
            fold_state_gen: 0,
            transcript_hit_rows: RefCell::new(Vec::new()),
            visible_plain_lines: RefCell::new((0, Vec::new())),
            sidebar_hidden: false,
            palette_mru: Vec::new(),
            prompt_stash: None,
            inline_mode: false,
            raw_mode: false,
            emitted_message_count: 0,
            transcript_cache: RefCell::new(TranscriptCache::default()),
            diff_cache: RefCell::new(DiffOverlayCache::default()),
            agent_detail_cache: RefCell::new(AgentDetailCache::default()),
            command_detail_cache: RefCell::new(CommandDetailCache::default()),
            skill_detail_cache: RefCell::new(SkillDetailCache::default()),
            diff_overlay_seq: 0,
            at_suggest_cache: RefCell::new(AtSuggestCache::default()),
            slash_suggest_cache: RefCell::new(SlashSuggestCache::default()),
            session_tree_cache: RefCell::new(SessionTreeCache::default()),
            history_search_cache: RefCell::new(HistorySearchCache::default()),
            copy_filter_cache: RefCell::new(CopyFilterCache::default()),
            status_breakdown_cache: RefCell::new(None),
            search_seq: 0,
            search_cancel_gen: Arc::new(AtomicU64::new(0)),
            connect_seq: 0,
            broadcast_connect_seq: None,
            models_seq: 0,
            thread_connect_seq: HashMap::new(),
            thread_models_seq: HashMap::new(),
            pending_connect_persist: HashMap::new(),
            endpoint_probe_seq: 0,
            mcp_seq: 0,
            compact_seq: 0,
            pin_after_connect: false,
            persist_after_connect: false,
            persist_api_key_after_connect: false,
            scroll_from_bottom: 0,
            scroll_top_anchor: Cell::new(None),
            max_scroll: Cell::new(0),
            overlay_max_scroll: Cell::new(0),
            overlay_scroll: 0,
            composer_width: Cell::new(0),
            transcript_viewport: Cell::new(Rect::default()),
            subagent_sidebar_rect: Cell::new(Rect::default()),
            subagent_sidebar_rows: RefCell::new(Vec::new()),
            subagent_pill_rect: Cell::new(Rect::default()),
            command_sidebar_rect: Cell::new(Rect::default()),
            command_sidebar_rows: RefCell::new(Vec::new()),
            command_pill_rect: Cell::new(Rect::default()),
            threads_strip_rect: Cell::new(Rect::default()),
            transcript_text_width: Cell::new(0),
            transcript_render_width: Cell::new(0),
            transcript_scroll_top: Cell::new(0),
            transcript_total_lines: Cell::new(0),
            transcript_user_message_lines: RefCell::new(Vec::new()),
            transcript_user_lines_gen: Cell::new(0),
            transcript_selection: None,
            transcript_copy_mode: None,
            screen_selection: None,
            last_mouse_click: None,
            auto_follow: true,
            tick: 0,
            welcome_anim_remaining: if has_existing_messages || accessible_mode {
                0
            } else {
                crate::ui::entropy_3d::LOOP_TICKS
            },
            welcome_anim_paused: false,
            should_quit: false,
            last_ctrl_c_at: None,
            last_esc_at: None,
            update_available: None,
            update_in_progress: false,
            update_progress: None,
        };
        if has_existing_messages {
            state.hydrate_loaded_session();
        }
        state.composer.load_persisted_history();
        state
    }

    /// Shows an ephemeral success toast in the footer for 3.5 seconds without polluting the transcript.
    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Ok, Instant::now()));
    }

    /// Shows an ephemeral informational toast in the footer.
    pub fn set_info_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Info, Instant::now()));
    }

    /// Shows an ephemeral warning toast in the footer.
    pub fn set_warn_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Warn, Instant::now()));
    }

    /// Shows an ephemeral error toast in the footer.
    pub fn set_error_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ToastKind::Error, Instant::now()));
    }

    /// Returns the active toast text and severity if it has not expired yet.
    pub fn active_toast(&self) -> Option<(&str, ToastKind)> {
        let (msg, kind, at) = self.toast.as_ref()?;
        (at.elapsed() < std::time::Duration::from_millis(3_500)).then_some((msg.as_str(), *kind))
    }

    /// Returns remaining duration until the current toast expires (if any), for one-shot sleep timers.
    pub fn toast_remaining(&self) -> Option<std::time::Duration> {
        let (_, _, at) = self.toast.as_ref()?;
        let ttl = std::time::Duration::from_millis(3_500);
        // Add a 5ms buffer past the exact deadline so Tokio's 1ms timer wheel never wakes slightly
        // early while `active_toast()` is still `Some` and triggers tight re-sleeps.
        Some(ttl.saturating_sub(at.elapsed()).saturating_add(std::time::Duration::from_millis(5)))
    }

    /// Submits the active `ask_user` clarification card answers to the waiting turn.
    pub fn submit_pending_question(&mut self) {
        if let Some(q) = self.pending_question.take() {
            let payload = q.build_response_json();
            self.sessions.answer_user_question(&q.request_id, payload);
        }
    }

    /// Skips/dismisses the active `ask_user` clarification card.
    pub fn skip_pending_question(&mut self) {
        if let Some(q) = self.pending_question.take() {
            self.sessions.skip_user_question(&q.request_id);
        }
    }

    pub fn with_cli_launch_flags(
        mut self,
        cli_overrides: CliConfigOverrides,
        cli_trust_workspace: bool,
    ) -> Self {
        if cli_overrides.persistent {
            self.persistent_mode = true;
        }
        if cli_overrides.accessible {
            self.accessible_mode = true;
            self.welcome_anim_remaining = 0;
        }
        if let Some(target) = cli_overrides.ssh_target.clone() {
            self.ssh_target = Some(target);
        }
        self.cli_overrides = cli_overrides;
        self.cli_trust_workspace = cli_trust_workspace;
        self.rebuild_lsp_manager();
        self
    }

    pub fn is_workspace_trusted(&self) -> bool {
        self.cli_trust_workspace
            || matches!(self.workspace_trust, WorkspaceTrustStatus::Trusted { .. })
    }

    /// Rebuilds `lsp_manager` from the active config and workspace trust state.
    /// Language servers (`rust-analyzer`, `typescript-language-server`, etc.) execute repo-controlled
    /// build scripts/plugins unsandboxed on the host, so automatic LSP activation requires explicit
    /// workspace trust (mirroring `post_edit_check = "auto"`).
    pub(crate) fn rebuild_lsp_manager(&mut self) {
        if !self.is_workspace_trusted() {
            self.lsp_manager = None;
            return;
        }
        let stripped_env = entropy::collect_config_secret_env_vars(&self.config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let lsp_auto = entropy::is_lsp_post_edit_mode(self.post_edit_check.as_deref());
        self.lsp_manager = if lsp_auto || !self.config.lsp.is_empty() {
            let mgr = LspManager::new(&self.workspace_root, self.config.lsp.clone(), lsp_auto)
                .with_stripped_env(stripped_env);
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        };
    }

    pub fn effective_approvals_for_chat(&self, chat_id: &str) -> ApprovalPolicy {
        if self.sessions.is_auto_allow_session_for_chat(chat_id) {
            ApprovalPolicy::Never
        } else {
            self.approvals
        }
    }

    pub fn effective_approvals(&self) -> ApprovalPolicy {
        self.effective_approvals_for_chat(&self.chat.id)
    }

    /// Clears chat-scoped runtime state (`FileReadTracker`, session approval overrides, and warm
    /// external harness subprocesses) for `chat_id` without affecting any other open thread.
    pub(crate) fn clear_chat_runtime_state(&self, chat_id: &str) {
        self.sessions.clear_file_tracker_for_chat(chat_id);
        self.sessions.clear_session_approvals_for_chat(chat_id);
        self.invalidate_external_harness_for_chat(chat_id);
    }

    /// Drops persistent shell runners across the foreground thread and all parked background
    /// threads (call when sandbox mode/paths, permissions, or workspace root changes).
    pub(crate) fn clear_all_persistent_runners(&mut self) {
        self.persistent_runner = None;
        for bg in self.background_threads.values_mut() {
            bg.persistent_runner = None;
        }
    }

    /// Re-applies `[budget]` / `[model_pricing]` from the current config to the shared spending
    /// tracker (keeping any `/budget` runtime override).
    pub fn sync_budget_from_config(&mut self) {
        self.spend.apply_config(&self.config, self.budget_override);
    }

    /// Multi-line `/budget status` report (cap, spend, remaining, unpriced and local calls).
    pub fn budget_status_text(&self) -> String {
        let snap = self.spend.snapshot();
        let source = match self.budget_override {
            Some(_) => "set via /budget for this session",
            None if self.cli_overrides.max_cost_usd.is_some() => "--max-cost",
            None if snap.limit_usd.is_some() => "[budget] session_usd",
            None => "not set",
        };
        let mut lines = vec![format!("Session budget: {} ({source})", snap.summary())];
        if snap.limit_usd.is_some() && !snap.warn_at.is_empty() {
            let pcts: Vec<String> = snap
                .warn_at
                .iter()
                .map(|w| format!("{:.0}%", w * 100.0))
                .collect();
            lines.push(format!("Warnings at {}.", pcts.join(", ")));
        }
        if snap.local_calls > 0 {
            lines.push(format!(
                "{} local request{} (free, not counted).",
                snap.local_calls,
                if snap.local_calls == 1 { "" } else { "s" }
            ));
        }
        if snap.halts > 0 {
            lines.push(format!(
                "Stopped {} turn{} at the cap.",
                snap.halts,
                if snap.halts == 1 { "" } else { "s" }
            ));
        }
        lines.push(
            "Covers main turns, sub-agents, background threads, and external harness turns since Entropy started. Use `/budget <usd>`, `/budget off`, or `/budget reset`."
                .into(),
        );
        lines.join("\n")
    }

    /// Handles `/budget [<usd>|off|reset|status]` (runtime-only override; config is unchanged).
    pub fn handle_budget_command(&mut self, rest: &str) {
        let arg = rest.trim().to_ascii_lowercase();
        match arg.as_str() {
            "" | "status" | "show" => {
                let text = self.budget_status_text();
                self.push_notice(text, false);
            }
            "off" | "none" | "disable" | "unlimited" => {
                self.budget_override = Some(None);
                self.sync_budget_from_config();
                self.push_notice(
                    format!(
                        "Spending cap disabled for this session ({} spent so far).",
                        entropy::format_usd(self.spend.spent_usd())
                    ),
                    false,
                );
            }
            "reset" | "default" | "config" => {
                self.budget_override = None;
                self.sync_budget_from_config();
                let text = self.budget_status_text();
                self.push_notice(text, false);
            }
            other => match entropy::budget::parse_usd(other) {
                Some(usd) if usd > 0.0 => {
                    self.budget_override = Some(Some(usd));
                    self.sync_budget_from_config();
                    let snap = self.spend.snapshot();
                    let mut text = format!("Session spending cap set to {}.", snap.short_label());
                    if snap.is_exhausted() {
                        text.push_str(" Spend already exceeds it — raise it further to continue.");
                    }
                    self.push_notice(text, false);
                }
                Some(_) => {
                    self.budget_override = Some(None);
                    self.sync_budget_from_config();
                    self.push_notice("Spending cap disabled for this session.", false);
                }
                None => self.push_notice(
                    "Usage: /budget [<usd>|off|reset|status] — e.g. `/budget 5` caps priced cloud spend at $5.00 for this session.",
                    true,
                ),
            },
        }
    }

    /// Returns the refusal notice when the session spending cap is exhausted (new prompts are
    /// held until the cap is raised or disabled).
    pub fn budget_block_notice(&self) -> Option<String> {
        self.spend.is_exhausted().then(|| {
            format!(
                "Session spending cap reached ({}). Prompt not sent. {}",
                self.spend.snapshot().short_label(),
                entropy::budget::RAISE_HINT
            )
        })
    }

    /// Total estimated cloud USD cost across both main turns and sub-agents in this session.
    pub fn total_session_cost_usd(&self) -> Option<f64> {
        match (self.session_metrics.estimated_cost_usd, self.subagent_cost_usd) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Resets per-session accumulated telemetry and idle cache-warming trackers.
    pub fn reset_session_telemetry(&mut self) {
        self.last_turn_metrics = None;
        self.session_metrics = TurnMetrics::default();
        self.session_turns = 0;
        self.subagent_usage = TokenUsage::default();
        self.subagent_cost_usd = None;
        self.last_llm_activity = None;
        self.idle_warm_count = 0;
        self.cache_warm_in_flight = false;
        self.warm_seq = self.warm_seq.wrapping_add(1);
        if let Some((_, runner)) = &self.persistent_runner {
            runner.reset();
        }
    }

    /// Returns (creating if needed) a thread-scoped [`entropy::PersistentShellRunner`] matching
    /// the current sandbox mode so `cwd` and exported env persist across multiple turns for the
    /// foreground thread.
    pub fn persistent_shell_runner(&mut self) -> Arc<dyn entropy::CommandRunner> {
        if let Some((mode, runner)) = &self.persistent_runner
            && *mode == self.sandbox
        {
            return runner.clone();
        }
        let wrapped =
            crate::build_persistent_shell_runner(&self.workspace_root, self.sandbox, &self.config);
        self.persistent_runner = Some((self.sandbox, wrapped.clone()));
        wrapped
    }

    /// Returns (creating if needed) a thread-scoped [`entropy::PersistentShellRunner`] for
    /// `chat_id` (foreground or parked background thread).
    pub fn persistent_shell_runner_for_chat(&mut self, chat_id: &str) -> Arc<dyn entropy::CommandRunner> {
        if chat_id == self.chat.id {
            return self.persistent_shell_runner();
        }
        if let Some(bg) = self.background_threads.get_mut(chat_id) {
            if let Some((mode, runner)) = &bg.persistent_runner
                && *mode == self.sandbox
            {
                return runner.clone();
            }
            let wrapped = crate::build_persistent_shell_runner(
                &self.workspace_root,
                self.sandbox,
                &self.config,
            );
            bg.persistent_runner = Some((self.sandbox, wrapped.clone()));
            return wrapped;
        }
        crate::build_persistent_shell_runner(&self.workspace_root, self.sandbox, &self.config)
    }

    /// Applies CLI flags (`--plan` and `--max-steps`) while preserving `build_capabilities` so
    /// toggling out of Plan mode restores the real build permissions.
    pub fn with_cli_options(mut self, start_in_plan_mode: bool, max_steps: usize) -> Self {
        self.max_steps = max_steps.max(1);
        if start_in_plan_mode {
            self.plan_mode = true;
            self.minimal_context = false;
            self.capabilities.edits = false;
            self.capabilities.bash = false;
        }
        self
    }

    /// Attaches workspace trust status and opens the trust prompt overlay when sensitive
    /// `.entropy/config.toml` settings were withheld.
    pub fn with_workspace_trust(
        mut self,
        trust: WorkspaceTrustStatus,
        pending: Option<Box<PendingWorkspaceTrust>>,
    ) -> Self {
        self.workspace_trust = trust;
        if pending.is_some() {
            self.pending_trust = pending;
            self.overlay = Some(Overlay::TrustWorkspace);
        }
        self.rebuild_lsp_manager();
        self
    }

    /// Invalidates cached finalized transcript lines and incrementally indexed tool metadata.
    pub fn invalidate_transcript_cache(&self) {
        self.transcript_cache.borrow_mut().invalidate();
        self.visible_plain_lines.borrow_mut().1.clear();
        self.transcript_user_message_lines.borrow_mut().clear();
        self.transcript_user_lines_gen.set(0);
    }

    /// Loads persisted per-model usage stats (backfilling historical chats once if needed) and
    /// computes API + optional custom/local model costs against `self.config.model_pricing`.
    pub fn build_usage_stats_summary(&self) -> entropy::UsageStatsSummary {
        let usage_store = entropy::UsageStore::for_chat_store(&self.store);
        let ledger = usage_store.load_or_backfill(&self.store);
        entropy::UsageStatsSummary::build(&ledger, &self.config.model_pricing)
    }

    /// Opens the interactive `/stats` split-pane token usage & cost overlay.
    /// Returns `true` when cold backfill is needed (so callers in the async event loop can offload
    /// `load_or_backfill` onto `spawn_blocking` instead of scanning all historical chats on the UI thread).
    pub fn open_stats_overlay(&mut self) -> bool {
        let usage_store = entropy::UsageStore::for_chat_store(&self.store);
        // A ledger can exist without ever having been backfilled: recording the first turn after
        // an upgrade creates it with `backfilled: false`. Treat that like a missing file, or the
        // one-time chat-store scan would never run here and would instead land on a synchronous
        // `build_usage_stats_summary` call on the UI thread (custom pricing, export).
        let ledger = if usage_store.path().exists() {
            usage_store.load().ok()
        } else {
            None
        };
        let needs_async_backfill = ledger.as_ref().is_none_or(|l| !l.backfilled);
        // Show what is already recorded while the backfill runs.
        let summary = ledger
            .map(|l| entropy::UsageStatsSummary::build(&l, &self.config.model_pricing))
            .unwrap_or_default();
        self.overlay_scroll = 0;
        self.overlay = Some(Overlay::Stats {
            summary: Box::new(summary),
            selected: 0,
            cost_prompt: None,
            tab: StatsTab::Overview,
            range: entropy::UsageRange::default(),
        });
        needs_async_backfill
    }

    /// Sets or clears an optional custom $/1M token rate for `model` and persists it to global
    /// `~/.config/entropy/config.toml`.
    pub fn set_custom_model_pricing(
        &mut self,
        model: &str,
        rate: Option<entropy::CustomModelPricing>,
    ) {
        let key = model.trim().to_string();
        if key.is_empty() {
            return;
        }
        // Remove any case-variant duplicate before inserting/clearing.
        let existing_keys: Vec<String> = self
            .config
            .model_pricing
            .keys()
            .filter(|k| k.trim().eq_ignore_ascii_case(&key))
            .cloned()
            .collect();
        // The `/stats` prompt only edits base rates; keep a configured long-context tier.
        let keep_tier = |rate: Option<entropy::CustomModelPricing>,
                         prior: Option<&entropy::CustomModelPricing>| {
            rate.map(|mut r| {
                if r.long_context.is_none() {
                    r.long_context = prior.and_then(|p| p.long_context);
                }
                r
            })
        };
        let rate_local = keep_tier(
            rate,
            existing_keys
                .first()
                .and_then(|k| self.config.model_pricing.get(k)),
        );
        for k in &existing_keys {
            self.config.model_pricing.remove(k);
        }
        if let Some(pricing) = rate_local {
            self.config.model_pricing.insert(key.clone(), pricing);
        }
        self.spend.set_custom_pricing(self.config.model_pricing.clone());
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            let _ = mutate_global_config_file(&path, |global| {
                let stale: Vec<String> = global
                    .model_pricing
                    .keys()
                    .filter(|k| k.trim().eq_ignore_ascii_case(&key))
                    .cloned()
                    .collect();
                let rate_global =
                    keep_tier(rate, stale.first().and_then(|k| global.model_pricing.get(k)));
                for k in stale {
                    global.model_pricing.remove(&k);
                }
                if let Some(pricing) = rate_global {
                    global.model_pricing.insert(key.clone(), pricing);
                }
            });
        }
    }

    /// Exports cumulative per-model token stats to CSV or JSON in the workspace (or `explicit_path`).
    pub fn export_usage_stats(
        &self,
        summary: &entropy::UsageStatsSummary,
        format: entropy::StatsExportFormat,
        explicit_path: Option<&str>,
    ) -> Result<PathBuf, String> {
        let dest = if let Some(raw) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
            let expanded = if let Some(rest) = raw.strip_prefix("~/")
                && let Some(dirs) = directories::BaseDirs::new()
            {
                dirs.home_dir().join(rest)
            } else {
                PathBuf::from(raw)
            };
            if expanded.is_absolute() {
                expanded
            } else {
                self.workspace_root.join(expanded)
            }
        } else {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let ts = entropy::format_unix_utc(stamp)
                .replace([':', '-'], "")
                .replace('T', "-");
            self.workspace_root
                .join(format!("entropy-stats-{ts}.{}", format.extension()))
        };
        entropy::write_stats_export(summary, format, &dest).map_err(|e| format!("{e:#}"))?;
        Ok(dest)
    }

    /// Returns `true` when the last measured transcript column is wide enough for the 3D Braille
    /// welcome stage (`card_inner >= 50`).
    pub fn welcome_stage_fits(&self) -> bool {
        self.transcript_render_width
            .get()
            .saturating_sub(6)
            .clamp(24, 78)
            .saturating_sub(4)
            >= 50
    }

    /// Returns `true` when the empty-chat welcome card is visible and can play the 3D Braille
    /// animation inline without an overlay.
    pub fn can_animate_welcome_card(&self) -> bool {
        !self.accessible_mode
            && self.chat.messages.is_empty()
            && self.streaming_content.is_empty()
            && self.streaming_reasoning.is_empty()
            && self.overlay.is_none()
            && self.pending_approval.is_none()
            && !self.busy
            && !self.inline_mode
            && self.welcome_stage_fits()
    }

    /// Replays one full cycle of the 3D Braille entropy animation: inline on the welcome card
    /// when the empty-chat stage is visible, or in a centered modal overlay otherwise.
    pub fn replay_entropy_animation(&mut self) {
        let loop_ticks = crate::ui::entropy_3d::LOOP_TICKS;
        self.welcome_anim_paused = false;
        let welcome_ready = self.chat.messages.is_empty()
            && self.streaming_content.is_empty()
            && self.streaming_reasoning.is_empty()
            && !self.busy
            && !self.inline_mode
            && self.pending_approval.is_none()
            && (self.transcript_render_width.get() == 0 || self.welcome_stage_fits());
        if welcome_ready {
            self.overlay = None;
            self.tick = 0;
            self.welcome_anim_remaining = loop_ticks;
        } else {
            self.welcome_anim_remaining = 0;
            self.overlay = Some(Overlay::Entropy {
                anim_tick: 0,
                remaining: Some(loop_ticks),
                fullscreen: false,
                paused: false,
            });
        }
    }

    /// Opens the full-screen high-resolution 3D Braille entropy animation with infinite looping.
    pub fn open_entropy_fullscreen(&mut self) {
        self.welcome_anim_remaining = 0;
        self.overlay = Some(Overlay::Entropy {
            anim_tick: 0,
            remaining: None,
            fullscreen: true,
            paused: false,
        });
    }

    /// Stops any active welcome or `/entropy` overlay animation and rests cleanly on frame 0.
    pub fn pause_entropy_animation(&mut self) {
        self.welcome_anim_remaining = 0;
        self.welcome_anim_paused = true;
        if !self.busy {
            self.tick = 0;
        }
        if matches!(self.overlay, Some(Overlay::Entropy { .. })) {
            self.overlay = None;
        }
    }

    /// Approves the withheld `.entropy/config.toml` settings, optionally persisting trust to
    /// `~/.config/entropy/trusted-workspaces.json`.
    pub fn approve_workspace_trust(&mut self, persist: bool) -> CommandAction {
        let store_path = WorkspaceTrustStore::default_path();
        self.approve_workspace_trust_with_store(persist, store_path.as_deref())
    }

    /// Lower-level variant of [`Self::approve_workspace_trust`] accepting an explicit trust store path (for tests).
    pub fn approve_workspace_trust_with_store(
        &mut self,
        persist: bool,
        store_path: Option<&Path>,
    ) -> CommandAction {
        let Some(pending) = self.pending_trust.take() else {
            return CommandAction::None;
        };

        let mut persisted_note = "this session only";
        if persist && let Some(path) = store_path {
            match WorkspaceTrustStore::trust_and_save(
                path,
                &self.workspace_root,
                &pending.config_sha256,
            ) {
                Ok(()) => persisted_note = "saved to trusted-workspaces.json",
                Err(e) => {
                    self.push_notice(
                        format!("Trusted for this session, but couldn't save allowlist: {e:#}"),
                        true,
                    );
                }
            }
        }

        // Reload current global config from disk (falling back to the snapshot captured at startup
        // or `/cd`) so runtime changes made before `/trust` (e.g. `/theme`, `/config save`) aren't clobbered.
        let mut merged = EntropyConfig::global_path()
            .filter(|p| p.is_file())
            .and_then(|p| {
                let loaded = EntropyConfig::load_from_paths(Some(&p), None, None, false);
                loaded.warnings.is_empty().then_some(loaded.global)
            })
            .unwrap_or_else(|| pending.global_config.clone());
        merged.merge(pending.project_config.clone());
        pending.cli_overrides.apply(&mut merged);

        let approvals = pending
            .cli_overrides
            .approvals
            .or_else(|| pending.project_config.approval_policy())
            .unwrap_or(self.approvals);
        let requested_sandbox = pending
            .cli_overrides
            .sandbox
            .or_else(|| pending.project_config.sandbox_mode())
            .unwrap_or(self.sandbox);
        let mut sandbox_warning: Option<String> = None;
        let sandbox = if requested_sandbox.is_enabled() && requested_sandbox != self.sandbox {
            match entropy::SandboxedShellRunner::check_available_for_mode(requested_sandbox) {
                Ok(()) => requested_sandbox,
                Err(err) => {
                    sandbox_warning = Some(format!(
                        "Warning: trusted workspace requested sandbox `{}` which is unavailable ({err}); keeping `{}`.",
                        requested_sandbox.config_value(),
                        self.sandbox.config_value()
                    ));
                    self.sandbox
                }
            }
        } else {
            requested_sandbox
        };
        if pending.cli_overrides.sandbox.is_some() {
            merged.sandbox = Some(sandbox.config_value().to_string());
        }

        let post_edit_check = merged
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());
        let stripped_env = entropy::collect_config_secret_env_vars(&merged);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let lsp_auto = entropy::is_lsp_post_edit_mode(post_edit_check.as_deref());
        let lsp_manager = if lsp_auto || !merged.lsp.is_empty() {
            let mgr = LspManager::new(&self.workspace_root, merged.lsp.clone(), lsp_auto)
                .with_stripped_env(stripped_env);
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        };

        let proj = &pending.project_config;
        let project_changes_endpoint = proj.profile.is_some()
            || proj.provider.is_some()
            || proj.wire.is_some()
            || proj.base_url.is_some()
            || proj.api_key.is_some()
            || proj.api_key_env.is_some()
            || !proj.profiles.is_empty();
        let cli_targets_project_profile = pending
            .cli_overrides
            .profile
            .as_deref()
            .is_some_and(|p| proj.profiles.contains_key(p));
        let cli_locked_endpoint = pending.cli_overrides.url.is_some()
            || pending.cli_overrides.provider.is_some()
            || (pending.cli_overrides.profile.is_some() && !cli_targets_project_profile);
        let connect = if (project_changes_endpoint && !cli_locked_endpoint)
            || (cli_targets_project_profile
                && pending.cli_overrides.url.is_none()
                && pending.cli_overrides.provider.is_none())
        {
            Some(
                pending
                    .cli_overrides
                    .connection_spec(&merged)
                    .with_workspace_root(self.workspace_root.clone()),
            )
        } else {
            None
        };

        let reconnect_mcp = !merged.mcp.is_empty();
        let next_persistent_shell = merged.persistent_shell.unwrap_or(false);
        let effective_profile = connect
            .as_ref()
            .map(|s| s.profile.as_deref())
            .unwrap_or(self.connection.profile.as_deref());
        let effective_model = connect
            .as_ref()
            .and_then(|s| s.model.as_deref())
            .or((!self.connection.model.trim().is_empty()).then_some(self.connection.model.as_str()));
        let next_toolset = if let Some(cli_ts) = pending.cli_overrides.toolset {
            cli_ts
        } else {
            merged.effective_toolset(effective_profile, effective_model)
        };
        let next_minimal_context = (pending.cli_overrides.minimal_context
            || next_toolset.is_bash_only())
            && self.capabilities.bash
            && self.capabilities.edits
            && !self.plan_mode;
        if connect.is_none() {
            self.connection.apply_config_overrides(
                &merged,
                pending.cli_overrides.stream_idle_timeout_secs,
                false,
                true,
            );
        }
        self.config = merged;
        self.sync_budget_from_config();
        if !self.toolset_user_override {
            self.toolset = next_toolset;
        }
        self.slash_suggest_cache.borrow_mut().valid = false;
        let approvals_specified = pending.cli_overrides.approvals.is_some()
            || pending.project_config.approval_policy().is_some();
        self.approvals = approvals;
        if approvals_specified && approvals != ApprovalPolicy::Never {
            self.sessions.set_auto_allow_session(false);
        }
        self.sandbox = sandbox;
        self.persistent_shell = next_persistent_shell;
        if next_minimal_context && !self.minimal_context {
            self.saved_approvals_before_minimal = Some(self.approvals);
            self.minimal_context = true;
            if !approvals_specified {
                self.approvals = ApprovalPolicy::Never;
            }
        } else if !next_minimal_context && self.minimal_context {
            self.minimal_context = false;
            if !approvals_specified && let Some(prev) = self.saved_approvals_before_minimal.take() {
                self.approvals = prev;
            }
        }
        // Rebuild persistent runners on next turn so updated sandbox_writable_paths/mode apply.
        self.clear_all_persistent_runners();
        self.post_edit_check = post_edit_check;
        self.lsp_manager = lsp_manager;
        self.workspace_trust = WorkspaceTrustStatus::Trusted {
            config_path: pending.config_path,
            config_sha256: pending.config_sha256,
        };
        self.refresh_skills();
        if let Some(warn) = sandbox_warning {
            self.push_notice(warn, true);
        }
        if matches!(self.overlay, Some(Overlay::TrustWorkspace)) {
            self.overlay = None;
        }

        self.push_notice(
            format!(
                "Trusted project .entropy/config.toml ({persisted_note}; {} sensitive setting(s) enabled).",
                pending.sensitive_items.len()
            ),
            false,
        );

        if reconnect_mcp || connect.is_some() {
            CommandAction::ApplyWorkspaceTrust {
                reconnect_mcp,
                connect,
            }
        } else {
            CommandAction::None
        }
    }

    /// Declines untrusted `.entropy/config.toml` sensitive settings (keeping safe preferences active).
    pub fn decline_workspace_trust(&mut self) {
        if matches!(self.overlay, Some(Overlay::TrustWorkspace)) {
            self.overlay = None;
        }
        if let Some(pending) = &self.pending_trust {
            self.push_notice(
                format!(
                    "Ignored {} sensitive setting(s) from untrusted .entropy/config.toml (safe display preferences remain active). Run `/trust` to review and enable.",
                    pending.sensitive_items.len()
                ),
                false,
            );
        }
    }

    /// Revokes persisted workspace trust for the current workspace directory.
    pub fn revoke_workspace_trust(&mut self) {
        let store_path = WorkspaceTrustStore::default_path();
        self.revoke_workspace_trust_with_store(store_path.as_deref());
    }

    pub fn revoke_workspace_trust_with_store(&mut self, store_path: Option<&Path>) {
        let Some(path) = store_path else {
            self.push_notice("Couldn't determine config directory for trusted-workspaces.json.", true);
            return;
        };
        match WorkspaceTrustStore::revoke_and_save(path, &self.workspace_root) {
            Ok(true) => self.push_notice(
                "Revoked persisted trust for this workspace (restart Entropy to drop already-loaded project settings).",
                false,
            ),
            Ok(false) => self.push_notice(
                "This workspace is not currently in trusted-workspaces.json.",
                false,
            ),
            Err(e) => self.push_notice(format!("Couldn't update trusted-workspaces.json: {e:#}"), true),
        }
    }

    /// Returns `true` when `trimmed` is already an exact built-in slash command, alias, or skill
    /// (so pressing `Enter` runs it instead of letting a description-substring suggestion hijack it).
    pub fn is_exact_slash_command(&self, trimmed: &str) -> bool {
        let Some(without) = trimmed.strip_prefix('/') else {
            return false;
        };
        if without.contains(char::is_whitespace) {
            return false;
        }
        let lower = without.to_ascii_lowercase();
        composer::is_builtin_slash_command(&lower)
            || matches!(
                lower.as_str(),
                "?" | "shortcuts"
                    | "keybindings"
                    | "build"
                    | "ctx"
                    | "models"
                    | "providers"
                    | "profile"
                    | "profiles"
                    | "approve"
                    | "effort"
                    | "exit"
                    | "q"
                    | "clear"
                    | "history"
                    | "resume"
                    | "find"
                    | "todo"
                    | "websearch"
                    | "web"
                    | "mem"
                    | "branch"
                    | "git-commit"
                    | "git-push"
                    | "git-pr"
                    | "reasoning"
                    | "subagents"
                    | "minimal-context"
                    | "bash"
                    | "bg"
                    | "audit"
                    | "side"
                    | "vim"
                    | "thread"
                    | "automation"
            )
            || self.skills.iter().any(|s| s.name.eq_ignore_ascii_case(&lower))
            || lower
                .strip_prefix("mcp:")
                .filter(|r| r.contains(':'))
                .unwrap_or(&lower)
                .split_once(':')
                .is_some_and(|(srv, name)| {
                self.mcp_manager.as_ref().is_some_and(|mcp| {
                    mcp.live_prompts().iter().any(|p| {
                        p.server.eq_ignore_ascii_case(srv) && p.name.eq_ignore_ascii_case(name)
                    })
                })
            })
    }

    /// Reconciles orphaned sub-agents, restores persisted per-turn file checkpoints, and flags
    /// any dangling tool calls left behind by a previous unexpected termination.
    pub fn hydrate_loaded_session(&mut self) {
        let orphaned_subs = self
            .store
            .reconcile_orphaned_subagents(&self.project_id, &self.chat.id);
        self.checkpoints = self.store.load_checkpoints(&self.project_id, &self.chat.id);
        if self.checkpoints.len() > MAX_PERSISTED_CHECKPOINTS {
            let excess = self.checkpoints.len() - MAX_PERSISTED_CHECKPOINTS;
            self.checkpoints.drain(..excess);
        }
        self.redo_checkpoints.clear();
        self.load_persisted_subagents();
        if self.chat.session_cost_usd > 0.0 {
            self.session_metrics.estimated_cost_usd = Some(self.chat.session_cost_usd);
        }
        if self.chat.session_prompt_tokens > 0 {
            self.session_metrics.prompt_tokens = self.chat.session_prompt_tokens;
        }
        if self.chat.session_completion_tokens > 0 {
            self.session_metrics.completion_tokens = self.chat.session_completion_tokens;
        }

        let dangling = self.chat.active_dangling_tool_calls();
        if !dangling.is_empty() {
            let n = dangling.len();
            let s = if n == 1 { "" } else { "s" };
            if dangling.iter().all(|d| d.at_tail) {
                self.push_notice(
                    format!(
                        "Previous turn was interrupted mid-tool-call ({n} call{s}). Run `/continue` to resume or send a new message."
                    ),
                    false,
                );
            } else {
                self.push_notice(
                    format!(
                        "Detected {n} interrupted tool call{s} in session history; will reconcile automatically on the next turn."
                    ),
                    false,
                );
            }
        } else if orphaned_subs > 0 {
            self.push_notice(
                format!(
                    "Marked {orphaned_subs} interrupted sub-agent run{} from an earlier session.",
                    if orphaned_subs == 1 { "" } else { "s" }
                ),
                false,
            );
        }
    }

    /// Rebuilds the effective keymap when `config.keybindings` changed (config reloads), pushing
    /// any keybinding warnings as notices. Returns `true` when the keymap was rebuilt.
    pub fn sync_keymap(&mut self) -> bool {
        if self.keymap.is_built_from(&self.config.keybindings) {
            return false;
        }
        self.keymap = crate::input::Keymap::from_config(&self.config.keybindings);
        for warn in self.keymap.warnings.clone() {
            self.push_notice(warn, true);
        }
        true
    }

    pub fn push_notice(&mut self, text: impl Into<String>, is_error: bool) {
        self.notices.push(NoticeEntry {
            after_message: self.chat.messages.len(),
            is_error,
            text: text.into(),
        });
        if self.notices.len() > MAX_NOTICES {
            let excess = self.notices.len() - MAX_NOTICES;
            self.notices.drain(..excess);
        }
        self.notices_gen = self.notices_gen.wrapping_add(1);
        if self.auto_follow {
            self.scroll_from_bottom = 0;
        }
    }

    /// Pushes a notice into `chat_id`'s thread: the foreground thread, or a parked background
    /// thread (marked unread). Dropped when the thread is no longer open.
    pub fn push_notice_to_chat(&mut self, chat_id: &str, text: impl Into<String>, is_error: bool) {
        if chat_id == self.chat.id {
            self.push_notice(text, is_error);
        } else if let Some(bg) = self.background_threads.get_mut(chat_id) {
            bg.push_notice(text.into(), is_error);
            bg.unread = true;
        }
    }

    /// Returns the chat id of a `/commit split` in progress in any thread (snapshotting, running,
    /// or verifying). A pending split whose turn is no longer running (e.g. its thread was
    /// closed before `TurnFinished` arrived) is stale and dropped here.
    pub fn commit_split_in_progress(&mut self) -> Option<String> {
        if let Some(p) = &self.commit_split_pending {
            let running = if p.chat_id == self.chat.id {
                self.busy && self.active_turn_id == p.turn_id
            } else {
                self.background_threads
                    .get(&p.chat_id)
                    .is_some_and(|bg| bg.busy && bg.active_turn_id == p.turn_id)
            };
            if !running {
                self.commit_split_pending = None;
            }
        }
        self.commit_split_starting
            .clone()
            .or_else(|| self.commit_split_launch.as_ref().map(|l| l.chat_id.clone()))
            .or_else(|| self.commit_split_pending.as_ref().map(|p| p.chat_id.clone()))
            .or_else(|| self.commit_split_verify.as_ref().map(|p| p.chat_id.clone()))
            .or_else(|| self.commit_split_verifying.clone())
    }

    /// Updates `streaming_content` and `streaming_reasoning` from a cumulative `HarnessEvent::Delta`,
    /// maintaining O(1) `(gen, epoch)` counters so `StreamingRenderCache` and `StreamingThinkingCache`
    /// detect unchanged frames and pure appends without O(N) prefix scans.
    pub fn set_streaming_delta(&mut self, content: String, reasoning: String) {
        update_streaming_field(
            &mut self.streaming_content,
            &mut self.streaming_content_gen,
            &mut self.streaming_content_epoch,
            content,
        );
        update_streaming_field(
            &mut self.streaming_reasoning,
            &mut self.streaming_reasoning_gen,
            &mut self.streaming_reasoning_epoch,
            reasoning,
        );
    }

    /// Clears both live streaming buffers and advances their epochs so incremental caches reset.
    pub fn clear_streaming(&mut self) {
        if !self.streaming_content.is_empty() {
            self.streaming_content.clear();
            self.streaming_content_epoch = self.streaming_content_epoch.wrapping_add(1);
            self.streaming_content_gen = self.streaming_content_gen.wrapping_add(1);
        }
        if !self.streaming_reasoning.is_empty() {
            self.streaming_reasoning.clear();
            self.streaming_reasoning_epoch = self.streaming_reasoning_epoch.wrapping_add(1);
            self.streaming_reasoning_gen = self.streaming_reasoning_gen.wrapping_add(1);
        }
        let mut cache = self.transcript_cache.borrow_mut();
        cache.streaming.clear();
        cache.streaming_thinking.clear();
    }

    pub fn refresh_skills(&mut self) {
        let global_dirs = skills::default_global_dirs();
        self.skills = skills::discover_in_with_trust(
            Some(&self.workspace_root),
            &global_dirs,
            self.is_workspace_trusted(),
        );
        self.skill_detail_cache.borrow_mut().clear();
    }

    /// Resets slash and `@file` autosuggest selection/dismissal after the user edits the composer text.
    pub fn on_composer_edited(&mut self) {
        self.slash_dismissed = false;
        self.slash_selected = 0;
        self.slash_navigated = false;
        self.at_dismissed = false;
        self.at_selected = 0;
    }


    /// Attaches a validated image file (relative to workspace or absolute) to the next user message.
    pub fn attach_image(&mut self, raw_path: &str) {
        if self.pending_images.len() >= MAX_IMAGES_PER_MESSAGE {
            self.push_notice(
                format!("Maximum {MAX_IMAGES_PER_MESSAGE} images per message reached."),
                true,
            );
            return;
        }
        let cleaned = raw_path.trim().trim_matches(|c| c == '"' || c == '\'');
        if cleaned.is_empty() {
            self.push_notice("Usage: `/attach <path-to-image>` (PNG, JPEG, WebP, or GIF).", true);
            return;
        }
        let path = if let Some(rest) = cleaned.strip_prefix("~/") {
            directories::BaseDirs::new()
                .map(|b| b.home_dir().join(rest))
                .unwrap_or_else(|| PathBuf::from(cleaned))
        } else {
            let p = PathBuf::from(cleaned);
            if p.is_absolute() { p } else { self.workspace_root.join(p) }
        };
        let max_dim = self.config.effective_image_max_dimension();
        match ImageAttachment::from_path_with_max_dim(&path, max_dim) {
            Ok(img) => {
                let label = img.name.clone();
                let detail = img.summary_detail();
                self.pending_images.push(img);
                self.push_notice(
                    format!("Attached image `{label}` ({detail}). Send a message or `/detach` to clear."),
                    false,
                );
            }
            Err(e) => self.push_notice(format!("Couldn't attach image: {e:#}"), true),
        }
    }


    pub fn scroll_up(&mut self, lines: usize) {
        let max = self.max_scroll.get();
        if max == 0 {
            self.scroll_from_bottom = 0;
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
            return;
        }
        let current_top = if self.auto_follow {
            max
        } else {
            self.scroll_top_anchor
                .get()
                .unwrap_or_else(|| max.saturating_sub(self.scroll_from_bottom.min(max)))
                .min(max)
        };
        let next_top = current_top.saturating_sub(lines);
        self.scroll_from_bottom = max.saturating_sub(next_top);
        if self.scroll_from_bottom == 0 {
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
        } else {
            self.scroll_top_anchor.set(Some(next_top));
            self.auto_follow = false;
        }
    }

    pub fn scroll_down(&mut self, lines: usize) {
        let max = self.max_scroll.get();
        if max == 0 || self.auto_follow {
            self.scroll_from_bottom = 0;
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
            return;
        }
        let current_top = self
            .scroll_top_anchor
            .get()
            .unwrap_or_else(|| max.saturating_sub(self.scroll_from_bottom.min(max)))
            .min(max);
        let next_top = current_top.saturating_add(lines).min(max);
        self.scroll_from_bottom = max.saturating_sub(next_top);
        if self.scroll_from_bottom == 0 {
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
        } else {
            self.scroll_top_anchor.set(Some(next_top));
            self.auto_follow = false;
        }
    }

    pub fn scroll_to_top(&mut self) {
        let max = self.max_scroll.get();
        if max == 0 {
            self.scroll_to_bottom();
        } else {
            self.scroll_top_anchor.set(Some(0));
            self.scroll_from_bottom = max;
            self.auto_follow = false;
        }
    }

    pub fn scroll_to_line(&mut self, line: usize) {
        let max = self.max_scroll.get();
        if max == 0 {
            self.scroll_to_bottom();
            return;
        }
        let target = line.saturating_sub(3).min(max);
        self.scroll_from_bottom = max.saturating_sub(target);
        if self.scroll_from_bottom == 0 {
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
        } else {
            self.scroll_top_anchor.set(Some(target));
            self.auto_follow = false;
        }
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll_from_bottom = 0;
        self.scroll_top_anchor.set(None);
        self.auto_follow = true;
    }

    /// Jumps the transcript viewport to the previous user message strictly above the current
    /// scroll top. Returns `true` when the viewport moved.
    pub fn jump_prev_user_message(&mut self) -> bool {
        let user_lines = self.transcript_user_message_lines.borrow().clone();
        if user_lines.is_empty() {
            self.set_info_toast("No user messages in this transcript.");
            return false;
        }
        let max = self.max_scroll.get();
        if max == 0 {
            self.set_info_toast("Transcript fits on screen.");
            return false;
        }
        let cur_top = self.current_transcript_scroll_top();
        let idx = user_lines.partition_point(|&l| l < cur_top);
        if idx == 0 {
            if cur_top > 0 {
                self.scroll_to_top();
                self.set_info_toast(format!("User message 1/{}", user_lines.len()));
                return true;
            }
            self.set_info_toast(format!("Already at first user message (1/{})", user_lines.len()));
            return false;
        }
        let target_idx = idx - 1;
        let target_top = user_lines[target_idx].min(max);
        self.scroll_from_bottom = max.saturating_sub(target_top);
        self.transcript_scroll_top.set(target_top);
        if self.scroll_from_bottom == 0 {
            self.scroll_top_anchor.set(None);
            self.auto_follow = true;
        } else {
            self.scroll_top_anchor.set(Some(target_top));
            self.auto_follow = false;
        }
        self.set_info_toast(format!(
            "User message {}/{}",
            target_idx + 1,
            user_lines.len()
        ));
        true
    }

    /// Jumps the transcript viewport to the next user message strictly below the current
    /// scroll top (or to the bottom if already past the last user message). Returns `true` when
    /// the viewport moved.
    pub fn jump_next_user_message(&mut self) -> bool {
        let user_lines = self.transcript_user_message_lines.borrow().clone();
        if user_lines.is_empty() {
            self.set_info_toast("No user messages in this transcript.");
            return false;
        }
        let max = self.max_scroll.get();
        if max == 0 || self.auto_follow {
            self.set_info_toast("Already at latest message.");
            return false;
        }
        let cur_top = self.current_transcript_scroll_top();
        let idx = user_lines.partition_point(|&l| l <= cur_top);
        if let Some(&target_line) = user_lines.get(idx) {
            let target_top = target_line.min(max);
            if target_top >= max {
                self.scroll_to_bottom();
                self.set_info_toast(format!(
                    "User message {}/{} (bottom)",
                    idx + 1,
                    user_lines.len()
                ));
            } else {
                self.scroll_from_bottom = max.saturating_sub(target_top);
                self.transcript_scroll_top.set(target_top);
                self.scroll_top_anchor.set(Some(target_top));
                self.auto_follow = false;
                self.set_info_toast(format!("User message {}/{}", idx + 1, user_lines.len()));
            }
            true
        } else {
            self.scroll_to_bottom();
            self.set_info_toast("Jumped to bottom.");
            true
        }
    }

    /// Moves the Vim copy-mode cursor to the previous (`forward = false`) or next (`forward = true`)
    /// user message line.
    pub fn copy_mode_jump_user_message(&mut self, forward: bool) -> bool {
        let Some(mut mode) = self.transcript_copy_mode else {
            return false;
        };
        let user_lines = self.transcript_user_message_lines.borrow().clone();
        if user_lines.is_empty() {
            return false;
        }
        let cur = mode.cursor.line;
        let target = if forward {
            let idx = user_lines.partition_point(|&l| l <= cur);
            user_lines.get(idx).copied()
        } else {
            let idx = user_lines.partition_point(|&l| l < cur);
            idx.checked_sub(1).map(|i| user_lines[i])
        };
        if let Some(line) = target {
            let max_line = self.transcript_total_lines.get().saturating_sub(1);
            mode.cursor.line = line.min(max_line);
            mode.cursor.col = 0;
            self.transcript_copy_mode = Some(mode);
            self.sync_copy_mode_selection();
            true
        } else {
            false
        }
    }

    /// Computes the current top-visible transcript line index, matching `draw_transcript`.
    pub fn current_transcript_scroll_top(&self) -> usize {
        let max = self.max_scroll.get();
        if self.auto_follow || max == 0 {
            max
        } else {
            self.scroll_top_anchor
                .get()
                .unwrap_or_else(|| max.saturating_sub(self.scroll_from_bottom.min(max)))
                .min(max)
        }
    }

    /// Clears any active mouse text selection (transcript or overlay).
    pub fn clear_selection(&mut self) {
        self.transcript_selection = None;
        self.transcript_copy_mode = None;
        self.screen_selection = None;
    }

    /// Enters keyboard-only Vim transcript copy/browse mode positioned on the current viewport.
    pub fn enter_transcript_copy_mode(&mut self) {
        let total = self.transcript_total_lines.get();
        if total == 0 {
            self.set_info_toast("Transcript is empty.");
            return;
        }
        let top = self.transcript_scroll_top.get();
        let vp = self.transcript_viewport.get();
        let vis = vp.height as usize;
        // Reserve the bottom row when the floating `VIM COPY` pill is rendered so the initial
        // cursor never lands obscured underneath the pill.
        let usable_vis = if vp.width >= 24 && vis >= 2 {
            vis - 1
        } else {
            vis
        };
        let initial_line = if usable_vis > 0 {
            top.saturating_add(usable_vis.saturating_sub(1))
                .min(total.saturating_sub(1))
        } else {
            total.saturating_sub(1)
        };
        // Pause auto-follow so live streaming output does not yank the viewport away while
        // navigating or selecting in Vim copy mode.
        self.auto_follow = false;
        self.scroll_top_anchor.set(Some(top));
        self.transcript_selection = None;
        self.transcript_copy_mode = Some(TranscriptCopyMode::new(initial_line));
        self.sync_copy_mode_selection();
    }

    /// Exits keyboard-only Vim transcript copy mode and clears any visual selection.
    pub fn exit_transcript_copy_mode(&mut self) {
        self.transcript_copy_mode = None;
        self.transcript_selection = None;
    }

    /// Synchronizes `transcript_selection` and scroll viewport to keep the Vim copy-mode cursor visible.
    pub fn sync_copy_mode_selection(&mut self) {
        let Some(mut mode) = self.transcript_copy_mode else {
            return;
        };
        let total = self.transcript_total_lines.get();
        if total > 0 {
            mode.cursor.line = mode.cursor.line.min(total - 1);
            mode.anchor.line = mode.anchor.line.min(total - 1);
        } else {
            mode.cursor.line = 0;
            mode.anchor.line = 0;
        }
        self.transcript_copy_mode = Some(mode);
        self.transcript_selection = mode.selection();

        // Keep cursor line inside the visible transcript viewport above the `VIM COPY` pill.
        let vp = self.transcript_viewport.get();
        let vis = (vp.height as usize).max(1);
        let usable_vis = if vp.width >= 24 && vis >= 2 {
            vis - 1
        } else {
            vis
        };
        let max_scroll = total.saturating_sub(vis);
        let cur_top = self.transcript_scroll_top.get();
        let new_top = if mode.cursor.line < cur_top {
            Some(mode.cursor.line)
        } else if mode.cursor.line >= cur_top.saturating_add(usable_vis) {
            Some(mode.cursor.line.saturating_add(1).saturating_sub(usable_vis))
        } else {
            None
        };
        if let Some(target_top) = new_top {
            let clamped = target_top.min(max_scroll);
            self.scroll_top_anchor.set(Some(clamped));
            self.transcript_scroll_top.set(clamped);
            self.scroll_from_bottom = max_scroll.saturating_sub(clamped);
        }
        self.auto_follow = false;
    }

    /// Registers a left-button click at `(col, row)` and returns the click streak (`1`, `2`, or `3`).
    pub fn register_mouse_click(&mut self, col: u16, row: u16) -> u8 {
        const MULTI_CLICK_MS: u128 = 450;
        let now = Instant::now();
        let count = match self.last_mouse_click {
            Some((prev_at, prev_col, prev_row, prev_count))
                if prev_col == col
                    && prev_row == row
                    && now.duration_since(prev_at).as_millis() <= MULTI_CLICK_MS =>
            {
                if prev_count >= 3 { 1 } else { prev_count + 1 }
            }
            _ => 1,
        };
        self.last_mouse_click = Some((now, col, row, count));
        count
    }

    pub fn open_transcript_search(&mut self) {
        if self.transcript_search.is_none() {
            self.transcript_search = Some(TranscriptSearch::default());
        }
    }

    /// Replaces the indexed workspace file list and bumps `workspace_files_gen` to invalidate `@` caches.
    pub fn set_workspace_files(&mut self, files: Vec<String>) {
        self.workspace_files = files;
        self.workspace_files_gen = self.workspace_files_gen.wrapping_add(1);
    }

    /// Allocates a unique non-zero monotonic ID for a newly opened `Overlay::Diff`.
    pub fn next_diff_overlay_id(&mut self) -> u64 {
        self.diff_overlay_seq = self.diff_overlay_seq.wrapping_add(1).max(1);
        self.diff_overlay_seq
    }

    /// Reverts any live-previewed theme from `Overlay::Themes` or `Overlay::ThemeEditor` before
    /// replacing or dismissing `self.overlay` from an asynchronous event or workspace switch.
    pub fn revert_active_theme_preview_if_any(&self) {
        match self.overlay.as_ref() {
            Some(Overlay::ThemeEditor(editor)) => editor.revert_live(),
            Some(Overlay::Themes {
                original_theme,
                original_palette,
                ..
            }) => {
                crate::ui::apply_live_theme(original_theme.clone(), *original_palette);
            }
            _ => {}
        }
    }

    /// Opens a new `Overlay::Diff` with a fresh unique ID.
    pub fn open_diff_overlay(
        &mut self,
        title: String,
        lines: Vec<String>,
        split_pane: bool,
        return_to: Option<Box<Overlay>>,
    ) {
        self.revert_active_theme_preview_if_any();
        let id = self.next_diff_overlay_id();
        self.overlay = Some(Overlay::Diff {
            id,
            title,
            lines,
            scroll: 0,
            split_pane,
            return_to,
        });
    }

    /// Opens a plain-English explanation modal (`[?]`) for the pending `bash` approval command.
    pub fn open_approval_explain(&mut self) {
        let Some(pending) = self.pending_approval.as_ref() else {
            return;
        };
        if pending.name != "bash" && !pending.is_sandbox_retry() {
            self.set_info_toast("Plain-English command explanation is available for `bash` approvals.");
            return;
        }
        let cmd = entropy::extract_bash_command(&pending.arguments);
        let explanation = entropy::explain_shell_command(&cmd);
        let mut lines = explanation.to_lines();
        lines.push(String::new());
        lines.push("Command:".into());
        lines.extend(cmd.lines().map(|l| format!("  {l}")));
        self.open_diff_overlay("Command Explanation".into(), lines, false, None);
    }

    /// Returns `(turn_user_idx, final_assistant_idx, tool_count, step_count)` for every completed
    /// multi-step turn eligible for whole-turn folding. Never includes the live running turn or
    /// turns split by a `/clear` or compaction boundary.
    pub fn foldable_turn_spans(&self) -> Vec<(usize, usize, usize, usize)> {
        let msgs = &self.chat.messages;
        let mut user_indices: Vec<usize> = msgs
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m["role"].as_str() == Some("user")).then_some(i))
            .collect();
        if user_indices.is_empty() {
            return Vec::new();
        }
        // Never fold the currently running turn while busy.
        if self.busy {
            user_indices.pop();
        }
        let clear_idx = self.chat.clear_before_index;
        let compact_idx = self.chat.compaction.as_ref().map(|c| c.before_index);
        let mut spans = Vec::new();
        for (pos, &start) in user_indices.iter().enumerate() {
            let end = user_indices
                .get(pos + 1)
                .copied()
                .unwrap_or(msgs.len());
            if end <= start + 2 {
                continue;
            }
            // Find the final assistant message in this turn.
            let Some(final_asst) = (start + 1..end)
                .rev()
                .find(|&i| msgs[i]["role"].as_str() == Some("assistant"))
            else {
                continue;
            };
            if final_asst <= start + 1 {
                continue;
            }
            // Don't fold across `/clear` or compaction boundaries so dividers remain visible.
            if clear_idx.is_some_and(|c| c > start && c <= final_asst)
                || compact_idx.is_some_and(|c| c > start && c <= final_asst)
            {
                continue;
            }
            let mut tool_count = 0usize;
            let mut step_count = 0usize;
            for msg in &msgs[(start + 1)..final_asst] {
                match msg["role"].as_str() {
                    Some("tool") => tool_count += 1,
                    Some("assistant") => step_count += 1,
                    _ => {}
                }
            }
            if tool_count > 0 || step_count > 0 {
                spans.push((start, final_asst, tool_count, step_count.max(1)));
            }
        }
        spans
    }

    /// Toggles whole-turn folding for `turn_user_idx`; returns `true` if now folded.
    pub fn toggle_turn_fold(&mut self, turn_user_idx: usize) -> bool {
        let now_folded = if self.folded_turns.remove(&turn_user_idx) {
            false
        } else {
            self.folded_turns.insert(turn_user_idx);
            true
        };
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_selection = None;
        now_folded
    }

    /// Folds or unfolds all completed multi-step turns (`None` toggles: unfolds if any are folded,
    /// otherwise folds all eligible completed turns). Returns `(now_folded, count)`.
    pub fn toggle_all_turns_folded(&mut self, force: Option<bool>) -> (bool, usize) {
        let eligible = self.foldable_turn_spans();
        let should_fold = force.unwrap_or(self.folded_turns.is_empty());
        self.transcript_selection = None;
        if should_fold {
            self.folded_turns.clear();
            for (start, _, _, _) in &eligible {
                self.folded_turns.insert(*start);
            }
            self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
            (true, self.folded_turns.len())
        } else {
            let cleared = self.folded_turns.len();
            self.folded_turns.clear();
            self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
            (false, cleared)
        }
    }

    /// Effective transcript verbosity derived from `expand_tools` + `group_tool_activity`.
    pub fn transcript_verbosity(&self) -> TranscriptVerbosity {
        if self.expand_tools {
            TranscriptVerbosity::Verbose
        } else if self.group_tool_activity {
            TranscriptVerbosity::Grouped
        } else {
            TranscriptVerbosity::Normal
        }
    }

    /// Applies a transcript verbosity level (`/tools grouped|normal|verbose`).
    pub fn set_transcript_verbosity(&mut self, verbosity: TranscriptVerbosity) {
        self.expand_tools = verbosity == TranscriptVerbosity::Verbose;
        self.group_tool_activity = verbosity == TranscriptVerbosity::Grouped;
        if verbosity == TranscriptVerbosity::Grouped {
            // Grouping only applies to the unfiltered view; leave errors/none/zen filters behind.
            self.tool_visibility = ToolVisibility::ShowAll;
        }
        self.expanded_activity_groups.clear();
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_selection = None;
    }

    /// Whether the transcript currently collapses tool runs into activity rows. Grouping steps
    /// aside whenever the user asked to see more (`Ctrl+E` / verbose), filtered tool cards, raw
    /// mode, inline scrollback mode, or an active `Ctrl+F` search (so matches inside tool output
    /// stay findable and visible).
    pub fn activity_grouping_active(&self) -> bool {
        self.group_tool_activity
            && !self.expand_tools
            && !self.raw_mode
            && !self.inline_mode
            && self.tool_visibility == ToolVisibility::ShowAll
            && self
                .transcript_search
                .as_ref()
                .is_none_or(|s| s.query.trim().is_empty())
    }

    /// Toggles in-place expansion of the grouped tool-activity row starting at `group_start`.
    /// Returns `true` if the group is now expanded.
    pub fn toggle_activity_group(&mut self, group_start: usize) -> bool {
        let now_expanded = if self.expanded_activity_groups.remove(&group_start) {
            false
        } else {
            self.expanded_activity_groups.insert(group_start);
            true
        };
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_selection = None;
        now_expanded
    }

    /// Toggles individual expansion for a specific tool call ID (e.g. one read inside a stacked
    /// read-only tool group). Returns `true` if now individually expanded.
    pub fn toggle_tool_call_expanded(&mut self, call_id: &str) -> bool {
        let now_expanded = if self.expanded_tool_calls.remove(call_id) {
            false
        } else {
            self.expanded_tool_calls.insert(call_id.to_string());
            true
        };
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_selection = None;
        // Surgically invalidate only the toggled tool message (and its immediate predecessor for
        // `next_is_compact_ro` spacing) instead of wiping the entire transcript cache.
        if let Some(idx) = self.chat.messages.iter().position(|m| {
            m["role"].as_str() == Some("tool") && m["tool_call_id"].as_str() == Some(call_id)
        }) {
            let mut cache = self.transcript_cache.borrow_mut();
            cache.invalidate_message_slot(idx);
            if idx > 0 {
                cache.invalidate_message_slot(idx - 1);
            }
        }
        now_expanded
    }

    /// `Ctrl+T`: collapse / expand model reasoning blocks.
    pub fn toggle_thinking_visibility(&mut self) {
        self.show_thinking = !self.show_thinking;
        self.transcript_selection = None;
    }

    /// `Ctrl+E` (empty composer): toggle compact vs. full tool cards.
    pub fn toggle_expand_tools(&mut self) {
        self.expand_tools = !self.expand_tools;
        self.transcript_selection = None;
    }

    /// `F7`: collapse / restore the docked right-hand sidebars.
    pub fn toggle_docked_sidebars(&mut self) {
        self.sidebar_hidden = !self.sidebar_hidden;
        self.transcript_selection = None;
        self.set_toast(if self.sidebar_hidden {
            "Docked sidebars hidden (F7 to restore)."
        } else {
            "Docked sidebars visible."
        });
    }

    /// `Ctrl+R`: open reverse prompt-history search (or explain that history is empty).
    pub fn open_history_search(&mut self) {
        if self.composer.history.is_empty() {
            self.set_toast("No prompt history yet.");
        } else {
            self.overlay = Some(Overlay::HistorySearch {
                query: String::new(),
                selected: 0,
            });
        }
    }

    /// `?` / `F1` / `/keys`: open the keyboard shortcuts viewer.
    pub fn open_shortcuts_overlay(&mut self) {
        self.overlay = Some(Overlay::Shortcuts { scroll: 0 });
    }

    /// Explicitly stashes `draft` into the prompt stash (used by `/stash <draft>`).
    pub fn stash_text(&mut self, draft: &str) {
        let trimmed = draft.trim();
        if trimmed.is_empty() {
            self.stash_or_pop_composer(false);
            return;
        }
        let prev = self.prompt_stash.replace(trimmed.to_string());
        if let Some(old) = prev {
            self.composer.clear();
            self.composer.insert_str(&old);
            self.on_composer_edited();
            self.set_toast("Stashed draft and restored previous stash into composer.");
        } else {
            self.set_toast("Stashed draft (run `/stash` or press `Alt+S` to pop).");
        }
    }

    /// Stashes the current composer draft (or pops a previously stashed draft when the composer is empty).
    pub fn stash_or_pop_composer(&mut self, force_pop: bool) {
        let current = self.composer.expanded_text();
        if force_pop || current.trim().is_empty() {
            let Some(stashed) = self.prompt_stash.take() else {
                self.set_info_toast("Prompt stash is empty.");
                return;
            };
            if !current.trim().is_empty() {
                self.prompt_stash = Some(current);
            }
            self.composer.clear();
            self.composer.insert_str(&stashed);
            self.on_composer_edited();
            self.set_toast("Restored stashed prompt into composer.");
        } else {
            let prev = self.prompt_stash.replace(current);
            self.composer.clear();
            if let Some(old) = prev {
                self.composer.insert_str(&old);
                self.on_composer_edited();
                self.set_toast("Swapped composer draft with prompt stash.");
            } else {
                self.on_composer_edited();
                self.set_toast("Stashed composer draft (run `/stash` again to pop).");
            }
        }
    }

    /// Pops a queued pre-connect prompt (or latest visible queued follow-up preview) back into the
    /// composer for quick editing (`Alt+Up`).
    pub fn pop_queued_into_composer(&mut self) -> bool {
        if let Some(queued) = self.queued_prompt.take() {
            if !queued.text.is_empty() {
                if self.composer.text.is_empty() {
                    self.composer.insert_str(&queued.text);
                } else {
                    let existing = self.composer.expanded_text();
                    self.composer.clear();
                    self.composer.insert_str(&format!("{}\n{existing}", queued.text));
                }
                self.on_composer_edited();
            }
            if !queued.images.is_empty() {
                let mut merged = queued.images;
                merged.append(&mut self.pending_images);
                self.pending_images = merged;
            }
            self.set_toast("Popped queued prompt into composer.");
            return true;
        }
        false
    }

    pub fn close_transcript_search(&mut self) {
        self.transcript_search = None;
        self.transcript_search_matches.borrow_mut().clear();
        self.transcript_cache.borrow_mut().search.clear();
    }

    pub fn jump_transcript_search(&mut self, delta: isize) {
        let target_line = {
            let matches = self.transcript_search_matches.borrow();
            let Some(search) = self.transcript_search.as_mut() else {
                return;
            };
            if matches.is_empty() {
                return;
            }
            let len = matches.len();
            search.current = if delta >= 0 {
                (search.current + delta as usize) % len
            } else {
                let back = (-delta) as usize % len;
                (search.current + len - back) % len
            };
            matches[search.current]
        };
        self.scroll_to_line(target_line);
    }

    /// Resets transient per-turn/per-session UI and runtime tracking state when switching,
    /// starting, forking, or rewinding a session.
    pub(crate) fn reset_transient_session_state(&mut self, clear_checkpoints: bool, clear_notices: bool) {
        if clear_notices {
            self.notices.clear();
            self.notices_gen = self.notices_gen.wrapping_add(1);
        }
        self.clear_streaming();
        self.live_tool_outputs.clear();
        self.live_tool_output_gen = self.live_tool_output_gen.wrapping_add(1);
        self.diff_cache.borrow_mut().clear();
        self.agent_detail_cache.borrow_mut().clear();
        self.command_detail_cache.borrow_mut().clear();
        self.copy_filter_cache.borrow_mut().valid = false;
        self.session_tree_cache.borrow_mut().valid = false;
        self.tool_started_at.clear();
        self.tool_durations_ms.clear();
        self.turn_started_at = None;
        self.step_started_at = None;
        self.busy_label = None;
        self.turn_may_have_mutated_files = false;
        self.turn_used_subagent = false;
        self.pending_approval = None;
        self.approval_feedback = None;
        self.pending_question = None;
        self.queued_prompt = None;
        self.queued_compact = None;
        self.send_now_armed = false;
        self.queued_turn_items.clear();
        self.exit_transcript_copy_mode();
        self.close_transcript_search();
        self.clear_selection();
        self.last_llm_activity = None;
        self.idle_warm_count = 0;
        self.active_subagents.clear();
        self.subagent_order.clear();
        self.bash_commands.clear();
        self.bash_command_order.clear();
        self.bash_command_seq = 0;
        self.folded_turns.clear();
        self.expanded_tool_calls.clear();
        self.expanded_activity_groups.clear();
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_hit_rows.borrow_mut().clear();
        if clear_checkpoints {
            self.checkpoints.clear();
        }
        self.redo_checkpoints.clear();
        let active_chat_id = self.chat.id.clone();
        self.clear_chat_runtime_state(&active_chat_id);
        self.persistent_runner = None;
        self.cache_warm_in_flight = false;
        self.warm_seq = self.warm_seq.wrapping_add(1);
        self.welcome_anim_remaining = 0;
        self.welcome_anim_paused = false;
        self.invalidate_transcript_cache();
        self.usage_used = 0;
        self.usage_cached = 0;
        self.usage_cache_write = 0;
        self.reset_session_telemetry();
    }

    pub fn start_new_chat(&mut self) {
        self.open_new_thread(false);
    }

    /// Switches the active TUI workspace to `raw_arg` (supports `~`, relative paths, and `-` for
    /// the previous workspace), performing a full security-boundary reset (trust, session
    /// approvals, background/persistent shells, LSP/MCP servers, checkpoints, and session state).
    pub fn change_workspace(&mut self, raw_arg: &str) -> CommandAction {
        let store_path = WorkspaceTrustStore::default_path();
        self.change_workspace_with_store(raw_arg, store_path.as_deref())
    }

    /// Lower-level variant of [`Self::change_workspace`] accepting an explicit trust store path (for tests).
    pub fn change_workspace_with_store(
        &mut self,
        raw_arg: &str,
        trust_store_path: Option<&Path>,
    ) -> CommandAction {
        let trimmed = raw_arg.trim();
        let unquoted = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| trimmed.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(trimmed)
            .trim();

        if unquoted.is_empty() {
            let prev = self
                .previous_workspace_root
                .as_ref()
                .map(|p| format!(" (previous: {} — use `/cd -` to switch back)", p.display()))
                .unwrap_or_default();
            self.push_notice(
                format!("Current workspace: {}{prev}", self.workspace_root.display()),
                false,
            );
            return CommandAction::None;
        }

        if self.busy
            || self.pending_approval.is_some()
            || self.active_subagents.values().any(|s| s.is_running())
            || self.has_active_background_threads()
        {
            self.push_notice(
                "Cannot switch workspace while a thread, approval prompt, or sub-agent is active. Stop active threads first.",
                true,
            );
            return CommandAction::None;
        }

        let target_candidate = if unquoted == "-" {
            match &self.previous_workspace_root {
                Some(prev) => prev.clone(),
                None => {
                    self.push_notice("No previous workspace to switch back to.", true);
                    return CommandAction::None;
                }
            }
        } else if unquoted == "~"
            || unquoted.starts_with("~/")
            || unquoted.starts_with("~\\")
        {
            let Some(home) = directories::BaseDirs::new()
                .map(|b| b.home_dir().to_path_buf())
                .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
                .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
            else {
                self.push_notice("Could not determine home directory for `~`.", true);
                return CommandAction::None;
            };
            let rest = unquoted
                .strip_prefix("~/")
                .or_else(|| unquoted.strip_prefix("~\\"))
                .unwrap_or("");
            if rest.is_empty() {
                home
            } else {
                home.join(rest)
            }
        } else {
            let p = Path::new(unquoted);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.workspace_root.join(p)
            }
        };

        let new_root = match canonicalize_workspace_path(&target_candidate) {
            Ok(p) => p,
            Err(e) => {
                self.push_notice(
                    format!("Workspace directory not found: {} ({e})", target_candidate.display()),
                    true,
                );
                return CommandAction::None;
            }
        };
        if !new_root.is_dir() {
            self.push_notice(
                format!("Not a directory: {}", new_root.display()),
                true,
            );
            return CommandAction::None;
        }
        if new_root == self.workspace_root {
            self.push_notice(
                format!("Already in workspace {}.", new_root.display()),
                false,
            );
            return CommandAction::None;
        }

        // Stop any background bash processes and discard persistent shell state bound to the old directory.
        self.sessions.background_processes().stop_all();
        self.clear_all_persistent_runners();
        self.worktree_info = None;

        // Capture old endpoint spec before switching so we know whether the new repo's trusted
        // `.entropy/config.toml` (or leaving an old project-pinned endpoint) changes the endpoint.
        let prev_spec = self.cli_overrides.connection_spec(&self.config);

        let old_root = std::mem::replace(&mut self.workspace_root, new_root.clone());
        self.previous_workspace_root = Some(old_root);
        self.project_name = self
            .workspace_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("workspace")
            .to_string();
        self.project_id = entropy::project_id_for_path(&self.workspace_root);

        // Security boundary: NEVER carry `--trust-workspace` or old workspace trust into a new directory.
        self.cli_trust_workspace = false;
        let loaded = EntropyConfig::load_with_trust(
            Some(&self.workspace_root),
            trust_store_path,
            false,
        );
        let config_warnings = loaded.warnings;
        let mut new_config = loaded.config;
        self.cli_overrides.apply(&mut new_config);

        let next_spec = self.cli_overrides.connection_spec(&new_config);
        let cli_locked_endpoint =
            self.cli_overrides.url.is_some() || self.cli_overrides.provider.is_some();
        let connect = if (!cli_locked_endpoint && next_spec != prev_spec)
            || self.connection.connecting
        {
            Some(next_spec.with_workspace_root(self.workspace_root.clone()))
        } else {
            None
        };

        let next_profile = connect
            .as_ref()
            .and_then(|s| s.profile.as_deref())
            .or(self.connection.profile.as_deref());
        let next_model = connect
            .as_ref()
            .and_then(|s| s.model.as_deref())
            .or((!self.connection.model.trim().is_empty()).then_some(self.connection.model.as_str()));
        let next_toolset = if let Some(cli_ts) = self.cli_overrides.toolset {
            cli_ts
        } else {
            new_config.effective_toolset(next_profile, next_model)
        };
        let next_minimal = (self.cli_overrides.minimal_context || next_toolset.is_bash_only())
            && self.build_capabilities.bash
            && self.build_capabilities.edits
            && !self.plan_mode;
        let base_approvals = self
            .cli_overrides
            .approvals
            .or_else(|| new_config.approval_policy())
            .unwrap_or(ApprovalPolicy::Commands);
        let next_approvals = if next_minimal && self.cli_overrides.approvals.is_none() {
            ApprovalPolicy::Never
        } else {
            base_approvals
        };
        let requested_sandbox = self
            .cli_overrides
            .sandbox
            .or_else(|| new_config.sandbox_mode())
            .unwrap_or(SandboxMode::Off);
        let mut cd_sandbox_warning: Option<String> = None;
        let next_sandbox = if requested_sandbox.is_enabled() {
            match entropy::SandboxedShellRunner::check_available_for_mode(requested_sandbox) {
                Ok(()) => requested_sandbox,
                Err(err) => {
                    cd_sandbox_warning = Some(format!(
                        "Warning: workspace requested sandbox `{}` which is unavailable ({err}); using `off`.",
                        requested_sandbox.config_value(),
                    ));
                    SandboxMode::Off
                }
            }
        } else {
            requested_sandbox
        };
        if self.cli_overrides.sandbox.is_some() {
            new_config.sandbox = Some(next_sandbox.config_value().to_string());
        }

        let new_pending_trust = match (&loaded.trust, loaded.project) {
            (
                WorkspaceTrustStatus::Untrusted {
                    config_path,
                    config_sha256,
                    sensitive_items,
                    changed_since_trusted,
                },
                Some(project_config),
            ) => Some(Box::new(PendingWorkspaceTrust {
                config_path: config_path.clone(),
                config_sha256: config_sha256.clone(),
                sensitive_items: sensitive_items.clone(),
                changed_since_trusted: *changed_since_trusted,
                global_config: loaded.global,
                project_config,
                cli_overrides: self.cli_overrides.clone(),
            })),
            _ => None,
        };

        let post_edit_check = new_config
            .post_edit_check
            .clone()
            .filter(|s| !s.trim().is_empty());
        let new_ws_trusted = matches!(loaded.trust, WorkspaceTrustStatus::Trusted { .. });
        let stripped_env = entropy::collect_config_secret_env_vars(&new_config);
        entropy::register_process_stripped_env_vars(&stripped_env);
        let lsp_auto = entropy::is_lsp_post_edit_mode(post_edit_check.as_deref());
        let lsp_manager = if new_ws_trusted && (lsp_auto || !new_config.lsp.is_empty()) {
            let mgr = LspManager::new(&self.workspace_root, new_config.lsp.clone(), lsp_auto)
                .with_stripped_env(stripped_env);
            mgr.is_active().then(|| Arc::new(mgr))
        } else {
            None
        };

        // Always cancel any in-flight `/connect` / `Ctrl+S` pin-to-project from the old workspace
        // so it can never write Workspace A's model/provider into Workspace B's `.entropy/config.toml`.
        self.pin_after_connect = false;
        self.persist_after_connect = false;
        self.persist_api_key_after_connect = false;
        self.pending_connect_persist.clear();
        self.connect_seq = self.connect_seq.wrapping_add(1);
        self.broadcast_connect_seq = Some(self.connect_seq);
        self.models_seq = self.models_seq.wrapping_add(1);
        self.active_turn_id = self.active_turn_id.wrapping_add(1);

        // Always replace per-workspace request/endpoint overrides cleanly from `new_config` so
        // Workspace A's trusted headers/overrides never bleed into Workspace B (even while a new
        // endpoint connection is resolving).
        self.connection.apply_config_overrides(
            &new_config,
            self.cli_overrides.stream_idle_timeout_secs,
            false,
            false,
        );

        let reconnect_mcp = !new_config.mcp.is_empty();
        self.config = new_config;
        self.sync_budget_from_config();
        self.workspace_trust = loaded.trust;
        self.pending_trust = new_pending_trust;
        self.approvals = next_approvals;
        self.sandbox = next_sandbox;
        self.persistent_shell = self.config.persistent_shell.unwrap_or(false);
        self.toolset = next_toolset;
        self.toolset_user_override = false;
        self.saved_toolset_before_minimal = None;
        self.minimal_context = next_minimal;
        self.minimal_context_user_override = None;
        self.was_minimal_before_plan = false;
        self.saved_approvals_before_minimal = next_minimal.then_some(base_approvals);
        self.post_edit_check = post_edit_check;
        self.lsp_manager = lsp_manager;
        self.mcp_manager = None;
        self.mcp_pending = None;
        self.mcp_statuses.clear();
        self.sessions.clear_all_file_trackers();
        self.sessions.clear_session_approvals();

        // Start a fresh session for the new project and discard all state from the old workspace.
        self.shutdown_all_external_harnesses();
        self.background_threads.clear();
        self.thread_connect_seq.clear();
        self.thread_models_seq.clear();
        self.chat = Chat::new(&self.project_id);
        self.open_thread_order = vec![self.chat.id.clone()];
        self.reset_transient_session_state(true, true);
        self.persistent_mode = self.cli_overrides.persistent;
        self.composer_vim_normal = false;
        self.composer_vim_pending_d = false;
        self.composer.reset_for_context_switch("");
        self.on_composer_edited();
        self.emitted_message_count = 0;
        self.pending_images.clear();
        self.pending_reviews.clear();
        self.git = None;
        self.git_changed_files.clear();
        self.skills.clear();
        self.set_workspace_files(Vec::new());
        self.status_breakdown_cache.borrow_mut().take();
        self.slash_suggest_cache.borrow_mut().valid = false;
        self.revert_active_theme_preview_if_any();
        self.overlay = None;
        if !cfg!(test)
            && std::env::var_os("ENTROPY_THEME").is_none()
            && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        {
            let target = self.config.theme.as_deref().unwrap_or("auto");
            let _ = crate::ui::set_theme_by_name(target);
        }
        self.overlay_scroll = 0;
        self.scroll_to_bottom();

        // Bump all async sequence numbers so stale probes/MCP/search/compaction from the old
        // workspace are ignored cleanly.
        self.workspace_seq = self.workspace_seq.wrapping_add(1);
        self.mcp_seq = self.mcp_seq.wrapping_add(1);
        self.compact_seq = self.compact_seq.wrapping_add(1);
        self.warm_seq = self.warm_seq.wrapping_add(1);
        self.search_seq = self.search_seq.wrapping_add(1);
        self.search_cancel_gen
            .store(self.search_seq, Ordering::Release);

        self.push_notice(
            format!(
                "Switched workspace to {} (fresh session; approvals & trust reset).",
                self.workspace_root.display()
            ),
            false,
        );
        if let Some(warn) = cd_sandbox_warning {
            self.push_notice(warn, true);
        }
        for warning in config_warnings {
            self.push_notice(warning, true);
        }
        if let Some(pending) = &self.pending_trust {
            self.push_notice(
                format!(
                    "Untrusted sensitive settings ({}) in `.entropy/config.toml` were withheld — run `/trust` to review.",
                    pending.sensitive_items.len()
                ),
                true,
            );
        }

        CommandAction::WorkspaceChanged {
            reconnect_mcp,
            connect,
        }
    }

    /// Loads persisted child sub-agent transcripts for the active chat without overwriting
    /// any live running sub-agent state.
    pub fn load_persisted_subagents(&mut self) {
        let children = self.store.list_children(&self.project_id, &self.chat.id);
        for child in children {
            let Some(meta) = child.subagent.clone() else {
                continue;
            };
            let call_id = meta.call_id.clone();
            if let Some(existing) = self.active_subagents.get_mut(&call_id) {
                existing.child_chat_id = Some(child.id.clone());
                if existing.is_running() {
                    continue;
                }
            }
            if !self.subagent_order.contains(&call_id) {
                self.subagent_order.push(call_id.clone());
            }
            let prev = self.active_subagents.get(&call_id);
            let prev_patch_status = prev.and_then(|s| s.patch_status.clone());
            let prev_max_tokens = prev.and_then(|s| s.max_tokens);
            let prev_max_steps = prev.map_or(0, |s| s.max_steps);
            let prev_turn = prev.map_or(0, |s| s.turn);
            let prev_pruned_epochs = prev.map_or(0, |s| s.pruned_epochs);
            let prev_cached_tokens = prev.map_or(0, |s| s.last_usage.cached_tokens);
            let prev_cache_write_tokens = prev.map_or(0, |s| s.last_usage.cache_write_tokens);
            let prev_context_window = prev.map_or(0, |s| s.context_window);
            let prev_context_tokens = prev.map_or(0, |s| s.context_tokens);
            let prev_context_estimated = prev.is_some_and(|s| s.context_estimated);
            let (prompt, steps, result) = extract_subagent_steps_from_chat(&child);
            let patch_path = meta
                .patch_path
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    result
                        .as_deref()
                        .and_then(entropy::extract_worktree_patch_path)
                })
                .filter(|p| entropy::is_worktree_patch_file(p));
            let patch_exists = patch_path.as_ref().is_some_and(|p| p.is_file());
            let (context_tokens, context_estimated) = match meta.last_context_tokens {
                Some(toks) => (toks, false),
                None if prev_context_tokens > 0 => (prev_context_tokens, prev_context_estimated),
                None => (0, false),
            };
            self.active_subagents.insert(
                call_id.clone(),
                ActiveSubagent {
                    id: call_id,
                    child_chat_id: Some(child.id),
                    role: meta.role,
                    title: child.title,
                    prompt,
                    model: meta.model,
                    status: meta.status.unwrap_or_else(|| "done".into()),
                    started_at: None,
                    elapsed_ms: meta.elapsed_ms.unwrap_or(0),
                    tokens: meta.total_tokens.unwrap_or(0),
                    last_usage: TokenUsage {
                        prompt_tokens: meta.prompt_tokens.unwrap_or(0),
                        completion_tokens: meta.completion_tokens.unwrap_or(0),
                        total_tokens: meta.total_tokens.unwrap_or(0),
                        cached_tokens: prev_cached_tokens,
                        cache_write_tokens: prev_cache_write_tokens,
                    },
                    steps,
                    context_window: meta.context_window.unwrap_or(prev_context_window),
                    context_tokens,
                    context_estimated,
                    max_tokens: prev_max_tokens,
                    max_steps: prev_max_steps,
                    turn: prev_turn,
                    pruned_epochs: prev_pruned_epochs,
                    live_text: None,
                    live_text_gen: 0,
                    result,
                    patch_path,
                    patch_exists,
                    patch_status: prev_patch_status,
                    ..ActiveSubagent::default()
                },
            );
        }
        self.evict_excess_completed_subagents();
    }

    /// Bounds in-memory `active_subagents` to prevent unbounded RAM growth in long autonomous
    /// sessions while always keeping running sub-agents and unapplied worktree patches.
    pub(crate) fn evict_excess_completed_subagents(&mut self) {
        const MAX_TRACKED_SUBAGENTS: usize = 64;
        while self.subagent_order.len() > MAX_TRACKED_SUBAGENTS {
            // Prefer evicting the oldest completed entry without an unapplied worktree patch.
            let candidate = self
                .subagent_order
                .iter()
                .position(|cid| {
                    self.active_subagents.get(cid).is_none_or(|s| {
                        !s.is_running() && !(s.patch_exists && s.patch_status.is_none())
                    })
                })
                .or_else(|| {
                    self.subagent_order.iter().position(|cid| {
                        self.active_subagents
                            .get(cid)
                            .is_none_or(|s| !s.is_running())
                    })
                });
            let Some(pos) = candidate else {
                break;
            };
            let evicted = self.subagent_order.remove(pos);
            self.active_subagents.remove(&evicted);
            if let Some(Overlay::Agents { selected, detail }) = &mut self.overlay {
                if pos < *selected {
                    *selected = selected.saturating_sub(1);
                }
                if self.subagent_order.is_empty() {
                    *selected = 0;
                    *detail = None;
                } else {
                    *selected = (*selected).min(self.subagent_order.len() - 1);
                    if detail.as_ref().is_some_and(|v| v.id == evicted) {
                        *detail = None;
                    }
                }
            }
        }
    }

    pub fn open_agents_overlay(&mut self) {
        self.load_persisted_subagents();
        let selected = self.subagent_order.len().saturating_sub(1);
        self.overlay = Some(Overlay::Agents {
            selected,
            detail: None,
        });
    }

    /// Opens the `/agents` detail inspector directly on the sub-agent at `index` in `subagent_order`.
    pub fn open_agent_detail(&mut self, index: usize) {
        if self.subagent_order.is_empty() {
            self.open_agents_overlay();
            return;
        }
        let idx = index.min(self.subagent_order.len() - 1);
        let id = self.subagent_order[idx].clone();
        self.overlay = Some(Overlay::Agents {
            selected: idx,
            detail: Some(AgentDetailView {
                id,
                scroll: 0,
                expanded_steps: std::collections::HashSet::new(),
                focused_step: 0,
                expand_all: false,
            }),
        });
    }

    /// Returns the number of currently running sub-agents.
    pub fn running_subagent_count(&self) -> usize {
        self.active_subagents
            .values()
            .filter(|s| s.is_running())
            .count()
    }

    fn pending_approval_tracked_call_id(&self) -> Option<&str> {
        self.pending_approval.as_ref().map(|p| {
            p.call
                .strip_suffix(":unsandboxed")
                .unwrap_or(p.call.as_str())
        })
    }

    /// Fast O(n) check for whether any foreground or managed background `bash` command is
    /// actively executing (excluding calls still waiting for interactive user approval).
    pub fn has_running_bash_commands(&self) -> bool {
        let pending_call = self.pending_approval_tracked_call_id();
        if self.bash_commands.values().any(|cmd| {
            cmd.status == BashCommandStatus::Running && pending_call != Some(cmd.id.as_str())
        }) {
            return true;
        }
        self.sessions.background_processes().has_running()
    }

    /// Collects all tracked foreground `bash` calls and managed background processes into a
    /// unified list ordered with ongoing commands first (newest first), then recent completed ones.
    #[cfg(test)]
    pub fn command_items(&self) -> Vec<CommandViewItem> {
        self.collect_command_items(true)
    }

    /// Lightweight metadata-only command list (zero command-output buffer cloning) for list views
    /// and switcher tab strips that do not render captured stdout/stderr.
    pub fn command_summaries(&self) -> Vec<CommandViewItem> {
        self.collect_command_items(false)
    }

    /// Returns a cheap O(1) output-change epoch for `id` (`"bg:<id>"` or tool call ID) without
    /// cloning up to 64 KiB of output text on every 80ms frame tick.
    pub fn command_output_epoch_for_id(&self, id: &str) -> u64 {
        if let Some(bg_id) = id.strip_prefix("bg:") {
            return self
                .sessions
                .background_processes()
                .output_epoch_for(bg_id)
                .unwrap_or(0) as u64;
        }
        let Some(cmd) = self.bash_commands.get(id) else {
            return 0;
        };
        // Combine live output generation with output byte length and status discriminant so any
        // streaming chunk or completion update invalidates the detail cache immediately.
        let status_tag = match cmd.status {
            BashCommandStatus::Running => 1u64,
            BashCommandStatus::Done => 2u64,
            BashCommandStatus::Failed => 3u64,
            BashCommandStatus::Cancelled => 4u64,
            BashCommandStatus::Backgrounded => 5u64,
        };
        self.live_tool_output_gen
            .wrapping_mul(1_000_003)
            ^ (cmd.output.len() as u64).wrapping_mul(31)
            ^ status_tag
    }

    /// Fetches up to `max_bytes` of output for a single command ID (`"bg:<id>"` or tool call ID)
    /// without cloning output buffers of unrelated tracked commands.
    pub fn command_output_for_id(&self, id: &str, max_bytes: usize) -> String {
        if let Some(bg_id) = id.strip_prefix("bg:") {
            return self
                .sessions
                .background_processes()
                .output_tail_for(bg_id, max_bytes)
                .unwrap_or_default();
        }
        let Some(cmd) = self.bash_commands.get(id) else {
            return String::new();
        };
        if cmd.output.len() > max_bytes {
            let mut start = cmd.output.len() - max_bytes;
            while start < cmd.output.len() && !cmd.output.is_char_boundary(start) {
                start += 1;
            }
            cmd.output[start..].to_string()
        } else {
            cmd.output.clone()
        }
    }

    fn collect_command_items(&self, include_output: bool) -> Vec<CommandViewItem> {
        const MAX_BG_TAIL_BYTES: usize = 64 * 1024;
        let bg_snaps = self
            .sessions
            .background_processes()
            .snapshots(if include_output { MAX_BG_TAIL_BYTES } else { 0 });
        let bg_commands: HashSet<&str> = bg_snaps.iter().map(|s| s.command.as_str()).collect();
        let pending_call = self.pending_approval_tracked_call_id();

        let mut items = Vec::with_capacity(self.bash_commands.len() + bg_snaps.len());
        let base_bg_seq = self.bash_command_seq.saturating_add(1);
        for (idx, snap) in bg_snaps.iter().enumerate() {
            let status = if snap.running {
                BashCommandStatus::Running
            } else if snap.exit_summary.as_deref() == Some("stopped") {
                BashCommandStatus::Cancelled
            } else if snap
                .exit_summary
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("exit code 0"))
            {
                BashCommandStatus::Done
            } else {
                BashCommandStatus::Failed
            };
            items.push(CommandViewItem {
                id: format!("bg:{}", snap.id),
                bg_id: Some(snap.id.clone()),
                command: snap.command.clone(),
                cwd: None,
                description: None,
                status,
                awaiting_approval: false,
                elapsed_ms: snap.elapsed_ms,
                output: if include_output {
                    snap.output_tail.clone()
                } else {
                    String::new()
                },
                exit_summary: snap.exit_summary.clone(),
                sort_seq: base_bg_seq.saturating_add(idx as u64),
            });
        }

        for id in &self.bash_command_order {
            let Some(cmd) = self.bash_commands.get(id) else {
                continue;
            };
            // Avoid duplicate row when a `bash` call handed off to a live/tracked background job.
            if cmd.status == BashCommandStatus::Backgrounded
                && bg_commands.contains(cmd.command.as_str())
            {
                continue;
            }
            let awaiting_approval =
                cmd.status == BashCommandStatus::Running && pending_call == Some(cmd.id.as_str());
            items.push(CommandViewItem {
                id: cmd.id.clone(),
                bg_id: None,
                command: cmd.command.clone(),
                cwd: cmd.cwd.clone(),
                description: cmd.description.clone(),
                status: cmd.status,
                awaiting_approval,
                elapsed_ms: cmd.elapsed_ms_now(),
                output: if include_output {
                    cmd.output.clone()
                } else {
                    String::new()
                },
                exit_summary: cmd.exit_summary.clone(),
                sort_seq: cmd.seq,
            });
        }

        items.sort_by_key(|item| {
            let tier = if item.is_ongoing() {
                0u8
            } else if item.awaiting_approval {
                1u8
            } else {
                2u8
            };
            (tier, std::cmp::Reverse(item.sort_seq))
        });
        items
    }

    /// Returns only actively executing foreground & background `bash` commands (for the docked
    /// sidebar panel and narrow-screen pill) without cloning completed command buffers.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn ongoing_command_items(&self) -> Vec<CommandViewItem> {
        self.ongoing_command_items_with_tail(8 * 1024)
    }

    /// Like [`Self::ongoing_command_items`], capping cloned output tail bytes per command
    /// (pass `0` when only the compact narrow-screen pill is rendered so zero output bytes are cloned).
    pub fn ongoing_command_items_with_tail(&self, max_tail_bytes: usize) -> Vec<CommandViewItem> {
        let bg_snaps = self
            .sessions
            .background_processes()
            .running_snapshots(max_tail_bytes);
        let pending_call = self.pending_approval_tracked_call_id();
        let mut items = Vec::new();
        let base_bg_seq = self.bash_command_seq.saturating_add(1);
        for (idx, snap) in bg_snaps.iter().enumerate() {
            if !snap.running {
                continue;
            }
            items.push(CommandViewItem {
                id: format!("bg:{}", snap.id),
                bg_id: Some(snap.id.clone()),
                command: snap.command.clone(),
                cwd: None,
                description: None,
                status: BashCommandStatus::Running,
                awaiting_approval: false,
                elapsed_ms: snap.elapsed_ms,
                output: if max_tail_bytes == 0 {
                    String::new()
                } else {
                    snap.output_tail.clone()
                },
                exit_summary: snap.exit_summary.clone(),
                sort_seq: base_bg_seq.saturating_add(idx as u64),
            });
        }
        for id in &self.bash_command_order {
            let Some(cmd) = self.bash_commands.get(id) else {
                continue;
            };
            if cmd.status != BashCommandStatus::Running || pending_call == Some(cmd.id.as_str()) {
                continue;
            }
            let tail = if max_tail_bytes == 0 {
                String::new()
            } else if cmd.output.len() > max_tail_bytes {
                let mut start = cmd.output.len() - max_tail_bytes;
                while start < cmd.output.len() && !cmd.output.is_char_boundary(start) {
                    start += 1;
                }
                cmd.output[start..].to_string()
            } else {
                cmd.output.clone()
            };
            items.push(CommandViewItem {
                id: cmd.id.clone(),
                bg_id: None,
                command: cmd.command.clone(),
                cwd: cmd.cwd.clone(),
                description: cmd.description.clone(),
                status: cmd.status,
                awaiting_approval: false,
                elapsed_ms: cmd.elapsed_ms_now(),
                output: tail,
                exit_summary: cmd.exit_summary.clone(),
                sort_seq: cmd.seq,
            });
        }
        items.sort_by_key(|item| std::cmp::Reverse(item.sort_seq));
        items
    }
}
