//! Core UI and application state data types, events, and approval preview builders.

use std::cell::Cell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use entropy::{
    ApprovalPolicy, Chat, ChatSearchHit, ChatSummary, EntropyConfig, EventSink, GitSummary,
    HarnessEvent, ImageAttachment, McpManager, McpServerStatus, ModelInfo, ReasoningEffort,
    SandboxMode, Skill, SubagentEvent, SubagentObserver, TokenUsage, TurnCheckpoint,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{ContextBreakdown, CopyFilterTab, CopyItem, ToolInspectState};
use crate::connect::{Connection, ConnectionSpec};

/// Live progress state shown in the inline `/update` progress strip while checking, downloading,
/// verifying, or installing a release.
#[derive(Debug, Clone)]
pub struct UpdateProgressState {
    pub stage: entropy::UpdateProgress,
    pub started_at: Instant,
    pub download_started_at: Option<Instant>,
    pub bytes_per_sec: f64,
}

impl UpdateProgressState {
    pub fn new(stage: entropy::UpdateProgress) -> Self {
        let now = Instant::now();
        let download_started_at = matches!(stage, entropy::UpdateProgress::Downloading { .. })
            .then_some(now);
        Self {
            stage,
            started_at: now,
            download_started_at,
            bytes_per_sec: 0.0,
        }
    }

    pub fn update(&mut self, stage: entropy::UpdateProgress) {
        if let entropy::UpdateProgress::Downloading { downloaded_bytes, .. } = &stage {
            let now = Instant::now();
            let dl_start = *self.download_started_at.get_or_insert(now);
            let secs = dl_start.elapsed().as_secs_f64();
            if secs >= 0.05 && *downloaded_bytes > 0 {
                self.bytes_per_sec = (*downloaded_bytes as f64) / secs;
            }
        }
        self.stage = stage;
    }
}

/// Visual severity for short-lived footer toasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastKind {
    Ok,
    Info,
    Warn,
    Error,
}

/// Active in-transcript search bar state (`Ctrl+F`).
#[derive(Debug, Clone, Default)]
pub struct TranscriptSearch {
    pub query: String,
    pub current: usize,
    /// When `true`, the next draw pass snaps the transcript viewport directly onto `matches[current]`
    /// so typing a search query immediately scrolls to the first hit without a 1-frame lag.
    pub pending_jump: Cell<bool>,
}

/// A position inside the rendered chat transcript (`line` is 0-based absolute rendered line,
/// `col` is 0-based display column within the transcript inner area).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SelectionPoint {
    pub line: usize,
    pub col: usize,
}

/// Mouse text-selection granularity (single-click drag, double-click word, triple-click line).
/// Word and Line modes retain the original anchor unit's `(start, end)` bounds so backward drags
/// keep the originally clicked word/line selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionMode {
    Char,
    Word(SelectionPoint, SelectionPoint),
    Line(SelectionPoint, SelectionPoint),
}

/// Active mouse text selection inside the chat transcript viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptSelection {
    pub anchor: SelectionPoint,
    pub head: SelectionPoint,
    pub dragging: bool,
    pub mode: SelectionMode,
}

impl TranscriptSelection {
    /// Returns `(start, end)` ordered so `start <= end`.
    pub fn ordered(self) -> (SelectionPoint, SelectionPoint) {
        if self.anchor <= self.head {
            (self.anchor, self.head)
        } else {
            (self.head, self.anchor)
        }
    }

    pub fn is_empty(self) -> bool {
        self.anchor == self.head
    }
}

/// Visual selection mode active inside keyboard-only Vim transcript copy mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VimVisualKind {
    None,
    Char,
    Line,
}

/// Keyboard-only Vim-style transcript navigation, visual selection, yank, and link-open state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptCopyMode {
    pub cursor: SelectionPoint,
    pub visual: VimVisualKind,
    pub anchor: SelectionPoint,
}

impl TranscriptCopyMode {
    pub fn new(line: usize) -> Self {
        let pt = SelectionPoint { line, col: 0 };
        Self {
            cursor: pt,
            visual: VimVisualKind::None,
            anchor: pt,
        }
    }

    /// Computes the active [`TranscriptSelection`] when in visual char (`v`) or visual line (`V`) mode.
    pub fn selection(self) -> Option<TranscriptSelection> {
        match self.visual {
            VimVisualKind::None => None,
            VimVisualKind::Char => {
                let (start, end) = if self.anchor <= self.cursor {
                    (
                        self.anchor,
                        SelectionPoint {
                            line: self.cursor.line,
                            col: self.cursor.col.saturating_add(1),
                        },
                    )
                } else {
                    (
                        self.cursor,
                        SelectionPoint {
                            line: self.anchor.line,
                            col: self.anchor.col.saturating_add(1),
                        },
                    )
                };
                Some(TranscriptSelection {
                    anchor: start,
                    head: end,
                    dragging: false,
                    mode: SelectionMode::Char,
                })
            }
            VimVisualKind::Line => {
                let lo = self.anchor.line.min(self.cursor.line);
                let hi = self.anchor.line.max(self.cursor.line);
                let start = SelectionPoint { line: lo, col: 0 };
                let end = SelectionPoint {
                    line: hi,
                    col: usize::MAX,
                };
                Some(TranscriptSelection {
                    anchor: start,
                    head: end,
                    dragging: false,
                    mode: SelectionMode::Line(start, end),
                })
            }
        }
    }
}

/// Active mouse text selection in screen cell coordinates (used while a modal overlay is open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenSelection {
    pub anchor: (u16, u16),
    pub head: (u16, u16),
    pub dragging: bool,
}

impl ScreenSelection {
    /// Returns `((start_row, start_col), (end_row, end_col))` ordered in reading order.
    pub fn ordered_row_col(self) -> ((u16, u16), (u16, u16)) {
        let a = (self.anchor.1, self.anchor.0);
        let b = (self.head.1, self.head.0);
        if a <= b { (a, b) } else { (b, a) }
    }

    pub fn is_empty(self) -> bool {
        self.anchor == self.head
    }
}

/// Controls how completed tool-call cards appear in the transcript (`/tools [all|errors|none|zen]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolVisibility {
    #[default]
    ShowAll,
    HideSuccessful,
    HideAll,
    Zen,
}

impl ToolVisibility {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "show" | "show-all" => Some(Self::ShowAll),
            "errors" | "hide-ok" | "hide-successful" | "failures" => Some(Self::HideSuccessful),
            "none" | "hide" | "hide-all" => Some(Self::HideAll),
            "zen" => Some(Self::Zen),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ShowAll => "all",
            Self::HideSuccessful => "errors only",
            Self::HideAll => "hidden",
            Self::Zen => "zen",
        }
    }
}

/// How much tool activity the transcript shows (`transcript_verbosity`, `/tools grouped|normal|verbose`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptVerbosity {
    /// Consecutive tool calls (and interleaved reasoning) within a turn collapse into one
    /// expandable activity row; failures stay individually visible.
    #[default]
    Grouped,
    /// One compact card per tool call.
    Normal,
    /// Fully expanded tool cards (`expand_tools = true`).
    Verbose,
}

impl TranscriptVerbosity {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "grouped" | "group" | "activity" | "quiet" => Some(Self::Grouped),
            "normal" | "cards" | "compact" => Some(Self::Normal),
            "verbose" | "expanded" | "full" => Some(Self::Verbose),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Grouped => "grouped",
            Self::Normal => "normal",
            Self::Verbose => "verbose",
        }
    }

    /// Resolves the configured verbosity, honouring legacy `expand_tools = true` when
    /// `transcript_verbosity` is unset or unrecognised.
    pub fn from_config(verbosity: Option<&str>, expand_tools: Option<bool>) -> Self {
        verbosity
            .and_then(Self::parse)
            .unwrap_or(if expand_tools == Some(true) {
                Self::Verbose
            } else {
                Self::default()
            })
    }
}

/// Clickable action associated with a rendered transcript screen row.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum TranscriptRowAction {
    /// Click on a folded-turn summary banner toggles that turn's fold state.
    ToggleTurnFold(usize),
    /// Click on a tool result row (including items inside stacked read-only groups) toggles
    /// individual expansion for that specific tool call ID.
    ToggleToolExpand(String),
    /// Click on a grouped tool-activity row toggles expansion of the group starting at this
    /// message index.
    ToggleActivityGroup(usize),
}

/// CLI flag overrides preserved so accepting workspace trust mid-session does not clobber explicit CLI flags.
#[derive(Clone, Default)]
pub struct CliConfigOverrides {
    pub profile: Option<String>,
    pub provider: Option<String>,
    pub url: Option<String>,
    pub wire: Option<entropy::WireProtocol>,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub headers: std::collections::BTreeMap<String, String>,
    pub model: Option<String>,
    pub context: Option<u64>,
    pub think: Option<ReasoningEffort>,
    pub reasoning_summary: Option<entropy::ReasoningSummary>,
    pub verbosity: Option<entropy::TextVerbosity>,
    pub stream_idle_timeout_secs: Option<u64>,
    pub approvals: Option<ApprovalPolicy>,
    pub approvals_reviewer: Option<entropy::ApprovalsReviewer>,
    pub sandbox: Option<SandboxMode>,
    pub check: Option<String>,
    pub web_fetch: bool,
    pub web_search: bool,
    pub persistent_shell: bool,
    pub persistent: bool,
    pub accessible: bool,
    pub ssh_target: Option<entropy::SshTarget>,
    pub minimal_context: bool,
    pub toolset: Option<entropy::ToolSet>,
    pub auto_load_skills: bool,
    pub edit_mode: Option<entropy::EditMode>,
    pub image_max_dimension: Option<u32>,
    pub no_image_resize: bool,
    /// `--max-cost <USD>` session spending cap override (`0` disables).
    pub max_cost_usd: Option<f64>,
}

impl CliConfigOverrides {
    /// Builds a [`ConnectionSpec`] from `config` with all explicit CLI endpoint/auth/header
    /// overrides applied uniformly (used at startup, `/trust`, and `/cd`).
    pub fn connection_spec(&self, config: &EntropyConfig) -> ConnectionSpec {
        let has_explicit_api_key = self
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty());
        ConnectionSpec::from_cli_and_config(
            config,
            self.profile.clone(),
            self.provider.clone(),
            self.url.clone(),
            self.api_key.clone(),
            self.model.clone(),
            self.context,
            self.think,
        )
        .with_wire_override(self.wire)
        .with_reasoning_summary_override(self.reasoning_summary)
        .with_api_key_env_override(self.api_key_env.clone(), has_explicit_api_key)
        .with_header_overrides(self.headers.clone())
        .with_stream_idle_timeout_override(self.stream_idle_timeout_secs)
    }

    /// Applies every CLI flag override uniformly onto a freshly loaded/merged [`EntropyConfig`]
    /// so startup, `/trust`, `/cd`, `/config edit`, and ACP secondary-`cwd` sessions stay in lockstep.
    pub fn apply(&self, cfg: &mut EntropyConfig) {
        if let Some(usd) = self.max_cost_usd {
            cfg.budget.session_usd = Some(usd);
        }
        if let Some(reviewer) = self.approvals_reviewer {
            cfg.approvals_reviewer = Some(reviewer);
        }
        if let Some(check) = &self.check {
            cfg.post_edit_check = Some(check.clone());
        }
        if let Some(rs) = self.reasoning_summary {
            cfg.reasoning_summary = Some(rs);
            for prof in cfg.profiles.values_mut() {
                prof.reasoning_summary = Some(rs);
            }
        }
        if let Some(v) = self.verbosity {
            cfg.verbosity = Some(v);
            for prof in cfg.profiles.values_mut() {
                prof.verbosity = Some(v);
            }
        }
        if self.web_fetch {
            cfg.web_fetch = Some(true);
        }
        if self.web_search {
            cfg.web_search.enabled = Some(true);
        }
        if self.persistent_shell {
            cfg.persistent_shell = Some(true);
        }
        if self.minimal_context {
            cfg.minimal_context = Some(true);
            cfg.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal).to_config();
            for prof in cfg.profiles.values_mut() {
                prof.minimal_context = None;
                prof.toolset = entropy::ToolSetConfig::default();
            }
            cfg.model_tools.clear();
        } else if let Some(ts) = self.toolset {
            cfg.toolset = ts.to_config();
            cfg.minimal_context = ts.is_bash_only().then_some(true);
            for prof in cfg.profiles.values_mut() {
                prof.minimal_context = None;
                prof.toolset = entropy::ToolSetConfig::default();
            }
            cfg.model_tools.clear();
        }
        if self.auto_load_skills {
            cfg.auto_load_skills = Some(true);
        }
        if let Some(edit_mode) = self.edit_mode {
            cfg.edit_mode = Some(edit_mode);
        }
        if self.no_image_resize {
            cfg.image_auto_resize = Some(false);
        } else if let Some(max_dim) = self.image_max_dimension {
            cfg.image_max_dimension = Some(max_dim);
            if max_dim > 0 {
                cfg.image_auto_resize = Some(true);
            }
        }
        if let Some(timeout) = self.stream_idle_timeout_secs {
            cfg.stream_idle_timeout_secs = Some(timeout);
        }
    }
}

impl std::fmt::Debug for CliConfigOverrides {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_keys: Vec<&String> = self.headers.keys().collect();
        f.debug_struct("CliConfigOverrides")
            .field("profile", &self.profile)
            .field("provider", &self.provider)
            .field("url", &self.url)
            .field("wire", &self.wire)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("api_key_env", &self.api_key_env)
            .field("header_keys", &header_keys)
            .field("model", &self.model)
            .field("context", &self.context)
            .field("think", &self.think)
            .field("stream_idle_timeout_secs", &self.stream_idle_timeout_secs)
            .field("approvals", &self.approvals)
            .field("sandbox", &self.sandbox)
            .field("check", &self.check)
            .field("web_fetch", &self.web_fetch)
            .field("web_search", &self.web_search)
            .field("persistent_shell", &self.persistent_shell)
            .field("minimal_context", &self.minimal_context)
            .field("toolset", &self.toolset)
            .field("edit_mode", &self.edit_mode)
            .field("image_max_dimension", &self.image_max_dimension)
            .field("no_image_resize", &self.no_image_resize)
            .finish()
    }
}

/// Untrusted `.entropy/config.toml` metadata held while awaiting explicit user trust in TUI.
#[derive(Debug, Clone)]
pub struct PendingWorkspaceTrust {
    pub config_path: PathBuf,
    pub config_sha256: String,
    pub sensitive_items: Vec<String>,
    pub changed_since_trusted: bool,
    pub global_config: EntropyConfig,
    pub project_config: EntropyConfig,
    pub cli_overrides: CliConfigOverrides,
}

/// Internal events fed from background harness tasks into the TUI loop.
#[derive(Debug)]
pub enum TuiEvent {
    Harness {
        turn_id: u64,
        event: HarnessEvent,
    },
    Subagent(SubagentEvent),
    ModelsLoaded {
        seq: u64,
        chat_id: Option<String>,
        result: Result<Vec<ModelInfo>, String>,
    },
    ExternalToolsLoaded {
        spec: entropy::ExternalHarnessSpec,
        tools: Vec<crate::harness::ExternalToolInfo>,
        notify: bool,
    },
    EndpointProbed {
        seq: u64,
        result: Result<(Vec<String>, Option<u64>), String>,
    },
    Connected {
        seq: u64,
        chat_id: Option<String>,
        connection: Box<Connection>,
    },
    SkillsLoaded {
        seq: u64,
        skills: Vec<Skill>,
    },
    GitUpdated {
        seq: u64,
        summary: Option<GitSummary>,
        changed_files: Vec<String>,
    },
    CommitDraftReady {
        seq: u64,
        chat_id: String,
        message: String,
        stage_all: bool,
    },
    GitActionFinished {
        seq: u64,
        message: String,
        is_error: bool,
    },
    /// Background `/commit split` working-tree snapshot finished.
    CommitSplitSnapshotted {
        seq: u64,
        chat_id: String,
        root: PathBuf,
        focus: Option<String>,
        result: Result<Box<entropy::git::WorkingTreeSnapshot>, String>,
    },
    /// Background `/commit split` verification finished (routed to `chat_id`'s thread).
    CommitSplitVerified {
        chat_id: String,
        message: String,
        is_error: bool,
    },
    PatchApplied {
        workspace_seq: u64,
        chat_id: String,
        subagent_id: String,
        result: Result<String, String>,
    },
    DiffLoaded {
        seq: u64,
        title: String,
        result: Result<String, String>,
    },
    ShellFinished {
        seq: u64,
        command: String,
        output: String,
        is_error: bool,
    },
    FilesIndexed {
        seq: u64,
        files: Vec<String>,
    },
    SearchResults {
        seq: u64,
        query: String,
        hits: Vec<ChatSearchHit>,
    },
    McpReady {
        seq: u64,
        manager: Arc<McpManager>,
        timed_out_statuses: Option<Vec<McpServerStatus>>,
    },
    McpAuthSucceeded {
        seq: u64,
    },
    McpPromptResolved {
        seq: u64,
        chat_id: String,
        label: String,
        result: Result<String, String>,
    },
    SideChatFinished {
        chat_id: String,
        workspace_seq: u64,
        question: String,
        result: Result<String, String>,
    },
    Notice {
        message: String,
        is_error: bool,
    },
    CacheWarmed {
        seq: u64,
        chat_id: String,
        model: String,
        completions_url: String,
        result: Result<Option<TokenUsage>, String>,
    },
    LearnMemoryFinished {
        seq: u64,
        result: Result<entropy::LearnMemoryResult, String>,
    },
    /// AI-suggested session title for `/rename` (no argument), drafted into the composer.
    ChatTitleSuggested {
        chat_id: String,
        result: Result<String, String>,
    },
    SkillImportFinished {
        seq: u64,
        result: entropy::SkillImportRunOutcome,
    },
    UpdateCheckFinished {
        result: Result<entropy::UpdateCheckResult, String>,
        silent: bool,
    },
    UpdateProgress(entropy::UpdateProgress),
    UpdateInstallFinished {
        result: Result<entropy::UpdateOutcome, String>,
    },
    CompactFinished {
        seq: u64,
        chat_id: String,
        result: Result<Option<String>, String>,
    },
    ExternalCompactFinished {
        seq: u64,
        chat_id: String,
        result: Result<String, String>,
    },
    HandoffFinished {
        seq: u64,
        source_chat_id: String,
        result: Result<Box<entropy::HandoffResult>, String>,
    },
    ReviewFinished {
        chat_id: String,
        label: String,
        result: Result<String, String>,
    },
    OracleFinished {
        chat_id: String,
        question: String,
        model_label: String,
        result: Result<String, String>,
    },
    CustomAgentFinished {
        chat_id: String,
        agent_name: String,
        task: String,
        result: Result<String, String>,
    },
    ClipboardImageLoaded {
        result: Result<ImageAttachment, String>,
    },
    DroppedImageLoaded {
        pasted: String,
        image: Option<ImageAttachment>,
    },
    DeltaAvailable {
        coalescer: Arc<DeltaCoalescer>,
        barrier_gen: u64,
    },
    ApprovalPending {
        turn_id: u64,
        chat: String,
        call: String,
        name: String,
        arguments: String,
    },
    ApprovalDiffReady {
        turn_id: u64,
        chat: String,
        call: String,
        diff_preview: Vec<String>,
    },
    WorktreesLoaded {
        seq: u64,
        worktrees: Vec<WorktreeSessionEntry>,
    },
    StatsLoaded {
        summary: Box<entropy::UsageStatsSummary>,
    },
    TurnFinished {
        project_id: String,
        chat_id: String,
        turn_id: u64,
        error: Option<String>,
        checkpoint: Option<TurnCheckpoint>,
        /// Updated in-memory `Chat` returned by the turn task so the TUI event loop does not need
        /// to synchronously re-read and deserialize the full chat JSON from disk on turn completion.
        chat: Option<Box<Chat>>,
    },
}

/// Pre-split snapshot for an in-flight `/commit split` agent turn, verified when that turn ends.
#[derive(Debug, Clone)]
pub struct CommitSplitPending {
    pub chat_id: String,
    pub turn_id: u64,
    pub workspace_seq: u64,
    pub root: PathBuf,
    pub snapshot: entropy::git::WorkingTreeSnapshot,
}

/// `/commit split` snapshot taken in the background, waiting for the main loop to launch the
/// split turn in `chat_id`.
#[derive(Debug, Clone)]
pub struct CommitSplitLaunch {
    pub chat_id: String,
    pub root: PathBuf,
    pub focus: Option<String>,
    pub snapshot: entropy::git::WorkingTreeSnapshot,
}

/// Outcome returned by [`super::AppState::apply_event_with_outcome`] so the event loop only reacts
/// to events that were actually accepted for their target thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyEventOutcome {
    /// `true` when an accepted `TuiEvent::TurnFinished` completed a turn whose tool calls may have
    /// mutated workspace files (matching both `project_id` and `turn_id`).
    pub accepted_turn_mutated_files: bool,
}

/// Coalesces rapid cumulative `HarnessEvent::Delta` snapshots into a single shared slot so at
/// most one `TuiEvent::DeltaAvailable` sits in the unbounded channel per step.
#[derive(Debug, Default)]
pub struct DeltaCoalescer {
    inner: Mutex<DeltaCoalescerState>,
    notified: AtomicBool,
}

#[derive(Debug, Default)]
struct DeltaCoalescerState {
    barrier_gen: u64,
    latest: Option<(u64, String, String, String)>,
}

impl DeltaCoalescer {
    /// Stores the latest cumulative delta and returns `Some(gen)` if the caller should send a
    /// wakeup `TuiEvent::DeltaAvailable` (or `None` if one is already pending in the channel).
    pub fn push(
        &self,
        turn_id: u64,
        chat: String,
        content: String,
        reasoning: String,
    ) -> Option<u64> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.latest = Some((turn_id, chat, content, reasoning));
        let barrier_gen = guard.barrier_gen;
        if !self.notified.swap(true, Ordering::AcqRel) {
            Some(barrier_gen)
        } else {
            None
        }
    }

    /// Advances the barrier generation and drops any unconsumed delta before a finalized `Message`
    /// or `State { busy: false }` event so stale wakeups never steal deltas from a later step.
    pub fn on_barrier(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.barrier_gen = guard.barrier_gen.wrapping_add(1);
        guard.latest = None;
        self.notified.store(false, Ordering::Release);
    }

    /// Drains the latest coalesced delta if `expected_gen` still matches the active step barrier.
    pub fn take(&self, expected_gen: u64) -> Option<(u64, String, String, String)> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.barrier_gen != expected_gen {
            return None;
        }
        self.notified.store(false, Ordering::Release);
        guard.latest.take()
    }
}

/// Bridges `entropy::EventSink` into the TUI's `mpsc::UnboundedSender<TuiEvent>`, coalescing
/// cumulative `Delta` updates and offloading blocking approval diff previews off the UI thread.
pub struct TuiEventSink {
    pub tx: mpsc::UnboundedSender<TuiEvent>,
    pub turn_id: u64,
    pub workspace_root: PathBuf,
    pub path_rules: entropy::PathBoundaryRules,
    pub coalescer: Arc<DeltaCoalescer>,
}

impl TuiEventSink {
    pub fn new(tx: mpsc::UnboundedSender<TuiEvent>, turn_id: u64, workspace_root: PathBuf) -> Self {
        Self {
            tx,
            turn_id,
            workspace_root,
            path_rules: entropy::PathBoundaryRules::default(),
            coalescer: Arc::new(DeltaCoalescer::default()),
        }
    }

    pub fn with_path_rules(mut self, path_rules: entropy::PathBoundaryRules) -> Self {
        self.path_rules = path_rules;
        self
    }
}

impl EventSink for TuiEventSink {
    fn emit(&self, event: HarnessEvent) {
        match event {
            HarnessEvent::Delta {
                chat,
                content,
                reasoning,
            } => {
                if let Some(barrier_gen) =
                    self.coalescer.push(self.turn_id, chat, content, reasoning)
                {
                    let _ = self.tx.send(TuiEvent::DeltaAvailable {
                        coalescer: Arc::clone(&self.coalescer),
                        barrier_gen,
                    });
                }
            }
            HarnessEvent::Approval {
                chat,
                call,
                name,
                arguments,
            } => {
                let needs_diff = name == "edit" || name == "write";
                let _ = self.tx.send(TuiEvent::ApprovalPending {
                    turn_id: self.turn_id,
                    chat: chat.clone(),
                    call: call.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                });
                if needs_diff {
                    let root = self.workspace_root.clone();
                    let rules = self.path_rules.clone();
                    let tx = self.tx.clone();
                    let turn_id = self.turn_id;
                    if let Ok(handle) = tokio::runtime::Handle::try_current() {
                        handle.spawn_blocking(move || {
                            let diff_preview = compute_approval_diff_preview_with_rules(
                                &root,
                                &name,
                                &arguments,
                                Some(&rules),
                            );
                            if !diff_preview.is_empty() {
                                let _ = tx.send(TuiEvent::ApprovalDiffReady {
                                    turn_id,
                                    chat,
                                    call,
                                    diff_preview,
                                });
                            }
                        });
                    } else {
                        let diff_preview = compute_approval_diff_preview_with_rules(
                            &root,
                            &name,
                            &arguments,
                            Some(&rules),
                        );
                        if !diff_preview.is_empty() {
                            let _ = tx.send(TuiEvent::ApprovalDiffReady {
                                turn_id,
                                chat,
                                call,
                                diff_preview,
                            });
                        }
                    }
                }
            }
            other => {
                if matches!(
                    &other,
                    HarnessEvent::Message { .. } | HarnessEvent::State { busy: false, .. }
                ) {
                    self.coalescer.on_barrier();
                }
                let _ = self.tx.send(TuiEvent::Harness {
                    turn_id: self.turn_id,
                    event: other,
                });
            }
        }
    }
}

/// Bridges `entropy::SubagentObserver` into the TUI's `mpsc::UnboundedSender<TuiEvent>`.
pub struct TuiSubagentObserver {
    pub tx: mpsc::UnboundedSender<TuiEvent>,
}

impl SubagentObserver for TuiSubagentObserver {
    fn on_event(&self, event: SubagentEvent) {
        let _ = self.tx.send(TuiEvent::Subagent(event));
    }
}

/// A tool approval currently waiting for the user's `[y] / [n] / [a]` keypress.
#[derive(Debug, Clone, Default)]
pub struct PendingApproval {
    pub chat: String,
    pub call: String,
    pub name: String,
    pub arguments: String,
    /// Optional compact unified diff preview lines shown before approving `edit` / `write` calls.
    pub diff_preview: Vec<String>,
    /// Lazily cached `summarize_tool_args(&self.name, &self.arguments)` so 80ms spinner ticks
    /// never re-parse large JSON payloads per frame.
    pub summary_cache: std::sync::OnceLock<String>,
    /// Lazily cached `suggested_prefix()` so approval-bar layout & drawing never re-parse JSON.
    pub suggested_prefix_cache: std::sync::OnceLock<Option<String>>,
}

impl PendingApproval {
    pub fn new(
        chat: String,
        call: String,
        name: String,
        arguments: String,
        diff_preview: Vec<String>,
    ) -> Self {
        Self {
            chat,
            call,
            name,
            arguments,
            diff_preview,
            summary_cache: std::sync::OnceLock::new(),
            suggested_prefix_cache: std::sync::OnceLock::new(),
        }
    }

    /// Returns `true` when this prompt is a one-shot *"Retry outside sandbox"* approval.
    pub fn is_sandbox_retry(&self) -> bool {
        self.name == entropy::SANDBOX_RETRY_TOOL_NAME
    }

    /// Returns the cached compact argument summary for rendering in the approval bar.
    pub fn summary(&self) -> &str {
        self.summary_cache.get_or_init(|| {
            crate::ui::format::summarize_tool_args_for_approval(&self.name, &self.arguments)
        })
    }

    /// Returns a clean session-allow target for `[p]`: a command prefix (e.g. `"cargo fmt"`)
    /// for simple `bash` calls, or the scoped tool key (`session_tool_approval_key`) for non-bash tools.
    pub fn suggested_prefix(&self) -> Option<String> {
        self.suggested_prefix_cached().map(str::to_string)
    }

    /// Borrowed cached variant of [`Self::suggested_prefix`] for per-frame rendering.
    pub fn suggested_prefix_cached(&self) -> Option<&str> {
        self.suggested_prefix_cache
            .get_or_init(|| {
                if self.is_sandbox_retry() {
                    // Unsandboxed retries are strictly one-shot and never inherit or create
                    // session/persistent prefix allow rules.
                    return None;
                }
                if self.name == "bash" {
                    let cmd = entropy::extract_bash_command(&self.arguments);
                    entropy::suggest_command_prefix(&cmd)
                } else {
                    let key = entropy::session_tool_approval_key(&self.name, &self.arguments);
                    (!key.is_empty()).then_some(key)
                }
            })
            .as_deref()
    }
}

/// Safely computes a bounded unified diff for a pending `edit` or `write` tool call, failing
/// closed if the target path escapes the canonical workspace root or exceeds 2 MiB.
fn compute_edit_or_write_diff(
    workspace_root: &Path,
    name: &str,
    arguments: &str,
    context_lines: usize,
    fallback_context_lines: usize,
    max_diff_lines: usize,
    path_rules: Option<&entropy::PathBoundaryRules>,
) -> Option<(String, String)> {
    let val = serde_json::from_str::<Value>(arguments).ok()?;
    let preview = entropy::preview_edit_or_write_with_rules(
        workspace_root,
        name,
        &val,
        entropy::MAX_PREVIEW_FILE_BYTES,
        None,
        path_rules,
    )?;
    let diff = match preview.applied_diff {
        Some(diff) => diff,
        None => {
            let ctx = if preview.is_fallback {
                fallback_context_lines
            } else {
                context_lines
            };
            entropy::unified_diff(
                &preview.rel_path,
                preview.old_text.as_deref().unwrap_or(""),
                &preview.new_text,
                ctx,
                max_diff_lines,
            )
        }
    };
    Some((preview.rel_path, diff))
}

/// Computes a bounded unified-diff preview for pending `edit` or `write` tool approvals.
#[cfg_attr(not(test), allow(dead_code))]
pub fn compute_approval_diff_preview(
    workspace_root: &std::path::Path,
    name: &str,
    arguments: &str,
) -> Vec<String> {
    compute_approval_diff_preview_with_rules(workspace_root, name, arguments, None)
}

/// Variant of [`compute_approval_diff_preview`] enforcing workspace [`entropy::PathBoundaryRules`].
pub fn compute_approval_diff_preview_with_rules(
    workspace_root: &std::path::Path,
    name: &str,
    arguments: &str,
    path_rules: Option<&entropy::PathBoundaryRules>,
) -> Vec<String> {
    const MAX_PREVIEW_LINES: usize = 12;
    let Some((_, diff)) =
        compute_edit_or_write_diff(workspace_root, name, arguments, 2, 1, 40, path_rules)
    else {
        return Vec::new();
    };
    let mut lines: Vec<String> = diff
        .lines()
        .filter(|l| !l.starts_with("--- ") && !l.starts_with("+++ "))
        .map(str::to_string)
        .collect();
    if lines.len() > MAX_PREVIEW_LINES {
        let omitted = lines.len() - (MAX_PREVIEW_LINES - 1);
        lines.truncate(MAX_PREVIEW_LINES - 1);
        lines.push(format!("… +{omitted} more diff line(s)"));
    }
    lines
}

/// Computes the full untruncated command, arguments, or unified diff for `[v]` on the approval bar.
#[cfg(test)]
pub fn compute_approval_full_preview(
    workspace_root: &std::path::Path,
    name: &str,
    arguments: &str,
) -> (String, Vec<String>) {
    compute_approval_full_preview_with_rules(workspace_root, name, arguments, None)
}

/// Variant of `compute_approval_full_preview` enforcing workspace [`entropy::PathBoundaryRules`]
/// so hidden or write-protected file contents never leak into full `[v]` approval previews.
pub fn compute_approval_full_preview_with_rules(
    workspace_root: &std::path::Path,
    name: &str,
    arguments: &str,
    path_rules: Option<&entropy::PathBoundaryRules>,
) -> (String, Vec<String>) {
    const MAX_FULL_DIFF_LINES: usize = 800;
    if name == "bash" || name == entropy::SANDBOX_RETRY_TOOL_NAME {
        let cmd = entropy::extract_bash_command(arguments);
        let mut lines = Vec::new();
        if let Ok(val) = serde_json::from_str::<Value>(arguments) {
            if let Some(desc) = val["description"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                lines.push(format!("# description: {desc}"));
            }
            if let Some(cwd) = val["cwd"]
                .as_str()
                .or_else(|| val["workdir"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                lines.push(format!("# cwd: {cwd}"));
            }
            if val["background"].as_bool().unwrap_or(false) {
                lines.push("# background: true".to_string());
            }
            if let Some(bg) = val["bg"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                lines.push(format!("# bg: {bg}"));
            }
            if let Some(timeout) = val["timeout"].as_u64() {
                lines.push(format!("# timeout: {timeout}s"));
            } else if let Some(timeout_ms) = val["timeout_ms"].as_u64() {
                lines.push(format!("# timeout_ms: {timeout_ms}"));
            }
            if !lines.is_empty() {
                lines.push(String::new());
            }
        }
        if cmd.is_empty() {
            lines.push(arguments.to_string());
        } else {
            lines.extend(cmd.lines().map(str::to_string));
        }
        let title = if name == entropy::SANDBOX_RETRY_TOOL_NAME {
            "Approval preview: bash (outside sandbox)".into()
        } else {
            "Approval preview: bash".into()
        };
        return (title, lines);
    }
    if let Some((rel_path, diff)) = compute_edit_or_write_diff(
        workspace_root,
        name,
        arguments,
        3,
        3,
        MAX_FULL_DIFF_LINES,
        path_rules,
    ) && !diff.trim().is_empty()
    {
        return (
            format!("Approval diff: {name} {rel_path}"),
            diff.lines().map(str::to_string).collect(),
        );
    }
    let formatted = serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| arguments.to_string());
    (
        format!("Approval arguments: {name}"),
        formatted.lines().map(str::to_string).collect(),
    )
}

/// One tool step executed inside a read-only sub-agent.
#[derive(Debug, Clone)]
pub struct SubagentStep {
    pub step_id: String,
    pub verb: String,
    pub subject: String,
    pub status: String,
    pub output: String,
}

impl SubagentStep {
    pub fn label(&self) -> String {
        if self.subject.is_empty() {
            self.verb.clone()
        } else {
            format!("{} {}", self.verb, self.subject)
        }
    }
}

/// High-level activity of the **main** Entropy agent while a turn is running, used to distinguish
/// whether the main agent is actively working, running a tool, awaiting approval, or simply
/// waiting on one or more delegated sub-agents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MainAgentActivity {
    /// Explicit harness busy label (e.g. `"compacting…"`).
    Custom(String),
    /// Main agent is paused waiting for the user to approve `tool_name`.
    WaitingApproval(String),
    /// Main agent is streaming visible assistant text.
    Writing,
    /// Main agent is streaming reasoning / thinking tokens.
    Thinking,
    /// Main agent is executing one or more non-subagent tools (`bash`, `edit`, `read`, etc.).
    RunningTool {
        label: String,
        running_subagents: usize,
    },
    /// Main agent is awaiting completion of delegated sub-agent(s).
    WaitingOnSubagents {
        count: usize,
        single_role: Option<String>,
    },
    /// Main agent is waiting on the LLM (prompt processing / first token).
    Working { running_subagents: usize },
}

impl MainAgentActivity {
    /// Short single-line status label suitable for the top header bar.
    pub fn header_label(&self) -> Option<String> {
        match self {
            Self::Custom(s) => Some(s.clone()),
            Self::WaitingApproval(tool) => Some(format!("awaiting approval ({tool})")),
            Self::Writing => Some("writing".into()),
            Self::Thinking => Some("thinking".into()),
            Self::RunningTool {
                label,
                running_subagents,
            } => {
                if *running_subagents > 0 {
                    Some(format!(
                        "{label} · {running_subagents} sub-agent{}",
                        if *running_subagents == 1 { "" } else { "s" }
                    ))
                } else {
                    Some(label.clone())
                }
            }
            Self::WaitingOnSubagents { count, .. } => Some(format!(
                "waiting on {count} sub-agent{}",
                if *count == 1 { "" } else { "s" }
            )),
            Self::Working { running_subagents } => {
                if *running_subagents > 0 {
                    Some(format!(
                        "working · {running_subagents} sub-agent{}",
                        if *running_subagents == 1 { "" } else { "s" }
                    ))
                } else {
                    None
                }
            }
        }
    }

    /// Descriptive status line for the live main-agent block in the transcript.
    pub fn transcript_label(&self) -> Option<String> {
        match self {
            Self::Custom(s) => Some(s.clone()),
            Self::WaitingApproval(tool) => Some(format!("waiting for your approval ({tool})…")),
            Self::Writing | Self::Thinking => None,
            Self::RunningTool {
                label,
                running_subagents,
            } => {
                if *running_subagents > 0 {
                    Some(format!(
                        "{label} ({running_subagents} sub-agent{} also running)…",
                        if *running_subagents == 1 { "" } else { "s" }
                    ))
                } else {
                    Some(format!("{label}…"))
                }
            }
            Self::WaitingOnSubagents { count, single_role } => {
                if *count == 1
                    && let Some(role) = single_role.as_deref()
                    && !role.is_empty()
                {
                    Some(format!("waiting on sub-agent ({role})…"))
                } else {
                    Some(format!(
                        "waiting on {count} sub-agent{}…",
                        if *count == 1 { "" } else { "s" }
                    ))
                }
            }
            Self::Working { running_subagents } => {
                if *running_subagents > 0 {
                    Some(format!(
                        "working ({running_subagents} sub-agent{} running)…",
                        if *running_subagents == 1 { "" } else { "s" }
                    ))
                } else {
                    None
                }
            }
        }
    }
}

/// Live or persisted state of a read-only sub-agent associated with the current chat.
#[derive(Debug, Clone, Default)]
pub struct ActiveSubagent {
    #[allow(dead_code)]
    pub id: String,
    pub child_chat_id: Option<String>,
    pub role: String,
    pub title: String,
    pub prompt: String,
    pub model: String,
    pub status: String,
    pub started_at: Option<Instant>,
    pub elapsed_ms: u64,
    pub tokens: u64,
    pub last_usage: TokenUsage,
    /// Sub-agent's own model context window limit (0 if unknown / legacy persisted chat).
    pub context_window: u64,
    /// Latest pre-flight estimated or server-reported context window fill for the active/last step.
    pub context_tokens: u64,
    /// True while `context_tokens` is a pre-flight estimate before server usage arrives.
    pub context_estimated: bool,
    /// Optional cumulative token budget configured for this sub-agent.
    pub max_tokens: Option<u64>,
    /// Maximum step budget configured for this sub-agent (0 if unknown).
    pub max_steps: usize,
    /// Current 1-based LLM turn number inside the sub-agent loop.
    pub turn: usize,
    /// Stage-1/emergency pruning epochs triggered inside this sub-agent.
    pub pruned_epochs: usize,
    pub steps: Vec<SubagentStep>,
    pub live_text: Option<String>,
    /// Incrementally maintained last non-empty sanitized line of `live_text` for O(1) sidebar rendering.
    pub live_text_preview: Option<String>,
    /// Monotonic generation bumped on every `LiveText`/completion/cancel/fail update so
    /// `AgentDetailCache` never freezes when `live_text` hits its 64 KiB rolling cap.
    pub live_text_gen: u64,
    pub live_thinking: Option<String>,
    /// Incrementally maintained last non-empty sanitized line of `live_thinking` for O(1) sidebar rendering.
    pub live_thinking_preview: Option<String>,
    pub live_thinking_gen: u64,
    /// Timestamp when the current LLM step started streaming output or reasoning tokens.
    pub live_stream_started_at: Option<Instant>,
    /// Total streamed content + reasoning chars observed in the current LLM step (for live est. tokens & tok/s).
    pub live_stream_chars: usize,
    pub result: Option<String>,
    pub patch_path: Option<PathBuf>,
    pub patch_exists: bool,
    pub patch_status: Option<String>,
}

impl ActiveSubagent {
    pub fn refresh_patch_exists(&mut self) {
        self.patch_exists = self.patch_path.as_ref().is_some_and(|p| p.is_file());
    }

    pub fn is_running(&self) -> bool {
        self.status == "running" || self.status == "synthesizing"
    }

    /// Returns `(used_tokens, context_window, is_estimated)` for this sub-agent's own context window.
    /// While streaming an active step, adds a live `~chars / 4` estimate of generated tokens on top
    /// of the pre-flight prompt estimate so the meter moves smoothly even during Step 0.
    pub fn effective_context_usage(&self) -> Option<(u64, u64, bool)> {
        if self.context_window == 0 {
            return None;
        }
        let live_extra = if self.is_running() && self.context_estimated {
            (self.live_stream_chars as u64) / 4
        } else {
            0
        };
        let used = self.context_tokens.saturating_add(live_extra);
        let estimated = self.context_estimated || live_extra > 0;
        Some((used, self.context_window, estimated))
    }

    /// Percentage (`0..=100`) of this sub-agent's own context window currently filled.
    pub fn context_percent(&self) -> Option<u8> {
        let (used, win, _) = self.effective_context_usage()?;
        if win == 0 {
            return None;
        }
        Some(((used.saturating_mul(100)) / win).min(100) as u8)
    }

    /// Approximate live streaming throughput in tokens/sec for the active step, if streaming.
    pub fn live_tok_per_sec(&self) -> Option<f64> {
        if !self.is_running() || self.live_stream_chars < 16 {
            return None;
        }
        let secs = self.live_stream_started_at?.elapsed().as_secs_f64();
        if secs < 0.2 {
            return None;
        }
        let est_tok = (self.live_stream_chars as f64) / 4.0;
        Some(est_tok / secs)
    }

    pub fn elapsed_ms_now(&self) -> u64 {
        if self.is_running()
            && let Some(started) = self.started_at
        {
            return started.elapsed().as_millis() as u64;
        }
        self.elapsed_ms
    }

    pub fn elapsed_display(&self) -> String {
        let ms = self.elapsed_ms_now();
        if ms < 1_000 {
            format!("{ms}ms")
        } else if ms < 60_000 {
            format!("{:.1}s", ms as f64 / 1_000.0)
        } else {
            let secs = ms / 1_000;
            format!("{}m{:02}s", secs / 60, secs % 60)
        }
    }
}

/// Interactive child-transcript inspection state inside `Overlay::Agents`.
#[derive(Debug, Clone)]
pub struct AgentDetailView {
    /// Stable sub-agent identifier (`subagent_order` entry) so eviction never shifts targets.
    pub id: String,
    pub scroll: usize,
    pub expanded_steps: HashSet<usize>,
    pub focused_step: usize,
    pub expand_all: bool,
}

impl AgentDetailView {
    pub fn resolve_index(&self, order: &[String]) -> Option<usize> {
        order.iter().position(|cid| cid == &self.id)
    }
}

/// Lifecycle state of a tracked foreground `bash` tool call in the current session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BashCommandStatus {
    Running,
    Done,
    Failed,
    Backgrounded,
    Cancelled,
}

/// A tracked foreground `bash` tool call for the docked Commands panel and `/commands` inspector.
#[derive(Debug, Clone)]
pub struct TrackedBashCommand {
    pub id: String,
    pub command: String,
    pub cwd: Option<String>,
    pub description: Option<String>,
    pub status: BashCommandStatus,
    pub started_at: Instant,
    pub elapsed_ms: u64,
    pub output: String,
    pub exit_summary: Option<String>,
    pub seq: u64,
}

impl TrackedBashCommand {
    pub fn elapsed_ms_now(&self) -> u64 {
        if self.status == BashCommandStatus::Running {
            self.started_at.elapsed().as_millis() as u64
        } else {
            self.elapsed_ms
        }
    }
}

/// Unified read-only view of either a foreground `bash` call or a managed background process,
/// rendered in the docked Commands panel, narrow-screen pill, and `Overlay::Commands` inspector.
#[derive(Debug, Clone)]
pub struct CommandViewItem {
    /// Stable identifier (`call_id` for foreground calls, `"bg:<bg_id>"` for background jobs).
    pub id: String,
    /// Managed background process ID (e.g. `"bg_1"`), when backed by `BackgroundProcessManager`.
    pub bg_id: Option<String>,
    pub command: String,
    pub cwd: Option<String>,
    pub description: Option<String>,
    pub status: BashCommandStatus,
    pub awaiting_approval: bool,
    pub elapsed_ms: u64,
    pub output: String,
    pub exit_summary: Option<String>,
    pub sort_seq: u64,
}

impl CommandViewItem {
    pub fn is_ongoing(&self) -> bool {
        self.status == BashCommandStatus::Running && !self.awaiting_approval
    }

    pub fn elapsed_display(&self) -> String {
        let ms = self.elapsed_ms;
        if ms < 1_000 {
            format!("{ms}ms")
        } else if ms < 60_000 {
            format!("{:.1}s", ms as f64 / 1_000.0)
        } else {
            let secs = ms / 1_000;
            format!("{}m{:02}s", secs / 60, secs % 60)
        }
    }

    pub fn label(&self) -> String {
        if let Some(bg) = &self.bg_id {
            bg.clone()
        } else {
            "bash".to_string()
        }
    }
}

/// Expanded inspection state inside `Overlay::Commands` showing the full command + live output.
#[derive(Debug, Clone)]
pub struct CommandDetailView {
    /// Stable `CommandViewItem::id` of the command being inspected.
    pub id: String,
    /// Scroll offset for the output (or unified) viewport when `!follow`.
    pub scroll: usize,
    /// When `true`, automatically pins the output viewport to the latest trailing lines.
    pub follow: bool,
    /// When `true`, renders the entire command and output together in one scrollable buffer
    /// (useful for very long multi-line scripts); when `false` (default), pins the full command
    /// at the top while streaming live output below.
    pub unified_scroll: bool,
    /// Whether `Esc` returns to the Commands list (`true`) or closes the overlay directly (`false`).
    pub return_to_list: bool,
}

/// One prior user turn selectable in the `Esc Esc` / `/rewind` overlay.
#[derive(Debug, Clone)]
pub struct RewindTurn {
    pub message_index: usize,
    pub turn_number: usize,
    pub prompt: String,
    pub has_checkpoint: bool,
    /// Already folded into the active summary checkpoint (or hidden behind `/clear`).
    pub compacted: bool,
}

/// Ephemeral status notice shown inline in the transcript (not persisted to `chat.messages`).
#[derive(Debug, Clone)]
pub struct NoticeEntry {
    /// Insert after this index in `chat.messages`.
    pub after_message: usize,
    pub is_error: bool,
    pub text: String,
}

/// A prompt submitted by the user before the backend connection finished initializing.
#[derive(Debug, Clone)]
pub struct QueuedPrompt {
    pub text: String,
    pub images: Vec<ImageAttachment>,
}

impl QueuedPrompt {
    /// `true` when there is nothing to send (blank text and no images).
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.images.is_empty()
    }
}

/// A mid-turn steer or follow-up shown in the queued strip while a turn is running.
#[derive(Debug, Clone)]
pub struct QueuedTurnItem {
    pub is_steer: bool,
    pub preview: String,
    /// Full follow-up payload (`None` for steers) so "send now" can withdraw queued follow-ups
    /// from the engine and re-send them merged into a single message.
    pub follow_up: Option<QueuedPrompt>,
}

impl QueuedTurnItem {
    pub fn steer(preview: String) -> Self {
        Self {
            is_steer: true,
            preview,
            follow_up: None,
        }
    }

    pub fn follow_up(preview: String, payload: QueuedPrompt) -> Self {
        Self {
            is_steer: false,
            preview,
            follow_up: Some(payload),
        }
    }
}

/// Removes the queued steer/follow-up that a just-injected user `message` corresponds to.
/// Follow-ups are only removed when their payload text matches, so engine-generated user nudges
/// never drop a still-queued follow-up (whose payload "send now" would otherwise lose).
pub(crate) fn pop_consumed_queued_item(items: &mut Vec<QueuedTurnItem>, message: &Value) {
    if items.is_empty() {
        return;
    }
    let text = match &message["content"] {
        Value::String(s) => s.as_str(),
        Value::Array(parts) => parts
            .iter()
            .find(|p| p["type"] == "text" && p.get("entropy_meta").is_none())
            .and_then(|p| p["text"].as_str())
            .unwrap_or(""),
        _ => "",
    };
    // A follow-up whose payload matches is consumed wherever it sits: a steer sent just before
    // the engine injected it may have been inserted ahead of it in the strip.
    if let Some(idx) = items
        .iter()
        .position(|item| item.follow_up.as_ref().is_some_and(|p| p.text == text))
    {
        items.remove(idx);
        return;
    }
    if items[0].follow_up.is_none() {
        items.remove(0);
    }
}

/// Joins prompt fragments (queued follow-ups first, then the live draft) into one message,
/// skipping blank parts. Returns `None` when nothing (no text, no images) is left.
///
/// Images are never dropped here: the merged prompt may carry more than
/// `MAX_IMAGES_PER_MESSAGE`; the send path keeps the overflow as composer attachments.
pub(crate) fn merge_queued_prompts(
    parts: impl IntoIterator<Item = QueuedPrompt>,
) -> Option<QueuedPrompt> {
    let mut merged = QueuedPrompt {
        text: String::new(),
        images: Vec::new(),
    };
    for part in parts {
        let text = part.text.trim();
        if !text.is_empty() {
            if !merged.text.is_empty() {
                merged.text.push_str("\n\n");
            }
            merged.text.push_str(text);
        }
        merged.images.extend(part.images);
    }
    (!merged.is_empty()).then_some(merged)
}

/// Explicit target kind for a `/provider` overlay entry so built-in auto-detect or presets
/// never collide with identically named user profiles (e.g. `[profiles.local]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderTarget {
    Profile(String),
    AddCustom,
    AutoLocal,
    Preset(&'static str),
    Harness(&'static str),
}

/// One selectable entry in the `/provider` switcher overlay (profiles, local servers, cloud APIs).
#[derive(Debug, Clone)]
pub struct ProviderOption {
    /// Display/filter identifier (e.g. `"local"`, `"openrouter"`, `"claude"`).
    pub target: String,
    /// Structured dispatch target (distinguishes user profiles from built-in presets/auto-detect).
    pub kind: ProviderTarget,
    /// Display name.
    pub label: String,
    /// Group badge: `"Profile"`, `"Local"`, or `"API"`.
    pub category: &'static str,
    /// Endpoint URL or configured model hint.
    pub detail: String,
    /// Auth / availability badge (e.g. `"✓ key set"`, `"set OPENAI_API_KEY"`, `"local"`).
    pub status: String,
    pub key_ready: bool,
    pub is_active: bool,
}

/// Modal prompt state inside `Overlay::Providers` when connecting to a cloud provider/profile
/// whose API key is not yet set in the environment or config.
#[derive(Clone)]
pub struct ProviderApiKeyPrompt {
    pub option: ProviderOption,
    pub env_var: Option<String>,
    pub input: String,
    /// When `true`, also persist the key to private global `~/.config/entropy/config.toml` (`0600`)
    /// after a successful connection; when `false`, use for this session only.
    pub save_to_global: bool,
    /// When `true`, show the entered key in plain text; otherwise mask with `•`.
    pub reveal: bool,
    pub error: Option<String>,
}

impl std::fmt::Debug for ProviderApiKeyPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderApiKeyPrompt")
            .field("option", &self.option.target)
            .field("env_var", &self.env_var)
            .field(
                "input",
                &if self.input.is_empty() { "" } else { "[REDACTED]" },
            )
            .field("save_to_global", &self.save_to_global)
            .field("reveal", &self.reveal)
            .field("error", &self.error)
            .finish()
    }
}

/// Tab shown inside `Overlay::Stats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatsTab {
    /// Accumulated totals, per-source breakdown and the usage graph.
    #[default]
    Overview,
    /// Per-model list + detail split pane.
    Models,
}

impl StatsTab {
    pub fn toggle(self) -> Self {
        match self {
            Self::Overview => Self::Models,
            Self::Models => Self::Overview,
        }
    }
}

/// Inline custom-rate editor opened inside `Overlay::Stats` when the user presses `c`.
#[derive(Debug, Clone)]
pub struct StatsCostPrompt {
    pub model: String,
    pub is_local: bool,
    pub input: String,
    pub error: Option<String>,
}

/// One active git worktree surfaced inside `/sessions` for quick cross-worktree jumping.
#[derive(Debug, Clone)]
pub struct WorktreeSessionEntry {
    pub path: PathBuf,
    pub branch: Option<String>,
    pub head_short: Option<String>,
    pub is_current: bool,
    pub session_count: usize,
    pub latest_session: Option<ChatSummary>,
}

/// Pending two-press confirmation target inside `Overlay::Threads`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThreadConfirmAction {
    Close(String),
    Archive(String),
    DeleteArchived(String),
}

/// Persistence destination when applying a toolset from `Overlay::Tools` / `Overlay::WebToolsConfirm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSaveTarget {
    SessionOnly,
    Global,
    Model,
    Profile,
}

/// Inline form for adding a new stdio or Streamable HTTP MCP server from `/mcp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpAddForm {
    pub name: String,
    /// `false` = local stdio (`command` + `args`), `true` = remote Streamable HTTP (`url`).
    pub is_http: bool,
    /// Endpoint URL (when `is_http`) or shell command line (when `!is_http`).
    pub target: String,
    /// Optional env var holding a bearer token (HTTP only, e.g. `GITHUB_TOKEN`).
    pub bearer_token_env: String,
    /// Active field: `0` = name, `1` = transport, `2` = target, `3` = bearer_token_env (HTTP only).
    pub field: usize,
    pub error: Option<String>,
}

impl McpAddForm {
    pub fn new() -> Self {
        Self {
            name: String::new(),
            is_http: true,
            target: String::new(),
            bearer_token_env: String::new(),
            field: 0,
            error: None,
        }
    }

    pub fn field_count(&self) -> usize {
        if self.is_http { 4 } else { 3 }
    }
}

/// Detailed view inside `Overlay::Mcp` inspecting one server's metadata, discovered tools
/// (with per-tool enable/disable checkboxes), resources, and prompts.
#[derive(Debug, Clone, Default)]
pub struct McpServerDetailView {
    pub server_name: String,
    /// Sub-tab inside the server detail view: `0` = Tools, `1` = Resources, `2` = Prompts.
    pub sub_tab: usize,
    /// Selected tool index within the filtered tool list on sub-tab `0`.
    pub selected_tool: usize,
    /// Scroll offset for Resources (`sub_tab == 1`) and Prompts (`sub_tab == 2`).
    pub scroll: usize,
    /// Live case-insensitive filter query for tools on sub-tab `0`.
    pub filter: String,
    /// `true` while typing into the tool filter bar (`/`).
    pub filtering: bool,
}

/// Interactive MCP management overlay state (opened by `/mcp`).
#[derive(Debug, Clone, Default)]
pub struct McpOverlayState {
    /// Draft enabled/disabled map (`server_name -> enabled`), initialized from `state.config.mcp`.
    pub draft_enabled: std::collections::BTreeMap<String, bool>,
    /// Draft `trust_readonly_hints` map (`server_name -> trusted`).
    pub draft_trust_ro: std::collections::BTreeMap<String, bool>,
    /// Draft per-server disabled tool names (`server_name -> set of remote_name`).
    pub draft_disabled_tools:
        std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
    /// Currently selected server index on Tab 0.
    pub selected: usize,
    /// Two-press confirmation target for removing a configured server (`x` / `Delete`).
    pub confirm_delete: Option<String>,
    /// Optional inline form for adding a new MCP server (`a`).
    pub add_form: Option<McpAddForm>,
    /// Optional drill-down detail view inspecting one server's tools, resources, and prompts.
    pub detail: Option<McpServerDetailView>,
    /// Active tab: `0` = MCP Servers, `1` = Custom Tools (`[[tools]]`).
    pub tab: usize,
}

/// Interactive modal overlays triggered by slash commands or hotkeys.
#[derive(Debug, Clone)]
pub enum Overlay {
    Sessions {
        items: Vec<ChatSummary>,
        filter: String,
        selected: usize,
        worktrees: Vec<WorktreeSessionEntry>,
        show_worktrees: bool,
    },
    Threads {
        selected: usize,
        /// `0` = Open threads, `1` = Archived threads.
        tab: usize,
        archived: Vec<ChatSummary>,
        confirm_action: Option<ThreadConfirmAction>,
    },
    Search {
        query: String,
        hits: Vec<ChatSearchHit>,
        selected: usize,
        searching: bool,
    },
    HistorySearch {
        query: String,
        selected: usize,
    },
    Models {
        items: Vec<ModelInfo>,
        filter: String,
        selected: usize,
        loading: bool,
        error: Option<String>,
    },
    Providers {
        items: Vec<ProviderOption>,
        filter: String,
        selected: usize,
        /// Inline API key entry dialog opened when selecting a provider/profile that lacks a key.
        api_key_prompt: Option<ProviderApiKeyPrompt>,
        /// Interactive form for creating or editing a custom local/remote API endpoint profile.
        endpoint_editor: Option<Box<crate::ui::CustomEndpointEditor>>,
        /// Two-press `Ctrl+D` confirmation target for deleting a saved profile.
        confirm_delete_profile: Option<String>,
    },
    Agents {
        selected: usize,
        detail: Option<AgentDetailView>,
    },
    Commands {
        selected: usize,
        detail: Option<CommandDetailView>,
    },
    Diff {
        id: u64,
        title: String,
        lines: Vec<String>,
        scroll: usize,
        split_pane: bool,
        return_to: Option<Box<Overlay>>,
    },
    Status {
        tab: usize,
        scroll: usize,
    },
    Context {
        breakdown: Box<ContextBreakdown>,
        scroll: usize,
    },
    Stats {
        summary: Box<entropy::UsageStatsSummary>,
        selected: usize,
        cost_prompt: Option<StatsCostPrompt>,
        tab: StatsTab,
        range: entropy::UsageRange,
    },
    Rewind {
        turns: Vec<RewindTurn>,
        selected: usize,
    },
    Skills {
        items: Vec<Skill>,
        selected: usize,
        /// When `Some(scroll)`, renders the selected skill's full Markdown instructions in a
        /// scrollable reader view so users can inspect it before activating.
        detail_scroll: Option<usize>,
    },
    Themes {
        selected: usize,
        original_theme: String,
        original_palette: crate::ui::Theme,
    },
    ThemeEditor(Box<crate::ui::ThemeEditorState>),
    Copy {
        items: Vec<CopyItem>,
        tab: CopyFilterTab,
        filter: String,
        selected: usize,
    },
    Mcp(McpOverlayState),
    Tools {
        draft: entropy::ToolSet,
        selected: usize,
        inspect: Option<ToolInspectState>,
        read_only: bool,
    },
    WebToolsConfirm {
        pending_toolset: entropy::ToolSet,
        save_target: ToolSaveTarget,
        offline_sandbox: bool,
    },
    TrustWorkspace,
    MinimalConfirm,
    Shortcuts {
        scroll: usize,
    },
    /// Fuzzy command palette (`Ctrl+P` / `/palette`).
    Palette(Box<super::CommandPaletteState>),
    /// Searchable `/settings` editor for common scalar settings.
    Settings(Box<super::SettingsOverlayState>),
    Entropy {
        anim_tick: usize,
        /// Remaining frames for one-shot playback (`None` loops infinitely in fullscreen mode).
        remaining: Option<usize>,
        fullscreen: bool,
        paused: bool,
    },
    Help,
}


/// Interactive state for a pending `ask_user` structured clarification card shown above the composer.
#[derive(Debug, Clone)]
pub struct PendingQuestionState {
    pub chat: String,
    pub request_id: String,
    pub questions: Vec<entropy::UserQuestionItem>,
    pub current_q: usize,
    pub option_cursor: usize,
    /// Per-question selected option indices (`0..options.len()`).
    pub selections: Vec<Vec<usize>>,
    /// Per-question optional custom freeform "Other…" text answer.
    pub custom_answers: Vec<String>,
    /// True while typing a custom freeform answer for `current_q`.
    pub editing_custom: bool,
}

impl PendingQuestionState {
    pub fn new(
        chat: String,
        request_id: String,
        questions: Vec<entropy::UserQuestionItem>,
    ) -> Self {
        let count = questions.len();
        Self {
            chat,
            request_id,
            questions,
            current_q: 0,
            option_cursor: 0,
            selections: vec![Vec::new(); count],
            custom_answers: vec![String::new(); count],
            editing_custom: false,
        }
    }

    pub fn active_question(&self) -> Option<&entropy::UserQuestionItem> {
        self.questions.get(self.current_q)
    }

    pub fn option_count_with_other(&self) -> usize {
        self.active_question().map_or(0, |q| q.options.len() + 1)
    }

    pub fn is_on_other(&self) -> bool {
        self.active_question()
            .is_some_and(|q| self.option_cursor >= q.options.len())
    }

    pub fn question_has_answer(&self, idx: usize) -> bool {
        self.selections.get(idx).is_some_and(|s| !s.is_empty())
            || self
                .custom_answers
                .get(idx)
                .is_some_and(|c| !c.trim().is_empty())
    }

    /// Serializes the user's selections and custom answers into the JSON receipt returned to the model.
    pub fn build_response_json(&self) -> String {
        let answers: Vec<entropy::UserQuestionAnswer> = self
            .questions
            .iter()
            .enumerate()
            .map(|(idx, q)| {
                let selected: Vec<String> = self
                    .selections
                    .get(idx)
                    .into_iter()
                    .flatten()
                    .filter_map(|&opt_idx| q.options.get(opt_idx).cloned())
                    .collect();
                let custom = self
                    .custom_answers
                    .get(idx)
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                entropy::UserQuestionAnswer {
                    question: q.question.clone(),
                    selected,
                    custom,
                }
            })
            .collect();
        serde_json::json!({ "answers": answers }).to_string()
    }
}

/// Capabilities enabled for the current workspace session.
#[derive(Debug, Clone, Copy)]
pub struct WorkspaceCapabilities {
    pub edits: bool,
    pub bash: bool,
    pub subagents: bool,
}

/// One autosuggest entry displayed above the composer when typing `/...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashSuggestion {
    /// Text inserted into the composer when completed with `Tab` (e.g. `"/compact"` or `"/approvals "`).
    pub insert: String,
    /// Primary label shown in the popup (e.g. `"/model"` or `"never"`).
    pub label: String,
    /// Optional argument hint shown dimmed next to the label (e.g. `"[id]"`).
    pub arg_hint: String,
    /// Short description shown on the right.
    pub description: String,
    /// Optional category tag (e.g. `"Skill · Project"`).
    pub badge: Option<String>,
    /// If true, pressing Enter fills `insert` into the composer instead of executing immediately
    /// (e.g. `/approvals ` so the user can pick a mode from sub-suggestions).
    pub needs_more_input: bool,
}


/// Action returned by `AppState::handle_slash_command` for the async runtime loop to execute.
#[derive(Debug)]
pub enum CommandAction {
    None,
    SendPrompt(String),
    ContinueTurn,
    RefreshModels,
    RefreshExternalTools,
    ProbeEndpoint {
        seq: u64,
        request: crate::ui::EndpointProbeRequest,
    },
    Connect(ConnectionSpec),
    ConnectAndMcpReconnect(ConnectionSpec),
    GitStatus,
    GitDiff {
        args: Vec<String>,
    },
    TurnDiff {
        index: usize,
    },
    LoadWorktrees,
    LoadStats,
    Review {
        args: String,
    },
    Oracle {
        question: String,
    },
    SideChat {
        question: String,
    },
    RunMcpPrompt {
        server: String,
        name: String,
        raw_args: String,
    },
    RunCustomAgent {
        agent: entropy::CustomAgent,
        task: String,
    },
    GitCommit {
        message: Option<String>,
        stage_all: Option<bool>,
    },
    GitPush,
    GitPr {
        title: Option<String>,
        draft: bool,
    },
    Compact {
        focus: Option<String>,
        /// Partial compaction: summarize only the turns before the user message at this index,
        /// keeping it and everything after verbatim (rewind picker `c` / `/compact before <N>`).
        before_index: Option<usize>,
    },
    Handoff {
        goal: String,
    },
    LearnMemory {
        focus: Option<String>,
    },
    /// `/commit split [--split <guidance>]`: snapshot the working tree, then run an agent turn
    /// that splits uncommitted changes into logical commits (verified afterwards).
    CommitSplit {
        focus: Option<String>,
    },
    /// `/rename` without a title: ask the `[classifier]` (or active) model for a suggestion.
    SuggestChatTitle,
    ImportSkills {
        options: entropy::SkillImportOptions,
    },
    McpAuth {
        server: String,
    },
    McpReconnect,
    ApplyWorkspaceTrust {
        reconnect_mcp: bool,
        connect: Option<ConnectionSpec>,
    },
    WorkspaceChanged {
        reconnect_mcp: bool,
        connect: Option<ConnectionSpec>,
    },
    SearchSessions {
        query: String,
    },
    CopyLastResponse,
    CopyText {
        label: String,
        text: String,
    },
    EditMemory,
    EditConfig,
    RefreshGit,
    CheckUpdate,
    PerformUpdate(entropy::UpdateOptions),
    Quit,
}
