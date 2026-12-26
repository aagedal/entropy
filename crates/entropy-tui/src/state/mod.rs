//! TUI application state, multi-line composer, overlays, and slash-command controller.

mod commands;
mod composer;
mod copy;
mod events;
mod tree;
#[cfg(test)]
mod tests;

pub use commands::ContextBreakdown;
pub use composer::Composer;
pub(crate) use composer::has_special_at_mentions;
pub use copy::{
    CopyFilterTab, CopyItem, CopyItemKind, default_copy_tab, filtered_copy_indices,
    filtered_copy_items,
};
#[cfg(test)]
pub use copy::extract_fenced_code_blocks;
pub use tree::{build_session_tree, filtered_models, filtered_providers};

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use entropy::{
    ApprovalPolicy, BUILTIN_PROVIDERS, Chat, ChatSearchHit, ChatStore, ChatSummary, EntropyConfig,
    EventSink, GitSummary, HarnessEvent, ImageAttachment, LspManager, MAX_IMAGES_PER_MESSAGE,
    McpManager, McpServerStatus, ModelInfo, ReasoningEffort, SandboxMode, SessionManager,
    SessionWorktreeInfo, Skill, SubagentEvent, SubagentObserver, TokenUsage, TurnCheckpoint,
    TurnMetrics, WireProtocol, WorkspaceTrustStatus, WorkspaceTrustStore, find_provider_preset,
    skills,
};
use ratatui::layout::Rect;
use ratatui::text::Line;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::connect::{Connection, ConnectionSpec};

/// Maximum number of per-turn file checkpoints kept in memory (matches persisted cap in `ChatStore`).
pub(crate) const MAX_PERSISTED_CHECKPOINTS: usize = 50;
/// Maximum byte length of tool output retained per sub-agent step in TUI memory.
pub(crate) const MAX_SUBAGENT_STEP_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum number of inline ephemeral notices retained in memory.
pub(crate) const MAX_NOTICES: usize = 500;
/// Upper bounds on cached rendered transcript messages/lines before far-offscreen messages are evicted.
pub(crate) const MAX_CACHED_TRANSCRIPT_MESSAGES: usize = 2_000;
pub(crate) const MAX_CACHED_TRANSCRIPT_LINES: usize = 100_000;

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

/// Cache key for `/status` Tab 1 context breakdown so redraw ticks stay O(1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusBreakdownKey {
    pub chat_id: String,
    pub message_count: usize,
    pub compaction_before: Option<usize>,
    pub prune_epoch: usize,
    pub usage_used: u64,
    pub context_window: u64,
    pub model: String,
    pub wire: entropy::WireProtocol,
    pub minimal_context: bool,
    pub capabilities_bash: bool,
    pub capabilities_edits: bool,
    pub plan_mode: bool,
    pub sandbox: SandboxMode,
    pub goal: Option<String>,
    pub mcp_tools: usize,
    pub skills_len: usize,
    pub web_fetch: Option<bool>,
    pub web_search_enabled: bool,
    pub custom_tools_len: usize,
    pub edit_mode: Option<entropy::EditMode>,
    pub workspace_trusted: bool,
    pub compaction_buffer: Option<String>,
    pub compaction_max_tokens: Option<u64>,
    pub clear_before: Option<usize>,
    pub auto_load_skills: bool,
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

/// Clickable action associated with a rendered transcript screen row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptRowAction {
    /// Click on a folded-turn summary banner toggles that turn's fold state.
    ToggleTurnFold(usize),
    /// Click on a tool result row (including items inside stacked read-only groups) toggles
    /// individual expansion for that specific tool call ID.
    ToggleToolExpand(String),
}

/// Layout parameters that determine how finalized transcript messages render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptLayoutKey {
    pub width: usize,
    pub show_thinking: bool,
    pub expand_tools: bool,
    pub tool_visibility: ToolVisibility,
    pub raw_mode: bool,
    pub compaction_before: Option<usize>,
    pub theme_gen: u64,
}

/// Incremental cache for live streaming assistant Markdown.
///
/// Finalized lines before the last `\n` (outside open GFM tables) are parsed and highlighted once
/// into `prefix_lines` along with fence/comment parser state; subsequent token appends only parse
/// the small active tail using `(content_gen, content_epoch, synced_bytes)` + a 32-byte tail check
/// without duplicating the full streaming buffer, and unchanged 80ms ticks hit in O(1).
#[derive(Debug, Default)]
pub struct StreamingRenderCache {
    pub content_gen: u64,
    pub content_epoch: u64,
    pub synced_bytes: usize,
    pub synced_tail: [u8; 32],
    pub synced_tail_len: u8,
    pub width: usize,
    pub theme_gen: u64,
    /// Byte offset in `content` up to which `prefix_lines` is finalized.
    pub prefix_bytes: usize,
    pub prefix_fence: Option<(char, usize)>,
    pub prefix_lang: crate::highlight::Lang,
    pub prefix_in_block_comment: bool,
    /// Pre-formatted assistant body lines for `content[..prefix_bytes]`.
    pub prefix_lines: Vec<Line<'static>>,
    /// Pre-formatted assistant body lines for `content[prefix_bytes..]`.
    pub tail_lines: Vec<Line<'static>>,
}

impl StreamingRenderCache {
    pub fn clear(&mut self) {
        self.content_gen = 0;
        self.content_epoch = 0;
        self.synced_bytes = 0;
        self.synced_tail = [0; 32];
        self.synced_tail_len = 0;
        self.width = 0;
        self.theme_gen = 0;
        self.prefix_bytes = 0;
        self.prefix_fence = None;
        self.prefix_lang = crate::highlight::Lang::Generic;
        self.prefix_in_block_comment = false;
        self.prefix_lines.clear();
        self.tail_lines.clear();
    }
}

/// Incremental cache for live streaming reasoning tokens (`<think>`), avoiding O(N) re-wrapping on
/// 80ms spinner ticks, O(N²) prefix scans, and duplicate full-string buffers.
#[derive(Debug, Default)]
pub struct StreamingThinkingCache {
    pub reasoning_gen: u64,
    pub reasoning_epoch: u64,
    pub synced_bytes: usize,
    pub synced_tail: [u8; 32],
    pub synced_tail_len: u8,
    pub width: usize,
    pub show_thinking: bool,
    pub theme_gen: u64,
    pub char_count: usize,
    /// Byte offset in `reasoning` up to which `prefix_lines` is finalized (on a `\n` boundary).
    pub prefix_bytes: usize,
    /// Pre-formatted expanded reasoning body lines for `reasoning[..prefix_bytes]`.
    pub prefix_lines: Vec<Line<'static>>,
    /// Pre-formatted expanded reasoning body lines for `reasoning[prefix_bytes..]`.
    pub tail_lines: Vec<Line<'static>>,
    /// Last non-empty sanitized line snippet for collapsed live display.
    pub preview_snippet: Option<String>,
}

impl StreamingThinkingCache {
    pub fn clear(&mut self) {
        self.reasoning_gen = 0;
        self.reasoning_epoch = 0;
        self.synced_bytes = 0;
        self.synced_tail = [0; 32];
        self.synced_tail_len = 0;
        self.width = 0;
        self.theme_gen = 0;
        self.char_count = 0;
        self.prefix_bytes = 0;
        self.prefix_lines.clear();
        self.tail_lines.clear();
        self.preview_snippet = None;
    }
}

/// Cached in-transcript `Ctrl+F` match line indices so scrolling and match navigation are O(1),
/// and streaming updates reuse per-message finalized matches instead of rescanning history.
#[derive(Debug, Default)]
pub struct TranscriptSearchCache {
    pub query_lower: String,
    pub total_lines: usize,
    pub layout_key: Option<TranscriptLayoutKey>,
    pub fold_state_gen: u64,
    pub message_count: usize,
    pub notice_count: usize,
    pub notices_gen: u64,
    pub streaming_content_len: usize,
    pub streaming_content_gen: u64,
    pub streaming_content_epoch: u64,
    pub streaming_reasoning_len: usize,
    pub streaming_reasoning_gen: u64,
    pub streaming_reasoning_epoch: u64,
    pub live_tool_bytes: usize,
    pub live_tool_output_gen: u64,
    pub match_lines: Vec<usize>,
    /// Per-finalized-message relative match line offsets under `(layout_key, query_lower)`.
    pub per_message_matches: Vec<Option<Vec<usize>>>,
    /// Per-rendered-notice-bucket relative match line offsets under `(layout_key, notices_gen, query_lower)`.
    pub per_notice_matches: Vec<Option<Vec<usize>>>,
    pub per_notice_gen: u64,
    pub per_notice_count: usize,
    /// Incremental streaming prefix match caches so `Ctrl+F` during fast streaming scans only
    /// newly committed prefix lines (`O(delta)`) instead of rescanning from line 0 every 50ms.
    pub streaming_content_prefix_epoch: u64,
    pub streaming_content_prefix_scanned: usize,
    pub streaming_content_prefix_matches: Vec<usize>,
    pub streaming_think_prefix_epoch: u64,
    pub streaming_think_prefix_scanned: usize,
    pub streaming_think_prefix_matches: Vec<usize>,
}

impl TranscriptSearchCache {
    pub fn clear(&mut self) {
        self.query_lower.clear();
        self.total_lines = 0;
        self.layout_key = None;
        self.fold_state_gen = 0;
        self.message_count = 0;
        self.notice_count = 0;
        self.notices_gen = 0;
        self.streaming_content_len = 0;
        self.streaming_content_gen = 0;
        self.streaming_content_epoch = 0;
        self.streaming_reasoning_len = 0;
        self.streaming_reasoning_gen = 0;
        self.streaming_reasoning_epoch = 0;
        self.live_tool_bytes = 0;
        self.live_tool_output_gen = 0;
        self.match_lines.clear();
        self.per_message_matches.clear();
        self.per_notice_matches.clear();
        self.per_notice_gen = 0;
        self.per_notice_count = 0;
        self.clear_streaming_prefixes();
    }

    pub fn clear_streaming_prefixes(&mut self) {
        self.streaming_content_prefix_epoch = 0;
        self.streaming_content_prefix_scanned = 0;
        self.streaming_content_prefix_matches.clear();
        self.streaming_think_prefix_epoch = 0;
        self.streaming_think_prefix_scanned = 0;
        self.streaming_think_prefix_matches.clear();
    }

    pub fn invalidate_per_message(&mut self) {
        self.per_message_matches.clear();
        self.per_notice_matches.clear();
        self.clear_streaming_prefixes();
    }
}

/// Cached wrapped body + bottom cap lines for an active streaming tool card, keyed by
/// `(output_gen, width, expand_tools, theme_gen)` so 80ms spinner ticks only swap the header row.
#[derive(Debug, Default)]
pub struct CachedLiveToolBody {
    pub output_gen: u64,
    pub width: usize,
    pub expand_tools: bool,
    pub theme_gen: u64,
    pub lines: Vec<Line<'static>>,
}

/// Cached slash-command autosuggest results so 80ms ticks don't re-scan commands or env vars.
#[derive(Debug, Default)]
pub struct SlashSuggestCache {
    pub valid: bool,
    pub workspace_seq: u64,
    pub composer_text: String,
    pub skills_len: usize,
    pub skills_first_name: String,
    pub models_len: usize,
    pub models_first_id: String,
    pub active_model: String,
    pub active_source: String,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub theme_gen: u64,
    pub profiles_len: usize,
    pub mcp_seq: u64,
    pub mcp_prompts_len: usize,
    pub items: Vec<SlashSuggestion>,
    /// Cached `(search_dir, mtime, sorted_subdir_names)` for `/cd` directory completion so
    /// typing characters inside the same directory avoids repeated `read_dir` syscalls.
    pub cd_dir_cache: Option<(PathBuf, Option<std::time::SystemTime>, Vec<String>)>,
}

/// One cached owned row for `Overlay::Sessions` tree display.
#[derive(Debug, Clone)]
pub struct CachedSessionRow {
    pub item_idx: usize,
    pub prefix: String,
    pub depth: usize,
    pub orphaned_branch: bool,
}

/// Cached hierarchical session tree for `Overlay::Sessions`.
#[derive(Debug, Default)]
pub struct SessionTreeCache {
    pub valid: bool,
    pub items_ptr: usize,
    pub items_len: usize,
    pub first_id: String,
    pub last_id: String,
    pub first_updated: u64,
    pub filter: String,
    pub rows: Vec<CachedSessionRow>,
}

impl SessionTreeCache {
    /// Refreshes the cached session tree only when `items` or `filter` has changed.
    pub fn ensure(&mut self, items: &[ChatSummary], filter: &str) {
        let items_ptr = items.as_ptr() as usize;
        let items_len = items.len();
        let first_id = items.first().map(|s| s.id.as_str()).unwrap_or("");
        let last_id = items.last().map(|s| s.id.as_str()).unwrap_or("");
        let first_updated = items.first().map(|s| s.updated).unwrap_or(0);
        let hit = self.valid
            && self.items_ptr == items_ptr
            && self.items_len == items_len
            && self.first_id == first_id
            && self.last_id == last_id
            && self.first_updated == first_updated
            && self.filter == filter;
        if hit {
            return;
        }
        let id_to_idx: HashMap<&str, usize> = items
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id.as_str(), i))
            .collect();
        let built = build_session_tree(items, filter);
        self.rows = built
            .into_iter()
            .filter_map(|row| {
                let &item_idx = id_to_idx.get(row.summary.id.as_str())?;
                Some(CachedSessionRow {
                    item_idx,
                    prefix: row.prefix,
                    depth: row.depth,
                    orphaned_branch: row.orphaned_branch,
                })
            })
            .collect();
        self.valid = true;
        self.items_ptr = items_ptr;
        self.items_len = items_len;
        self.first_id.clear();
        self.first_id.push_str(first_id);
        self.last_id.clear();
        self.last_id.push_str(last_id);
        self.first_updated = first_updated;
        self.filter.clear();
        self.filter.push_str(filter);
    }
}

/// Cached filtered prompt history indices for `Overlay::HistorySearch`.
#[derive(Debug, Default)]
pub struct HistorySearchCache {
    pub valid: bool,
    pub history_len: usize,
    pub history_last: String,
    pub query: String,
    /// Indices into `Composer::history` in reverse chronological display order.
    pub match_indices: Vec<usize>,
}

/// Cached wrapped & colorized lines for `Overlay::Diff` so scrolling large diffs is O(visible_height).
#[derive(Debug, Default)]
pub struct DiffOverlayCache {
    pub overlay_id: u64,
    pub width: usize,
    pub theme_gen: u64,
    pub rendered: Vec<Line<'static>>,
}

impl DiffOverlayCache {
    pub fn clear(&mut self) {
        self.overlay_id = 0;
        self.width = 0;
        self.theme_gen = 0;
        self.rendered = Vec::new();
    }
}

/// Cached body lines for `Overlay::Agents` detail view so 80ms ticks and scrolling don't re-parse
/// and re-highlight full Markdown results or re-wrap 64 KiB streaming output every frame.
#[derive(Debug, Default)]
pub struct AgentDetailCache {
    pub valid: bool,
    pub sub_id: String,
    pub status: String,
    pub steps_len: usize,
    pub steps_done_or_failed: usize,
    pub steps_output_bytes: usize,
    pub live_text_gen: u64,
    pub live_thinking_gen: u64,
    pub context_tokens: u64,
    pub context_estimated: bool,
    pub result_len: usize,
    pub focused_step: usize,
    pub expand_all: bool,
    pub expanded_steps: Vec<usize>,
    pub width: usize,
    pub theme_gen: u64,
    /// Indices into `body_lines` of currently running step header rows whose spinner span (index 2)
    /// is patched on the fly during rendering without rebuilding `body_lines` every 80ms.
    pub running_spinner_rows: Vec<usize>,
    pub body_lines: Vec<Line<'static>>,
}

impl AgentDetailCache {
    pub fn clear(&mut self) {
        self.valid = false;
        self.running_spinner_rows.clear();
        self.body_lines.clear();
    }
}

/// Cached wrapped output lines for the `Overlay::Commands` detail view so 80ms ticks don't
/// re-sanitize and re-wrap 64 KiB of command output every frame.
#[derive(Debug, Default)]
pub struct CommandDetailCache {
    pub valid: bool,
    pub id: String,
    pub output_epoch: u64,
    pub output_len: usize,
    pub output_hash: u64,
    pub wrap_w: usize,
    pub theme_gen: u64,
    pub awaiting_approval: bool,
    pub is_ongoing: bool,
    pub lines: Vec<Line<'static>>,
}

impl CommandDetailCache {
    pub fn clear(&mut self) {
        self.valid = false;
        self.id.clear();
        self.lines.clear();
    }
}

/// Cached wrapped Markdown lines for the `/skills` detail reader overlay so scrolling and idle
/// animation ticks are O(visible_height) instead of re-parsing/highlighting Markdown every frame.
#[derive(Debug, Default)]
pub struct SkillDetailCache {
    pub valid: bool,
    pub skill_path: PathBuf,
    pub instructions_len: usize,
    pub width: usize,
    pub theme_gen: u64,
    pub lines: Vec<Line<'static>>,
}

impl SkillDetailCache {
    pub fn clear(&mut self) {
        self.valid = false;
        self.lines.clear();
    }
}

/// Cached filtered indices for `Overlay::Copy` so 80ms redraws and ↑/↓ scrolling don't re-scan
/// every full assistant reply/tool output in the session on every frame.
#[derive(Debug, Default)]
pub struct CopyFilterCache {
    pub valid: bool,
    pub items_ptr: usize,
    pub items_len: usize,
    pub tab: CopyFilterTab,
    pub filter: String,
    pub indices: Vec<usize>,
}

impl CopyFilterCache {
    pub fn ensure<'a>(
        &'a mut self,
        items: &[CopyItem],
        tab: CopyFilterTab,
        filter: &str,
    ) -> &'a [usize] {
        let ptr = items.as_ptr() as usize;
        if !(self.valid
            && self.items_ptr == ptr
            && self.items_len == items.len()
            && self.tab == tab
            && self.filter == filter)
        {
            self.indices = filtered_copy_indices(items, tab, filter);
            self.valid = true;
            self.items_ptr = ptr;
            self.items_len = items.len();
            self.tab = tab;
            self.filter.clear();
            self.filter.push_str(filter);
        }
        &self.indices
    }
}

/// Cached `@file` fuzzy-match suggestions so 80ms ticks don't rescan workspace files.
#[derive(Debug, Default)]
pub struct AtSuggestCache {
    pub query: String,
    pub files_gen: Option<u64>,
    pub items: Vec<String>,
}

/// Key identifying when the cached finalized transcript prefix segment index can be reused
/// across frames in O(1) without re-iterating `chat.messages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptPrefixKey {
    pub layout_key: TranscriptLayoutKey,
    pub start_idx: usize,
    pub fold_state_gen: u64,
    pub clear_before_index: Option<usize>,
    pub notices_gen: u64,
    pub notices_count: usize,
    pub busy: bool,
    pub empty_welcome: bool,
}

/// One segment stored in the cached finalized prefix of `TranscriptCache`.
#[derive(Debug, Clone)]
pub enum PrefixSegment {
    /// Finalized chat message at `chat.messages[msg_idx]` (resident in `rendered_messages[msg_idx]`
    /// or evicted with exact height in `cached_line_counts[msg_idx]`).
    Message(usize),
    /// Cached rendered inline notice bucket at `rendered_notices[slot]`.
    Notice(usize),
    /// Clickable collapsed-turn summary banner for a folded multi-step turn.
    FoldBanner {
        turn_idx: usize,
        lines: Vec<Line<'static>>,
    },
    /// Static owned lines (leading spacer, context-cleared divider, etc.).
    Owned(Vec<Line<'static>>),
}

/// Per-message finalized transcript line cache + incrementally maintained tool-call metadata.
#[derive(Debug, Default)]
pub struct TranscriptCache {
    pub key: Option<TranscriptLayoutKey>,
    /// Cached rendered lines per message index (`None` while a message still has incomplete/live
    /// tool calls or was evicted while far offscreen).
    pub rendered_messages: Vec<Option<Vec<Line<'static>>>>,
    /// Known finalized line count per message index so evicted far-offscreen messages retain exact
    /// scroll offsets without keeping all `Line<'static>` allocations in memory.
    pub cached_line_counts: Vec<Option<usize>>,
    /// Total cached lines currently resident in `rendered_messages`.
    pub cached_total_lines: usize,
    /// Count of `Some(_)` slots currently resident in `rendered_messages`.
    pub cached_message_count: usize,
    /// Incrementally indexed `tool_call_id -> (name, summarized_args)` for `messages[..indexed_messages]`.
    /// Stores the compact display summary rather than raw multi-100KB JSON tool arguments so
    /// long sessions do not duplicate full file bodies in RAM or re-parse JSON on every redraw.
    pub call_meta: HashMap<String, (String, String)>,
    /// Maps `tool_call_id -> assistant message index` so completing a dangling call invalidates
    /// its cached assistant slot cleanly.
    pub call_owner: HashMap<String, usize>,
    /// Incrementally indexed completed `tool_call_id`s for `messages[..indexed_messages]`.
    pub completed_calls: HashSet<String>,
    /// Message indices cached as finalized while `!state.busy` even though they carry dangling tool
    /// calls; drained and evicted immediately if a turn resumes (`state.busy == true`).
    pub dangling_cached_indices: Vec<usize>,
    /// Immutable thinking + Markdown prefix cached per assistant message index while its tool calls
    /// are still running.
    pub assistant_prefix_cache: HashMap<usize, Vec<Line<'static>>>,
    /// Cached wrapped body lines for active live-streaming tool cards, keyed by `call_id`.
    pub live_tool_bodies: HashMap<String, CachedLiveToolBody>,
    /// Cached rendered inline notice buckets sorted by `after_message`.
    pub notices_width: usize,
    pub notices_theme_gen: u64,
    pub notices_gen: u64,
    pub notices_count: usize,
    pub rendered_notices: Vec<(usize, Vec<Line<'static>>)>,
    /// Number of messages already reflected in `call_meta` and `completed_calls`.
    pub indexed_messages: usize,
    /// Cached finalized prefix segment index so 80ms ticks, scrolling, streaming, and mouse
    /// interaction on multi-thousand-message threads are O(log M + visible_height) instead of O(M).
    pub prefix_key: Option<TranscriptPrefixKey>,
    pub prefix_segments: Vec<PrefixSegment>,
    pub prefix_seg_starts: Vec<usize>,
    pub prefix_total_lines: usize,
    pub prefix_msg_end: usize,
    pub prefix_notice_cursor: usize,
    /// Sorted 0-based rendered line start of every `"user"` message in the finalized prefix.
    pub prefix_user_lines: Vec<usize>,
    pub prefix_gen: u64,
    /// Incremental cached lines for the active streaming assistant reply.
    pub streaming: StreamingRenderCache,
    /// Incremental cached lines for active streaming reasoning tokens.
    pub streaming_thinking: StreamingThinkingCache,
    /// Cached `Ctrl+F` transcript search line matches.
    pub search: TranscriptSearchCache,
    /// Cached foldable turn spans (`(start_idx, final_asst_idx, tool_count, step_count)`),
    /// keyed by `(messages.len(), busy, clear_before_index, compaction_before_index)` so folded
    /// transcripts stay fresh across busy/clear/compaction transitions without rescanning every 80ms.
    pub foldable_spans_key: Option<(usize, bool, Option<usize>, Option<usize>)>,
    pub foldable_spans: Vec<(usize, usize, usize, usize)>,
}

impl TranscriptCache {
    pub fn clear_prefix_segments(&mut self) {
        self.prefix_key = None;
        self.prefix_segments.clear();
        self.prefix_seg_starts.clear();
        self.prefix_total_lines = 0;
        self.prefix_msg_end = 0;
        self.prefix_notice_cursor = 0;
        self.prefix_user_lines.clear();
        self.prefix_gen = self.prefix_gen.wrapping_add(1);
    }

    pub fn invalidate(&mut self) {
        self.clear_prefix_segments();
        self.key = None;
        self.rendered_messages.clear();
        self.cached_line_counts.clear();
        self.cached_total_lines = 0;
        self.cached_message_count = 0;
        self.call_meta.clear();
        self.call_owner.clear();
        self.completed_calls.clear();
        self.dangling_cached_indices.clear();
        self.assistant_prefix_cache.clear();
        self.live_tool_bodies.clear();
        self.notices_width = 0;
        self.notices_theme_gen = 0;
        self.notices_gen = 0;
        self.notices_count = 0;
        self.rendered_notices.clear();
        self.indexed_messages = 0;
        self.streaming.clear();
        self.streaming_thinking.clear();
        self.search.clear();
        self.foldable_spans_key = None;
        self.foldable_spans.clear();
    }

    /// Stores a finalized message's rendered lines and updates line-count/memory accounting.
    pub fn store_rendered_message(&mut self, idx: usize, lines: Vec<Line<'static>>) {
        let len = lines.len();
        if idx < self.rendered_messages.len() {
            if let Some(prev) = self.rendered_messages[idx].replace(lines) {
                self.cached_total_lines = self.cached_total_lines.saturating_sub(prev.len());
            } else {
                self.cached_message_count += 1;
            }
            self.cached_total_lines += len;
        }
        if idx < self.cached_line_counts.len() {
            self.cached_line_counts[idx] = Some(len);
        }
        self.assistant_prefix_cache.remove(&idx);
    }

    /// Drops a message's cached lines AND its known line count (forcing a full re-render).
    pub fn invalidate_message_slot(&mut self, idx: usize) {
        if idx < self.prefix_msg_end {
            self.clear_prefix_segments();
        }
        if let Some(slot) = self.rendered_messages.get_mut(idx)
            && let Some(prev) = slot.take()
        {
            self.cached_total_lines = self.cached_total_lines.saturating_sub(prev.len());
            self.cached_message_count = self.cached_message_count.saturating_sub(1);
        }
        if let Some(cnt) = self.cached_line_counts.get_mut(idx) {
            *cnt = None;
        }
        self.assistant_prefix_cache.remove(&idx);
        if let Some(pm) = self.search.per_message_matches.get_mut(idx) {
            *pm = None;
        }
    }

    /// Evicts far-offscreen cached `Vec<Line<'static>>` payloads while preserving `cached_line_counts`
    /// when a very long session exceeds memory budgets (`MAX_CACHED_TRANSCRIPT_MESSAGES` / `LINES`).
    pub fn evict_offscreen_if_needed(&mut self, keep_min: usize, keep_max: usize) {
        if self.cached_message_count <= MAX_CACHED_TRANSCRIPT_MESSAGES
            && self.cached_total_lines <= MAX_CACHED_TRANSCRIPT_LINES
        {
            return;
        }
        let guard_lo = keep_min.saturating_sub(200);
        let guard_hi = keep_max.saturating_add(200);
        let target_msgs = MAX_CACHED_TRANSCRIPT_MESSAGES * 3 / 4;
        let target_lines = MAX_CACHED_TRANSCRIPT_LINES * 3 / 4;
        for idx in 0..self.rendered_messages.len() {
            if self.cached_message_count <= target_msgs && self.cached_total_lines <= target_lines {
                break;
            }
            if idx >= guard_lo && idx <= guard_hi {
                continue;
            }
            if let Some(prev) = self.rendered_messages[idx].take() {
                let len = prev.len();
                self.cached_total_lines = self.cached_total_lines.saturating_sub(len);
                self.cached_message_count = self.cached_message_count.saturating_sub(1);
                if idx < self.cached_line_counts.len() {
                    self.cached_line_counts[idx] = Some(len);
                }
            }
        }
    }

    /// Incrementally reconciles the cache after reloading a persisted chat at turn completion:
    /// preserves cached finalized renders for unchanged prefix messages instead of throwing away
    /// the entire transcript cache on every turn.
    pub fn sync_after_reload(&mut self, prev_messages: &[Value], new_messages: &[Value]) {
        let common = prev_messages
            .iter()
            .zip(new_messages.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common == 0 || common < self.indexed_messages {
            // Earlier history changed (e.g. compaction or rewind): `completed_calls` and
            // `next_is_compact_ro` may have changed for earlier messages, so clear all cached renders.
            self.rendered_messages.clear();
            self.cached_line_counts.clear();
            self.cached_total_lines = 0;
            self.cached_message_count = 0;
            self.call_meta.clear();
            self.call_owner.clear();
            self.completed_calls.clear();
            self.dangling_cached_indices.clear();
            self.assistant_prefix_cache.clear();
            self.live_tool_bodies.clear();
            self.indexed_messages = 0;
            self.sync_metadata(new_messages);
        } else {
            // In append-only (or unindexed-tail-changed) reloads, evict the boundary message so it
            // re-evaluates `next_is_compact_ro` against the newly appended message.
            let keep = if common < new_messages.len() {
                common.saturating_sub(1)
            } else {
                common
            };
            if keep < self.rendered_messages.len() {
                for lines in self.rendered_messages[keep..].iter().flatten() {
                    self.cached_total_lines =
                        self.cached_total_lines.saturating_sub(lines.len());
                    self.cached_message_count = self.cached_message_count.saturating_sub(1);
                }
                self.rendered_messages.truncate(keep);
            }
            self.cached_line_counts.truncate(keep);
            self.dangling_cached_indices.retain(|&idx| idx < keep);
            self.assistant_prefix_cache.retain(|&idx, _| idx < keep);
            if keep < self.prefix_msg_end {
                self.clear_prefix_segments();
            }
            self.sync_metadata(new_messages);
        }
        self.streaming.clear();
        self.streaming_thinking.clear();
        self.search.clear();
        self.foldable_spans_key = None;
        self.foldable_spans.clear();
    }

    /// Incrementally indexes newly appended chat messages (or resets if messages shrank).
    pub fn sync_metadata(&mut self, messages: &[Value]) {
        if messages.len() < self.indexed_messages {
            self.invalidate();
        }
        let mut invalidated_owners: Vec<usize> = Vec::new();
        for (offset, msg) in messages[self.indexed_messages..].iter().enumerate() {
            let msg_idx = self.indexed_messages + offset;
            if let Some(calls) = msg["tool_calls"].as_array() {
                for c in calls {
                    if let Some(id) = c["id"].as_str() {
                        let name = c["function"]["name"].as_str().unwrap_or("tool").to_string();
                        let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                        let summary = crate::ui::format::summarize_tool_args(&name, raw_args);
                        self.call_meta.insert(id.to_string(), (name, summary));
                        self.call_owner.insert(id.to_string(), msg_idx);
                    }
                }
            }
            if msg["role"].as_str() == Some("tool")
                && let Some(id) = msg["tool_call_id"].as_str()
                && self.completed_calls.insert(id.to_string())
                && let Some(&owner_idx) = self.call_owner.get(id)
            {
                invalidated_owners.push(owner_idx);
            }
        }
        for owner_idx in invalidated_owners {
            self.invalidate_message_slot(owner_idx);
        }
        self.indexed_messages = messages.len();
    }

    /// Ensures the cached line slots match `key` and `messages.len()`.
    ///
    /// When only `theme_gen` changed (e.g. live `/theme` preview), line counts and wrapping are
    /// invariant so `cached_line_counts` and search text matches are preserved—keeping offscreen
    /// messages lazily evicted and reducing theme-preview redraws from `O(M)` to `O(visible)`.
    pub fn prepare_layout(&mut self, key: TranscriptLayoutKey, message_count: usize) {
        if self.key != Some(key) {
            let geometry_unchanged = self.key.is_some_and(|prev| {
                prev.width == key.width
                    && prev.show_thinking == key.show_thinking
                    && prev.expand_tools == key.expand_tools
                    && prev.tool_visibility == key.tool_visibility
                    && prev.raw_mode == key.raw_mode
                    && prev.compaction_before == key.compaction_before
            });
            self.key = Some(key);
            self.clear_prefix_segments();
            self.rendered_messages.clear();
            self.cached_total_lines = 0;
            self.cached_message_count = 0;
            self.dangling_cached_indices.clear();
            self.assistant_prefix_cache.clear();
            self.live_tool_bodies.clear();
            if !geometry_unchanged {
                self.cached_line_counts.clear();
                self.search.invalidate_per_message();
            }
        }
        if self.rendered_messages.len() > message_count {
            self.clear_prefix_segments();
            for lines in self.rendered_messages[message_count..].iter().flatten() {
                self.cached_total_lines = self.cached_total_lines.saturating_sub(lines.len());
                self.cached_message_count = self.cached_message_count.saturating_sub(1);
            }
            self.rendered_messages.truncate(message_count);
        }
        if self.rendered_messages.len() < message_count {
            self.rendered_messages.resize(message_count, None);
        }
        if self.cached_line_counts.len() > message_count {
            self.cached_line_counts.truncate(message_count);
        }
        if self.cached_line_counts.len() < message_count {
            self.cached_line_counts.resize(message_count, None);
        }
    }
}

/// Canonicalizes a workspace path and strips Windows verbatim `\\?\` prefixes (for standard
/// local drive paths) so `/cd .`, `project_id_for_path`, and UI headers match `current_dir()`.
pub(crate) fn canonicalize_workspace_path(path: &Path) -> std::io::Result<PathBuf> {
    let canon = std::fs::canonicalize(path)?;
    #[cfg(windows)]
    {
        if let Some(s) = canon.to_str() {
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                return Ok(PathBuf::from(format!(r"\\{rest}")));
            }
            if let Some(rest) = s.strip_prefix(r"\\?\")
                && rest.len() < 260
            {
                return Ok(PathBuf::from(rest));
            }
        }
    }
    Ok(canon)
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
    pub sandbox: Option<SandboxMode>,
    pub check: Option<String>,
    pub web_fetch: bool,
    pub web_search: bool,
    pub persistent_shell: bool,
    pub minimal_context: bool,
    pub toolset: Option<entropy::ToolSet>,
    pub auto_load_skills: bool,
    pub edit_mode: Option<entropy::EditMode>,
    pub image_max_dimension: Option<u32>,
    pub no_image_resize: bool,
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
        if let Some(check) = &self.check {
            cfg.post_edit_check = Some(check.clone());
        }
        if let Some(rs) = self.reasoning_summary {
            cfg.reasoning_summary = Some(rs);
        }
        if let Some(v) = self.verbosity {
            cfg.verbosity = Some(v);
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
        result: Result<Vec<ModelInfo>, String>,
    },
    EndpointProbed {
        seq: u64,
        result: Result<(Vec<String>, Option<u64>), String>,
    },
    Connected {
        seq: u64,
        connection: Connection,
    },
    SkillsLoaded {
        seq: u64,
        skills: Vec<Skill>,
    },
    GitUpdated {
        seq: u64,
        summary: Option<GitSummary>,
    },
    CommitDraftReady {
        seq: u64,
        message: String,
        stage_all: bool,
    },
    GitActionFinished {
        seq: u64,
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

/// Explicit target kind for a `/provider` overlay entry so built-in auto-detect or presets
/// never collide with identically named user profiles (e.g. `[profiles.local]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderTarget {
    Profile(String),
    AddCustom,
    AutoLocal,
    Preset(&'static str),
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
    },
    Handoff {
        goal: String,
    },
    LearnMemory {
        focus: Option<String>,
    },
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

/// Complete state of the Entropy TUI.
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
    pub connection: Connection,
    pub config: EntropyConfig,
    pub workspace_trust: WorkspaceTrustStatus,
    pub pending_trust: Option<Box<PendingWorkspaceTrust>>,
    pub cli_overrides: CliConfigOverrides,
    pub cli_trust_workspace: bool,
    pub capabilities: WorkspaceCapabilities,
    pub build_capabilities: WorkspaceCapabilities,
    pub plan_mode: bool,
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
    pub notices: Vec<NoticeEntry>,
    /// Monotonic generation bumped whenever `notices` is pushed, cleared, or modified.
    pub notices_gen: u64,
    pub busy: bool,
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
    /// Visible mid-turn queued steers (`true`) and follow-ups (`false`) shown in a persistent strip while busy.
    pub queued_turn_items: Vec<(bool, String)>,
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
    pub models_seq: u64,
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
        let show_thinking = config.show_thinking.unwrap_or(false);
        let expand_tools = config.expand_tools.unwrap_or(false);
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
        let minimal_context = (initial_toolset.is_bash_only()
            || config.effective_minimal_context_for_active_profile(connection.profile.as_deref()))
            && capabilities.bash
            && capabilities.edits
            && !plan_mode;
        let toolset = if minimal_context {
            entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal)
        } else if plan_mode {
            entropy::ToolSet::from_preset(entropy::ToolPreset::ReadOnly)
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
        // Workspace starts untrusted (`NoProjectConfig`, `cli_trust_workspace = false`);
        // `rebuild_lsp_manager()` enables LSP once workspace trust is applied via
        // `with_workspace_trust`, `with_cli_launch_flags`, or `/trust`.
        let lsp_manager = None;

        let mut state = Self {
            workspace_root,
            previous_workspace_root: None,
            workspace_seq: 0,
            project_name,
            project_id,
            store,
            sessions: Arc::new(SessionManager::new()),
            connection,
            config,
            workspace_trust: WorkspaceTrustStatus::NoProjectConfig,
            pending_trust: None,
            cli_overrides: CliConfigOverrides::default(),
            cli_trust_workspace: false,
            capabilities,
            build_capabilities: capabilities,
            plan_mode,
            minimal_context,
            minimal_context_user_override: None,
            was_minimal_before_plan: false,
            toolset,
            toolset_user_override: false,
            saved_toolset_before_minimal: None,
            saved_approvals_before_minimal: None,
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
            notices,
            notices_gen: 0,
            busy: false,
            active_turn_id: 0,
            turn_may_have_mutated_files: false,
            last_turn_may_have_mutated_files: false,
            turn_used_subagent: false,
            max_steps: entropy::MAX_STEPS,
            turn_started_at: None,
            step_started_at: None,
            queued_prompt: None,
            queued_compact: None,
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
            show_thinking,
            expand_tools,
            tool_visibility: ToolVisibility::ShowAll,
            folded_turns: HashSet::new(),
            expanded_tool_calls: HashSet::new(),
            fold_state_gen: 0,
            transcript_hit_rows: RefCell::new(Vec::new()),
            visible_plain_lines: RefCell::new((0, Vec::new())),
            sidebar_hidden: false,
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
            models_seq: 0,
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
            welcome_anim_remaining: if has_existing_messages {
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

    pub fn effective_approvals(&self) -> ApprovalPolicy {
        if self.sessions.is_auto_allow_session_for_chat(&self.chat.id) {
            ApprovalPolicy::Never
        } else {
            self.approvals
        }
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

    /// Returns (creating if needed) a session-scoped [`entropy::PersistentShellRunner`] matching
    /// the current sandbox mode so `cwd` and exported env persist across multiple turns.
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
        let needs_async_backfill = !usage_store.path().exists();
        let summary = if needs_async_backfill {
            entropy::UsageStatsSummary::default()
        } else {
            let ledger = usage_store.load().unwrap_or_default();
            entropy::UsageStatsSummary::build(&ledger, &self.config.model_pricing)
        };
        self.overlay_scroll = 0;
        self.overlay = Some(Overlay::Stats {
            summary: Box::new(summary),
            selected: 0,
            cost_prompt: None,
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
        for k in &existing_keys {
            self.config.model_pricing.remove(k);
        }
        if let Some(pricing) = rate {
            self.config.model_pricing.insert(key.clone(), pricing);
        }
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
                for k in stale {
                    global.model_pricing.remove(&k);
                }
                if let Some(pricing) = rate {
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
        self.chat.messages.is_empty()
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
            Some(pending.cli_overrides.connection_spec(&merged))
        } else {
            None
        };

        let reconnect_mcp = !merged.mcp.is_empty();
        let next_persistent_shell = merged.persistent_shell.unwrap_or(false);
        let effective_profile = connect
            .as_ref()
            .map(|s| s.profile.as_deref())
            .unwrap_or(self.connection.profile.as_deref());
        let next_minimal_context = (pending.cli_overrides.minimal_context
            || merged.effective_minimal_context_for_active_profile(effective_profile))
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
        // Rebuild persistent runner on next turn so updated sandbox_writable_paths/mode apply.
        self.persistent_runner = None;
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
            )
            || self.skills.iter().any(|s| s.name.eq_ignore_ascii_case(&lower))
            || lower.split_once(':').is_some_and(|(srv, name)| {
                self.mcp_manager.as_ref().is_some_and(|mcp| {
                    mcp.prompts().iter().any(|p| {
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
        let vis = self.transcript_viewport.get().height as usize;
        let initial_line = if vis > 0 {
            top.saturating_add(vis.saturating_sub(1)).min(total.saturating_sub(1))
        } else {
            total.saturating_sub(1)
        };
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

        // Keep cursor line inside the visible transcript viewport.
        let vis = (self.transcript_viewport.get().height as usize).max(1);
        let max_scroll = total.saturating_sub(vis);
        let cur_top = self.transcript_scroll_top.get();
        let new_top = if mode.cursor.line < cur_top {
            Some(mode.cursor.line)
        } else if mode.cursor.line >= cur_top.saturating_add(vis) {
            Some(mode.cursor.line.saturating_add(1).saturating_sub(vis))
        } else {
            None
        };
        if let Some(target_top) = new_top {
            let clamped = target_top.min(max_scroll);
            self.scroll_top_anchor.set(Some(clamped));
            self.transcript_scroll_top.set(clamped);
            self.scroll_from_bottom = max_scroll.saturating_sub(clamped);
            self.auto_follow = self.scroll_from_bottom == 0;
        }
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
        self.queued_turn_items.clear();
        self.close_transcript_search();
        self.clear_selection();
        self.active_subagents.clear();
        self.subagent_order.clear();
        self.bash_commands.clear();
        self.bash_command_order.clear();
        self.bash_command_seq = 0;
        self.folded_turns.clear();
        self.expanded_tool_calls.clear();
        self.fold_state_gen = self.fold_state_gen.wrapping_add(1);
        self.transcript_hit_rows.borrow_mut().clear();
        if clear_checkpoints {
            self.checkpoints.clear();
        }
        self.redo_checkpoints.clear();
        self.sessions.file_tracker().clear();
        self.sessions.clear_session_approvals();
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
        if self.busy {
            self.sessions.stop(&self.chat.id);
        }
        self.sessions.cancel_all_subagents_for_chat(&self.chat.id);
        self.chat = Chat::new(&self.project_id);
        self.reset_transient_session_state(true, true);
        self.emitted_message_count = 0;
        self.compact_seq = self.compact_seq.wrapping_add(1);
        self.busy = false;
        self.scroll_to_bottom();
        self.set_info_toast("Started a fresh session.");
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
        {
            self.push_notice(
                "Cannot switch workspace while a turn, approval prompt, or sub-agent is active. Press Esc to stop first.",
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
        self.persistent_runner = None;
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
            Some(next_spec)
        } else {
            None
        };

        let next_profile = connect
            .as_ref()
            .map(|s| s.profile.as_deref())
            .unwrap_or(self.connection.profile.as_deref());
        let next_minimal = (self.cli_overrides.minimal_context
            || new_config.effective_minimal_context_for_active_profile(next_profile))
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
        self.connect_seq = self.connect_seq.wrapping_add(1);
        self.models_seq = self.models_seq.wrapping_add(1);
        self.active_turn_id = self.active_turn_id.wrapping_add(1);

        // When keeping the same endpoint connection, replace per-workspace request/endpoint
        // overrides cleanly from `new_config` so Workspace A's trusted headers/overrides never bleed.
        if connect.is_none() {
            self.connection.apply_config_overrides(
                &new_config,
                self.cli_overrides.stream_idle_timeout_secs,
                false,
                false,
            );
        }

        let reconnect_mcp = !new_config.mcp.is_empty();
        self.config = new_config;
        self.workspace_trust = loaded.trust;
        self.pending_trust = new_pending_trust;
        self.approvals = next_approvals;
        self.sandbox = next_sandbox;
        self.persistent_shell = self.config.persistent_shell.unwrap_or(false);
        self.minimal_context = next_minimal;
        self.minimal_context_user_override = None;
        self.was_minimal_before_plan = false;
        self.saved_approvals_before_minimal = next_minimal.then_some(base_approvals);
        self.post_edit_check = post_edit_check;
        self.lsp_manager = lsp_manager;
        self.mcp_manager = None;
        self.mcp_pending = None;
        self.mcp_statuses.clear();
        self.sessions.set_auto_allow_session(false);

        // Start a fresh session for the new project and discard all state from the old workspace.
        self.chat = Chat::new(&self.project_id);
        self.reset_transient_session_state(true, true);
        self.emitted_message_count = 0;
        self.pending_images.clear();
        self.git = None;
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

    /// Opens the Commands inspector (`Ctrl+B` / `F6` / `/commands`).
    /// When one or more commands are currently ongoing, jumps straight into the expanded detail
    /// view (with the multi-command tab strip when multiple commands exist) so one keypress reveals
    /// full command & live output; press `Tab`/`1`-`9` to switch or `l` for the full list.
    pub fn open_commands_overlay(&mut self) {
        let items = self.command_summaries();
        let ongoing: Vec<&CommandViewItem> = items.iter().filter(|i| i.is_ongoing()).collect();
        if let Some(first) = ongoing.first() {
            let target_id = first.id.clone();
            self.overlay = Some(Overlay::Commands {
                selected: 0,
                detail: Some(CommandDetailView {
                    id: target_id,
                    scroll: 0,
                    follow: true,
                    unified_scroll: false,
                    return_to_list: false,
                }),
            });
        } else {
            self.overlay = Some(Overlay::Commands {
                selected: 0,
                detail: None,
            });
        }
    }

    /// Opens the expanded detail view directly for command `id`.
    pub fn open_command_detail(&mut self, id: String, return_to_list: bool) {
        let items = self.command_summaries();
        let selected = items.iter().position(|i| i.id == id).unwrap_or(0);
        self.overlay = Some(Overlay::Commands {
            selected,
            detail: Some(CommandDetailView {
                id,
                scroll: 0,
                follow: true,
                unified_scroll: false,
                return_to_list,
            }),
        });
    }

    /// Classifies what the **main** Entropy agent is currently doing while `self.busy` is true.
    pub fn main_agent_activity(&self) -> Option<MainAgentActivity> {
        if !self.busy {
            return None;
        }
        if let Some(label) = &self.busy_label {
            return Some(MainAgentActivity::Custom(label.clone()));
        }
        if let Some(pending) = &self.pending_approval {
            return Some(MainAgentActivity::WaitingApproval(pending.name.clone()));
        }
        if !self.streaming_content.is_empty() {
            return Some(MainAgentActivity::Writing);
        }
        if !self.streaming_reasoning.is_empty() {
            return Some(MainAgentActivity::Thinking);
        }

        let mut running_subagents = 0usize;
        let mut single_role: Option<String> = None;
        for id in &self.subagent_order {
            if let Some(sub) = self.active_subagents.get(id)
                && sub.is_running()
            {
                running_subagents += 1;
                if running_subagents == 1 {
                    single_role = Some(sub.role.clone());
                } else {
                    single_role = None;
                }
            }
        }

        // Inspect uncompleted tool calls in the most recent assistant turn (if it hasn't settled).
        let mut completed_in_tail: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut other_tools: Vec<&str> = Vec::new();
        let mut pending_subagent_calls = 0usize;
        for msg in self.chat.messages.iter().rev() {
            match msg["role"].as_str() {
                Some("tool") => {
                    if let Some(id) = msg["tool_call_id"].as_str() {
                        completed_in_tail.insert(id);
                    }
                }
                Some("assistant") => {
                    if let Some(calls) = msg["tool_calls"].as_array() {
                        for call in calls {
                            let id = call["id"].as_str().unwrap_or("");
                            if !id.is_empty() && completed_in_tail.contains(id) {
                                continue;
                            }
                            let name = call["function"]["name"].as_str().unwrap_or("tool");
                            if name == "subagent" {
                                pending_subagent_calls += 1;
                            } else {
                                other_tools.push(name);
                            }
                        }
                    }
                    break;
                }
                _ => break,
            }
        }

        if !other_tools.is_empty() {
            let label = if other_tools.contains(&"bash") {
                "running command".to_string()
            } else if other_tools.iter().any(|&t| matches!(t, "edit" | "write")) {
                "editing files".to_string()
            } else if other_tools
                .iter()
                .all(|&t| matches!(t, "read" | "glob" | "grep" | "lsp"))
            {
                "reading workspace".to_string()
            } else if other_tools.len() == 1 {
                format!("running {}", other_tools[0])
            } else {
                format!("running {} tools", other_tools.len())
            };
            return Some(MainAgentActivity::RunningTool {
                label,
                running_subagents,
            });
        }

        if running_subagents > 0 || pending_subagent_calls > 0 {
            let count = running_subagents.max(pending_subagent_calls);
            return Some(MainAgentActivity::WaitingOnSubagents { count, single_role });
        }

        Some(MainAgentActivity::Working { running_subagents })
    }

    pub fn open_rewind_overlay(&mut self) {
        if self.busy {
            self.push_notice("Stop or wait for the current turn before rewinding.", true);
            return;
        }
        let turns = self.collect_rewind_turns();
        if turns.is_empty() {
            self.push_notice("No prior turns to rewind to yet.", false);
            return;
        }
        let selected = turns.len().saturating_sub(1);
        self.overlay = Some(Overlay::Rewind { turns, selected });
    }

    pub fn collect_rewind_turns(&self) -> Vec<RewindTurn> {
        let mut turns = Vec::new();
        for (idx, msg) in self.chat.messages.iter().enumerate() {
            if msg["role"].as_str() != Some("user") {
                continue;
            }
            let prompt = extract_user_text(&msg["content"]);
            let has_checkpoint = self
                .checkpoints
                .iter()
                .any(|c| c.turn_message_index >= idx);
            turns.push(RewindTurn {
                message_index: idx,
                turn_number: turns.len() + 1,
                prompt,
                has_checkpoint,
            });
        }
        turns
    }

    /// Rewinds (in-place with optional checkpoint restore) or forks from a prior user turn at `msg_idx`.
    pub fn rewind_to_turn(&mut self, msg_idx: usize, in_place: bool, prefill_composer: bool) -> bool {
        if msg_idx >= self.chat.messages.len() {
            return false;
        }
        if self.busy {
            self.push_notice(
                "Wait for the current turn to finish before rewinding or forking.",
                true,
            );
            return false;
        }
        let prompt = extract_user_text(&self.chat.messages[msg_idx]["content"]);
        if in_place {
            if !self.capabilities.edits
                && self
                    .checkpoints
                    .last()
                    .is_some_and(|c| c.turn_message_index >= msg_idx)
            {
                self.push_notice(
                    "In-place rewind with file restoration is disabled when file edits are off (`--no-edits` or Plan mode).",
                    true,
                );
                return false;
            }
            // Restore checkpoints from newest back to `msg_idx`.
            let mut restored_files = 0usize;
            let mut removed_files = 0usize;
            let mut restore_warnings: Vec<String> = Vec::new();
            let allowed_roots = [self.workspace_root.clone()];
            while let Some(last) = self.checkpoints.last() {
                if last.turn_message_index < msg_idx {
                    break;
                }
                let ckpt = self.checkpoints.pop().unwrap();
                match ckpt.restore_in(&allowed_roots) {
                    Ok(rep) => {
                        restored_files += rep.restored.len();
                        removed_files += rep.removed.len();
                    }
                    Err(e) => {
                        self.checkpoints.push(ckpt);
                        restore_warnings.push(format!("Checkpoint restore warning: {e:#}"));
                        break;
                    }
                }
            }
            if !restore_warnings.is_empty() {
                // Persist remaining checkpoints so disk matches the partial restore,
                // and leave `self.chat.messages` intact so checkpoint indices stay aligned.
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                for warn in restore_warnings {
                    self.push_notice(warn, true);
                }
                return false;
            }
            self.chat.messages.truncate(msg_idx);
            self.chat.prune_state = Default::default();
            self.reset_transient_session_state(false, false);
            self.emitted_message_count = self.emitted_message_count.min(msg_idx);
            if let Some(comp) = &self.chat.compaction
                && comp.before_index > msg_idx
            {
                self.chat.compaction = None;
            }
            if self
                .chat
                .clear_before_index
                .is_some_and(|c| c > msg_idx || msg_idx == 0)
            {
                self.chat.clear_before_index = None;
            }
            let _ = self.store.save(&mut self.chat);
            let _ = self
                .store
                .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
            self.notices.retain(|n| n.after_message <= msg_idx);
            let file_note = if restored_files + removed_files > 0 {
                format!(" (reverted {restored_files} modified, {removed_files} created file(s))")
            } else {
                String::new()
            };
            self.push_notice(format!("Rewound chat to message #{msg_idx}{file_note}."), false);
        } else {
            let mut forked = self.chat.fork(msg_idx);
            match self.store.save(&mut forked) {
                Ok(()) => {
                    self.chat = forked;
                    self.reset_transient_session_state(true, true);
                    self.emitted_message_count = 0;
                    self.push_notice(
                        format!("Forked from turn before message #{msg_idx} into \"{}\".", self.chat.title),
                        false,
                    );
                }
                Err(e) => {
                    self.push_notice(format!("Fork failed: {e:#}"), true);
                    return false;
                }
            }
        }
        if prefill_composer && !prompt.is_empty() {
            self.composer.clear();
            self.composer.insert_str(&prompt);
            self.on_composer_edited();
        }
        self.scroll_to_bottom();
        true
    }

    /// Reverts the most recent turn's file checkpoint (`/undo`), pushing its inverse onto the redo stack.
    pub fn undo_last_checkpoint(&mut self) -> bool {
        if !self.capabilities.edits {
            self.push_notice(
                "`/undo` is disabled when file edits are off (`--no-edits` or Plan mode).",
                true,
            );
            return false;
        }
        if self.busy {
            self.push_notice("Wait for the current turn to finish before running `/undo`.", true);
            return false;
        }
        let Some(ckpt) = self.checkpoints.pop() else {
            self.push_notice("No turn file checkpoints to undo in this session.", false);
            return false;
        };
        let allowed_roots = [self.workspace_root.clone()];
        match ckpt.restore_with_redo_in(&allowed_roots) {
            Ok((report, redo_ckpt)) => {
                self.redo_checkpoints.push(redo_ckpt);
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                let mut parts = Vec::new();
                if !report.restored.is_empty() {
                    parts.push(format!("restored {} file(s)", report.restored.len()));
                }
                if !report.removed.is_empty() {
                    parts.push(format!("removed {} created file(s)", report.removed.len()));
                }
                if !report.skipped_oversized.is_empty() {
                    parts.push(format!(
                        "skipped {} oversized file(s) (>4 MiB)",
                        report.skipped_oversized.len()
                    ));
                }
                let detail = if parts.is_empty() {
                    "no changes".to_string()
                } else {
                    parts.join(", ")
                };
                self.push_notice(
                    format!(
                        "Undid turn \"{}\": {detail}. (Run `/redo` to re-apply.)",
                        truncate_inline(&ckpt.label, 48)
                    ),
                    !report.skipped_oversized.is_empty(),
                );
                true
            }
            Err(e) => {
                self.checkpoints.push(ckpt);
                self.push_notice(format!("Undo failed: {e:#}"), true);
                false
            }
        }
    }

    /// Re-applies the most recently undone turn checkpoint (`/redo`).
    pub fn redo_last_checkpoint(&mut self) -> bool {
        if !self.capabilities.edits {
            self.push_notice(
                "`/redo` is disabled when file edits are off (`--no-edits` or Plan mode).",
                true,
            );
            return false;
        }
        if self.busy {
            self.push_notice("Wait for the current turn to finish before running `/redo`.", true);
            return false;
        }
        let Some(redo) = self.redo_checkpoints.pop() else {
            self.push_notice("No undone turn checkpoints to redo in this session.", false);
            return false;
        };
        let allowed_roots = [self.workspace_root.clone()];
        match redo.restore_with_redo_in(&allowed_roots) {
            Ok((report, undo_ckpt)) => {
                self.checkpoints.push(undo_ckpt);
                if self.checkpoints.len() > MAX_PERSISTED_CHECKPOINTS {
                    let excess = self.checkpoints.len() - MAX_PERSISTED_CHECKPOINTS;
                    self.checkpoints.drain(..excess);
                }
                let _ = self
                    .store
                    .save_checkpoints(&self.project_id, &self.chat.id, &self.checkpoints);
                let mut parts = Vec::new();
                if !report.restored.is_empty() {
                    parts.push(format!("restored {} file(s)", report.restored.len()));
                }
                if !report.removed.is_empty() {
                    parts.push(format!("removed {} file(s)", report.removed.len()));
                }
                let detail = if parts.is_empty() {
                    "no changes".to_string()
                } else {
                    parts.join(", ")
                };
                self.push_notice(
                    format!(
                        "Redid turn \"{}\": {detail}.",
                        truncate_inline(&redo.label, 48)
                    ),
                    false,
                );
                true
            }
            Err(e) => {
                self.redo_checkpoints.push(redo);
                self.push_notice(format!("Redo failed: {e:#}"), true);
                false
            }
        }
    }

    /// Returns the most recent non-empty assistant response text (or live streamed content).
    pub fn last_assistant_response(&self) -> Option<String> {
        if !self.streaming_content.trim().is_empty() {
            return Some(self.streaming_content.clone());
        }
        self.chat
            .messages
            .iter()
            .rev()
            .filter(|m| m["role"].as_str() == Some("assistant"))
            .filter_map(|m| m["content"].as_str())
            .map(str::trim)
            .find(|s| !s.is_empty())
            .map(str::to_string)
    }

    pub fn open_sessions_overlay(&mut self) {
        self.confirm_delete_session = None;
        let items = self.store.list(&self.project_id);
        self.session_tree_cache.borrow_mut().valid = false;
        let selected = build_session_tree(&items, "")
            .iter()
            .position(|row| row.summary.id == self.chat.id)
            .unwrap_or(0);
        // Worktrees are populated asynchronously on `spawn_blocking` via `TuiEvent::WorktreesLoaded`
        // so opening `/sessions` never blocks the UI thread on a `git worktree list` subprocess.
        self.overlay = Some(Overlay::Sessions {
            items,
            filter: String::new(),
            selected,
            worktrees: Vec::new(),
            show_worktrees: false,
        });
    }

    pub fn open_search_overlay(&mut self, initial_query: &str) -> CommandAction {
        let query = initial_query.trim().to_string();
        let searching = !query.is_empty();
        self.overlay = Some(Overlay::Search {
            query: query.clone(),
            hits: Vec::new(),
            selected: 0,
            searching,
        });
        if searching {
            CommandAction::SearchSessions { query }
        } else {
            CommandAction::None
        }
    }

    pub fn open_models_overlay(&mut self) -> CommandAction {
        let items = self.connection.available_models.clone();
        let selected = items
            .iter()
            .position(|m| m.id == self.connection.model)
            .unwrap_or(0);
        self.overlay = Some(Overlay::Models {
            items,
            filter: String::new(),
            selected,
            loading: true,
            error: None,
        });
        CommandAction::RefreshModels
    }

    pub fn open_providers_overlay(&mut self) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: None,
            confirm_delete_profile: None,
        });
    }

    /// Opens the interactive Add Custom Endpoint modal (optionally prefilled with `initial_url`).
    pub fn open_add_endpoint_overlay(&mut self, initial_url: Option<&str>, return_to_picker: bool) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        let existing_names: Vec<String> = self.config.profiles.keys().cloned().collect();
        let editor = match initial_url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(url) => crate::ui::CustomEndpointEditor::new_with_url(
                url,
                existing_names,
                return_to_picker,
            ),
            None => {
                crate::ui::CustomEndpointEditor::new_empty(existing_names, return_to_picker)
            }
        };
        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: Some(Box::new(editor)),
            confirm_delete_profile: None,
        });
    }

    /// Opens the Custom Endpoint editor for an existing profile, preset, or the active connection.
    pub fn open_edit_endpoint_overlay(&mut self, target: Option<&str>, return_to_picker: bool) {
        let items = self.provider_options();
        let selected = items.iter().position(|p| p.is_active).unwrap_or(0);
        let existing_names: Vec<String> = self.config.profiles.keys().cloned().collect();
        let target_name = target
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.connection.profile.clone());

        let editor = if let Some(name) = target_name {
            if let Some(prof) = self.config.profiles.get(&name).cloned() {
                let project_only = self.is_profile_project_only(&name);
                crate::ui::CustomEndpointEditor::from_profile(
                    &name,
                    &prof,
                    existing_names,
                    project_only,
                    return_to_picker,
                )
            } else if let Some(preset) = find_provider_preset(&name) {
                crate::ui::CustomEndpointEditor::from_preset(
                    preset,
                    existing_names,
                    return_to_picker,
                )
            } else {
                self.push_notice(
                    format!(
                        "No saved endpoint profile named `{name}`. Run `/provider add` to create one."
                    ),
                    true,
                );
                return;
            }
        } else if !self.connection.base_url.trim().is_empty() && !self.connection.auto_detected {
            crate::ui::CustomEndpointEditor::from_connection(
                &self.connection,
                existing_names,
                return_to_picker,
            )
        } else {
            crate::ui::CustomEndpointEditor::new_empty(existing_names, return_to_picker)
        };

        self.overlay = Some(Overlay::Providers {
            items,
            filter: String::new(),
            selected,
            api_key_prompt: None,
            endpoint_editor: Some(Box::new(editor)),
            confirm_delete_profile: None,
        });
    }

    /// Returns `true` when `name` exists in `self.config.profiles` but is not defined in global
    /// `~/.config/entropy/config.toml` (i.e. it came only from project `.entropy/config.toml`).
    pub(crate) fn is_profile_project_only(&self, name: &str) -> bool {
        if cfg!(test) {
            return false;
        }
        let Some(path) = EntropyConfig::global_path() else {
            return false;
        };
        if !path.exists() {
            return self.config.profiles.contains_key(name);
        }
        EntropyConfig::load_file(&path)
            .map(|g| !g.profiles.contains_key(name))
            .unwrap_or(false)
    }

    /// Saves a created or edited `[profiles.<name>]` entry to `path` and updates `self.config`.
    pub fn save_custom_endpoint_profile_to(
        &mut self,
        path: &Path,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if let Some(orig) = original_name
                && orig != name
            {
                let was_default = global.profile.as_deref() == Some(orig);
                global.remove_profile(orig);
                if was_default {
                    global.profile = Some(name.clone());
                }
                rewrite_profile_references(global, orig, &name);
            }
            global.upsert_profile(name.clone(), profile.clone());
        })?;
        self.apply_profile_mutation_in_memory(original_name, name, profile);
        Ok(())
    }

    /// Saves a created or edited `[profiles.<name>]` entry to `~/.config/entropy/config.toml`
    /// (skipped in unit tests unless using [`Self::save_custom_endpoint_profile_to`]) and updates
    /// `self.config` in memory.
    pub fn save_custom_endpoint_profile(
        &mut self,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) -> Result<(), String> {
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            return self.save_custom_endpoint_profile_to(&path, original_name, name, profile);
        }
        self.apply_profile_mutation_in_memory(original_name, name, profile);
        Ok(())
    }

    fn apply_profile_mutation_in_memory(
        &mut self,
        original_name: Option<&str>,
        name: String,
        profile: entropy::ProfileConfig,
    ) {
        if let Some(orig) = original_name
            && orig != name
        {
            let was_default = self.config.profile.as_deref() == Some(orig);
            self.config.remove_profile(orig);
            if was_default {
                self.config.profile = Some(name.clone());
            }
            rewrite_profile_references(&mut self.config, orig, &name);
            if self.connection.profile.as_deref() == Some(orig) {
                self.connection.profile = Some(name.clone());
            }
        }
        self.config.upsert_profile(name, profile);
        self.slash_suggest_cache.borrow_mut().valid = false;
    }

    /// Removes `[profiles.<name>]` from `path` and updates `self.config`. Returns `Ok(false)` if
    /// `name` was not present in `path` (e.g. defined only in project `.entropy/config.toml`).
    pub fn delete_custom_endpoint_profile_from(
        &mut self,
        path: &Path,
        name: &str,
    ) -> Result<bool, String> {
        let mut removed = false;
        mutate_global_config_file(path, |global| {
            removed = global.remove_profile(name).is_some();
        })?;
        if removed {
            self.config.remove_profile(name);
            if self.connection.profile.as_deref() == Some(name) {
                self.connection.profile = None;
            }
            self.slash_suggest_cache.borrow_mut().valid = false;
        }
        Ok(removed)
    }

    /// Removes `[profiles.<name>]` from `~/.config/entropy/config.toml` and `self.config`.
    pub fn delete_custom_endpoint_profile(&mut self, name: &str) -> Result<bool, String> {
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            return self.delete_custom_endpoint_profile_from(&path, name);
        }
        let removed = self.config.remove_profile(name).is_some();
        if removed {
            if self.connection.profile.as_deref() == Some(name) {
                self.connection.profile = None;
            }
            self.slash_suggest_cache.borrow_mut().valid = false;
        }
        Ok(removed)
    }

    /// Builds the ordered list of switchable targets for `/provider` (profiles, add custom, local auto/servers, cloud APIs).
    pub fn provider_options(&self) -> Vec<ProviderOption> {
        let mut out = Vec::new();

        // 1. User-defined `[profiles.<name>]` from global + project config.toml.
        for (name, prof) in &self.config.profiles {
            let preset = prof.provider.as_deref().and_then(find_provider_preset);
            let env_name = prof
                .api_key_env
                .as_deref()
                .or_else(|| preset.and_then(|p| p.api_key_env));
            let is_active = self.connection.profile.as_deref() == Some(name.as_str());
            let has_active_key = is_active && !self.connection.api_key.trim().is_empty();
            let has_auth_header = entropy::RequestOverrides {
                headers: prof.headers.clone(),
                ..Default::default()
            }
            .has_auth_header();
            let has_key = prof.api_key.as_deref().is_some_and(|k| !k.trim().is_empty())
                || prof
                    .api_key_env
                    .as_deref()
                    .is_some_and(|e| std::env::var(e).is_ok_and(|v| !v.trim().is_empty()))
                || (prof.api_key_env.is_none()
                    && preset.is_some_and(|p| p.has_env_api_key()))
                || has_auth_header
                || has_active_key;
            let is_local = preset.is_some_and(|p| p.is_local)
                || (env_name.is_none()
                    && prof
                        .base_url
                        .as_deref()
                        .is_some_and(entropy::is_local_url));
            let status = if is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = env_name {
                format!("set {env}")
            } else {
                "custom".into()
            };
            let wire_tag = prof
                .wire
                .filter(|w| *w != WireProtocol::OpenAiCompletions)
                .map(|w| w.label());
            let base_detail = match (&prof.model, &prof.provider, &prof.base_url) {
                (Some(m), Some(p), _) => format!("{p} · {m}"),
                (Some(m), None, Some(u)) => format!("{m} · {u}"),
                (Some(m), None, None) => m.clone(),
                (None, Some(p), _) => p.clone(),
                (None, None, Some(u)) => u.clone(),
                (None, None, None) => "profile".into(),
            };
            let detail = match wire_tag {
                Some(wt) => format!("{wt} · {base_detail}"),
                None => base_detail,
            };
            out.push(ProviderOption {
                target: name.clone(),
                kind: ProviderTarget::Profile(name.clone()),
                label: name.clone(),
                category: "Profile",
                detail,
                status,
                key_ready: is_local || has_key || env_name.is_none(),
                is_active,
            });
        }

        // 2. Built-in custom endpoint creator shortcut (local, LAN, or remote API).
        out.push(ProviderOption {
            target: "add".into(),
            kind: ProviderTarget::AddCustom,
            label: "+ Add custom endpoint…".into(),
            category: "Custom",
            detail: "Local, LAN, or remote OpenAI / Anthropic / Gemini API".into(),
            status: "Ctrl+A".into(),
            key_ready: true,
            is_active: false,
        });

        // 2. Local auto-discovery shortcut.
        let auto_active = self.connection.auto_detected && self.connection.profile.is_none();
        let auto_status = if auto_active {
            if self.connection.connecting {
                "scanning…".into()
            } else if self.connection.reachable {
                format!("auto · {}", self.connection.source_label)
            } else {
                "auto · offline".into()
            }
        } else {
            "auto".into()
        };
        out.push(ProviderOption {
            target: "local".into(),
            kind: ProviderTarget::AutoLocal,
            label: "Auto-detect local servers".into(),
            category: "Local",
            detail: "Agent Superviser, llama-server, LM Studio, Ollama, oMLX, Unsloth".into(),
            status: auto_status,
            key_ready: true,
            is_active: auto_active,
        });

        // 3. Built-in local & cloud presets.
        for preset in BUILTIN_PROVIDERS {
            let has_env_key = preset.has_env_api_key();
            let has_saved_key = self.config.provider.as_deref() == Some(preset.id)
                && self
                    .config
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty());
            let has_active_key = self.connection.profile.is_none()
                && self.connection.provider.as_deref() == Some(preset.id)
                && !self.connection.api_key.trim().is_empty();
            let has_key = has_env_key || has_saved_key || has_active_key;
            let status = if preset.is_local {
                "local".into()
            } else if has_key {
                "✓ key set".into()
            } else if let Some(env) = preset.api_key_env {
                format!("set {env}")
            } else {
                "ready".into()
            };
            let is_active = !auto_active
                && self.connection.profile.is_none()
                && self.connection.provider.as_deref() == Some(preset.id);
        let detail = preset
                .default_model
                .map(|m| {
                    if preset.wire != WireProtocol::OpenAiCompletions {
                        format!("{} · {} · {m}", preset.wire.label(), preset.base_url)
                    } else {
                        format!("{} · default {m}", preset.base_url)
                    }
                })
                .unwrap_or_else(|| preset.base_url.to_string());
            out.push(ProviderOption {
                target: preset.id.to_string(),
                kind: ProviderTarget::Preset(preset.id),
                label: preset.label.to_string(),
                category: if preset.is_local { "Local" } else { "API" },
                detail,
                status,
                key_ready: preset.is_local || has_key,
                is_active,
            });
        }

        out
    }

    /// Toggles read-only Plan mode (disables `edit`/`write`/`bash` tools and shrinks tool schema tokens).
    /// Returns `CommandAction::McpReconnect` when configured MCP servers should be re-filtered.
    pub fn toggle_plan_mode(&mut self) -> CommandAction {
        if self.plan_mode && !self.build_capabilities.edits && !self.build_capabilities.bash {
            self.push_notice(
                "Cannot switch to Build mode when both edits and bash are disabled by CLI flags (`--no-edits --no-bash`).",
                true,
            );
            return CommandAction::None;
        }
        let prev_edits = self.capabilities.edits;
        let prev_bash = self.capabilities.bash;
        self.plan_mode = !self.plan_mode;
        if self.plan_mode {
            let exited_minimal = if self.minimal_context {
                self.was_minimal_before_plan = true;
                self.minimal_context = false;
                if let Some(prev) = self.saved_approvals_before_minimal.take() {
                    self.approvals = prev;
                }
                true
            } else {
                self.was_minimal_before_plan = false;
                false
            };
            self.capabilities.edits = false;
            self.capabilities.bash = false;
            let extra = if exited_minimal {
                " Paused minimal context mode and restored approvals."
            } else {
                ""
            };
            self.push_notice(
                format!(
                    "Switched to Plan mode (read-only: `read`, `glob`, `grep`, `subagent`; fewer schema tokens). Press Shift+Tab or `/plan` to return to Build mode.{extra}"
                ),
                false,
            );
        } else {
            self.capabilities = self.build_capabilities;
            let config_wants_minimal = self
                .config
                .effective_minimal_context_for_active_profile(
                    self.connection.profile.as_deref(),
                );
            let restore_minimal = (self.was_minimal_before_plan
                || (self.minimal_context_user_override != Some(false)
                    && (self.cli_overrides.minimal_context || config_wants_minimal)))
                && self.capabilities.bash
                && self.capabilities.edits;
            self.was_minimal_before_plan = false;
            if restore_minimal && !self.minimal_context {
                self.saved_approvals_before_minimal = Some(self.approvals);
                self.minimal_context = true;
                if self.cli_overrides.approvals.is_none() {
                    self.approvals = ApprovalPolicy::Never;
                }
                self.push_notice(
                    "Switched to Build mode — restored minimal context mode (bash-only).",
                    false,
                );
            } else {
                self.push_notice("Switched to Build mode (edits & commands enabled).", false);
            }
        }
        // Optional per-mode profile pinning (`[modes]` in config.toml: e.g. cloud model for Plan,
        // local model for Build). Zero overhead when `[modes]` is unset.
        let target_profile = if self.plan_mode {
            self.config.modes.plan_profile.as_deref()
        } else {
            self.config.modes.build_profile.as_deref()
        }
        .map(str::trim)
        .filter(|s| !s.is_empty());
        let reconnect_mcp = !self.config.mcp.is_empty()
            && (prev_edits != self.capabilities.edits || prev_bash != self.capabilities.bash);
        if let Some(prof_name) = target_profile
            && self.connection.profile.as_deref() != Some(prof_name)
        {
            let spec = ConnectionSpec::from_cli_and_config(
                &self.config,
                Some(prof_name.to_string()),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .with_stream_idle_timeout_override(self.cli_overrides.stream_idle_timeout_secs);
            self.connection.connecting = true;
            self.pin_after_connect = false;
            self.persist_after_connect = false;
            self.persist_api_key_after_connect = false;
            let mode_name = if self.plan_mode { "Plan" } else { "Build" };
            self.push_notice(
                format!("{mode_name} mode pinned to profile `{prof_name}` — switching…"),
                false,
            );
            return if reconnect_mcp {
                CommandAction::ConnectAndMcpReconnect(spec)
            } else {
                CommandAction::Connect(spec)
            };
        }
        if reconnect_mcp {
            CommandAction::McpReconnect
        } else {
            CommandAction::None
        }
    }

    /// Enables Minimal Context (bash-only) mode after the user acknowledges the security warning.
    /// Switches exposed tools to `bash` only, turns off interactive approvals (`Never`), keeps
    /// catastrophic + non-`/tmp` recursive `rm` safety guards active, and optionally enables
    /// workspace OS sandboxing.
    pub fn enable_minimal_context(&mut self, enable_sandbox: bool) {
        if !self.build_capabilities.bash || !self.build_capabilities.edits {
            self.push_notice(
                "Cannot enable minimal context mode when shell execution or file edits are disabled (`--no-bash` / `--no-edits`).",
                true,
            );
            return;
        }
        if enable_sandbox && !self.sandbox.is_enabled() {
            if let Err(err) =
                entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::Workspace)
            {
                self.push_notice(
                    format!(
                        "Cannot enable OS sandbox (`workspace`): {err}. Minimal context mode was not enabled."
                    ),
                    true,
                );
                return;
            }
            self.sandbox = SandboxMode::Workspace;
            self.persistent_runner = None;
        }
        if self.plan_mode {
            self.plan_mode = false;
            self.capabilities = self.build_capabilities;
        }
        if !self.minimal_context {
            self.saved_approvals_before_minimal = Some(self.approvals);
            if !self.toolset.is_bash_only() {
                self.saved_toolset_before_minimal = Some(self.toolset);
            }
        }
        self.minimal_context = true;
        self.minimal_context_user_override = Some(true);
        self.toolset = entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal);
        self.toolset_user_override = true;
        self.was_minimal_before_plan = false;
        self.approvals = ApprovalPolicy::Never;
        let sb_note = if self.sandbox.is_enabled() {
            format!(" OS sandbox: {}.", self.sandbox.config_value())
        } else {
            " Consider `/sandbox workspace` to confine writes.".into()
        };
        self.push_notice(
            format!(
                "Minimal context mode ON (bash-only, approvals OFF; catastrophic commands & non-/tmp `rm -rf` remain guarded).{sb_note} Use `/minimal off` to restore full tools & approvals."
            ),
            true,
        );
        self.set_warn_toast("Minimal context ON (bash-only)");
    }

    /// Exits Minimal Context (bash-only) mode and restores the prior approval policy.
    pub fn disable_minimal_context(&mut self) {
        if !self.minimal_context {
            self.push_notice("Minimal context mode is already off.", false);
            return;
        }
        self.minimal_context = false;
        self.minimal_context_user_override = Some(false);
        self.toolset = self
            .saved_toolset_before_minimal
            .take()
            .filter(|t| !t.is_bash_only())
            .unwrap_or_default();
        self.toolset_user_override = true;
        let restored = self
            .saved_approvals_before_minimal
            .take()
            .unwrap_or(ApprovalPolicy::Commands);
        self.approvals = restored;
        if restored != ApprovalPolicy::Never {
            self.sessions.set_auto_allow_session(false);
        }
        let policy_label = match restored {
            ApprovalPolicy::Commands => "commands",
            ApprovalPolicy::Everything => "everything",
            ApprovalPolicy::Never => "never",
        };
        self.push_notice(
            format!(
                "Minimal context mode OFF — restored full toolset and approvals (`{policy_label}`)."
            ),
            false,
        );
        self.set_toast("Minimal context OFF");
    }

    /// Returns the effective [`entropy::ToolSet`] after enforcing Plan mode and hard capability bounds.
    pub fn effective_toolset(&self) -> entropy::ToolSet {
        let mut ts = if self.plan_mode {
            entropy::ToolSet::from_preset(entropy::ToolPreset::ReadOnly)
        } else if self.minimal_context && self.capabilities.bash && self.capabilities.edits {
            entropy::ToolSet::from_preset(entropy::ToolPreset::Minimal)
        } else {
            self.toolset
        };
        if !self.capabilities.edits {
            ts.write = false;
            ts.edit = false;
            ts.apply_patch = false;
        }
        if !self.capabilities.bash {
            ts.bash = false;
        }
        if !self.capabilities.subagents {
            ts.subagent = false;
            ts.swarm = false;
        }
        ts
    }

    /// Opens the interactive `/tools` overlay pre-populated with the active toolset.
    pub fn open_tools_overlay(&mut self) {
        self.transcript_selection = None;
        self.overlay_scroll = 0;
        self.overlay = Some(Overlay::Tools {
            draft: self.effective_toolset(),
            selected: 0,
        });
    }

    /// Opens the interactive `/mcp` management overlay pre-populated with configured MCP servers.
    pub fn open_mcp_overlay(&mut self) {
        self.transcript_selection = None;
        self.overlay_scroll = 0;
        let mut draft_enabled = std::collections::BTreeMap::new();
        let mut draft_trust_ro = std::collections::BTreeMap::new();
        let mut draft_disabled_tools = std::collections::BTreeMap::new();
        for (name, cfg) in &self.config.mcp {
            draft_enabled.insert(name.clone(), cfg.enabled);
            draft_trust_ro.insert(name.clone(), cfg.trust_readonly_hints);
            let disabled_set: std::collections::BTreeSet<String> =
                cfg.disabled_tools.iter().cloned().collect();
            draft_disabled_tools.insert(name.clone(), disabled_set);
        }
        self.overlay = Some(Overlay::Mcp(McpOverlayState {
            draft_enabled,
            draft_trust_ro,
            draft_disabled_tools,
            selected: 0,
            confirm_delete: None,
            add_form: None,
            detail: None,
            tab: 0,
        }));
    }

    /// Returns ALL discovered tools (enabled and disabled) for `server_name`, falling back to
    /// `self.mcp_statuses` when `self.mcp_manager` is absent (e.g., offline or unit tests).
    pub fn mcp_server_all_tools(&self, server_name: &str) -> Vec<entropy::McpToolInfo> {
        if let Some(mgr) = &self.mcp_manager {
            let mut tools: Vec<entropy::McpToolInfo> = mgr
                .all_live_tools()
                .into_iter()
                .filter(|t| t.server == server_name)
                .collect();
            tools.sort_by(|a, b| a.remote_name.cmp(&b.remote_name));
            return tools;
        }
        let Some(st) = self.mcp_statuses.iter().find(|s| s.name == server_name) else {
            return Vec::new();
        };
        let prefix = format!("mcp__{server_name}__");
        let mut tools: Vec<entropy::McpToolInfo> = st
            .tools
            .iter()
            .map(|raw| {
                let remote = raw.strip_prefix(&prefix).unwrap_or(raw).to_string();
                let qualified = if raw.starts_with("mcp__") {
                    raw.clone()
                } else {
                    format!("{prefix}{raw}")
                };
                entropy::McpToolInfo {
                    qualified_name: qualified,
                    server: server_name.to_string(),
                    remote_name: remote,
                    description: String::new(),
                    input_schema: serde_json::json!({"type": "object"}),
                    read_only_hint: None,
                    destructive_hint: None,
                }
            })
            .collect();
        tools.sort_by(|a, b| a.remote_name.cmp(&b.remote_name));
        tools
    }

    /// Filters `mcp_server_all_tools(server_name)` case-insensitively by `filter`.
    pub fn mcp_filtered_server_tools(
        &self,
        server_name: &str,
        filter: &str,
    ) -> Vec<entropy::McpToolInfo> {
        let tools = self.mcp_server_all_tools(server_name);
        let q = filter.trim().to_ascii_lowercase();
        if q.is_empty() {
            return tools;
        }
        tools
            .into_iter()
            .filter(|t| {
                t.remote_name.to_ascii_lowercase().contains(&q)
                    || t.qualified_name.to_ascii_lowercase().contains(&q)
                    || t.description.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }

    /// Returns live discovered resources for `server_name`.
    pub fn mcp_server_resources(&self, server_name: &str) -> Vec<entropy::McpResourceInfo> {
        let Some(mgr) = &self.mcp_manager else {
            return Vec::new();
        };
        let mut res: Vec<entropy::McpResourceInfo> = mgr
            .live_resources()
            .into_iter()
            .filter(|r| r.server == server_name)
            .collect();
        res.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.uri.cmp(&b.uri)));
        res
    }

    /// Returns live discovered prompts for `server_name`.
    pub fn mcp_server_prompts(&self, server_name: &str) -> Vec<entropy::McpPromptInfo> {
        let Some(mgr) = &self.mcp_manager else {
            return Vec::new();
        };
        let mut prm: Vec<entropy::McpPromptInfo> = mgr
            .live_prompts()
            .into_iter()
            .filter(|p| p.server == server_name)
            .collect();
        prm.sort_by(|a, b| a.name.cmp(&b.name));
        prm
    }

    /// Returns the sorted list of MCP server names displayed in `Overlay::Mcp` (union of
    /// configured servers in `self.config.mcp` and any live/test statuses).
    pub fn mcp_overlay_server_names(&self) -> Vec<String> {
        let mut names: std::collections::BTreeSet<String> =
            self.config.mcp.keys().cloned().collect();
        if let Some(mgr) = &self.mcp_manager {
            for st in mgr.live_statuses() {
                names.insert(st.name);
            }
        } else {
            for st in &self.mcp_statuses {
                names.insert(st.name.clone());
            }
        }
        names.into_iter().collect()
    }

    /// Returns `true` when `mcp_state`'s draft toggles differ from `self.config.mcp`.
    pub fn mcp_draft_has_changes(&self, mcp_state: &McpOverlayState) -> bool {
        self.config.mcp.iter().any(|(name, cfg)| {
            let cur_disabled: std::collections::BTreeSet<&str> =
                cfg.disabled_tools.iter().map(String::as_str).collect();
            let draft_disabled_differs = mcp_state.draft_disabled_tools.get(name).is_some_and(|set| {
                set.len() != cur_disabled.len()
                    || set.iter().any(|item| !cur_disabled.contains(item.as_str()))
            });
            mcp_state
                .draft_enabled
                .get(name)
                .is_some_and(|&en| en != cfg.enabled)
                || mcp_state
                    .draft_trust_ro
                    .get(name)
                    .is_some_and(|&tr| tr != cfg.trust_readonly_hints)
                || draft_disabled_differs
        })
    }

    /// Applies draft MCP server toggles (`enabled`, `trust_readonly_hints`, and per-server
    /// `disabled_tools`) to the current session and optionally saves them to
    /// `~/.config/entropy/config.toml`.
    ///
    /// Per-tool `disabled_tools` changes take effect immediately on the live `McpManager` without
    /// reconnecting; returns `true` only when server-level `enabled` or `trust_readonly_hints`
    /// changed and requires a reconnect.
    pub fn apply_mcp_draft(
        &mut self,
        draft_enabled: &std::collections::BTreeMap<String, bool>,
        draft_trust_ro: &std::collections::BTreeMap<String, bool>,
        draft_disabled_tools: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>,
        save_global: bool,
    ) -> bool {
        let mut changed_servers: Vec<(String, entropy::McpServerConfig)> = Vec::new();
        let mut needs_reconnect = false;
        for (name, cfg) in &mut self.config.mcp {
            let next_en = draft_enabled.get(name).copied().unwrap_or(cfg.enabled);
            let next_ro = draft_trust_ro
                .get(name)
                .copied()
                .unwrap_or(cfg.trust_readonly_hints);
            let next_disabled: Vec<String> = draft_disabled_tools
                .get(name)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_else(|| cfg.disabled_tools.clone());
            let mut cur_sorted = cfg.disabled_tools.clone();
            cur_sorted.sort();
            cur_sorted.dedup();
            let server_level_changed =
                next_en != cfg.enabled || next_ro != cfg.trust_readonly_hints;
            let tools_changed = next_disabled != cur_sorted;
            if server_level_changed || tools_changed {
                cfg.enabled = next_en;
                cfg.trust_readonly_hints = next_ro;
                cfg.disabled_tools = next_disabled;
                changed_servers.push((name.clone(), cfg.clone()));
                if server_level_changed {
                    needs_reconnect = true;
                }
            }
        }

        // Push per-tool disabled sets immediately into the live McpManager (no reconnect needed,
        // and even when a reconnect is triggered this hides newly disabled tools immediately).
        if !changed_servers.is_empty()
            && let Some(mgr) = &self.mcp_manager
        {
            let live_map: HashMap<String, HashSet<String>> = self
                .config
                .mcp
                .iter()
                .filter(|(_, c)| !c.disabled_tools.is_empty())
                .map(|(k, c)| (k.clone(), c.disabled_tools.iter().cloned().collect()))
                .collect();
            mgr.set_disabled_tools(live_map);
            self.mcp_statuses = mgr.live_statuses();
            self.slash_suggest_cache.borrow_mut().valid = false;
        }

        if save_global
            && !changed_servers.is_empty()
            && !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = mutate_global_config_file(&path, |global| {
                for (name, updated) in &changed_servers {
                    if let Some(existing) = global.mcp.get_mut(name) {
                        existing.enabled = updated.enabled;
                        existing.trust_readonly_hints = updated.trust_readonly_hints;
                        existing.disabled_tools = updated.disabled_tools.clone();
                    } else {
                        global.mcp.insert(name.clone(), updated.clone());
                    }
                }
            })
        {
            self.set_warn_toast(format!("Applied to session, but couldn't save config: {err}"));
            return needs_reconnect;
        }

        if changed_servers.is_empty() {
            return false;
        }
        let enabled_count = self.config.mcp.values().filter(|c| c.enabled).count();
        let total = self.config.mcp.len();
        let disabled_tool_total: usize = self
            .config
            .mcp
            .values()
            .map(|c| c.disabled_tools.len())
            .sum();
        let tool_note = if disabled_tool_total > 0 {
            format!(
                ", {disabled_tool_total} tool{} disabled",
                if disabled_tool_total == 1 { "" } else { "s" }
            )
        } else {
            String::new()
        };
        let reconn_suffix = if needs_reconnect {
            " Reconnecting…"
        } else {
            " Applied live."
        };
        if save_global {
            self.push_notice(
                format!(
                    "Saved MCP settings to ~/.config/entropy/config.toml ({enabled_count}/{total} enabled{tool_note}).{reconn_suffix}"
                ),
                false,
            );
            self.set_toast(format!("Saved MCP ({enabled_count}/{total} enabled{tool_note})"));
        } else {
            self.push_notice(
                format!(
                    "Updated MCP settings for this session ({enabled_count}/{total} enabled{tool_note}).{reconn_suffix}"
                ),
                false,
            );
            self.set_toast(format!("MCP: {enabled_count}/{total} enabled{tool_note}"));
        }
        needs_reconnect
    }

    /// Validates and adds (or updates) a configured MCP server from `McpAddForm`.
    pub fn add_mcp_server_from_form(
        &mut self,
        form: &McpAddForm,
        save_global: bool,
    ) -> Result<String, String> {
        let name = form.name.trim().to_string();
        if name.is_empty() {
            return Err("Server name is required (e.g. `github` or `filesystem`).".into());
        }
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err("Name may only contain letters, digits, `-`, `_`, and `.`.".into());
        }
        let target = form.target.trim();
        let cfg = if form.is_http {
            if !(target.starts_with("http://") || target.starts_with("https://")) {
                return Err("HTTP endpoint URL must start with `http://` or `https://`.".into());
            }
            let bearer_env = form.bearer_token_env.trim();
            if !bearer_env.is_empty()
                && !bearer_env
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err(
                    "Bearer token env var must be an identifier (e.g. `GITHUB_TOKEN`).".into(),
                );
            }
            entropy::McpServerConfig {
                url: Some(target.to_string()),
                bearer_token_env: (!bearer_env.is_empty()).then(|| bearer_env.to_string()),
                enabled: true,
                ..Default::default()
            }
        } else {
            let Some((command, args)) = parse_mcp_command_line(target) else {
                return Err("Command is required (e.g. `npx -y @modelcontextprotocol/server-filesystem .`).".into());
            };
            entropy::McpServerConfig {
                command,
                args,
                enabled: true,
                ..Default::default()
            }
        };

        if save_global && !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.mcp.insert(name.clone(), cfg.clone());
            })?;
        }
        self.config.mcp.insert(name.clone(), cfg);
        let scope = if save_global {
            "~/.config/entropy/config.toml"
        } else {
            "this session"
        };
        self.push_notice(
            format!("Added MCP server `{name}` ({scope}). Reconnecting…"),
            false,
        );
        self.set_toast(format!("Added MCP `{name}`"));
        Ok(name)
    }

    /// Removes a configured MCP server from the active session and (when not in test) from
    /// global `~/.config/entropy/config.toml`.
    pub fn remove_mcp_server(&mut self, name: &str) -> Result<(), String> {
        if self.config.mcp.remove(name).is_none() {
            return Err(format!("MCP server `{name}` is not in config."));
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.mcp.remove(name);
            })?;
        }
        self.push_notice(format!("Removed MCP server `{name}`. Reconnecting…"), false);
        self.set_toast(format!("Removed MCP `{name}`"));
        Ok(())
    }

    /// Enables the global `mcp` tool category in `self.toolset` (when not in Minimal mode).
    /// Returns `true` if MCP servers should reconnect.
    pub fn enable_global_mcp_tool(&mut self) -> bool {
        if self.minimal_context {
            self.set_warn_toast("MCP is suppressed in Minimal mode (run `/minimal off`).");
            return false;
        }
        if self.toolset.mcp {
            return false;
        }
        self.toolset.mcp = true;
        self.toolset_user_override = true;
        self.push_notice("Enabled MCP tools in active toolset. Reconnecting…", false);
        self.set_toast("MCP tools enabled");
        true
    }

    /// Applies a chosen [`entropy::ToolSet`] for the current session.
    ///
    /// When switching into `Minimal` (bash-only) mode interactively with `require_minimal_confirm`,
    /// opens `Overlay::MinimalConfirm` so the user explicitly confirms automatic approvals.
    /// Returns `true` if MCP servers should be reconnected (e.g. MCP was just enabled/re-enabled).
    pub fn apply_toolset(
        &mut self,
        mut next: entropy::ToolSet,
        require_minimal_confirm: bool,
    ) -> bool {
        if !self.build_capabilities.edits {
            next.write = false;
            next.edit = false;
            next.apply_patch = false;
        }
        if !self.build_capabilities.bash {
            next.bash = false;
        }
        if !self.build_capabilities.subagents {
            next.subagent = false;
            next.swarm = false;
        }

        let prev_mcp = !self.minimal_context && self.toolset.mcp;
        if next.is_bash_only() {
            if !self.build_capabilities.bash || !self.build_capabilities.edits {
                self.push_notice(
                    "Cannot enable Minimal (bash-only) preset when shell execution or file editing is disabled (`--no-bash` / `--no-edits`).",
                    true,
                );
                return false;
            }
            if !self.minimal_context && require_minimal_confirm {
                self.overlay_scroll = 0;
                self.overlay = Some(Overlay::MinimalConfirm);
                return false;
            }
            if !self.minimal_context {
                self.enable_minimal_context(false);
            }
            return false;
        }

        // Switching to a non-minimal toolset.
        let was_minimal = self.minimal_context;
        if was_minimal {
            self.minimal_context = false;
            self.minimal_context_user_override = Some(false);
            if self.cli_overrides.approvals.is_none()
                && let Some(prev) = self.saved_approvals_before_minimal.take()
            {
                self.approvals = prev;
                if prev != ApprovalPolicy::Never {
                    self.sessions.set_auto_allow_session(false);
                }
            }
        }
        if self.plan_mode && !next.is_read_only() {
            self.plan_mode = false;
            self.capabilities = self.build_capabilities;
        }
        self.toolset = next;
        self.toolset_user_override = true;
        self.saved_toolset_before_minimal = None;

        let lsp_avail = self.lsp_manager.is_some();
        let est_tok = next.estimated_schema_tokens(
            self.config.edit_mode.unwrap_or_default(),
            lsp_avail,
        );
        let label = next.preset_label();
        let count = next.enabled_count();
        self.push_notice(
            format!("Toolset set to {label} ({count} enabled · ~{est_tok} schema tok)."),
            false,
        );
        self.set_toast(format!("Tools: {label} (~{est_tok} tok)"));

        !self.config.mcp.is_empty() && (!prev_mcp && next.mcp)
    }

    /// Applies a toolset (and optionally saves it to global/model/profile config), prompting with
    /// [`Overlay::WebToolsConfirm`] when enabling `web_search` / `web_fetch` while the OS sandbox
    /// is either `off` (untrusted web prompt-injection warning) or `workspace` (offline).
    pub fn apply_toolset_with_confirm(
        &mut self,
        next: entropy::ToolSet,
        save_target: ToolSaveTarget,
    ) -> bool {
        let enabling_web = next.has_web_tools()
            && (!self.effective_toolset().has_web_tools()
                || self.sandbox == SandboxMode::Workspace);
        if enabling_web && self.sandbox != SandboxMode::WorkspaceNet {
            self.overlay_scroll = 0;
            self.overlay = Some(Overlay::WebToolsConfirm {
                pending_toolset: next,
                save_target,
                offline_sandbox: self.sandbox == SandboxMode::Workspace,
            });
            return false;
        }
        self.commit_toolset_with_save(next, save_target, true)
    }

    /// Completes [`Overlay::WebToolsConfirm`], optionally switching the OS sandbox to
    /// `workspace-net` before applying and saving `pending`.
    pub fn confirm_web_tools(
        &mut self,
        enable_workspace_net: bool,
        pending: entropy::ToolSet,
        save_target: ToolSaveTarget,
    ) -> bool {
        if enable_workspace_net && self.sandbox != SandboxMode::WorkspaceNet {
            if let Err(err) =
                entropy::SandboxedShellRunner::check_available_for_mode(SandboxMode::WorkspaceNet)
            {
                self.push_notice(
                    format!(
                        "Cannot enable OS sandbox (`workspace-net`): {err}. Keeping current sandbox (`{}`).",
                        self.sandbox.config_value()
                    ),
                    true,
                );
            } else {
                self.sandbox = SandboxMode::WorkspaceNet;
                self.persistent_runner = None;
                self.push_notice(
                    "OS sandbox switched to `workspace-net` (workspace+temp writes, outbound web allowed).",
                    false,
                );
            }
        }
        self.commit_toolset_with_save(pending, save_target, true)
    }

    fn commit_toolset_with_save(
        &mut self,
        next: entropy::ToolSet,
        save_target: ToolSaveTarget,
        require_minimal_confirm: bool,
    ) -> bool {
        match save_target {
            ToolSaveTarget::SessionOnly => self.apply_toolset(next, require_minimal_confirm),
            ToolSaveTarget::Global => match self.save_toolset_global(next) {
                Ok(()) => {
                    let label = next.preset_label();
                    let reconnect = self.apply_toolset(next, require_minimal_confirm);
                    self.push_notice(
                        format!(
                            "Saved {label} as global default toolset in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved global default: {label}"));
                    reconnect
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
            ToolSaveTarget::Model => match self.save_toolset_for_model(next) {
                Ok(model_name) => {
                    let label = next.preset_label();
                    let reconnect = self.apply_toolset(next, require_minimal_confirm);
                    self.push_notice(
                        format!(
                            "Saved {label} toolset for model `{model_name}` in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved {label} for {model_name}"));
                    reconnect
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
            ToolSaveTarget::Profile => match self.save_toolset_for_profile(next) {
                Ok(prof_name) => {
                    let label = next.preset_label();
                    let reconnect = self.apply_toolset(next, require_minimal_confirm);
                    self.push_notice(
                        format!(
                            "Saved {label} toolset for profile `{prof_name}` in ~/.config/entropy/config.toml."
                        ),
                        false,
                    );
                    self.set_toast(format!("Saved {label} for profile {prof_name}"));
                    reconnect
                }
                Err(err) => {
                    self.set_warn_toast(err);
                    false
                }
            },
        }
    }

    /// Saves `ts` as the default `[toolset]` in global `~/.config/entropy/config.toml`.
    pub fn save_toolset_global(&mut self, ts: entropy::ToolSet) -> Result<(), String> {
        let cfg_ts = ts.to_config();
        self.config.toolset = cfg_ts.clone();
        if ts.is_bash_only() {
            self.config.minimal_context = Some(true);
        } else if self.config.minimal_context == Some(true) {
            self.config.minimal_context = None;
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                global.toolset = cfg_ts.clone();
                if ts.is_bash_only() {
                    global.minimal_context = Some(true);
                } else if global.minimal_context == Some(true) {
                    global.minimal_context = None;
                }
            })?;
        }
        Ok(())
    }

    /// Saves `ts` for the active model under `[model_tools."<model>"]` in global `config.toml`.
    pub fn save_toolset_for_model(&mut self, ts: entropy::ToolSet) -> Result<String, String> {
        let key = self.connection.model.trim().to_string();
        if key.is_empty() {
            return Err("No active model selected.".into());
        }
        let cfg_ts = ts.to_config();
        let stale: Vec<String> = self
            .config
            .model_tools
            .keys()
            .filter(|k| k.trim().eq_ignore_ascii_case(&key))
            .cloned()
            .collect();
        for k in stale {
            self.config.model_tools.remove(&k);
        }
        self.config.model_tools.insert(key.clone(), cfg_ts.clone());
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                let stale: Vec<String> = global
                    .model_tools
                    .keys()
                    .filter(|k| k.trim().eq_ignore_ascii_case(&key))
                    .cloned()
                    .collect();
                for k in stale {
                    global.model_tools.remove(&k);
                }
                global.model_tools.insert(key.clone(), cfg_ts.clone());
            })?;
        }
        Ok(key)
    }

    /// Saves `ts` for the active named profile under `[profiles.<name>.toolset]` in global `config.toml`.
    pub fn save_toolset_for_profile(&mut self, ts: entropy::ToolSet) -> Result<String, String> {
        let Some(prof_name) = self
            .connection
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            return Err("No named profile active.".into());
        };
        let cfg_ts = ts.to_config();
        if let Some(prof) = self.config.profiles.get_mut(&prof_name) {
            prof.toolset = cfg_ts.clone();
            prof.minimal_context = None;
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
        {
            mutate_global_config_file(&path, |global| {
                if let Some(prof) = global.profiles.get_mut(&prof_name) {
                    prof.toolset = cfg_ts.clone();
                    prof.minimal_context = None;
                }
            })?;
        }
        Ok(prof_name)
    }

    /// Synchronizes `toolset` and `minimal_context` (plus approval policy) when the active profile
    /// or model changes.
    pub(crate) fn sync_minimal_context_for_active_profile(&mut self) {
        if self.cli_overrides.minimal_context || self.cli_overrides.toolset.is_some() || self.plan_mode {
            return;
        }
        if !self.capabilities.bash || !self.capabilities.edits {
            return;
        }
        let active_model = (!self.connection.model.trim().is_empty())
            .then_some(self.connection.model.as_str());
        let model_explicit = active_model
            .and_then(|m| self.config.lookup_model_toolset(m))
            .is_some_and(|t| !t.is_empty());
        let profile_explicit = self
            .connection
            .profile
            .as_deref()
            .and_then(|name| self.config.profiles.get(name))
            .is_some_and(|p| p.minimal_context.is_some() || !p.toolset.is_empty());
        if (self.minimal_context_user_override.is_some() || self.toolset_user_override)
            && !profile_explicit
            && !model_explicit
        {
            return;
        }
        let resolved = self
            .config
            .effective_toolset(self.connection.profile.as_deref(), active_model);
        let target = resolved.is_bash_only();
        let source_label = if model_explicit {
            format!("model `{}`", active_model.unwrap_or(""))
        } else if let Some(p) = self.connection.profile.as_deref() {
            format!("profile `{p}`")
        } else {
            "config".to_string()
        };
        let prev_toolset = self.toolset;
        self.toolset = resolved;
        if target && !self.minimal_context {
            self.saved_approvals_before_minimal = Some(self.approvals);
            if !prev_toolset.is_bash_only() {
                self.saved_toolset_before_minimal = Some(prev_toolset);
            }
            self.minimal_context = true;
            if self.cli_overrides.approvals.is_none() {
                self.approvals = ApprovalPolicy::Never;
            }
            let approvals_note = match self.effective_approvals() {
                ApprovalPolicy::Never => "approvals OFF",
                ApprovalPolicy::Commands => "approvals: commands",
                ApprovalPolicy::Everything => "approvals: everything",
            };
            self.push_notice(
                format!(
                    "Minimal context mode ON via {source_label} (bash-only, {approvals_note}; catastrophic commands & non-/tmp `rm -rf` remain guarded). Use `/minimal off` or `/tools` to restore full tools."
                ),
                true,
            );
            self.set_warn_toast("Minimal context ON (bash-only)");
        } else if !target && self.minimal_context {
            self.minimal_context = false;
            if self.cli_overrides.approvals.is_none()
                && let Some(prev) = self.saved_approvals_before_minimal.take()
            {
                self.approvals = prev;
                if prev != ApprovalPolicy::Never {
                    self.sessions.set_auto_allow_session(false);
                }
            }
            let policy_label = match self.effective_approvals() {
                ApprovalPolicy::Commands => "commands",
                ApprovalPolicy::Everything => "everything",
                ApprovalPolicy::Never => "never",
            };
            self.push_notice(
                format!(
                    "Minimal context mode OFF via {source_label} — restored {} toolset and approvals (`{policy_label}`).",
                    resolved.preset_label()
                ),
                false,
            );
            self.set_toast(format!("Tools: {}", resolved.preset_label()));
        } else if resolved != prev_toolset && (model_explicit || profile_explicit) {
            self.push_notice(
                format!(
                    "Loaded {} toolset via {source_label} ({} tools).",
                    resolved.preset_label(),
                    resolved.enabled_count()
                ),
                false,
            );
            self.set_toast(format!("Tools: {}", resolved.preset_label()));
        }
    }

    pub fn open_skills_overlay(&mut self) {
        self.refresh_skills();
        self.overlay = Some(Overlay::Skills {
            items: self.skills.clone(),
            selected: 0,
            detail_scroll: None,
        });
    }

    pub fn open_skill_reader(&mut self, query: &str) {
        self.refresh_skills();
        let needle = query.trim().trim_start_matches('/');
        if needle.is_empty() {
            self.overlay = Some(Overlay::Skills {
                items: self.skills.clone(),
                selected: 0,
                detail_scroll: (!self.skills.is_empty()).then_some(0),
            });
            return;
        }
        let slug = entropy::skills::slugify(needle);
        let idx = self
            .skills
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(needle) || s.name == slug);
        if let Some(selected) = idx {
            self.overlay = Some(Overlay::Skills {
                items: self.skills.clone(),
                selected,
                detail_scroll: Some(0),
            });
        } else {
            self.push_notice(
                format!(
                    "No discovered skill named `{needle}`. Run `/skills` to browse available skills."
                ),
                true,
            );
        }
    }

    /// Opens the live-preview interactive `/theme` palette picker, remembering the active theme so
    /// pressing `Esc` cleanly restores it.
    pub fn open_themes_overlay(&mut self) {
        let (orig_name, orig_pal) = crate::ui::active_theme_snapshot();
        let entries = crate::ui::all_theme_entries();
        let selected = entries
            .iter()
            .position(|p| p.name.eq_ignore_ascii_case(&orig_name))
            .unwrap_or(0);
        self.overlay = Some(Overlay::Themes {
            selected,
            original_theme: orig_name.to_string(),
            original_palette: orig_pal,
        });
    }

    /// Opens the interactive in-TUI Theme Creator / Editor starting from `target` (or the currently
    /// active theme when `None`).
    pub fn open_theme_editor(
        &mut self,
        target: Option<&str>,
        force_new: bool,
        return_to_picker: bool,
    ) -> Result<(), String> {
        let original = crate::ui::active_theme_snapshot();
        let entries = crate::ui::all_theme_entries();
        let chosen = if let Some(raw) = target.map(str::trim).filter(|s| !s.is_empty()) {
            entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(raw))
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "Unknown base theme `{raw}`. Run `/theme` to see available presets and custom themes."
                    )
                })?
        } else {
            entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(&original.0))
                .cloned()
                .unwrap_or_else(|| entries[0].clone())
        };
        let editing_existing = !force_new && chosen.is_custom;
        let editor =
            crate::ui::ThemeEditorState::from_entry(&chosen, editing_existing, original, return_to_picker);
        self.overlay = Some(Overlay::ThemeEditor(Box::new(editor)));
        Ok(())
    }

    /// Applies and persists the chosen theme preset or custom theme, refusing to overwrite a malformed config.toml.
    pub fn commit_theme_selection(&mut self, name: &str) -> Result<String, String> {
        let applied = crate::ui::set_theme_by_name(name)?;
        let persisted_val = if name.trim().eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(applied.clone())
        };
        self.config.theme = persisted_val.clone();
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = mutate_global_config_file(&path, |global| {
                global.theme = persisted_val;
            })
        {
            self.push_notice(
                format!("Theme applied for this session, but couldn't persist to {}: {err}", path.display()),
                true,
            );
        }
        Ok(applied)
    }

    pub fn switch_to_session(&mut self, id: &str) {
        if id == self.chat.id {
            return;
        }
        match self.store.load(&self.project_id, id) {
            Ok(loaded) => {
                if self.busy {
                    self.sessions.stop(&self.chat.id);
                }
                self.sessions.cancel_all_subagents_for_chat(&self.chat.id);
                self.active_turn_id = self.active_turn_id.wrapping_add(1);
                self.compact_seq = self.compact_seq.wrapping_add(1);
                self.chat = loaded;
                self.reset_transient_session_state(true, true);
                self.emitted_message_count = 0;
                self.busy = false;
                self.hydrate_loaded_session();
                self.scroll_to_bottom();
                self.push_notice(format!("Resumed session \"{}\".", self.chat.title), false);
            }
            Err(err) => {
                self.push_notice(format!("Couldn't open session: {err:#}"), true);
            }
        }
    }

    /// Persists the active connection's provider/profile/endpoint/model choice to `path`
    /// without touching unrelated global settings and refusing to clobber malformed TOML or
    /// write a project-only profile reference into global config.
    pub fn persist_provider_settings_to(&self, path: &Path) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if let Some(profile) = self.connection.profile.as_deref()
                && !global.profiles.contains_key(profile)
                && entropy::find_provider_preset(profile).is_none()
            {
                return;
            }
            commands::apply_connection_to_config(&self.connection, global);
        })
    }

    /// Persists only `model`/`context_window` to `path` when `path` already targets the same
    /// endpoint, so one-off CLI (`--provider`/`--url`) or project `.entropy/config.toml` sessions
    /// never clobber the user's global provider or saved `api_key`.
    pub fn persist_model_settings_to(&self, path: &Path) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            if commands::connection_matches_global_endpoint(&self.connection, global) {
                commands::apply_connection_to_config(&self.connection, global);
            }
        })
    }

    /// Persists the active connection's API key into `path`. Returns `Ok(true)` when written,
    /// or `Ok(false)` when connected to a project-only profile absent from global config.
    pub fn persist_global_api_key_to(&self, path: &Path) -> Result<bool, String> {
        let key = self.connection.api_key.trim().to_string();
        if key.is_empty() {
            return Ok(false);
        }
        if let Some(profile_name) = self.connection.profile.as_deref() {
            let mut found = false;
            mutate_global_config_file(path, |global| {
                if let Some(prof) = global.profiles.get_mut(profile_name) {
                    prof.api_key = Some(key.clone());
                    found = true;
                }
            })?;
            Ok(found)
        } else {
            mutate_global_config_file(path, |global| {
                global.api_key = Some(key.clone());
            })?;
            Ok(true)
        }
    }

    /// Persists the active provider's API key to private global `~/.config/entropy/config.toml`
    /// (`0600`) when explicitly requested by the user in the `/provider` API key dialog.
    pub(crate) fn persist_global_api_key(&mut self) {
        let key = self.connection.api_key.trim().to_string();
        if key.is_empty() {
            return;
        }
        if let Some(profile_name) = self.connection.profile.clone() {
            if let Some(prof) = self.config.profiles.get_mut(&profile_name) {
                prof.api_key = Some(key.clone());
            }
            if !cfg!(test)
                && let Some(path) = EntropyConfig::global_path()
            {
                match self.persist_global_api_key_to(&path) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.push_notice(
                            format!(
                                "Connected for this session, but profile `{profile_name}` is not defined in {} — define `[profiles.{profile_name}]` there or export its API key env var to persist it.",
                                path.display()
                            ),
                            true,
                        );
                    }
                    Err(err) => {
                        self.push_notice(
                            format!(
                                "Connected for this session, but couldn't save API key to {}: {err}",
                                path.display()
                            ),
                            true,
                        );
                    }
                }
            }
        } else {
            self.config.api_key = Some(key.clone());
            if !cfg!(test)
                && let Some(path) = EntropyConfig::global_path()
                && let Err(err) = self.persist_global_api_key_to(&path)
            {
                self.push_notice(
                    format!(
                        "Connected for this session, but couldn't save API key to {}: {err}",
                        path.display()
                    ),
                    true,
                );
            }
        }
    }

    /// Persists the active provider settings to `~/.config/entropy/config.toml` and keeps
    /// `self.config` in sync in memory.
    pub(crate) fn persist_provider_settings(&mut self) {
        commands::apply_connection_to_config(&self.connection, &mut self.config);
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = self.persist_provider_settings_to(&path)
        {
            self.push_notice(
                format!(
                    "Provider switched for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    /// Persists model switches to `~/.config/entropy/config.toml` only when the active endpoint
    /// matches the saved global endpoint (preserving CLI/project overrides and saved keys).
    pub(crate) fn persist_model_settings(&mut self) {
        if commands::connection_matches_global_endpoint(&self.connection, &self.config) {
            commands::apply_connection_to_config(&self.connection, &mut self.config);
        }
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = self.persist_model_settings_to(&path)
        {
            self.push_notice(
                format!(
                    "Model switched for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    /// Persists the active reasoning settings to `path` without touching unrelated global settings.
    pub fn persist_reasoning_settings_to(&self, path: &Path) -> Result<(), String> {
        mutate_global_config_file(path, |global| {
            commands::apply_reasoning_to_config(&self.connection, global);
        })
    }

    /// Persists reasoning effort/summary changes to `~/.config/entropy/config.toml` and keeps
    /// `self.config` in sync in memory.
    pub(crate) fn persist_reasoning_settings(&mut self) {
        commands::apply_reasoning_to_config(&self.connection, &mut self.config);
        if !cfg!(test)
            && let Some(path) = EntropyConfig::global_path()
            && let Err(err) = self.persist_reasoning_settings_to(&path)
        {
            self.push_notice(
                format!(
                    "Reasoning updated for this session, but couldn't save to {}: {err}",
                    path.display()
                ),
                true,
            );
        }
    }

    pub fn select_model(&mut self, model: ModelInfo) {
        self.warm_seq = self.warm_seq.wrapping_add(1);
        self.cache_warm_in_flight = false;
        self.last_llm_activity = None;
        self.idle_warm_count = 0;
        self.connection.model = model.id.clone();
        if let Some(ctx) = model
            .context_window
            .or_else(|| entropy::infer_context_window(&model.id))
        {
            self.connection.context_window = ctx;
            self.usage_size = ctx;
        }
        if !self.connection.auto_detected {
            self.persist_model_settings();
        }
        self.push_notice(format!("Switched model to `{}`.", model.id), false);
        self.sync_minimal_context_for_active_profile();
    }

    /// Sets or resets a session context window override (`None` restores the backend-detected
    /// default). Requested sizes are floored at `4,096` tokens and clamped so they never exceed
    /// the active model's known capability (`max_context_window`).
    pub fn apply_context_window_override(&mut self, requested: Option<u64>) -> (u64, String) {
        const MIN_CTX: u64 = 4_096;
        let detected = self.connection.detected_context_window();
        let max_cap = self.connection.max_context_window_capability();

        let Some(raw) = requested else {
            let restored = detected.unwrap_or(crate::connect::DEFAULT_CONTEXT_WINDOW);
            self.connection.context_window = restored;
            self.usage_size = restored;
            let label = crate::ui::format::fmt_tokens(restored);
            let msg = if detected.is_some() {
                format!("Context window reset to backend default ({label} tokens).")
            } else {
                format!("Context window reset to default ({label} tokens).")
            };
            return (restored, msg);
        };

        let floor = max_cap.map_or(MIN_CTX, |c| MIN_CTX.min(c).max(1));
        let mut target = raw.max(floor);
        let mut notes: Vec<String> = Vec::new();
        if raw < floor {
            let floor_lbl = crate::ui::format::fmt_tokens(floor);
            notes.push(format!("raised to minimum {floor_lbl}"));
        }
        if let Some(cap) = max_cap
            && target > cap
        {
            let cap_lbl = crate::ui::format::fmt_tokens(cap);
            let req_lbl = crate::ui::format::fmt_tokens(target);
            target = cap;
            notes.push(format!(
                "clamped from {req_lbl} to model max capability ({cap_lbl})"
            ));
        }

        self.connection.context_window = target;
        self.usage_size = target;

        if let Some(det) = detected
            && target > det
        {
            let det_lbl = crate::ui::format::fmt_tokens(det);
            if self.connection.is_llama_server() {
                notes.push(format!(
                    "llama-server currently reports a {det_lbl} slot — restart with `llama-server -c {target}` to raise the server limit"
                ));
            } else if self.connection.is_ollama() {
                notes.push(format!(
                    "Ollama's /v1 endpoint uses its loaded context ({det_lbl}) — set `OLLAMA_CONTEXT_LENGTH={target}` or Modelfile `PARAMETER num_ctx {target}` to raise the server limit"
                ));
            }
        }

        let target_lbl = crate::ui::format::fmt_tokens(target);
        let msg = if notes.is_empty() {
            format!("Context window set to {target_lbl} tokens ({target}).")
        } else {
            format!(
                "Context window set to {target_lbl} tokens ({target}) — {}.",
                notes.join("; ")
            )
        };
        (target, msg)
    }

    /// Steps the active context window up (`delta > 0`) or down (`delta < 0`) through standard
    /// token-window presets, bounded by `[4_096, max_context_window_capability]`.
    pub fn step_context_window(&mut self, up: bool) -> (u64, String) {
        const PRESETS: &[u64] = &[
            4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 200_000, 262_144, 524_288, 1_048_576,
        ];
        let cur = self.connection.context_window;
        let max_cap = self.connection.max_context_window_capability();
        let next = if up {
            match (PRESETS.iter().copied().find(|&p| p > cur), max_cap) {
                (_, Some(cap)) if cur >= cap => cap,
                (Some(p), Some(cap)) => p.min(cap),
                (None, Some(cap)) => cap,
                (Some(p), None) => p,
                (None, None) => cur,
            }
        } else {
            let floor = max_cap.map_or(4_096, |c| 4_096u64.min(c).max(1));
            PRESETS
                .iter()
                .rev()
                .copied()
                .find(|&p| p < cur)
                .unwrap_or(floor)
        };
        self.apply_context_window_override(Some(next))
    }

}

/// Parses a human-friendly context window size (`"32k"`, `"128k"`, `"1m"`, `"65536"`, `"131_072"`).
pub fn parse_context_window_arg(raw: &str) -> Option<u64> {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|&c| c != '_' && c != ',')
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    if let Some(m_str) = cleaned.strip_suffix('m') {
        let m: f64 = m_str.trim().parse().ok()?;
        if !m.is_finite() || m <= 0.0 || m > 128.0 {
            return None;
        }
        let tokens = (m * 1_048_576.0).round() as u64;
        return (tokens > 0).then_some(tokens);
    }
    if let Some(k_str) = cleaned.strip_suffix('k') {
        let k: f64 = k_str.trim().parse().ok()?;
        if !k.is_finite() || k <= 0.0 || k > 131_072.0 {
            return None;
        }
        let tokens = (k * 1_024.0).round() as u64;
        return (tokens > 0).then_some(tokens);
    }
    cleaned.parse::<u64>().ok().filter(|&n| n > 0)
}

/// Formats a duration in milliseconds compactly (`320ms`, `4.2s`, `1m 12s`).
pub fn fmt_duration_ms(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let total_secs = ms / 1_000;
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins}m {secs:02}s")
    }
}

fn extract_user_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| {
                !p.get("entropy_meta").and_then(Value::as_bool).unwrap_or(false)
                    && !p.get("superviser_meta").and_then(Value::as_bool).unwrap_or(false)
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_subagent_steps_from_chat(child: &Chat) -> (String, Vec<SubagentStep>, Option<String>) {
    let mut prompt = String::new();
    let mut steps: Vec<SubagentStep> = Vec::new();
    let mut result: Option<String> = None;

    for msg in &child.messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                if prompt.is_empty() {
                    prompt = extract_user_text(&msg["content"]);
                }
            }
            "assistant" => {
                if let Some(calls) = msg["tool_calls"].as_array() {
                    for c in calls {
                        let step_id = c["id"].as_str().unwrap_or("").to_string();
                        let name = c["function"]["name"].as_str().unwrap_or("tool");
                        let raw_args = c["function"]["arguments"].as_str().unwrap_or("");
                        let args: Value = serde_json::from_str(raw_args).unwrap_or_default();
                        let verb = match name {
                            "read" => "Read",
                            "glob" | "grep" => "Search",
                            other => other,
                        }
                        .to_string();
                        let subject = args["path"]
                            .as_str()
                            .or_else(|| args["pattern"].as_str())
                            .unwrap_or("")
                            .to_string();
                        steps.push(SubagentStep {
                            step_id,
                            verb,
                            subject,
                            status: "done".into(),
                            output: String::new(),
                        });
                    }
                }
                if let Some(text) = msg["content"].as_str()
                    && !text.trim().is_empty()
                {
                    result = Some(text.trim().to_string());
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let content = msg["content"].as_str().unwrap_or("");
                if let Some(step) = steps.iter_mut().find(|s| s.step_id == call_id) {
                    step.status = if content.starts_with("Error:") {
                        "failed"
                    } else {
                        "done"
                    }
                    .into();
                    step.output = entropy::clip(content, MAX_SUBAGENT_STEP_OUTPUT_BYTES);
                }
            }
            _ => {}
        }
    }

    (prompt, steps, result)
}


/// Safely loads an existing `config.toml` (refusing to clobber malformed TOML), applies `mutate`,
/// and saves it atomically back to `path`.
pub(crate) fn mutate_global_config_file(
    path: &Path,
    mutate: impl FnOnce(&mut EntropyConfig),
) -> Result<(), String> {
    let mut cfg = if path.exists() {
        EntropyConfig::load_file(path).map_err(|e| format!("existing config couldn't be parsed ({e:#})"))?
    } else {
        EntropyConfig::default()
    };
    mutate(&mut cfg);
    cfg.save_file(path).map_err(|e| format!("{e:#}"))
}

pub fn approval_label(policy: ApprovalPolicy) -> &'static str {
    policy.short_label()
}

/// Updates a cumulative streaming buffer in O(1), bumping `rev` on any change and `epoch` only
/// when the buffer shrinks, clears, or diverges at its old boundary.
fn update_streaming_field(buf: &mut String, rev: &mut u64, epoch: &mut u64, next: String) {
    let old_len = buf.len();
    let new_len = next.len();
    if new_len == old_len {
        if new_len == 0 {
            return;
        }
        let unchanged = if new_len <= 128 {
            buf.as_bytes() == next.as_bytes()
        } else {
            let mid = new_len / 2;
            let tail = new_len - 32;
            buf.as_bytes()[..32] == next.as_bytes()[..32]
                && buf.as_bytes()[mid - 16..mid + 16] == next.as_bytes()[mid - 16..mid + 16]
                && buf.as_bytes()[tail..] == next.as_bytes()[tail..]
        };
        if unchanged {
            return;
        }
        *buf = next;
        *epoch = epoch.wrapping_add(1);
        *rev = rev.wrapping_add(1);
        return;
    }
    if new_len > old_len && old_len > 0 {
        let check_start = old_len.saturating_sub(32);
        let is_append = buf.as_bytes()[check_start..old_len] == next.as_bytes()[check_start..old_len]
            && buf.as_bytes()[..old_len.min(32)] == next.as_bytes()[..old_len.min(32)];
        *buf = next;
        if !is_append {
            *epoch = epoch.wrapping_add(1);
        }
        *rev = rev.wrapping_add(1);
        return;
    }
    // Shrunk, cleared, or started fresh from empty.
    *buf = next;
    *epoch = epoch.wrapping_add(1);
    *rev = rev.wrapping_add(1);
}

fn rewrite_profile_references(cfg: &mut EntropyConfig, old_name: &str, new_name: &str) {
    if cfg.modes.plan_profile.as_deref() == Some(old_name) {
        cfg.modes.plan_profile = Some(new_name.to_string());
    }
    if cfg.modes.build_profile.as_deref() == Some(old_name) {
        cfg.modes.build_profile = Some(new_name.to_string());
    }
    if cfg.subagent.profile.as_deref() == Some(old_name) {
        cfg.subagent.profile = Some(new_name.to_string());
    }
    if cfg.oracle.profile.as_deref() == Some(old_name) {
        cfg.oracle.profile = Some(new_name.to_string());
    }
}

/// Splits a stdio MCP command line into `(command, args)`, respecting single/double quotes.
pub(crate) fn parse_mcp_command_line(raw: &str) -> Option<(String, Vec<String>)> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in raw.trim().chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
        } else if ch == '\\' && quote != Some('\'') {
            escaped = true;
        } else if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if escaped {
        cur.push('\\');
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    let mut iter = parts.into_iter();
    let cmd = iter.next()?;
    Some((cmd, iter.collect()))
}

pub fn truncate_inline(s: &str, max_cols: usize) -> String {
    crate::ui::format::truncate_inline_display(s, max_cols)
}

