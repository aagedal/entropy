//! Render, layout, search, and overlay caches for the TUI.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use entropy::{ChatSummary, ReasoningEffort, SandboxMode};
use ratatui::text::Line;
use serde_json::Value;

use super::{
    CopyFilterTab, CopyItem, MAX_CACHED_TRANSCRIPT_LINES, MAX_CACHED_TRANSCRIPT_MESSAGES,
    SlashSuggestion, ToolVisibility, build_session_tree, filtered_copy_indices,
};

/// Cache key for `/status` Tab 1 context breakdown so redraw ticks stay O(1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusBreakdownKey {
    pub chat_id: String,
    pub message_count: usize,
    pub compaction_before: Option<usize>,
    pub prune_epoch: usize,
    pub usage_used: u64,
    pub usage_size: u64,
    pub external_harness: bool,
    pub context_window: u64,
    pub model: String,
    pub wire: entropy::WireProtocol,
    pub minimal_context: bool,
    pub toolset: entropy::ToolSet,
    pub capabilities_bash: bool,
    pub capabilities_edits: bool,
    pub capabilities_subagents: bool,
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
    pub compaction_auto_compact_at: Option<String>,
    pub compaction_max_tokens: Option<u64>,
    pub compaction_background: bool,
    pub clear_before: Option<usize>,
    pub auto_load_skills: bool,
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

fn fnv1a_hash_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn session_items_fingerprint(items: &[ChatSummary]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    h = fnv1a_hash_bytes(h, &(items.len() as u64).to_le_bytes());
    for s in items {
        h = fnv1a_hash_bytes(h, s.id.as_bytes());
        h = fnv1a_hash_bytes(h, &[0xff]);
        h = fnv1a_hash_bytes(h, s.title.as_bytes());
        h = fnv1a_hash_bytes(h, &s.updated.to_le_bytes());
        h = fnv1a_hash_bytes(h, &[u8::from(s.archived)]);
        if let Some(p) = s.parent_id.as_deref() {
            h = fnv1a_hash_bytes(h, p.as_bytes());
        }
        h = fnv1a_hash_bytes(h, &[0xfe]);
    }
    h
}

fn copy_items_fingerprint(items: &[CopyItem]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    h = fnv1a_hash_bytes(h, &(items.len() as u64).to_le_bytes());
    for item in items {
        h = fnv1a_hash_bytes(h, &[item.kind as u8]);
        h = fnv1a_hash_bytes(h, item.badge.as_bytes());
        h = fnv1a_hash_bytes(h, &[0xff]);
        h = fnv1a_hash_bytes(h, item.summary.as_bytes());
        h = fnv1a_hash_bytes(h, &(item.content.len() as u64).to_le_bytes());
        let cb = item.content.as_bytes();
        let head = &cb[..cb.len().min(32)];
        let tail = &cb[cb.len().saturating_sub(32)..];
        h = fnv1a_hash_bytes(h, head);
        h = fnv1a_hash_bytes(h, tail);
    }
    h
}

/// Cached hierarchical session tree for `Overlay::Sessions`.
#[derive(Debug, Default)]
pub struct SessionTreeCache {
    pub valid: bool,
    pub items_hash: u64,
    pub items_len: usize,
    pub filter: String,
    pub rows: Vec<CachedSessionRow>,
}

impl SessionTreeCache {
    /// Refreshes the cached session tree only when `items` or `filter` has changed.
    pub fn ensure(&mut self, items: &[ChatSummary], filter: &str) {
        let items_hash = session_items_fingerprint(items);
        let items_len = items.len();
        let hit = self.valid
            && self.items_hash == items_hash
            && self.items_len == items_len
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
        self.items_hash = items_hash;
        self.items_len = items_len;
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
    pub items_hash: u64,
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
        let hash = copy_items_fingerprint(items);
        if !(self.valid
            && self.items_hash == hash
            && self.items_len == items.len()
            && self.tab == tab
            && self.filter == filter)
        {
            self.indices = filtered_copy_indices(items, tab, filter);
            self.valid = true;
            self.items_hash = hash;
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
    /// Whether tool runs are collapsed into grouped activity rows.
    pub grouped: bool,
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
    /// Clickable grouped tool-activity row for the group starting at `group_start`.
    ActivityBanner {
        group_start: usize,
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
    /// Incrementally maintained grouped tool-activity runs (only synced while grouping is active).
    pub activity: super::activity::ActivityIndex,
    /// `(group_start, group_end)` of a trailing activity group committed to the finalized prefix
    /// while it still touched the end of `messages`; if that group later grows the prefix is
    /// rebuilt so its summary row never goes stale.
    pub prefix_activity_guard: Option<(usize, usize)>,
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
        self.prefix_activity_guard = None;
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
        self.activity.clear();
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
            self.clear_prefix_segments();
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
        self.activity.clear();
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
