//! Chat transcript layout: full-width left-accent messages, compact tool cards, rich Markdown
//! (parse-before-wrap inline spans, GFM tables, nested lists, blockquotes, soft-wrapped code
//! blocks), thinking blocks, viewport-sliced rendering, and scrollback formatting.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use serde_json::Value;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::state::activity::{ActivityGroup, activity_summary_text, is_bash_nonzero_exit};
use crate::state::{
    AppState, MAX_CACHED_TRANSCRIPT_LINES, MAX_CACHED_TRANSCRIPT_MESSAGES, NoticeEntry,
    PrefixSegment, SelectionPoint, StreamingRenderCache, StreamingThinkingCache,
    TranscriptLayoutKey, TranscriptPrefixKey, TranscriptSelection,
};
use super::{
    ALT_M_LABEL, ALT_P_LABEL, BRAND_PULSE, SPINNER, blend_color, c_accent, c_accent_alt,
    c_badge_fg, c_border_subtle, c_branch, c_diff_add_bg, c_diff_del_bg,
    c_err, c_err_bg, c_key_bg, c_muted, c_ok, c_sel_bg, c_surface_bg, c_surface_fg, c_text_fg,
    c_think_bg, c_think_border, c_think_fg, c_tool_accent, c_tool_bg, c_tool_border, c_user_bg,
    c_user_border, c_user_fg, c_warn,
};
use super::format::{
    clean_ascii_width, extract_image_names, extract_text, sanitize_terminal_multiline,
    sanitize_terminal_text, sanitize_terminal_text_cow, summarize_tool_args, truncate_display,
    wrap_plain,
};
#[cfg(test)]
pub(super) use super::markdown::parse_inline_spans_with_base;
pub(super) use super::markdown::{
    looks_like_table_row, parse_markdown_block_step, render_markdown_rows,
    split_lines_with_offsets, wrap_with_continuation_prefix,
};

/// Lightweight segment referencing cached finalized messages, notices, live tool bodies,
/// or streaming caches directly so 80ms spinner ticks, scrolling, and mouse selection clone
/// ONLY the lines they need.
enum TranscriptSegment {
    Cached(usize),
    /// Evicted far-offscreen finalized message whose exact line count is still known.
    Evicted {
        msg_idx: usize,
        line_count: usize,
    },
    CachedNotice(usize),
    AssistantPrefix(usize),
    LiveToolBody(String),
    StreamingThinkPrefix,
    StreamingThinkTail,
    /// Slice of `cache.streaming.prefix_lines[..end]`.
    StreamingContentPrefix(usize),
    /// Slice of `cache.streaming.tail_lines[..end]` (omitting the last row when it carries the live cursor).
    StreamingContentTail(usize),
    /// Clickable collapsed-turn summary banner for a folded multi-step turn.
    FoldBanner {
        turn_idx: usize,
        lines: Vec<Line<'static>>,
    },
    /// Clickable grouped tool-activity row (`transcript_verbosity = "grouped"`).
    ActivityBanner {
        group_start: usize,
        lines: Vec<Line<'static>>,
    },
    Owned(Vec<Line<'static>>),
}

fn seg_len(seg: &TranscriptSegment, cache: &crate::state::TranscriptCache) -> usize {
    match seg {
        TranscriptSegment::Cached(idx) => cache.rendered_messages[*idx].as_deref().map_or(0, <[_]>::len),
        TranscriptSegment::Evicted { line_count, .. } => *line_count,
        TranscriptSegment::CachedNotice(slot) => cache
            .rendered_notices
            .get(*slot)
            .map_or(0, |(_, lines)| lines.len()),
        TranscriptSegment::AssistantPrefix(idx) => cache
            .assistant_prefix_cache
            .get(idx)
            .map_or(0, Vec::len),
        TranscriptSegment::LiveToolBody(id) => cache
            .live_tool_bodies
            .get(id)
            .map_or(0, |b| b.lines.len()),
        TranscriptSegment::StreamingThinkPrefix => cache.streaming_thinking.prefix_lines.len(),
        TranscriptSegment::StreamingThinkTail => cache.streaming_thinking.tail_lines.len(),
        TranscriptSegment::StreamingContentPrefix(end) => *end,
        TranscriptSegment::StreamingContentTail(end) => *end,
        TranscriptSegment::FoldBanner { lines, .. }
        | TranscriptSegment::ActivityBanner { lines, .. } => lines.len(),
        TranscriptSegment::Owned(v) => v.len(),
    }
}

fn seg_slice<'a>(
    seg: &'a TranscriptSegment,
    cache: &'a crate::state::TranscriptCache,
) -> &'a [Line<'static>] {
    match seg {
        TranscriptSegment::Cached(idx) => cache.rendered_messages[*idx].as_deref().unwrap_or(&[]),
        TranscriptSegment::Evicted { .. } => &[],
        TranscriptSegment::CachedNotice(slot) => cache
            .rendered_notices
            .get(*slot)
            .map_or(&[], |(_, lines)| lines.as_slice()),
        TranscriptSegment::AssistantPrefix(idx) => cache
            .assistant_prefix_cache
            .get(idx)
            .map_or(&[], Vec::as_slice),
        TranscriptSegment::LiveToolBody(id) => cache
            .live_tool_bodies
            .get(id)
            .map_or(&[], |b| b.lines.as_slice()),
        TranscriptSegment::StreamingThinkPrefix => cache.streaming_thinking.prefix_lines.as_slice(),
        TranscriptSegment::StreamingThinkTail => cache.streaming_thinking.tail_lines.as_slice(),
        TranscriptSegment::StreamingContentPrefix(end) => &cache.streaming.prefix_lines[..*end],
        TranscriptSegment::StreamingContentTail(end) => &cache.streaming.tail_lines[..*end],
        TranscriptSegment::FoldBanner { lines, .. }
        | TranscriptSegment::ActivityBanner { lines, .. } => lines.as_slice(),
        TranscriptSegment::Owned(v) => v.as_slice(),
    }
}

fn ensure_segment_materialized(
    seg: &mut TranscriptSegment,
    state: &AppState,
    cache: &mut crate::state::TranscriptCache,
    width: usize,
) {
    if let TranscriptSegment::Evicted { msg_idx, .. } = *seg {
        if cache.rendered_messages[msg_idx].is_none() {
            let msg = &state.chat.messages[msg_idx];
            let (msg_lines, _, has_dangling) = render_message_lines(
                msg_idx,
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            );
            cache.store_rendered_message(msg_idx, msg_lines);
            if has_dangling && !cache.dangling_cached_indices.contains(&msg_idx) {
                cache.dangling_cached_indices.push(msg_idx);
            }
        }
        *seg = TranscriptSegment::Cached(msg_idx);
    }
}

fn assistant_has_pending_tool_calls(msg: &Value, completed_calls: &HashSet<String>) -> bool {
    msg["tool_calls"].as_array().is_some_and(|calls| {
        calls.iter().any(|call| {
            let id = call["id"].as_str().unwrap_or("");
            id.is_empty() || !completed_calls.contains(id)
        })
    })
}

/// Fast SIMD-friendly newline counter matching `str::lines().count()` without UTF-8 decoding.
#[inline]
fn count_lines_fast(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    let bytes = s.as_bytes();
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    newlines + usize::from(bytes[bytes.len() - 1] != b'\n')
}

/// Active tail segments built per frame on top of `cache.prefix_segments` (typically 0–6 entries).
struct TranscriptTail {
    segments: Vec<TranscriptSegment>,
    /// Absolute starting line index for each segment in `segments` (>= `cache.prefix_total_lines`).
    seg_starts: Vec<usize>,
    total_lines: usize,
    layout_key: TranscriptLayoutKey,
    tail_user_lines: Vec<usize>,
}

#[inline]
fn prefix_seg_len(seg: &PrefixSegment, cache: &crate::state::TranscriptCache) -> usize {
    match seg {
        PrefixSegment::Message(idx) => cache
            .rendered_messages
            .get(*idx)
            .and_then(|o| o.as_deref())
            .map(<[_]>::len)
            .or_else(|| cache.cached_line_counts.get(*idx).copied().flatten())
            .unwrap_or(0),
        PrefixSegment::Notice(slot) => cache
            .rendered_notices
            .get(*slot)
            .map_or(0, |(_, lines)| lines.len()),
        PrefixSegment::FoldBanner { lines, .. }
        | PrefixSegment::ActivityBanner { lines, .. }
        | PrefixSegment::Owned(lines) => lines.len(),
    }
}

#[inline]
fn prefix_seg_slice<'a>(
    seg: &'a PrefixSegment,
    cache: &'a crate::state::TranscriptCache,
) -> &'a [Line<'static>] {
    match seg {
        PrefixSegment::Message(idx) => cache.rendered_messages[*idx].as_deref().unwrap_or(&[]),
        PrefixSegment::Notice(slot) => cache
            .rendered_notices
            .get(*slot)
            .map_or(&[], |(_, lines)| lines.as_slice()),
        PrefixSegment::FoldBanner { lines, .. }
        | PrefixSegment::ActivityBanner { lines, .. }
        | PrefixSegment::Owned(lines) => lines.as_slice(),
    }
}

fn ensure_prefix_msg_materialized(
    msg_idx: usize,
    state: &AppState,
    cache: &mut crate::state::TranscriptCache,
    width: usize,
) {
    if cache.rendered_messages[msg_idx].is_none() {
        let msg = &state.chat.messages[msg_idx];
        let (msg_lines, _, has_dangling) = render_message_lines(
            msg_idx,
            msg,
            state,
            &cache.call_meta,
            &cache.completed_calls,
            width,
        );
        cache.store_rendered_message(msg_idx, msg_lines);
        if has_dangling && !cache.dangling_cached_indices.contains(&msg_idx) {
            cache.dangling_cached_indices.push(msg_idx);
        }
    }
}

/// How a message renders while grouped tool activity (`transcript_verbosity = "grouped"`) is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupedRender {
    /// Not hidden behind a collapsed activity row: render exactly as in the ungrouped view.
    Normal,
    /// Successful tool result or completed assistant step folded into a collapsed row.
    Hidden,
    /// Collapsed assistant step whose calls are still running (or were interrupted): render only
    /// those call status rows so the live action stays visible.
    PendingCalls,
}

/// Placement of one message relative to its activity group (all `Copy` so no cache borrow leaks).
#[derive(Debug, Clone, Copy)]
struct GroupedPlacement {
    start: usize,
    end: usize,
    /// Emit the clickable activity row before this message (first member of a group that has at
    /// least one completed tool result).
    banner: bool,
    expanded: bool,
    render: GroupedRender,
}

fn grouped_placement(
    idx: usize,
    msg: &Value,
    state: &AppState,
    cache: &crate::state::TranscriptCache,
) -> Option<GroupedPlacement> {
    let group = cache.activity.group_of(idx)?;
    let expanded = state.expanded_activity_groups.contains(&group.start);
    let render = if expanded {
        GroupedRender::Normal
    } else if msg["role"].as_str() == Some("tool") {
        if cache.activity.is_failed(idx) {
            GroupedRender::Normal
        } else {
            GroupedRender::Hidden
        }
    } else if assistant_has_pending_tool_calls(msg, &cache.completed_calls) {
        GroupedRender::PendingCalls
    } else {
        GroupedRender::Hidden
    };
    Some(GroupedPlacement {
        start: group.start,
        end: group.end,
        banner: idx == group.start && group.stats.tools > 0,
        expanded,
        render,
    })
}

/// Builds the clickable one-line activity row (plus spacer) for `group`, e.g.
/// `▸ Read 4 files, searched 2 patterns, ran 3 commands (1 failed) · 12s`.
fn build_activity_banner_lines(
    group: &ActivityGroup,
    expanded: bool,
    state: &AppState,
    call_meta: &HashMap<String, (String, String)>,
    width: usize,
) -> Vec<Line<'static>> {
    let stats = &group.stats;
    let single = stats
        .first_call_id
        .as_deref()
        .and_then(|id| call_meta.get(id))
        .map(|(name, summary)| (name.as_str(), summary.as_str()));
    let text = sanitize_terminal_text(&activity_summary_text(stats, single));
    let end = group.end.min(state.chat.messages.len());
    let total_ms: u64 = state.chat.messages[group.start.min(end)..end]
        .iter()
        .filter(|m| m["role"].as_str() == Some("tool"))
        .filter_map(|m| m["tool_call_id"].as_str())
        .filter_map(|id| state.tool_durations_ms.get(id).copied())
        .sum();
    let failed = if stats.failed > 0 {
        format!(" ({} failed)", stats.failed)
    } else {
        String::new()
    };
    let duration = if total_ms >= 200 {
        format!(" · {}", crate::state::fmt_duration_ms(total_ms))
    } else {
        String::new()
    };
    let budget = width
        .saturating_sub(5 + failed.width() + duration.width())
        .max(8);
    let mut spans = vec![
        Span::raw("  "),
        Span::styled(
            if expanded { "▾ " } else { "▸ " },
            Style::default()
                .fg(c_tool_accent())
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_display(&text, budget),
            Style::default().fg(c_muted()),
        ),
    ];
    if !failed.is_empty() {
        spans.push(Span::styled(
            failed,
            Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
        ));
    }
    if !duration.is_empty() {
        spans.push(Span::styled(duration, Style::default().fg(c_muted())));
    }
    vec![Line::from(spans), Line::default()]
}

/// Renders only the still-running (or interrupted) call rows of a collapsed assistant step: the
/// live header (spinner + elapsed) for streaming tools, or a pending/`⚙` row otherwise.
fn render_grouped_pending_call_lines(
    msg: &Value,
    state: &AppState,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    width: usize,
) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    for call in msg["tool_calls"].as_array().into_iter().flatten() {
        let id = call["id"].as_str().unwrap_or("");
        if !id.is_empty() && completed_calls.contains(id) {
            continue;
        }
        let name = call["function"]["name"].as_str().unwrap_or("tool");
        let summary: std::borrow::Cow<'_, str> = call_meta
            .get(id)
            .map(|(_, s)| std::borrow::Cow::Borrowed(s.as_str()))
            .unwrap_or_else(|| {
                let args = call["function"]["arguments"].as_str().unwrap_or("");
                std::borrow::Cow::Owned(summarize_tool_args(name, args))
            });
        if state.live_tool_outputs.contains_key(id) {
            let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
            let elapsed_ms = state
                .tool_started_at
                .get(id)
                .map(|s| s.elapsed().as_millis() as u64);
            out.push(build_live_tool_header_line(
                spin, name, &summary, elapsed_ms, width,
            ));
        } else {
            out.push(render_pending_tool_call_line(
                name, &summary, state.busy, state.tick, width,
            ));
        }
    }
    if !out.is_empty() {
        out.push(Line::default());
    }
    out
}

/// Ensures `cache.prefix_segments` covers the finalized prefix of `state.chat.messages` in O(1)
/// steady state (or O(delta) when new messages arrive), and builds only the tiny live tail.
fn build_transcript_layout(
    state: &AppState,
    cache: &mut crate::state::TranscriptCache,
    width: usize,
    theme_gen: u64,
    main_activity: Option<&crate::state::MainAgentActivity>,
) -> TranscriptTail {
    let layout_key = TranscriptLayoutKey {
        width,
        show_thinking: state.show_thinking && state.tool_visibility != crate::state::ToolVisibility::Zen,
        expand_tools: state.expand_tools,
        tool_visibility: state.tool_visibility,
        raw_mode: state.raw_mode,
        compaction_before: state.chat.compaction.as_ref().map(|c| c.before_index),
        theme_gen,
    };
    cache.sync_metadata(&state.chat.messages);
    cache.prepare_layout(layout_key, state.chat.messages.len());

    let grouped = state.activity_grouping_active();
    if grouped {
        cache.activity.sync(
            &state.chat.messages,
            state.chat.clear_before_index,
            state.chat.compaction.as_ref().map(|c| c.before_index),
            &cache.call_owner,
        );
        // A trailing group committed to the finalized prefix while idle may have grown since
        // (e.g. a resumed turn appended more tool calls): rebuild so its row stays accurate.
        if let Some((g_start, g_end)) = cache.prefix_activity_guard
            && cache
                .activity
                .group_of(g_start)
                .is_none_or(|g| g.start != g_start || g.end != g_end)
        {
            cache.clear_prefix_segments();
        }
    }

    // If a turn is running again, invalidate any assistant messages that were cached with
    // static `⚙` dangling tool calls while idle so they immediately animate/update.
    if state.busy && !cache.dangling_cached_indices.is_empty() {
        let to_evict = std::mem::take(&mut cache.dangling_cached_indices);
        for idx in to_evict {
            cache.invalidate_message_slot(idx);
        }
    }
    if !cache.live_tool_bodies.is_empty() {
        cache
            .live_tool_bodies
            .retain(|id, _| state.live_tool_outputs.contains_key(id));
    }

    // Refresh cached rendered inline notices only when notices, width, or theme change.
    let notices_hit = cache.notices_width == width
        && cache.notices_theme_gen == theme_gen
        && cache.notices_gen == state.notices_gen
        && cache.notices_count == state.notices.len()
        && (state.notices.is_empty() || !cache.rendered_notices.is_empty());
    if !notices_hit {
        cache.rendered_notices.clear();
        if !state.notices.is_empty() {
            let mut walker = NoticeWalker::new(&state.notices);
            while let Some(after_msg) = walker.peek_after_message() {
                let mut bucket = Vec::new();
                walker.push_at(&mut bucket, after_msg, width);
                if !bucket.is_empty() {
                    cache.rendered_notices.push((after_msg, bucket));
                }
            }
        }
        cache.notices_width = width;
        cache.notices_theme_gen = theme_gen;
        cache.notices_gen = state.notices_gen;
        cache.notices_count = state.notices.len();
        cache.clear_prefix_segments();
    }

    let start_idx = if state.inline_mode {
        state.emitted_message_count.min(state.chat.messages.len())
    } else {
        0
    };
    let empty_welcome = state.chat.messages.is_empty()
        && state.streaming_content.is_empty()
        && state.streaming_reasoning.is_empty();

    let prefix_key = TranscriptPrefixKey {
        layout_key,
        start_idx,
        fold_state_gen: state.fold_state_gen,
        clear_before_index: state.chat.clear_before_index,
        notices_gen: state.notices_gen,
        notices_count: state.notices.len(),
        busy: state.busy,
        empty_welcome,
        grouped,
    };

    let notice_bucket_count = cache.rendered_notices.len();

    if cache.prefix_key != Some(prefix_key) || cache.prefix_msg_end > state.chat.messages.len() {
        cache.clear_prefix_segments();
        cache.prefix_key = Some(prefix_key);
        // Leading spacer row.
        cache.prefix_seg_starts.push(0);
        cache.prefix_total_lines = 1;
        cache
            .prefix_segments
            .push(PrefixSegment::Owned(vec![Line::default()]));
        let mut notice_cursor = 0usize;
        while notice_cursor < notice_bucket_count
            && cache.rendered_notices[notice_cursor].0 < start_idx
        {
            notice_cursor += 1;
        }
        while notice_cursor < notice_bucket_count
            && cache.rendered_notices[notice_cursor].0 == start_idx
        {
            let len = cache.rendered_notices[notice_cursor].1.len();
            if len > 0 {
                cache.prefix_seg_starts.push(cache.prefix_total_lines);
                cache.prefix_total_lines += len;
                cache
                    .prefix_segments
                    .push(PrefixSegment::Notice(notice_cursor));
            }
            notice_cursor += 1;
        }
        cache.prefix_msg_end = start_idx;
        cache.prefix_notice_cursor = notice_cursor;
        cache.prefix_gen = cache.prefix_gen.wrapping_add(1);
    }

    // Build lookup of active whole-turn folds only when needed (and only if extending prefix/tail).
    let needs_msg_walk = cache.prefix_msg_end < state.chat.messages.len();
    let active_folds: HashMap<usize, (usize, usize, usize)> =
        if !needs_msg_walk || state.folded_turns.is_empty() {
            HashMap::new()
        } else {
            let spans_key = (
                state.chat.messages.len(),
                state.busy,
                state.chat.clear_before_index,
                state.chat.compaction.as_ref().map(|c| c.before_index),
            );
            if cache.foldable_spans_key != Some(spans_key) {
                cache.foldable_spans = state.foldable_turn_spans();
                cache.foldable_spans_key = Some(spans_key);
            }
            cache
                .foldable_spans
                .iter()
                .copied()
                .filter(|(start, _, _, _)| state.folded_turns.contains(start))
                .map(|(start, final_asst, tools, steps)| (start, (final_asst, tools, steps)))
                .collect()
        };

    // Incrementally extend the cached finalized prefix over any newly added finalized messages.
    let mut first_unfinalized_render: Option<(usize, Vec<Line<'static>>)> = None;
    let mut idx = cache.prefix_msg_end;
    let mut notice_cursor = cache.prefix_notice_cursor;
    while idx < state.chat.messages.len() {
        let msg = &state.chat.messages[idx];
        let mut grouped_render = GroupedRender::Normal;
        let mut grouped_place: Option<GroupedPlacement> = None;
        if grouped && let Some(place) = grouped_placement(idx, msg, state, cache) {
            // While busy, the trailing (still growing) group and any step with running calls stay
            // in the per-frame tail so their row and live call lines update.
            if state.busy
                && (place.end >= state.chat.messages.len()
                    || assistant_has_pending_tool_calls(msg, &cache.completed_calls))
            {
                break;
            }
            grouped_render = place.render;
            grouped_place = Some(place);
        }
        // Owned lines are only pushed once this message is known to be committed to the prefix
        // (the normal render path below may still `break` on an unfinalized message).
        let mut pending_call_lines: Option<Vec<Line<'static>>> = None;
        let seg_len_opt = if grouped_render == GroupedRender::Hidden {
            Some(0)
        } else if grouped_render == GroupedRender::PendingCalls {
            pending_call_lines = Some(render_grouped_pending_call_lines(
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            ));
            Some(0)
        } else if let Some(cached) = cache.rendered_messages[idx].as_ref() {
            Some(cached.len())
        } else if let Some(line_count) = cache.cached_line_counts[idx] {
            Some(line_count)
        } else if !state.raw_mode
            && state.busy
            && msg["role"].as_str() == Some("assistant")
            && assistant_has_pending_tool_calls(msg, &cache.completed_calls)
        {
            None
        } else {
            let (msg_lines, is_finalized, has_dangling) = render_message_lines(
                idx,
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            );
            if is_finalized {
                let len = msg_lines.len();
                cache.store_rendered_message(idx, msg_lines);
                if has_dangling && !cache.dangling_cached_indices.contains(&idx) {
                    cache.dangling_cached_indices.push(idx);
                }
                // Keep memory bounded during cold loads / resizes of multi-thousand-message threads.
                if cache.cached_message_count > MAX_CACHED_TRANSCRIPT_MESSAGES
                    || cache.cached_total_lines > MAX_CACHED_TRANSCRIPT_LINES
                {
                    cache.evict_offscreen_if_needed(idx, idx);
                }
                Some(len)
            } else {
                first_unfinalized_render = Some((idx, msg_lines));
                None
            }
        };

        let Some(msg_len) = seg_len_opt else {
            break;
        };

        if let Some(place) = grouped_place {
            if place.banner
                && let Some(group) = cache.activity.group_of(idx)
            {
                let lines = build_activity_banner_lines(
                    group,
                    place.expanded,
                    state,
                    &cache.call_meta,
                    width,
                );
                cache.prefix_seg_starts.push(cache.prefix_total_lines);
                cache.prefix_total_lines += lines.len();
                cache.prefix_segments.push(PrefixSegment::ActivityBanner {
                    group_start: place.start,
                    lines,
                });
            }
            if place.end >= state.chat.messages.len() {
                cache.prefix_activity_guard = Some((place.start, place.end));
            }
        }
        if let Some(lines) = pending_call_lines.filter(|l| !l.is_empty()) {
            cache.prefix_seg_starts.push(cache.prefix_total_lines);
            cache.prefix_total_lines += lines.len();
            cache.prefix_segments.push(PrefixSegment::Owned(lines));
        }

        if msg_len > 0 {
            if msg["role"].as_str() == Some("user") {
                cache.prefix_user_lines.push(cache.prefix_total_lines);
            }
            cache.prefix_seg_starts.push(cache.prefix_total_lines);
            cache.prefix_total_lines += msg_len;
            cache.prefix_segments.push(PrefixSegment::Message(idx));
        }

        if state.chat.clear_before_index == Some(idx + 1) {
            let mut div = Vec::with_capacity(2);
            push_centered_divider(
                &mut div,
                "context cleared · fresh model context below",
                width,
                c_muted(),
            );
            div.push(Line::default());
            cache.prefix_seg_starts.push(cache.prefix_total_lines);
            cache.prefix_total_lines += div.len();
            cache.prefix_segments.push(PrefixSegment::Owned(div));
        }

        if let Some(&(final_asst, tool_count, step_count)) = active_folds.get(&idx) {
            let tool_lbl = if tool_count == 1 { "tool call" } else { "tool calls" };
            let step_lbl = if step_count == 1 { "step" } else { "steps" };
            let banner_lines = vec![
                Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        "▸ ",
                        Style::default().fg(c_tool_accent()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("Folded {tool_count} {tool_lbl} · {step_count} {step_lbl}"),
                        Style::default().fg(c_muted()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        "  (click or /fold to expand)",
                        Style::default().fg(c_muted()),
                    ),
                ]),
                Line::default(),
            ];
            let len = banner_lines.len();
            cache.prefix_seg_starts.push(cache.prefix_total_lines);
            cache.prefix_total_lines += len;
            cache.prefix_segments.push(PrefixSegment::FoldBanner {
                turn_idx: idx,
                lines: banner_lines,
            });
            while notice_cursor < notice_bucket_count
                && cache.rendered_notices[notice_cursor].0 <= final_asst
            {
                notice_cursor += 1;
            }
            idx = final_asst;
            cache.prefix_msg_end = idx;
            cache.prefix_notice_cursor = notice_cursor;
            cache.prefix_gen = cache.prefix_gen.wrapping_add(1);
            continue;
        }

        while notice_cursor < notice_bucket_count
            && cache.rendered_notices[notice_cursor].0 == idx + 1
        {
            let len = cache.rendered_notices[notice_cursor].1.len();
            if len > 0 {
                cache.prefix_seg_starts.push(cache.prefix_total_lines);
                cache.prefix_total_lines += len;
                cache
                    .prefix_segments
                    .push(PrefixSegment::Notice(notice_cursor));
            }
            notice_cursor += 1;
        }
        idx += 1;
        cache.prefix_msg_end = idx;
        cache.prefix_notice_cursor = notice_cursor;
        cache.prefix_gen = cache.prefix_gen.wrapping_add(1);
    }

    // Build only the small active tail (welcome animation, unfinalized messages, trailing notices,
    // and live streaming thinking/content).
    let mut segments: Vec<TranscriptSegment> = Vec::new();
    let mut seg_starts: Vec<usize> = Vec::new();
    let mut total_lines: usize = cache.prefix_total_lines;
    let mut tail_user_lines: Vec<usize> = Vec::new();

    fn push_seg(
        segments: &mut Vec<TranscriptSegment>,
        seg_starts: &mut Vec<usize>,
        total_lines: &mut usize,
        seg: TranscriptSegment,
        len: usize,
    ) {
        if len > 0 {
            seg_starts.push(*total_lines);
            *total_lines += len;
            segments.push(seg);
        }
    }

    fn push_owned(
        segments: &mut Vec<TranscriptSegment>,
        seg_starts: &mut Vec<usize>,
        total_lines: &mut usize,
        lines: Vec<Line<'static>>,
    ) {
        let len = lines.len();
        if len > 0 {
            seg_starts.push(*total_lines);
            *total_lines += len;
            segments.push(TranscriptSegment::Owned(lines));
        }
    }

    if empty_welcome {
        let mut welcome = Vec::new();
        render_welcome_card(&mut welcome, state, width);
        push_owned(&mut segments, &mut seg_starts, &mut total_lines, welcome);
    }

    let mut skip_until_idx: Option<usize> = None;
    for (t_idx, msg) in state.chat.messages.iter().enumerate().skip(cache.prefix_msg_end) {
        if let Some(until) = skip_until_idx {
            if t_idx < until {
                while notice_cursor < notice_bucket_count
                    && cache.rendered_notices[notice_cursor].0 <= t_idx + 1
                {
                    notice_cursor += 1;
                }
                continue;
            }
            skip_until_idx = None;
        }
        let mut grouped_render = GroupedRender::Normal;
        if grouped && let Some(place) = grouped_placement(t_idx, msg, state, cache) {
            if place.banner
                && let Some(group) = cache.activity.group_of(t_idx)
            {
                let lines = build_activity_banner_lines(
                    group,
                    place.expanded,
                    state,
                    &cache.call_meta,
                    width,
                );
                let len = lines.len();
                push_seg(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    TranscriptSegment::ActivityBanner {
                        group_start: place.start,
                        lines,
                    },
                    len,
                );
            }
            grouped_render = place.render;
        }
        if grouped_render == GroupedRender::Hidden {
            // Folded into the activity row above.
        } else if grouped_render == GroupedRender::PendingCalls {
            let lines = render_grouped_pending_call_lines(
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            );
            push_owned(&mut segments, &mut seg_starts, &mut total_lines, lines);
        } else if let Some((pre_idx, pre_lines)) = first_unfinalized_render.take()
            && pre_idx == t_idx
        {
            if !pre_lines.is_empty() && msg["role"].as_str() == Some("user") {
                tail_user_lines.push(total_lines);
            }
            push_owned(&mut segments, &mut seg_starts, &mut total_lines, pre_lines);
        } else if let Some(cached) = cache.rendered_messages[t_idx].as_ref() {
            let len = cached.len();
            if len > 0 && msg["role"].as_str() == Some("user") {
                tail_user_lines.push(total_lines);
            }
            push_seg(
                &mut segments,
                &mut seg_starts,
                &mut total_lines,
                TranscriptSegment::Cached(t_idx),
                len,
            );
        } else if let Some(line_count) = cache.cached_line_counts[t_idx] {
            if line_count > 0 && msg["role"].as_str() == Some("user") {
                tail_user_lines.push(total_lines);
            }
            push_seg(
                &mut segments,
                &mut seg_starts,
                &mut total_lines,
                TranscriptSegment::Evicted {
                    msg_idx: t_idx,
                    line_count,
                },
                line_count,
            );
        } else if !state.raw_mode
            && state.busy
            && msg["role"].as_str() == Some("assistant")
            && assistant_has_pending_tool_calls(msg, &cache.completed_calls)
        {
            if let Some(comp) = &state.chat.compaction
                && comp.before_index == t_idx
            {
                let mut div = Vec::with_capacity(2);
                push_centered_divider(
                    &mut div,
                    "compacted earlier turns into summary",
                    width,
                    c_branch(),
                );
                div.push(Line::default());
                push_owned(&mut segments, &mut seg_starts, &mut total_lines, div);
            }
            let prefix_len = cache
                .assistant_prefix_cache
                .entry(t_idx)
                .or_insert_with(|| render_assistant_prefix_lines(msg, layout_key.show_thinking, width))
                .len();
            if prefix_len > 0 {
                push_seg(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    TranscriptSegment::AssistantPrefix(t_idx),
                    prefix_len,
                );
            }
            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let id = call["id"].as_str().unwrap_or("");
                    if !id.is_empty() && cache.completed_calls.contains(id) {
                        continue;
                    }
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let summary_cow: std::borrow::Cow<'_, str> = cache
                        .call_meta
                        .get(id)
                        .map(|(_, s)| std::borrow::Cow::Borrowed(s.as_str()))
                        .unwrap_or_else(|| {
                            let args = call["function"]["arguments"].as_str().unwrap_or("");
                            std::borrow::Cow::Owned(summarize_tool_args(name, args))
                        });
                    if let Some(live) = state.live_tool_outputs.get(id) {
                        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
                        let elapsed_ms = state
                            .tool_started_at
                            .get(id)
                            .map(|s| s.elapsed().as_millis() as u64);
                        let hdr_line = build_live_tool_header_line(
                            spin, name, &summary_cow, elapsed_ms, width,
                        );
                        push_owned(
                            &mut segments,
                            &mut seg_starts,
                            &mut total_lines,
                            vec![hdr_line],
                        );
                        let body_entry = cache
                            .live_tool_bodies
                            .entry(id.to_string())
                            .or_default();
                        if body_entry.output_gen != state.live_tool_output_gen
                            || body_entry.width != width
                            || body_entry.expand_tools != state.expand_tools
                            || body_entry.theme_gen != theme_gen
                            || body_entry.lines.is_empty()
                        {
                            body_entry.lines =
                                build_live_tool_body_lines(live, state.expand_tools, width);
                            body_entry.output_gen = state.live_tool_output_gen;
                            body_entry.width = width;
                            body_entry.expand_tools = state.expand_tools;
                            body_entry.theme_gen = theme_gen;
                        }
                        let body_len = body_entry.lines.len();
                        push_seg(
                            &mut segments,
                            &mut seg_starts,
                            &mut total_lines,
                            TranscriptSegment::LiveToolBody(id.to_string()),
                            body_len,
                        );
                    } else {
                        let pending_line = render_pending_tool_call_line(
                            name, &summary_cow, state.busy, state.tick, width,
                        );
                        push_owned(
                            &mut segments,
                            &mut seg_starts,
                            &mut total_lines,
                            vec![pending_line],
                        );
                    }
                }
            }
        } else {
            let (msg_lines, is_finalized, has_dangling) = render_message_lines(
                t_idx,
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            );
            if !msg_lines.is_empty() && msg["role"].as_str() == Some("user") {
                tail_user_lines.push(total_lines);
            }
            if is_finalized {
                let len = msg_lines.len();
                cache.store_rendered_message(t_idx, msg_lines);
                if has_dangling && !cache.dangling_cached_indices.contains(&t_idx) {
                    cache.dangling_cached_indices.push(t_idx);
                }
                push_seg(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    TranscriptSegment::Cached(t_idx),
                    len,
                );
            } else {
                push_owned(&mut segments, &mut seg_starts, &mut total_lines, msg_lines);
            }
        }
        if state.chat.clear_before_index == Some(t_idx + 1) {
            let mut div = Vec::with_capacity(2);
            push_centered_divider(
                &mut div,
                "context cleared · fresh model context below",
                width,
                c_muted(),
            );
            div.push(Line::default());
            push_owned(&mut segments, &mut seg_starts, &mut total_lines, div);
        }
        if let Some(&(final_asst, tool_count, step_count)) = active_folds.get(&t_idx) {
            let tool_lbl = if tool_count == 1 { "tool call" } else { "tool calls" };
            let step_lbl = if step_count == 1 { "step" } else { "steps" };
            let banner_lines = vec![
                Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        "▸ ",
                        Style::default().fg(c_tool_accent()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("Folded {tool_count} {tool_lbl} · {step_count} {step_lbl}"),
                        Style::default().fg(c_muted()).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        "  (click or /fold to expand)",
                        Style::default().fg(c_muted()),
                    ),
                ]),
                Line::default(),
            ];
            let len = banner_lines.len();
            push_seg(
                &mut segments,
                &mut seg_starts,
                &mut total_lines,
                TranscriptSegment::FoldBanner {
                    turn_idx: t_idx,
                    lines: banner_lines,
                },
                len,
            );
            skip_until_idx = Some(final_asst);
        }
        while notice_cursor < notice_bucket_count
            && cache.rendered_notices[notice_cursor].0 == t_idx + 1
        {
            let len = cache.rendered_notices[notice_cursor].1.len();
            push_seg(
                &mut segments,
                &mut seg_starts,
                &mut total_lines,
                TranscriptSegment::CachedNotice(notice_cursor),
                len,
            );
            notice_cursor += 1;
        }
    }
    while notice_cursor < notice_bucket_count {
        let len = cache.rendered_notices[notice_cursor].1.len();
        push_seg(
            &mut segments,
            &mut seg_starts,
            &mut total_lines,
            TranscriptSegment::CachedNotice(notice_cursor),
            len,
        );
        notice_cursor += 1;
    }

    // Live streaming reasoning & assistant output (incrementally cached for O(1) spinner ticks).
    if state.busy {
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        if !state.streaming_reasoning.is_empty() {
            update_streaming_thinking_cache_versioned(
                &mut cache.streaming_thinking,
                &state.streaming_reasoning,
                state.streaming_reasoning_gen,
                state.streaming_reasoning_epoch,
                layout_key.show_thinking,
                width,
                theme_gen,
            );
            if !layout_key.show_thinking {
                let mut collapsed = Vec::with_capacity(2);
                push_collapsed_thinking_line(
                    &mut collapsed,
                    cache.streaming_thinking.char_count,
                    cache.streaming_thinking.preview_snippet.as_deref(),
                    width,
                    Some(spin),
                );
                collapsed.push(Line::default());
                push_owned(&mut segments, &mut seg_starts, &mut total_lines, collapsed);
            } else {
                let hdr = vec![build_thinking_header_line(
                    cache.streaming_thinking.char_count,
                    Some(spin),
                    width,
                )];
                push_owned(&mut segments, &mut seg_starts, &mut total_lines, hdr);
                if !cache.streaming_thinking.prefix_lines.is_empty() {
                    let len = cache.streaming_thinking.prefix_lines.len();
                    push_seg(
                        &mut segments,
                        &mut seg_starts,
                        &mut total_lines,
                        TranscriptSegment::StreamingThinkPrefix,
                        len,
                    );
                }
                if !cache.streaming_thinking.tail_lines.is_empty() {
                    let len = cache.streaming_thinking.tail_lines.len();
                    push_seg(
                        &mut segments,
                        &mut seg_starts,
                        &mut total_lines,
                        TranscriptSegment::StreamingThinkTail,
                        len,
                    );
                }
                push_owned(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    vec![build_thinking_footer_line(width), Line::default()],
                );
            }
        }
        if !state.streaming_content.is_empty() {
            update_streaming_content_cache_versioned(
                &mut cache.streaming,
                &state.streaming_content,
                state.streaming_content_gen,
                state.streaming_content_epoch,
                width,
                theme_gen,
            );
            let cursor_glyph = if (state.tick / 4).is_multiple_of(2) {
                "▍"
            } else {
                "▎"
            };
            let cursor_span = Span::styled(cursor_glyph, Style::default().fg(c_accent()));

            push_owned(
                &mut segments,
                &mut seg_starts,
                &mut total_lines,
                vec![Line::from(vec![
                    Span::raw(" "),
                    Span::styled(
                        format!("{spin} Entropy"),
                        Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                    ),
                ])],
            );

            let prefix_len = cache.streaming.prefix_lines.len();
            let tail_len = cache.streaming.tail_lines.len();
            if tail_len > 0 {
                if prefix_len > 0 {
                    push_seg(
                        &mut segments,
                        &mut seg_starts,
                        &mut total_lines,
                        TranscriptSegment::StreamingContentPrefix(prefix_len),
                        prefix_len,
                    );
                }
                if tail_len > 1 {
                    push_seg(
                        &mut segments,
                        &mut seg_starts,
                        &mut total_lines,
                        TranscriptSegment::StreamingContentTail(tail_len - 1),
                        tail_len - 1,
                    );
                }
                let mut last_line = cache.streaming.tail_lines[tail_len - 1].clone();
                last_line.spans.push(cursor_span);
                push_owned(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    vec![last_line, Line::default()],
                );
            } else if prefix_len > 0 {
                if prefix_len > 1 {
                    push_seg(
                        &mut segments,
                        &mut seg_starts,
                        &mut total_lines,
                        TranscriptSegment::StreamingContentPrefix(prefix_len - 1),
                        prefix_len - 1,
                    );
                }
                let mut last_line = cache.streaming.prefix_lines[prefix_len - 1].clone();
                last_line.spans.push(cursor_span);
                push_owned(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    vec![last_line, Line::default()],
                );
            } else {
                push_owned(
                    &mut segments,
                    &mut seg_starts,
                    &mut total_lines,
                    vec![Line::from(vec![Span::raw("  "), cursor_span]), Line::default()],
                );
            }
        } else if state.streaming_reasoning.is_empty() && state.pending_approval.is_none() {
            let mut live_lines = Vec::new();
            let (phase_text, phase_color) = match main_activity
                .and_then(crate::state::MainAgentActivity::transcript_label)
            {
                Some(label) => {
                    let color = match main_activity {
                        Some(crate::state::MainAgentActivity::WaitingOnSubagents { .. }) => {
                            c_branch()
                        }
                        Some(crate::state::MainAgentActivity::RunningTool { .. }) => {
                            c_tool_accent()
                        }
                        _ => c_muted(),
                    };
                    (label, color)
                }
                None => (busy_phase_label(state).to_string(), c_muted()),
            };
            render_assistant_block(
                &mut live_lines,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                )],
                vec![vec![Span::styled(
                    phase_text,
                    Style::default().fg(phase_color).add_modifier(Modifier::ITALIC),
                )]],
                width,
            );
            live_lines.push(Line::default());
            push_owned(&mut segments, &mut seg_starts, &mut total_lines, live_lines);
        }
    }

    TranscriptTail {
        segments,
        seg_starts,
        total_lines,
        layout_key,
        tail_user_lines,
    }
}

#[inline]
fn find_first_global_seg(
    cache: &crate::state::TranscriptCache,
    tail: &TranscriptTail,
    target_line: usize,
) -> usize {
    let prefix_len = cache.prefix_segments.len();
    if target_line < cache.prefix_total_lines {
        cache
            .prefix_seg_starts
            .partition_point(|&s| s <= target_line)
            .saturating_sub(1)
    } else {
        prefix_len
            + tail
                .seg_starts
                .partition_point(|&s| s <= target_line)
                .saturating_sub(1)
    }
}

#[inline]
fn global_seg_start(
    cache: &crate::state::TranscriptCache,
    tail: &TranscriptTail,
    global_idx: usize,
) -> usize {
    let prefix_len = cache.prefix_segments.len();
    if global_idx < prefix_len {
        cache.prefix_seg_starts[global_idx]
    } else {
        tail.seg_starts[global_idx - prefix_len]
    }
}

#[inline]
fn global_seg_len(
    cache: &crate::state::TranscriptCache,
    tail: &TranscriptTail,
    global_idx: usize,
) -> usize {
    let prefix_len = cache.prefix_segments.len();
    if global_idx < prefix_len {
        prefix_seg_len(&cache.prefix_segments[global_idx], cache)
    } else {
        seg_len(&tail.segments[global_idx - prefix_len], cache)
    }
}

fn ensure_global_seg_materialized(
    global_idx: usize,
    state: &AppState,
    cache: &mut crate::state::TranscriptCache,
    tail: &mut TranscriptTail,
    width: usize,
) -> Option<usize> {
    let prefix_len = cache.prefix_segments.len();
    if global_idx < prefix_len {
        if let PrefixSegment::Message(msg_idx) = cache.prefix_segments[global_idx] {
            ensure_prefix_msg_materialized(msg_idx, state, cache, width);
            return Some(msg_idx);
        }
        None
    } else {
        let local = global_idx - prefix_len;
        ensure_segment_materialized(&mut tail.segments[local], state, cache, width);
        if let TranscriptSegment::Cached(msg_idx) = tail.segments[local] {
            Some(msg_idx)
        } else {
            None
        }
    }
}

fn global_seg_slice<'a>(
    cache: &'a crate::state::TranscriptCache,
    tail: &'a TranscriptTail,
    global_idx: usize,
) -> &'a [Line<'static>] {
    let prefix_len = cache.prefix_segments.len();
    if global_idx < prefix_len {
        prefix_seg_slice(&cache.prefix_segments[global_idx], cache)
    } else {
        seg_slice(&tail.segments[global_idx - prefix_len], cache)
    }
}

fn global_seg_action(
    state: &AppState,
    cache: &crate::state::TranscriptCache,
    tail: &TranscriptTail,
    global_idx: usize,
) -> Option<crate::state::TranscriptRowAction> {
    let prefix_len = cache.prefix_segments.len();
    let (fold_turn, msg_idx_opt) = if global_idx < prefix_len {
        match &cache.prefix_segments[global_idx] {
            PrefixSegment::FoldBanner { turn_idx, .. } => (Some(*turn_idx), None),
            PrefixSegment::ActivityBanner { group_start, .. } => {
                return Some(crate::state::TranscriptRowAction::ToggleActivityGroup(
                    *group_start,
                ));
            }
            PrefixSegment::Message(msg_idx) => (None, Some(*msg_idx)),
            _ => (None, None),
        }
    } else {
        match &tail.segments[global_idx - prefix_len] {
            TranscriptSegment::FoldBanner { turn_idx, .. } => (Some(*turn_idx), None),
            TranscriptSegment::ActivityBanner { group_start, .. } => {
                return Some(crate::state::TranscriptRowAction::ToggleActivityGroup(
                    *group_start,
                ));
            }
            TranscriptSegment::Cached(msg_idx) => (None, Some(*msg_idx)),
            _ => (None, None),
        }
    };
    if let Some(turn_idx) = fold_turn {
        return Some(crate::state::TranscriptRowAction::ToggleTurnFold(turn_idx));
    }
    msg_idx_opt.and_then(|msg_idx| {
        state.chat.messages.get(msg_idx).and_then(|m| {
            (m["role"].as_str() == Some("tool"))
                .then(|| m["tool_call_id"].as_str().unwrap_or(""))
                .filter(|id| !id.is_empty())
                .map(|id| crate::state::TranscriptRowAction::ToggleToolExpand(id.to_string()))
        })
    })
}

pub(super) fn draw_transcript(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    main_activity: Option<&crate::state::MainAgentActivity>,
) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(c_border_subtle()));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width.saturating_sub(1).max(16) as usize;
    let visible = inner.height as usize;

    // Sync metadata & extend finalized prefix in O(1) steady state without walking history.
    let theme_gen = super::theme_generation();
    let mut cache = state.transcript_cache.borrow_mut();
    let mut tail = build_transcript_layout(state, &mut cache, width, theme_gen, main_activity);
    let total_lines = tail.total_lines;
    let layout_key = tail.layout_key;

    // Sync user-message line index for O(log U) next/previous user-message jumps only when changed.
    if !tail.tail_user_lines.is_empty() {
        let mut ul = state.transcript_user_message_lines.borrow_mut();
        ul.clear();
        ul.extend_from_slice(&cache.prefix_user_lines);
        ul.extend_from_slice(&tail.tail_user_lines);
        state.transcript_user_lines_gen.set(0);
    } else if state.transcript_user_lines_gen.get() != cache.prefix_gen
        || state.transcript_user_message_lines.borrow().len() != cache.prefix_user_lines.len()
    {
        let mut ul = state.transcript_user_message_lines.borrow_mut();
        ul.clear();
        ul.extend_from_slice(&cache.prefix_user_lines);
        state.transcript_user_lines_gen.set(cache.prefix_gen);
    }

    let max_scroll = total_lines.saturating_sub(visible);
    state.max_scroll.set(max_scroll);

    // If in-transcript search (`Ctrl+F`) is active, reuse cached match line indices whenever the
    // query & transcript dimensions haven't changed (O(1) on scroll/next/prev/tick), and reuse
    // per-message finalized matches so streaming only scans the active tail.
    let search_needle = state
        .transcript_search
        .as_ref()
        .map(|s| s.query.trim().to_ascii_lowercase())
        .filter(|q| !q.is_empty());
    let active_match_line: Option<usize> = if let Some(ref needle) = search_needle {
        let live_tool_bytes: usize = state.live_tool_outputs.values().map(String::len).sum();
        let search_cache_hit = cache.search.layout_key == Some(layout_key)
            && cache.search.fold_state_gen == state.fold_state_gen
            && cache.search.query_lower == *needle
            && cache.search.total_lines == total_lines
            && cache.search.message_count == state.chat.messages.len()
            && cache.search.notice_count == state.notices.len()
            && cache.search.notices_gen == state.notices_gen
            && cache.search.streaming_content_len == state.streaming_content.len()
            && cache.search.streaming_content_gen == state.streaming_content_gen
            && cache.search.streaming_content_epoch == state.streaming_content_epoch
            && cache.search.streaming_reasoning_len == state.streaming_reasoning.len()
            && cache.search.streaming_reasoning_gen == state.streaming_reasoning_gen
            && cache.search.streaming_reasoning_epoch == state.streaming_reasoning_epoch
            && cache.search.live_tool_bytes == live_tool_bytes
            && cache.search.live_tool_output_gen == state.live_tool_output_gen;

        if !search_cache_hit {
            let geometry_changed = cache.search.layout_key.is_none_or(|prev| {
                prev.width != layout_key.width
                    || prev.show_thinking != layout_key.show_thinking
                    || prev.expand_tools != layout_key.expand_tools
                    || prev.tool_visibility != layout_key.tool_visibility
                    || prev.raw_mode != layout_key.raw_mode
                    || prev.compaction_before != layout_key.compaction_before
            });
            if geometry_changed || cache.search.query_lower != *needle {
                cache.search.per_message_matches.clear();
                cache.search.per_notice_matches.clear();
                cache.search.clear_streaming_prefixes();
            }
            if cache.search.per_notice_gen != state.notices_gen
                || cache.search.per_notice_count != state.notices.len()
            {
                cache.search.per_notice_matches.clear();
                cache.search.per_notice_gen = state.notices_gen;
                cache.search.per_notice_count = state.notices.len();
            }
            let msg_len = state.chat.messages.len();
            if cache.search.per_message_matches.len() != msg_len {
                cache.search.per_message_matches.resize(msg_len, None);
            }
            let notice_buckets = cache.rendered_notices.len();
            if cache.search.per_notice_matches.len() != notice_buckets {
                cache.search.per_notice_matches.resize(notice_buckets, None);
            }

            let mut match_lines = Vec::new();
            let mut scratch = String::with_capacity(256);

            let scan_slice = |slice: &[Line<'static>],
                              needle: &str,
                              scratch: &mut String|
             -> Vec<usize> {
                let mut rel = Vec::new();
                for (off, line) in slice.iter().enumerate() {
                    scratch.clear();
                    for s in &line.spans {
                        scratch.push_str(s.content.as_ref());
                    }
                    scratch.make_ascii_lowercase();
                    if scratch.contains(needle) {
                        rel.push(off);
                    }
                }
                rel
            };

            let cache_ref = &mut *cache;
            let prefix_len = cache_ref.prefix_segments.len();
            for p_idx in 0..prefix_len {
                let line_base = cache_ref.prefix_seg_starts[p_idx];
                match &cache_ref.prefix_segments[p_idx] {
                    PrefixSegment::Message(msg_idx) => {
                        let msg_idx = *msg_idx;
                        if cache_ref.search.per_message_matches[msg_idx].is_none() {
                            let rel = if let Some(slice) =
                                cache_ref.rendered_messages[msg_idx].as_deref()
                            {
                                scan_slice(slice, needle.as_str(), &mut scratch)
                            } else {
                                // Render into a temporary buffer rather than pinning far-offscreen
                                // evicted messages back into `rendered_messages` RAM.
                                let msg = &state.chat.messages[msg_idx];
                                let (tmp_lines, _, _) = render_message_lines(
                                    msg_idx,
                                    msg,
                                    state,
                                    &cache_ref.call_meta,
                                    &cache_ref.completed_calls,
                                    width,
                                );
                                scan_slice(&tmp_lines, needle.as_str(), &mut scratch)
                            };
                            cache_ref.search.per_message_matches[msg_idx] = Some(rel);
                        }
                        if let Some(rel) = cache_ref.search.per_message_matches[msg_idx].as_ref() {
                            match_lines.extend(rel.iter().map(|&r| line_base + r));
                        }
                    }
                    PrefixSegment::Notice(slot) => {
                        let slot = *slot;
                        if cache_ref.search.per_notice_matches[slot].is_none() {
                            let slice = cache_ref
                                .rendered_notices
                                .get(slot)
                                .map_or(&[][..], |(_, lines)| lines.as_slice());
                            let rel = scan_slice(slice, needle.as_str(), &mut scratch);
                            cache_ref.search.per_notice_matches[slot] = Some(rel);
                        }
                        if let Some(rel) = cache_ref.search.per_notice_matches[slot].as_ref() {
                            match_lines.extend(rel.iter().map(|&r| line_base + r));
                        }
                    }
                    PrefixSegment::FoldBanner { lines, .. }
                    | PrefixSegment::ActivityBanner { lines, .. }
                    | PrefixSegment::Owned(lines) => {
                        for (off, line) in lines.iter().enumerate() {
                            scratch.clear();
                            for s in &line.spans {
                                scratch.push_str(s.content.as_ref());
                            }
                            scratch.make_ascii_lowercase();
                            if scratch.contains(needle.as_str()) {
                                match_lines.push(line_base + off);
                            }
                        }
                    }
                }
            }
            for (seg_idx, seg) in tail.segments.iter().enumerate() {
                let line_base = tail.seg_starts[seg_idx];
                match *seg {
                    TranscriptSegment::Cached(msg_idx) => {
                        if cache_ref.search.per_message_matches[msg_idx].is_none() {
                            let slice = cache_ref.rendered_messages[msg_idx].as_deref().unwrap_or(&[]);
                            let rel = scan_slice(slice, needle.as_str(), &mut scratch);
                            cache_ref.search.per_message_matches[msg_idx] = Some(rel);
                        }
                        if let Some(rel) = cache_ref.search.per_message_matches[msg_idx].as_ref() {
                            match_lines.extend(rel.iter().map(|&r| line_base + r));
                        }
                    }
                    TranscriptSegment::Evicted { msg_idx, .. } => {
                        if cache_ref.search.per_message_matches[msg_idx].is_none() {
                            let msg = &state.chat.messages[msg_idx];
                            let (tmp_lines, _, _) = render_message_lines(
                                msg_idx,
                                msg,
                                state,
                                &cache_ref.call_meta,
                                &cache_ref.completed_calls,
                                width,
                            );
                            let rel = scan_slice(&tmp_lines, needle.as_str(), &mut scratch);
                            cache_ref.search.per_message_matches[msg_idx] = Some(rel);
                        }
                        if let Some(rel) = cache_ref.search.per_message_matches[msg_idx].as_ref() {
                            match_lines.extend(rel.iter().map(|&r| line_base + r));
                        }
                    }
                    TranscriptSegment::CachedNotice(slot) => {
                        if cache_ref.search.per_notice_matches[slot].is_none() {
                            let slice = cache_ref
                                .rendered_notices
                                .get(slot)
                                .map_or(&[][..], |(_, lines)| lines.as_slice());
                            let rel = scan_slice(slice, needle.as_str(), &mut scratch);
                            cache_ref.search.per_notice_matches[slot] = Some(rel);
                        }
                        if let Some(rel) = cache_ref.search.per_notice_matches[slot].as_ref() {
                            match_lines.extend(rel.iter().map(|&r| line_base + r));
                        }
                    }
                    TranscriptSegment::StreamingContentPrefix(end) => {
                        let prefix_slice = &cache_ref.streaming.prefix_lines[..end];
                        if cache_ref.search.streaming_content_prefix_epoch
                            != state.streaming_content_epoch
                            || cache_ref.search.streaming_content_prefix_scanned > end
                        {
                            cache_ref.search.streaming_content_prefix_epoch =
                                state.streaming_content_epoch;
                            cache_ref.search.streaming_content_prefix_scanned = 0;
                            cache_ref.search.streaming_content_prefix_matches.clear();
                        }
                        let scanned = cache_ref.search.streaming_content_prefix_scanned;
                        if scanned < end {
                            for (rel_off, line) in prefix_slice[scanned..].iter().enumerate() {
                                scratch.clear();
                                for s in &line.spans {
                                    scratch.push_str(s.content.as_ref());
                                }
                                scratch.make_ascii_lowercase();
                                if scratch.contains(needle.as_str()) {
                                    cache_ref
                                        .search
                                        .streaming_content_prefix_matches
                                        .push(scanned + rel_off);
                                }
                            }
                            cache_ref.search.streaming_content_prefix_scanned = end;
                        }
                        match_lines.extend(
                            cache_ref
                                .search
                                .streaming_content_prefix_matches
                                .iter()
                                .map(|&r| line_base + r),
                        );
                    }
                    TranscriptSegment::StreamingThinkPrefix => {
                        let prefix_slice = cache_ref.streaming_thinking.prefix_lines.as_slice();
                        let end = prefix_slice.len();
                        if cache_ref.search.streaming_think_prefix_epoch
                            != state.streaming_reasoning_epoch
                            || cache_ref.search.streaming_think_prefix_scanned > end
                        {
                            cache_ref.search.streaming_think_prefix_epoch =
                                state.streaming_reasoning_epoch;
                            cache_ref.search.streaming_think_prefix_scanned = 0;
                            cache_ref.search.streaming_think_prefix_matches.clear();
                        }
                        let scanned = cache_ref.search.streaming_think_prefix_scanned;
                        if scanned < end {
                            for (rel_off, line) in prefix_slice[scanned..].iter().enumerate() {
                                scratch.clear();
                                for s in &line.spans {
                                    scratch.push_str(s.content.as_ref());
                                }
                                scratch.make_ascii_lowercase();
                                if scratch.contains(needle.as_str()) {
                                    cache_ref
                                        .search
                                        .streaming_think_prefix_matches
                                        .push(scanned + rel_off);
                                }
                            }
                            cache_ref.search.streaming_think_prefix_scanned = end;
                        }
                        match_lines.extend(
                            cache_ref
                                .search
                                .streaming_think_prefix_matches
                                .iter()
                                .map(|&r| line_base + r),
                        );
                    }
                    _ => {
                        let slice = seg_slice(seg, cache_ref);
                        for (off, line) in slice.iter().enumerate() {
                            scratch.clear();
                            for s in &line.spans {
                                scratch.push_str(s.content.as_ref());
                            }
                            scratch.make_ascii_lowercase();
                            if scratch.contains(needle.as_str()) {
                                match_lines.push(line_base + off);
                            }
                        }
                    }
                }
            }
            cache.search.query_lower.clear();
            cache.search.query_lower.push_str(needle);
            cache.search.total_lines = total_lines;
            cache.search.layout_key = Some(layout_key);
            cache.search.fold_state_gen = state.fold_state_gen;
            cache.search.message_count = state.chat.messages.len();
            cache.search.notice_count = state.notices.len();
            cache.search.notices_gen = state.notices_gen;
            cache.search.streaming_content_len = state.streaming_content.len();
            cache.search.streaming_content_gen = state.streaming_content_gen;
            cache.search.streaming_content_epoch = state.streaming_content_epoch;
            cache.search.streaming_reasoning_len = state.streaming_reasoning.len();
            cache.search.streaming_reasoning_gen = state.streaming_reasoning_gen;
            cache.search.streaming_reasoning_epoch = state.streaming_reasoning_epoch;
            cache.search.live_tool_bytes = live_tool_bytes;
            cache.search.live_tool_output_gen = state.live_tool_output_gen;
            cache.search.match_lines = match_lines;
            *state.transcript_search_matches.borrow_mut() = cache.search.match_lines.clone();
        }
        let chosen = if cache.search.match_lines.is_empty() {
            None
        } else {
            let cur = state
                .transcript_search
                .as_ref()
                .map_or(0, |s| s.current % cache.search.match_lines.len());
            Some(cache.search.match_lines[cur])
        };
        if let Some(search) = state.transcript_search.as_ref()
            && search.pending_jump.replace(false)
            && let Some(target_line) = chosen
        {
            let target_top = target_line.saturating_sub(3).min(max_scroll);
            state.scroll_top_anchor.set(Some(target_top));
        }
        chosen
    } else {
        if !cache.search.match_lines.is_empty() || !cache.search.query_lower.is_empty() {
            cache.search.clear();
        }
        state.transcript_search_matches.borrow_mut().clear();
        if let Some(search) = state.transcript_search.as_ref() {
            search.pending_jump.set(false);
        }
        None
    };

    // Anchor to `scroll_top` when scrolled up (`!auto_follow`) so live streaming at the bottom
    // never shifts what the user is actively reading off the top of the screen.
    let scroll_top = if state.auto_follow || max_scroll == 0 {
        state.scroll_top_anchor.set(None);
        max_scroll
    } else {
        let anchored = state
            .scroll_top_anchor
            .get()
            .unwrap_or_else(|| max_scroll.saturating_sub(state.scroll_from_bottom.min(max_scroll)))
            .min(max_scroll);
        state.scroll_top_anchor.set(Some(anchored));
        anchored
    };
    let lines_below = max_scroll.saturating_sub(scroll_top);
    let end = (scroll_top + visible).min(total_lines);
    let has_scrollbar = max_scroll > 0 && inner.width > 2 && inner.height > 2;
    let text_width = if has_scrollbar {
        inner.width.saturating_sub(1)
    } else {
        inner.width
    };
    state.transcript_viewport.set(inner);
    state.transcript_text_width.set(text_width);
    state.transcript_render_width.set(width);
    state.transcript_scroll_top.set(scroll_top);
    state.transcript_total_lines.set(total_lines);

    let active_selection = if state.overlay.is_none() {
        state
            .transcript_selection
            .filter(|sel| !sel.is_empty())
            .map(TranscriptSelection::ordered)
    } else {
        None
    };

    let copy_cursor = if state.overlay.is_none() {
        state.transcript_copy_mode.map(|m| (m.cursor, m.visual))
    } else {
        None
    };

    // Jump directly to the first visible segment via binary search and clone ONLY `scroll_top..end`.
    let mut visible_lines: Vec<Line<'static>> = Vec::with_capacity(end.saturating_sub(scroll_top));
    let mut visible_plain: Vec<String> = Vec::with_capacity(end.saturating_sub(scroll_top));
    let mut hit_rows: Vec<(u16, crate::state::TranscriptRowAction)> = Vec::new();
    let mut vis_msg_min = usize::MAX;
    let mut vis_msg_max = 0usize;
    let total_segs = cache.prefix_segments.len() + tail.segments.len();
    let first_seg = find_first_global_seg(&cache, &tail, scroll_top);
    for seg_idx in first_seg..total_segs {
        let cursor = global_seg_start(&cache, &tail, seg_idx);
        if cursor >= end {
            break;
        }
        let slen = global_seg_len(&cache, &tail, seg_idx);
        let seg_end = cursor + slen;
        if seg_end > scroll_top {
            if let Some(msg_idx) =
                ensure_global_seg_materialized(seg_idx, state, &mut cache, &mut tail, width)
            {
                vis_msg_min = vis_msg_min.min(msg_idx);
                vis_msg_max = vis_msg_max.max(msg_idx);
            }
            let seg_action = global_seg_action(state, &cache, &tail, seg_idx);
            let slice = global_seg_slice(&cache, &tail, seg_idx);
            let local_end = end.min(seg_end).saturating_sub(cursor).min(slice.len());
            let local_start = scroll_top.saturating_sub(cursor).min(local_end);
            for (off, raw_line) in slice[local_start..local_end].iter().enumerate() {
                let abs_line = cursor + local_start + off;
                if let Some(ref action) = seg_action {
                    let is_header_row = local_start + off == 0;
                    if is_header_row {
                        let screen_y = inner.y.saturating_add(visible_lines.len() as u16);
                        hit_rows.push((screen_y, action.clone()));
                    }
                }
                let mut line = raw_line.clone();
                visible_plain.push(line_content_text(raw_line));
                if let Some(ref needle) = search_needle
                    && cache.search.match_lines.binary_search(&abs_line).is_ok()
                {
                    let is_current = active_match_line == Some(abs_line);
                    line = highlight_search_matches_in_line(line, needle, is_current);
                }
                if let Some((sel_start, sel_end)) = active_selection
                    && abs_line >= sel_start.line
                    && abs_line <= sel_end.line
                {
                    let c_start = if abs_line == sel_start.line {
                        sel_start.col
                    } else {
                        0
                    };
                    let c_end = if abs_line == sel_end.line {
                        sel_end.col
                    } else {
                        usize::MAX
                    };
                    if c_start < c_end {
                        line = highlight_selection_in_line(line, c_start, c_end);
                    }
                } else if let Some((cursor_pt, _)) = copy_cursor
                    && abs_line == cursor_pt.line
                {
                    line = highlight_cursor_in_line(line, cursor_pt.col);
                }
                visible_lines.push(line);
            }
        }
    }
    if vis_msg_min <= vis_msg_max {
        cache.evict_offscreen_if_needed(vis_msg_min, vis_msg_max);
    }
    drop(cache);
    *state.transcript_hit_rows.borrow_mut() = hit_rows;
    *state.visible_plain_lines.borrow_mut() = (scroll_top, visible_plain);

    let text_area = Rect {
        width: text_width,
        ..inner
    };
    let paragraph = Paragraph::new(visible_lines);
    frame.render_widget(paragraph, text_area);

    if has_scrollbar {
        super::render_scrollbar(frame, inner, max_scroll, scroll_top, visible);
    }

    // Floating Vim copy-mode status pill when keyboard-only transcript selection is active.
    if let Some(mode) = state.transcript_copy_mode
        && state.overlay.is_none()
        && inner.width >= 24
        && inner.height >= 2
    {
        let label = match mode.visual {
            crate::state::VimVisualKind::None => {
                " VIM COPY · hjkl/wb · v/V select · y yank · Q quote · Enter open · q/Esc exit "
            }
            crate::state::VimVisualKind::Char => {
                " VISUAL · hjkl/wb extend · y yank · Q quote · Esc cancel "
            }
            crate::state::VimVisualKind::Line => {
                " VISUAL LINE · j/k extend · y yank · Q quote · Esc cancel "
            }
        };
        let pill_w = (label.width() as u16).min(inner.width.saturating_sub(2));
        let pill_area = Rect {
            x: inner.x.saturating_add(1),
            y: inner.y + inner.height.saturating_sub(1),
            width: pill_w,
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                truncate_display(label, pill_w as usize),
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_accent())
                    .add_modifier(Modifier::BOLD),
            ))),
            pill_area,
        );
    }

    // Floating scroll-to-bottom pill when scrolled up so users immediately see unread output.
    // Suppressed while Vim copy mode is active so the two bottom-row pills never overlap.
    if !state.auto_follow
        && state.transcript_copy_mode.is_none()
        && lines_below > 0
        && inner.width >= 26
        && inner.height >= 4
    {
        let pill = format!(" ↓ +{lines_below} lines · End ");
        let pill_w = (pill.width() as u16).min(inner.width.saturating_sub(2));
        let pill_area = Rect {
            x: inner.x + inner.width.saturating_sub(pill_w + 2),
            y: inner.y + inner.height.saturating_sub(1),
            width: pill_w,
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                pill,
                Style::default()
                    .fg(c_badge_fg())
                    .bg(c_warn())
                    .add_modifier(Modifier::BOLD),
            ))),
            pill_area,
        );
    }
}

/// Calm, slowly rotating Entropy-flavored status phrases shown while waiting for the first token.
fn busy_phase_label(state: &AppState) -> &'static str {
    const WAIT_PHASES: &[&str] = &[
        "reducing entropy…",
        "mapping the codebase…",
        "weighing paths…",
        "aligning context…",
        "converging on a solution…",
    ];
    const SYNTH_PHASES: &[&str] = &[
        "synthesizing results…",
        "reducing entropy…",
        "distilling findings…",
        "converging on a solution…",
    ];
    let after_tool = state
        .chat
        .messages
        .last()
        .is_some_and(|m| m["role"].as_str() == Some("tool"));
    let table = if after_tool { SYNTH_PHASES } else { WAIT_PHASES };
    // Rotate gently (~2.8s per phrase at 80ms tick) so it feels alive without ever jittering.
    let idx = (state.tick as usize / 35) % table.len();
    table[idx]
}

/// Highlights only the exact case-insensitive occurrences of `needle` inside `line`, preserving
/// syntax highlighting and Markdown formatting on surrounding spans.
pub(super) fn highlight_search_matches_in_line(
    line: Line<'static>,
    needle_lower: &str,
    is_current: bool,
) -> Line<'static> {
    if needle_lower.is_empty() {
        return line;
    }
    let plain: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
    let lower = plain.to_ascii_lowercase();
    if !lower.contains(needle_lower) {
        return line;
    }

    // Collect matched character-index ranges in `plain` so multi-byte spans split safely on char
    // boundaries even when `to_ascii_lowercase` matches across adjacent spans.
    let plain_chars: Vec<char> = plain.chars().collect();
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    let nlen = needle_chars.len();
    if nlen == 0 || plain_chars.len() < nlen {
        return line;
    }
    let mut matched = vec![false; plain_chars.len()];
    let mut i = 0usize;
    while i + nlen <= plain_chars.len() {
        let mut eq = true;
        for j in 0..nlen {
            if plain_chars[i + j].to_ascii_lowercase() != needle_chars[j] {
                eq = false;
                break;
            }
        }
        if eq {
            for slot in &mut matched[i..i + nlen] {
                *slot = true;
            }
            i += nlen;
        } else {
            i += 1;
        }
    }

    let hit_style = if is_current {
        Style::default()
            .fg(c_badge_fg())
            .bg(c_warn())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
            .fg(c_badge_fg())
            .bg(c_accent())
            .add_modifier(Modifier::BOLD)
    };
    let row_tint = is_current.then(|| Style::default().bg(c_sel_bg()));

    let mut out_spans: Vec<Span<'static>> = Vec::with_capacity(line.spans.len() + 2);
    let mut char_pos = 0usize;
    for span in line.spans {
        let base_style = match row_tint {
            Some(tint) => span.style.patch(tint),
            None => span.style,
        };
        let mut run = String::new();
        let mut run_is_hit: Option<bool> = None;
        for ch in span.content.chars() {
            let is_hit = matched.get(char_pos).copied().unwrap_or(false);
            char_pos += 1;
            if run_is_hit.is_some_and(|prev| prev != is_hit) && !run.is_empty() {
                let st = if run_is_hit == Some(true) {
                    hit_style
                } else {
                    base_style
                };
                out_spans.push(Span::styled(std::mem::take(&mut run), st));
            }
            run.push(ch);
            run_is_hit = Some(is_hit);
        }
        if !run.is_empty() {
            let st = if run_is_hit == Some(true) {
                hit_style
            } else {
                base_style
            };
            out_spans.push(Span::styled(run, st));
        }
    }
    Line::from(out_spans)
}

/// Returns `true` for right-side background fill-padding spans added solely to tint a full block width.
#[inline]
fn is_fill_padding_span(span: &Span<'_>) -> bool {
    span.style.fg.is_none()
        && span.style.add_modifier.is_empty()
        && span.style.bg.is_some()
        && !span.content.is_empty()
        && span.content.bytes().all(|b| b == b' ')
}

/// Extracts the visible text of a rendered transcript line without trailing background-fill padding.
fn line_content_text(line: &Line<'_>) -> String {
    let mut end = line.spans.len();
    while end > 0 && is_fill_padding_span(&line.spans[end - 1]) {
        end -= 1;
    }
    let mut out = String::new();
    for s in &line.spans[..end] {
        out.push_str(s.content.as_ref());
    }
    out
}

/// Detects decorative left-rail gutters added by Entropy's transcript renderer.
/// Returns `Some((display_cols, is_soft_wrap_continuation))`.
fn decorative_gutter_cols(line_text: &str) -> Option<(usize, bool)> {
    if line_text.starts_with("  ↳ ") {
        Some((4, true))
    } else if line_text.starts_with("  │ ")
        || line_text.starts_with("  ┃ ")
        || line_text.starts_with("  ┊ ")
    {
        Some((4, false))
    } else if line_text.starts_with(" ▌ ") {
        Some((3, false))
    } else {
        None
    }
}

/// Slices grapheme clusters overlapping display columns `[start_col, end_col)`.
fn slice_by_display_cols(s: &str, start_col: usize, end_col: usize) -> String {
    if start_col >= end_col || s.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut col = 0usize;
    let mut last_selected = false;
    for g in s.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            if last_selected {
                out.push_str(g);
            }
            continue;
        }
        if col >= end_col {
            break;
        }
        let selected = col + gw > start_col && col < end_col;
        if selected {
            out.push_str(g);
        }
        last_selected = selected;
        col += gw;
    }
    out
}

/// Applies `Modifier::REVERSED` to display columns `[col_start, col_end)` of a rendered line,
/// stopping before trailing background-fill padding spans so the highlight hugs real text.
pub(super) fn highlight_selection_in_line(
    line: Line<'static>,
    col_start: usize,
    col_end: usize,
) -> Line<'static> {
    if col_start >= col_end {
        return line;
    }
    let mut content_span_end = line.spans.len();
    while content_span_end > 0 && is_fill_padding_span(&line.spans[content_span_end - 1]) {
        content_span_end -= 1;
    }
    let mut out_spans: Vec<Span<'static>> = Vec::with_capacity(line.spans.len() + 2);
    let mut col = 0usize;
    let mut last_selected = false;

    for (span_idx, span) in line.spans.into_iter().enumerate() {
        if span_idx >= content_span_end {
            out_spans.push(span);
            continue;
        }
        let base_style = span.style;
        let sel_style = base_style.add_modifier(Modifier::REVERSED);
        let mut run = String::new();
        let mut run_sel: Option<bool> = None;

        for g in span.content.graphemes(true) {
            let gw = g.width();
            let is_sel = if gw == 0 {
                last_selected
            } else {
                let s = col + gw > col_start && col < col_end;
                last_selected = s;
                col += gw;
                s
            };
            if run_sel.is_some_and(|prev| prev != is_sel) && !run.is_empty() {
                let st = if run_sel == Some(true) {
                    sel_style
                } else {
                    base_style
                };
                out_spans.push(Span::styled(std::mem::take(&mut run), st));
            }
            run.push_str(g);
            run_sel = Some(is_sel);
        }
        if !run.is_empty() {
            let st = if run_sel == Some(true) {
                sel_style
            } else {
                base_style
            };
            out_spans.push(Span::styled(run, st));
        }
    }
    Line::from(out_spans)
}

/// Highlights a single Vim copy-mode cursor cell at `cursor_col`, appending a visible reversed
/// space on blank or shorter lines so the cursor never vanishes.
fn highlight_cursor_in_line(line: Line<'static>, cursor_col: usize) -> Line<'static> {
    let mut content_width = 0usize;
    let mut content_span_end = line.spans.len();
    while content_span_end > 0 && is_fill_padding_span(&line.spans[content_span_end - 1]) {
        content_span_end -= 1;
    }
    for span in &line.spans[..content_span_end] {
        content_width += span.content.width();
    }
    if cursor_col < content_width {
        highlight_selection_in_line(line, cursor_col, cursor_col.saturating_add(1))
    } else {
        let mut out_spans = line.spans;
        let pad = cursor_col.saturating_sub(content_width);
        let cursor_span = Span::styled(
            " ",
            Style::default()
                .fg(c_text_fg())
                .add_modifier(Modifier::REVERSED),
        );
        if pad > 0 {
            out_spans.insert(content_span_end, Span::raw(" ".repeat(pad)));
            out_spans.insert(content_span_end + 1, cursor_span);
        } else {
            out_spans.insert(content_span_end, cursor_span);
        }
        Line::from(out_spans)
    }
}

/// Extracts the plain rendered text of a single absolute transcript line `abs_line`.
pub fn extract_transcript_line(state: &AppState, abs_line: usize) -> Option<String> {
    {
        let vis = state.visible_plain_lines.borrow();
        if !vis.1.is_empty()
            && abs_line >= vis.0
            && let Some(cached) = vis.1.get(abs_line - vis.0)
        {
            return Some(cached.clone());
        }
    }
    let width = state.transcript_render_width.get().max(16);
    let theme_gen = super::theme_generation();
    let mut cache = state.transcript_cache.borrow_mut();
    let mut tail = build_transcript_layout(
        state,
        &mut cache,
        width,
        theme_gen,
        state.main_agent_activity().as_ref(),
    );
    if abs_line >= tail.total_lines {
        return None;
    }
    let seg_idx = find_first_global_seg(&cache, &tail, abs_line);
    let cursor = global_seg_start(&cache, &tail, seg_idx);
    ensure_global_seg_materialized(seg_idx, state, &mut cache, &mut tail, width);
    let slice = global_seg_slice(&cache, &tail, seg_idx);
    let line = slice.get(abs_line.saturating_sub(cursor))?;
    Some(line_content_text(line))
}

/// Extracts clean text for `sel` from the rendered transcript, stripping right-edge padding,
/// decorative left-rail gutters across multi-line selections, and rejoining soft-wrapped (`↳ `)
/// code lines so long bash commands copy as a single unbroken command.
pub fn extract_transcript_selection(
    state: &AppState,
    sel: TranscriptSelection,
) -> Option<String> {
    let (start, end) = sel.ordered();
    if start == end {
        return None;
    }
    let width = state.transcript_render_width.get().max(16);
    let theme_gen = super::theme_generation();
    let mut cache = state.transcript_cache.borrow_mut();
    let mut tail = build_transcript_layout(
        state,
        &mut cache,
        width,
        theme_gen,
        state.main_agent_activity().as_ref(),
    );
    if tail.total_lines == 0 || start.line >= tail.total_lines {
        return None;
    }
    let last_line = end.line.min(tail.total_lines - 1);
    let multi_line = start.line < last_line;

    let mut out = String::new();
    let mut first_emitted = false;
    let total_segs = cache.prefix_segments.len() + tail.segments.len();
    let first_seg = find_first_global_seg(&cache, &tail, start.line);

    for seg_idx in first_seg..total_segs {
        let cursor = global_seg_start(&cache, &tail, seg_idx);
        if cursor > last_line {
            break;
        }
        let slen = global_seg_len(&cache, &tail, seg_idx);
        let seg_end = cursor + slen;
        if seg_end > start.line {
            ensure_global_seg_materialized(seg_idx, state, &mut cache, &mut tail, width);
            let slice = global_seg_slice(&cache, &tail, seg_idx);
            let local_end = (last_line + 1).min(seg_end).saturating_sub(cursor).min(slice.len());
            let local_start = start.line.saturating_sub(cursor).min(local_end);
            for (off, line) in slice[local_start..local_end].iter().enumerate() {
                let abs_line = cursor + local_start + off;
                let plain = line_content_text(line);
                let col_end = if abs_line == end.line {
                    end.col
                } else {
                    usize::MAX
                };

                if !first_emitted {
                    let mut col_start = start.col;
                    if multi_line
                        && col_start == 0
                        && let Some((gutter_cols, _)) = decorative_gutter_cols(&plain)
                    {
                        col_start = gutter_cols;
                    }
                    out.push_str(&slice_by_display_cols(&plain, col_start, col_end));
                    first_emitted = true;
                } else {
                    match decorative_gutter_cols(&plain) {
                        Some((gutter_cols, true)) => {
                            // Soft-wrapped code continuation (`  ↳ `): rejoin directly without `\n`.
                            out.push_str(&slice_by_display_cols(&plain, gutter_cols, col_end));
                        }
                        Some((gutter_cols, false)) => {
                            out.push('\n');
                            out.push_str(&slice_by_display_cols(&plain, gutter_cols, col_end));
                        }
                        None => {
                            out.push('\n');
                            out.push_str(&slice_by_display_cols(&plain, 0, col_end));
                        }
                    }
                }
            }
        }
    }

    (!out.is_empty()).then_some(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordCharClass {
    Space,
    Word,
    Punct,
}

fn classify_word_char(ch: char) -> WordCharClass {
    if ch.is_whitespace() {
        WordCharClass::Space
    } else if ch.is_alphanumeric()
        || matches!(ch, '_' | '-' | '.' | '/' | ':' | '~' | '@' | '+' | '=')
    {
        WordCharClass::Word
    } else {
        WordCharClass::Punct
    }
}

/// Binary-searches segment prefix sums to read `target_line` in O(log S) time.
fn transcript_line_plain_at(
    tail: &mut TranscriptTail,
    state: &AppState,
    cache: &mut crate::state::TranscriptCache,
    width: usize,
    target_line: usize,
) -> Option<String> {
    if target_line >= tail.total_lines {
        return None;
    }
    let seg_i = find_first_global_seg(cache, tail, target_line);
    let cursor = global_seg_start(cache, tail, seg_i);
    let slen = global_seg_len(cache, tail, seg_i);
    if target_line >= cursor + slen {
        return None;
    }
    ensure_global_seg_materialized(seg_i, state, cache, tail, width);
    let slice = global_seg_slice(cache, tail, seg_i);
    slice.get(target_line - cursor).map(line_content_text)
}

/// Computes word-selection bounds `(start, end)` around `pt` (for double-click selection).
pub fn select_transcript_word(
    state: &AppState,
    pt: SelectionPoint,
) -> Option<(SelectionPoint, SelectionPoint)> {
    let width = state.transcript_render_width.get().max(16);
    let theme_gen = super::theme_generation();
    let mut cache = state.transcript_cache.borrow_mut();
    let mut tail =
        build_transcript_layout(state, &mut cache, width, theme_gen, state.main_agent_activity().as_ref());
    if pt.line >= tail.total_lines {
        return None;
    }
    let plain = transcript_line_plain_at(&mut tail, state, &mut cache, width, pt.line)?;
    let mut spans: Vec<(usize, usize, WordCharClass)> = Vec::new();
    let mut col = 0usize;
    for g in plain.graphemes(true) {
        let gw = g.width();
        if gw == 0 {
            continue;
        }
        let class = g
            .chars()
            .next()
            .map_or(WordCharClass::Punct, classify_word_char);
        spans.push((col, col + gw, class));
        col += gw;
    }
    if spans.is_empty() {
        return None;
    }
    let hit_idx = spans
        .iter()
        .position(|&(s, e, _)| pt.col >= s && pt.col < e)?;
    let target_class = spans[hit_idx].2;
    let mut start_i = hit_idx;
    while start_i > 0 && spans[start_i - 1].2 == target_class {
        start_i -= 1;
    }
    let mut end_i = hit_idx;
    while end_i + 1 < spans.len() && spans[end_i + 1].2 == target_class {
        end_i += 1;
    }
    Some((
        SelectionPoint {
            line: pt.line,
            col: spans[start_i].0,
        },
        SelectionPoint {
            line: pt.line,
            col: spans[end_i].1,
        },
    ))
}

/// Computes logical line-selection bounds `(start, end)` for `line_idx` (for triple-click selection),
/// skipping decorative left rails and spanning across any soft-wrapped (`↳ `) code continuations.
pub fn select_transcript_line(
    state: &AppState,
    line_idx: usize,
) -> Option<(SelectionPoint, SelectionPoint)> {
    let width = state.transcript_render_width.get().max(16);
    let theme_gen = super::theme_generation();
    let mut cache = state.transcript_cache.borrow_mut();
    let mut tail =
        build_transcript_layout(state, &mut cache, width, theme_gen, state.main_agent_activity().as_ref());
    let total_lines = tail.total_lines;
    if line_idx >= total_lines {
        return None;
    }

    // Walk backward if clicked on a soft-wrapped continuation (`  ↳ `).
    let mut start_line = line_idx;
    while start_line > 0 {
        let Some(cur_plain) =
            transcript_line_plain_at(&mut tail, state, &mut cache, width, start_line)
        else {
            break;
        };
        if matches!(decorative_gutter_cols(&cur_plain), Some((_, true))) {
            start_line -= 1;
        } else {
            break;
        }
    }

    // Walk forward across any immediately following soft-wrapped continuations (`  ↳ `).
    let mut end_line = line_idx;
    while end_line + 1 < total_lines {
        let Some(next_plain) =
            transcript_line_plain_at(&mut tail, state, &mut cache, width, end_line + 1)
        else {
            break;
        };
        if matches!(decorative_gutter_cols(&next_plain), Some((_, true))) {
            end_line += 1;
        } else {
            break;
        }
    }

    let first_plain =
        transcript_line_plain_at(&mut tail, state, &mut cache, width, start_line)?;
    let last_plain =
        transcript_line_plain_at(&mut tail, state, &mut cache, width, end_line)?;
    let start_col = match decorative_gutter_cols(&first_plain) {
        Some((gutter_cols, _)) => gutter_cols,
        None if first_plain.starts_with("  ") => 2,
        None => 0,
    };
    let end_col = last_plain.width();
    if start_line == end_line && start_col >= end_col {
        return None;
    }
    Some((
        SelectionPoint {
            line: start_line,
            col: start_col,
        },
        SelectionPoint {
            line: end_line,
            col: end_col,
        },
    ))
}

fn shorten_home_path(path: &std::path::Path) -> String {
    static HOME_PREFIX: OnceLock<Option<String>> = OnceLock::new();
    let home_opt = HOME_PREFIX.get_or_init(|| {
        directories::BaseDirs::new().map(|d| d.home_dir().display().to_string())
    });
    let raw = path.display().to_string();
    if let Some(home) = home_opt.as_deref()
        && !home.is_empty()
        && raw.starts_with(home)
    {
        let rest = &raw[home.len()..];
        if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') {
            return format!("~{rest}");
        }
    }
    raw
}

fn welcome_tagline(seed: &str) -> &'static str {
    const TAGLINES: &[&str] = &[
        "Low token overhead, high signal.",
        "Order from chaos, one diff at a time.",
        "Local-first speed, zero prompt bloat.",
        "Minimizing prompt entropy since v0.10.",
        "Crisp context, fast edits, clean diffs.",
    ];
    let hash = seed
        .bytes()
        .fold(0usize, |acc, b| acc.wrapping_mul(31).wrapping_add(b as usize));
    TAGLINES[hash % TAGLINES.len()]
}

/// Smooth triangle wave in `0.0..=1.0` with period `period` ticks.
#[inline]
fn smooth_wave(tick: usize, period: usize) -> f32 {
    if period <= 1 {
        return 0.0;
    }
    let pos = (tick % period) as f32 / (period as f32);
    let tri = if pos < 0.5 { pos * 2.0 } else { (1.0 - pos) * 2.0 };
    // Smoothstep easing (`3t² - 2t³`) for organic breathing motion.
    tri * tri * (3.0 - 2.0 * tri)
}

fn render_welcome_card(out: &mut Vec<Line<'static>>, state: &AppState, width: usize) {
    let card_max = width.saturating_sub(6).clamp(24, 78);
    let card_inner = card_max.saturating_sub(4).max(16);
    let tick = state.tick as usize;
    let spin = SPINNER[tick % SPINNER.len()];
    let has_color = c_accent() != Color::Reset;

    // Gentle continuous breathing phase on the launch screen (slightly livelier while connecting).
    let period = if state.connection.connecting { 24 } else { 40 };
    let breath = smooth_wave(tick, period);

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();
    // Show a rotating 3D Unicode Braille `"E"` entropy-cycle animation (order & pulse -> particle
    // dispersion -> contracting gravity wave -> re-order) alongside the shimmering wordmark,
    // theme swatch, and traveling signal rule; collapse gracefully on narrow splits.
    if card_inner >= 50 {
        const STAGE_COLS: usize = 20;
        const STAGE_ROWS: usize = 6;
        let ver = concat!("v", env!("CARGO_PKG_VERSION"));
        let tagline = welcome_tagline(&state.chat.id);
        let theme_name = super::active_theme_name();
        let braille_rows =
            super::entropy_3d::render_entropy_3d_rows(tick, STAGE_COLS, STAGE_ROWS, has_color);

        let cycle_t = (tick % super::entropy_3d::LOOP_TICKS) as f32
            / (super::entropy_3d::LOOP_TICKS as f32);
        let entropy_phase = super::entropy_3d::EntropyPhase::from_unit(cycle_t);

        // Periodic light-shimmer sweep across the `ENTROPY` wordmark.
        const WORDMARK: &[&str] = &["E", "N", "T", "R", "O", "P", "Y"];
        let sweep_cycle = tick % 64;
        let mut wordmark_row = Vec::new();
        if has_color && (2..16).contains(&sweep_cycle) {
            let center = (sweep_cycle as f32 - 2.0) * 0.65 - 1.0;
            for (i, ch) in WORDMARK.iter().enumerate() {
                let dist = (i as f32 - center).abs();
                let glow = (1.0 - dist / 2.2).clamp(0.0, 1.0);
                let col = if glow > 0.05 {
                    blend_color(c_surface_fg(), c_accent(), glow)
                } else {
                    c_surface_fg()
                };
                wordmark_row.push(Span::styled(
                    *ch,
                    Style::default().fg(col).add_modifier(Modifier::BOLD),
                ));
            }
        } else {
            wordmark_row.push(Span::styled(
                "ENTROPY",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ));
        }
        wordmark_row.extend([
            Span::styled(format!(" {ver}"), Style::default().fg(c_muted())),
            Span::styled("  ·  ", Style::default().fg(c_border_subtle())),
            Span::styled(theme_name.to_string(), Style::default().fg(c_branch())),
        ]);
        if card_inner >= 60 && has_color {
            let swatch_colors = [c_accent(), c_accent_alt(), c_branch(), c_ok()];
            let active_dot = if tick == 0 { None } else { Some((tick / 10) % 4) };
            wordmark_row.push(Span::raw(" "));
            for (idx, col) in swatch_colors.into_iter().enumerate() {
                let glyph = if active_dot == Some(idx) { "◉" } else { "●" };
                wordmark_row.push(Span::styled(glyph, Style::default().fg(col)));
            }
        }

        let right_budget = card_inner.saturating_sub(STAGE_COLS + 2);
        let tagline_row = vec![Span::styled(
            truncate_display(tagline, right_budget),
            Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
        )];

        // Traveling "entropy -> order" signal pulse along the divider rule, starting and resting
        // centered on the line at `tick % LOOP_TICKS == 0`.
        let rule_len = right_budget.min(44);
        let mut rule_row = Vec::new();
        if rule_len >= 12 {
            let max_pos = rule_len.saturating_sub(1);
            let center = (max_pos as f32) * 0.5;
            let pos = (center + (cycle_t * std::f32::consts::TAU).sin() * center)
                .round()
                .clamp(0.0, max_pos as f32) as usize;
            let left_plain = pos.saturating_sub(2);
            if left_plain > 0 {
                rule_row.push(Span::styled(
                    "─".repeat(left_plain),
                    Style::default().fg(c_border_subtle()),
                ));
            }
            let win_start = left_plain;
            let win_end = (pos + 3).min(rule_len);
            for col_i in win_start..win_end {
                let dist = col_i.abs_diff(pos);
                let (ch, col) = match dist {
                    0 => ("◈", blend_color(c_accent(), c_accent_alt(), breath)),
                    1 => ("━", blend_color(c_border_subtle(), c_accent(), 0.72)),
                    _ => ("─", blend_color(c_border_subtle(), c_accent(), 0.35)),
                };
                rule_row.push(Span::styled(ch, Style::default().fg(col)));
            }
            if win_end < rule_len {
                rule_row.push(Span::styled(
                    "─".repeat(rule_len - win_end),
                    Style::default().fg(c_border_subtle()),
                ));
            }
        } else if rule_len > 0 {
            rule_row.push(Span::styled(
                "─".repeat(rule_len),
                Style::default().fg(c_border_subtle()),
            ));
        }

        let (phase_glyph, phase_col) = match entropy_phase {
            super::entropy_3d::EntropyPhase::OrderPulse => ("◆", c_accent()),
            super::entropy_3d::EntropyPhase::Dispersion => ("✧", c_accent_alt()),
            super::entropy_3d::EntropyPhase::GravityWave => ("◎", c_branch()),
            super::entropy_3d::EntropyPhase::Reformation => ("✦", c_ok()),
        };
        let phase_label = entropy_phase.label();
        let phase_width = phase_glyph.width() + 1 + phase_label.width();
        let phase_pad = rule_len.saturating_sub(phase_width) / 2;
        let mut phase_row = Vec::with_capacity(3);
        if phase_pad > 0 {
            phase_row.push(Span::raw(" ".repeat(phase_pad)));
        }
        phase_row.push(Span::styled(
            format!("{phase_glyph} "),
            Style::default().fg(phase_col),
        ));
        phase_row.push(Span::styled(
            phase_label,
            Style::default().fg(blend_color(c_muted(), phase_col, 0.55)),
        ));

        let right_rows: [Vec<Span<'static>>; STAGE_ROWS] = [
            Vec::new(),
            wordmark_row,
            tagline_row,
            rule_row,
            phase_row,
            Vec::new(),
        ];

        for (braille, right) in braille_rows.into_iter().zip(right_rows) {
            let mut row = braille;
            if !right.is_empty() {
                row.push(Span::raw("  "));
                row.extend(right);
            }
            body.push(row);
        }
        body.push(vec![]);
    }

    let backend_line = if state.connection.connecting {
        vec![
            Span::styled("Backend    ", Style::default().fg(c_muted())),
            Span::styled(
                format!(
                    "{spin} Connecting to {}… (type right away!)",
                    state.connection.source_label
                ),
                Style::default().fg(c_accent()),
            ),
        ]
    } else if let Some(ext) = state.connection.external_harness.as_ref() {
        if state.connection.reachable {
            vec![
                Span::styled("Harness    ", Style::default().fg(c_muted())),
                Span::styled(
                    truncate_display(
                        &format!(
                            "⇄ {} ({}) · {}",
                            state.connection.source_label,
                            ext.kind.protocol_label(),
                            if state.connection.model.is_empty() {
                                "default"
                            } else {
                                &state.connection.model
                            }
                        ),
                        card_inner.saturating_sub(11),
                    ),
                    Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                ),
            ]
        } else {
            vec![
                Span::styled("Harness    ", Style::default().fg(c_muted())),
                Span::styled(
                    truncate_display(
                        &format!(
                            "`{}` not found on PATH — install it or press {ALT_P_LABEL} (`/provider`)",
                            ext.command
                        ),
                        card_inner.saturating_sub(11),
                    ),
                    Style::default().fg(c_err()),
                ),
            ]
        }
    } else if state.connection.reachable {
        vec![
            Span::styled("Backend    ", Style::default().fg(c_muted())),
            Span::styled(
                truncate_display(
                    &format!(
                        "{} · {}",
                        state.connection.source_label,
                        if state.connection.model.is_empty() {
                            "(no model)"
                        } else {
                            &state.connection.model
                        }
                    ),
                    card_inner.saturating_sub(11),
                ),
                Style::default().fg(c_ok()),
            ),
        ]
    } else {
        vec![
            Span::styled("Backend    ", Style::default().fg(c_muted())),
            Span::styled(
                format!("offline — press {ALT_P_LABEL} (`/provider`) or `/connect`"),
                Style::default().fg(c_warn()),
            ),
        ]
    };

    let ws_display = shorten_home_path(&state.workspace_root);
    body.push(backend_line);
    if state.connection.is_external_harness() {
        body.push(vec![
            Span::styled("Notice     ", Style::default().fg(c_muted())),
            Span::styled(
                truncate_display(
                    "External CLI backend (uses your CLI login) — /tools, /minimal, /mcp, /oracle & Entropy sandbox don't apply",
                    card_inner.saturating_sub(11),
                ),
                Style::default().fg(c_warn()),
            ),
        ]);
    }
    body.push(vec![
        Span::styled("Workspace  ", Style::default().fg(c_muted())),
        Span::styled(
            truncate_display(&ws_display, card_inner.saturating_sub(11)),
            Style::default().fg(c_accent_alt()),
        ),
    ]);
    if let Some(git) = &state.git {
        let color = if git.dirty > 0 { c_warn() } else { c_branch() };
        body.push(vec![
            Span::styled("Branch     ", Style::default().fg(c_muted())),
            Span::styled(
                format!(
                    "⎇ {}",
                    truncate_display(&git.badge(), card_inner.saturating_sub(13))
                ),
                Style::default().fg(color),
            ),
        ]);
    }
    if !state.skills.is_empty() {
        let names: Vec<String> = state
            .skills
            .iter()
            .take(6)
            .map(|s| format!("/{}", s.name))
            .collect();
        body.push(vec![
            Span::styled("Skills     ", Style::default().fg(c_muted())),
            Span::styled(names.join("  "), Style::default().fg(c_accent())),
        ]);
    }
    body.push(vec![]);
    let key_chip = |k: &str| {
        Span::styled(
            format!(" {k} "),
            Style::default()
                .fg(c_accent_alt())
                .bg(c_key_bg())
                .add_modifier(Modifier::BOLD),
        )
    };
    if card_inner >= 52 {
        body.push(vec![
            key_chip("/"),
            Span::styled(" commands  ", Style::default().fg(c_muted())),
            key_chip("@file"),
            Span::styled(" context  ", Style::default().fg(c_muted())),
            key_chip("/theme"),
            Span::styled(" palette  ", Style::default().fg(c_muted())),
            key_chip("?"),
            Span::styled(" keys", Style::default().fg(c_muted())),
        ]);
        body.push(vec![
            key_chip(ALT_P_LABEL),
            Span::styled(" provider  ", Style::default().fg(c_muted())),
            key_chip(ALT_M_LABEL),
            Span::styled(" model  ", Style::default().fg(c_muted())),
            key_chip("Shift+Tab"),
            Span::styled(" plan", Style::default().fg(c_muted())),
        ]);
    } else {
        body.push(vec![
            Span::styled("Type below, ", Style::default().fg(c_muted())),
            Span::styled(
                "/",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" commands, ", Style::default().fg(c_muted())),
            Span::styled(
                "?",
                Style::default()
                    .fg(c_surface_fg())
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" keys.", Style::default().fg(c_muted())),
        ]);
    }

    let gem = BRAND_PULSE[(tick / 8) % BRAND_PULSE.len()];
    let gem_col = blend_color(c_accent(), c_accent_alt(), breath);
    let border_col = blend_color(c_border_subtle(), c_accent(), breath * 0.28);
    render_centered_card(
        out,
        vec![
            Span::styled(
                format!("{gem} "),
                Style::default().fg(gem_col).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "Entropy",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            ),
        ],
        body,
        card_max,
        width,
        border_col,
        c_surface_bg(),
    );
    out.push(Line::default());
}

/// Renders a compact centered rounded card (used only for the empty-chat welcome panel).
fn render_centered_card(
    out: &mut Vec<Line<'static>>,
    label_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    max_box_width: usize,
    viewport_width: usize,
    border_color: Color,
    fill_bg: Color,
) {
    let max_box = max_box_width.max(12).min(viewport_width);
    let max_inner = max_box.saturating_sub(4).max(8);
    let label_w: usize = label_spans.iter().map(|s| s.content.width()).sum();
    let max_body_w: usize = body_rows
        .iter()
        .map(|row| row.iter().map(|s| s.content.width()).sum::<usize>())
        .max()
        .unwrap_or(0);
    let inner_w = max_body_w.max(label_w + 2).min(max_inner).max(8);
    let box_w = inner_w + 4;
    let left_pad = viewport_width.saturating_sub(box_w) / 2;
    let pad_str = " ".repeat(left_pad);

    let border_style = Style::default().fg(border_color);
    let side_style = Style::default().fg(border_color).bg(fill_bg);
    let fill_style = Style::default().bg(fill_bg);

    let dashes = box_w.saturating_sub(5 + label_w);
    let mut top = Vec::new();
    if left_pad > 0 {
        top.push(Span::raw(pad_str.clone()));
    }
    top.push(Span::styled("╭─ ", border_style));
    top.extend(label_spans);
    top.push(Span::styled(format!(" {}╮", "─".repeat(dashes.max(1))), border_style));
    out.push(Line::from(top));

    for row in body_rows {
        let mut line_spans = Vec::new();
        if left_pad > 0 {
            line_spans.push(Span::raw(pad_str.clone()));
        }
        line_spans.push(Span::styled("│ ", side_style));
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text_cow(&span.content);
            let sw = clean.width();
            if used_w >= inner_w {
                break;
            }
            let style = if span.style.bg.is_none() {
                span.style.bg(fill_bg)
            } else {
                span.style
            };
            if used_w + sw <= inner_w {
                line_spans.push(Span::styled(clean.into_owned(), style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, inner_w.saturating_sub(used_w));
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if used_w < inner_w {
            line_spans.push(Span::styled(" ".repeat(inner_w - used_w), fill_style));
        }
        line_spans.push(Span::styled(" │", side_style));
        out.push(Line::from(line_spans));
    }

    let mut bot = Vec::new();
    if left_pad > 0 {
        bot.push(Span::raw(pad_str));
    }
    bot.push(Span::styled(
        format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
        border_style,
    ));
    out.push(Line::from(bot));
}

/// Renders a full-width user prompt block with a crisp left accent bar (`▌`) and soft tint.
fn render_user_block(
    out: &mut Vec<Line<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    viewport_width: usize,
) {
    let fill_bg = c_user_bg();
    let bar_style = Style::default().fg(c_user_border()).bg(fill_bg);
    let fill_style = Style::default().bg(fill_bg);
    let inner_w = viewport_width.saturating_sub(4).max(12);

    // Header row: ` ▌ You`
    let hdr_pad = inner_w.saturating_sub(3);
    out.push(Line::from(vec![
        Span::raw(" "),
        Span::styled("▌ ", bar_style),
        Span::styled(
            "You",
            Style::default()
                .fg(c_accent())
                .bg(fill_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" ".repeat(hdr_pad + 1), fill_style),
    ]));

    let rows = if body_rows.is_empty() {
        vec![vec![]]
    } else {
        body_rows
    };
    for row in rows {
        let mut line_spans = vec![Span::raw(" "), Span::styled("▌ ", bar_style)];
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text_cow(&span.content);
            let sw = clean.width();
            if used_w >= inner_w {
                break;
            }
            let style = if span.style.bg.is_none() {
                span.style.bg(fill_bg)
            } else {
                span.style
            };
            if used_w + sw <= inner_w {
                line_spans.push(Span::styled(clean.into_owned(), style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, inner_w.saturating_sub(used_w));
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if used_w < inner_w {
            line_spans.push(Span::styled(" ".repeat(inner_w - used_w + 1), fill_style));
        } else {
            line_spans.push(Span::styled(" ", fill_style));
        }
        out.push(Line::from(line_spans));
    }
}

/// Formats a single Markdown body row for open-canvas assistant output (`"  "` indent, width-bounded).
fn format_assistant_body_row(row: Vec<Span<'static>>, max_body_w: usize) -> Line<'static> {
    let mut line_spans = Vec::with_capacity(row.len() + 1);
    line_spans.push(Span::raw("  "));
    let mut used_w = 0usize;
    for span in row {
        if used_w >= max_body_w {
            break;
        }
        if let Some(sw) = clean_ascii_width(&span.content) {
            if used_w + sw <= max_body_w {
                line_spans.push(span);
                used_w += sw;
            } else {
                let cut = truncate_display(&span.content, max_body_w.saturating_sub(used_w));
                line_spans.push(Span::styled(cut, span.style));
                break;
            }
            continue;
        }
        let clean = sanitize_terminal_text_cow(&span.content);
        let sw = clean.width();
        if used_w + sw <= max_body_w {
            line_spans.push(Span::styled(clean.into_owned(), span.style));
            used_w += sw;
        } else {
            let cut = truncate_display(&clean, max_body_w.saturating_sub(used_w));
            line_spans.push(Span::styled(cut, span.style));
            break;
        }
    }
    Line::from(line_spans)
}

/// Renders a full-width assistant response with a clean role header and open canvas body
/// (zero right-hand border so code blocks and diffs get maximum width and copy cleanly).
fn render_assistant_block(
    out: &mut Vec<Line<'static>>,
    label_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    viewport_width: usize,
) {
    let mut header = vec![Span::raw(" ")];
    header.extend(label_spans);
    out.push(Line::from(header));

    let max_body_w = viewport_width.saturating_sub(3).max(12);
    for row in body_rows {
        out.push(format_assistant_body_row(row, max_body_w));
    }
}

/// Renders a framed left-rail block with distinct top corner, vertical rail, optional subtle
/// surface tint, and crisp bottom rail cap (used to visually separate reasoning blocks vs tool cards).
#[allow(clippy::too_many_arguments)]
fn render_framed_rail_block(
    out: &mut Vec<Line<'static>>,
    top_corner: &'static str,
    body_bar: &'static str,
    bottom_corner: &'static str,
    bottom_rule_ch: char,
    header_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    viewport_width: usize,
    rail_color: Color,
    row_bg: Option<Color>,
) {
    let max_w = viewport_width.saturating_sub(5).max(12);
    let corner_style = match row_bg {
        Some(bg) => Style::default().fg(rail_color).bg(bg),
        None => Style::default().fg(rail_color),
    };
    let bar_style = corner_style;

    // Header row (`  ╭─ ...` or `  ╭┄ ...` or `  ┏━ ...`).
    let mut hdr = vec![Span::raw("  "), Span::styled(top_corner, corner_style)];
    let mut hdr_w = 0usize;
    let hdr_budget = max_w.saturating_sub(1);
    for span in header_spans {
        let clean = sanitize_terminal_text_cow(&span.content);
        let sw = clean.width();
        if hdr_w >= hdr_budget {
            break;
        }
        let style = match (span.style.bg, row_bg) {
            (None, Some(bg)) => span.style.bg(bg),
            _ => span.style,
        };
        if hdr_w + sw <= hdr_budget {
            hdr.push(Span::styled(clean.into_owned(), style));
            hdr_w += sw;
        } else {
            let cut = truncate_display(&clean, hdr_budget.saturating_sub(hdr_w));
            hdr_w += cut.width();
            hdr.push(Span::styled(cut, style));
            break;
        }
    }
    if let Some(bg) = row_bg
        && hdr_w < hdr_budget
    {
        hdr.push(Span::styled(
            " ".repeat(hdr_budget - hdr_w),
            Style::default().bg(bg),
        ));
    }
    out.push(Line::from(hdr));

    // Body rows (`  │ ...` or `  ┊ ...` or `  ┃ ...`).
    for row in body_rows {
        let mut line_spans = vec![Span::raw("  "), Span::styled(body_bar, bar_style)];
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text_cow(&span.content);
            let sw = clean.width();
            if used_w >= max_w {
                break;
            }
            let style = match (span.style.bg, row_bg) {
                (None, Some(bg)) => span.style.bg(bg),
                _ => span.style,
            };
            if used_w + sw <= max_w {
                line_spans.push(Span::styled(clean.into_owned(), style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, max_w.saturating_sub(used_w));
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if let Some(bg) = row_bg
            && used_w < max_w
        {
            line_spans.push(Span::styled(" ".repeat(max_w - used_w), Style::default().bg(bg)));
        }
        out.push(Line::from(line_spans));
    }

    // Subtle bottom cap (`  ╰────────────` / `  ╰┄┄┄┄┄┄┄┄┄┄┄┄` / `  ┗━━━━━━━━━━━━`).
    let cap_len = max_w.min(28);
    let mut cap_str = String::with_capacity(bottom_corner.len() + cap_len * 3);
    cap_str.push_str(bottom_corner);
    for _ in 0..cap_len {
        cap_str.push(bottom_rule_ch);
    }
    let mut cap = vec![Span::raw("  "), Span::styled(cap_str, corner_style)];
    if let Some(bg) = row_bg {
        let used_cap = bottom_corner.width() + cap_len;
        let full_w = max_w + body_bar.width();
        if used_cap < full_w {
            cap.push(Span::styled(
                " ".repeat(full_w - used_cap),
                Style::default().bg(bg),
            ));
        }
    }
    out.push(Line::from(cap));
}

/// Renders a compact full-width left-bar block (used for notices).
fn render_left_bar_block(
    out: &mut Vec<Line<'static>>,
    header_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    viewport_width: usize,
    bar_char: &'static str,
    bar_color: Color,
    row_bg: Option<Color>,
) {
    let max_w = viewport_width.saturating_sub(4).max(12);
    let bar_style = match row_bg {
        Some(bg) => Style::default().fg(bar_color).bg(bg),
        None => Style::default().fg(bar_color),
    };

    let mut hdr = vec![Span::raw("  "), Span::styled(bar_char, bar_style)];
    let mut hdr_w = 0usize;
    for span in header_spans {
        let clean = sanitize_terminal_text_cow(&span.content);
        let sw = clean.width();
        if hdr_w >= max_w {
            break;
        }
        let style = match (span.style.bg, row_bg) {
            (None, Some(bg)) => span.style.bg(bg),
            _ => span.style,
        };
        if hdr_w + sw <= max_w {
            hdr.push(Span::styled(clean.into_owned(), style));
            hdr_w += sw;
        } else {
            let cut = truncate_display(&clean, max_w.saturating_sub(hdr_w));
            hdr_w += cut.width();
            hdr.push(Span::styled(cut, style));
            break;
        }
    }
    if let Some(bg) = row_bg
        && hdr_w < max_w
    {
        hdr.push(Span::styled(" ".repeat(max_w - hdr_w), Style::default().bg(bg)));
    }
    out.push(Line::from(hdr));

    for row in body_rows {
        let mut line_spans = vec![Span::raw("  "), Span::styled(bar_char, bar_style)];
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text_cow(&span.content);
            let sw = clean.width();
            if used_w >= max_w {
                break;
            }
            let style = match (span.style.bg, row_bg) {
                (None, Some(bg)) => span.style.bg(bg),
                _ => span.style,
            };
            if used_w + sw <= max_w {
                line_spans.push(Span::styled(clean.into_owned(), style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, max_w.saturating_sub(used_w));
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if let Some(bg) = row_bg
            && used_w < max_w
        {
            line_spans.push(Span::styled(" ".repeat(max_w - used_w), Style::default().bg(bg)));
        }
        out.push(Line::from(line_spans));
    }
}

fn push_centered_divider(out: &mut Vec<Line<'static>>, text: &str, width: usize, color: Color) {
    let label = format!(" {text} ");
    let label_w = label.width();
    let total_dashes = width.saturating_sub(label_w + 4);
    let left = total_dashes / 2;
    let right = total_dashes.saturating_sub(left);
    out.push(Line::from(vec![
        Span::raw("  "),
        Span::styled("─".repeat(left), Style::default().fg(c_border_subtle())),
        Span::styled(label, Style::default().fg(color)),
        Span::styled("─".repeat(right), Style::default().fg(c_border_subtle())),
    ]));
}

/// Extracts trimmed thinking/reasoning text from an assistant transcript message.
///
/// Native Entropy turns persist reasoning under `reasoning`, while external CLI harnesses
/// (and OpenAI-compatible exports) persist it under `reasoning_content`.
fn extract_assistant_reasoning(msg: &Value) -> &str {
    msg["reasoning"]
        .as_str()
        .or_else(|| msg["reasoning_content"].as_str())
        .unwrap_or("")
        .trim()
}

/// Renders the immutable thinking + Markdown content prefix of an assistant message.
fn render_assistant_prefix_lines(
    msg: &Value,
    show_thinking: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let reasoning = extract_assistant_reasoning(msg);
    let content = msg["content"].as_str().unwrap_or("").trim();

    if !reasoning.is_empty() {
        render_thinking(&mut out, reasoning, show_thinking, width, false);
    }

    if !content.is_empty() {
        let body_w = width.saturating_sub(3).max(16);
        let body = render_markdown_rows(content, body_w);
        render_assistant_block(
            &mut out,
            vec![Span::styled(
                "◆ Entropy",
                Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
            )],
            body,
            width,
        );
        out.push(Line::default());
    }
    out
}

/// Renders one compact pending/dangling tool-call status row.
fn render_pending_tool_call_line(
    name: &str,
    summary: &str,
    busy: bool,
    tick: u64,
    width: usize,
) -> Line<'static> {
    let clean_name = sanitize_terminal_text(name);
    let icon = if busy {
        format!("{} ", SPINNER[(tick as usize) % SPINNER.len()])
    } else {
        "⚙ ".to_string()
    };
    let icon_color = if busy {
        if name == "subagent" {
            c_branch()
        } else {
            c_accent()
        }
    } else {
        c_warn()
    };
    let row_bg = (c_tool_bg() != Color::Reset).then(c_tool_bg);
    let apply_bg = |st: Style| match row_bg {
        Some(bg) => st.bg(bg),
        None => st,
    };
    let max_w = width.saturating_sub(5).max(12);
    let sum_budget = max_w.saturating_sub(clean_name.width() + 7);
    let sum_text = if summary.is_empty() || sum_budget < 4 {
        String::new()
    } else {
        format!(" {}", truncate_display(summary, sum_budget))
    };
    let name_pill = format!(" {clean_name} ");
    let used = 2 + name_pill.width() + sum_text.width();
    let mut spans = vec![
        Span::raw("  "),
        Span::styled("┃ ", apply_bg(Style::default().fg(icon_color))),
        Span::styled(
            icon,
            apply_bg(Style::default().fg(icon_color).add_modifier(Modifier::BOLD)),
        ),
        Span::styled(
            name_pill,
            Style::default()
                .fg(icon_color)
                .bg(if c_key_bg() != Color::Reset {
                    c_key_bg()
                } else {
                    row_bg.unwrap_or(Color::Reset)
                })
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if !sum_text.is_empty() {
        spans.push(Span::styled(
            sum_text,
            apply_bg(Style::default().fg(c_surface_fg())),
        ));
    }
    if let Some(bg) = row_bg
        && used < max_w
    {
        spans.push(Span::styled(" ".repeat(max_w - used), Style::default().bg(bg)));
    }
    Line::from(spans)
}

/// Renders one transcript message and returns `(lines, is_finalized, has_dangling_calls)`.
fn render_message_lines(
    idx: usize,
    msg: &Value,
    state: &AppState,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    width: usize,
) -> (Vec<Line<'static>>, bool, bool) {
    let mut out = Vec::new();
    if state.raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, state.show_thinking, width);
        return (out, true, false);
    }
    if let Some(comp) = &state.chat.compaction
        && comp.before_index == idx
    {
        push_centered_divider(&mut out, "compacted earlier turns into summary", width, c_branch());
        out.push(Line::default());
    }

    let mut is_finalized = true;
    let mut has_dangling = false;
    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            let text = extract_text(&msg["content"]);
            let images = extract_image_names(&msg["content"]);
            let inner_max = width.saturating_sub(4).max(12);
            let mut body: Vec<Vec<Span<'static>>> = Vec::new();
            if !images.is_empty() {
                let badges = images
                    .iter()
                    .map(|n| format!("[img: {n}]"))
                    .collect::<Vec<_>>()
                    .join(" ");
                body.push(vec![Span::styled(
                    truncate_display(&badges, inner_max),
                    Style::default().fg(c_accent()),
                )]);
            }
            if !text.trim().is_empty() || body.is_empty() {
                for line in wrap_plain(&text, inner_max) {
                    body.push(vec![Span::styled(line, Style::default().fg(c_user_fg()))]);
                }
            }
            render_user_block(&mut out, body, width);
            out.push(Line::default());
        }
        "assistant" => {
            let show_thinking =
                state.show_thinking && state.tool_visibility != crate::state::ToolVisibility::Zen;
            out.extend(render_assistant_prefix_lines(msg, show_thinking, width));

            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let id = call["id"].as_str().unwrap_or("");
                    if !id.is_empty() && completed_calls.contains(id) {
                        continue;
                    }
                    has_dangling = true;
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let summary_cow: std::borrow::Cow<'_, str> = call_meta
                        .get(id)
                        .map(|(_, s)| std::borrow::Cow::Borrowed(s.as_str()))
                        .unwrap_or_else(|| {
                            let args = call["function"]["arguments"].as_str().unwrap_or("");
                            std::borrow::Cow::Owned(summarize_tool_args(name, args))
                        });
                    if let Some(live) = state.live_tool_outputs.get(id) {
                        is_finalized = false;
                        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
                        let elapsed_ms = state
                            .tool_started_at
                            .get(id)
                            .map(|s| s.elapsed().as_millis() as u64);
                        out.push(build_live_tool_header_line(
                            spin, name, &summary_cow, elapsed_ms, width,
                        ));
                        out.extend(build_live_tool_body_lines(live, state.expand_tools, width));
                        continue;
                    }
                    // When `!state.busy`, dangling tool calls from cancelled/interrupted turns
                    // render with a static `⚙` badge and can be cached as finalized.
                    if state.busy {
                        is_finalized = false;
                    }
                    out.push(render_pending_tool_call_line(
                        name, &summary_cow, state.busy, state.tick, width,
                    ));
                }
            }
        }
        "tool" => {
            let call_id = msg["tool_call_id"].as_str().unwrap_or("");
            let (tool_name, tool_args) = call_meta
                .get(call_id)
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .unwrap_or(("tool", ""));
            let content = tool_display_text(msg);
            match state.tool_visibility {
                crate::state::ToolVisibility::HideAll | crate::state::ToolVisibility::Zen => {
                    return (out, is_finalized, has_dangling);
                }
                crate::state::ToolVisibility::HideSuccessful => {
                    let t = content.trim();
                    let is_err = t.starts_with("Error:")
                        || t.starts_with("Not run:")
                        || t.starts_with("The user declined")
                        || t.starts_with("Skipped:")
                        || (tool_name == "bash" && is_bash_nonzero_exit(t));
                    if !is_err {
                        return (out, is_finalized, has_dangling);
                    }
                }
                crate::state::ToolVisibility::ShowAll => {}
            }
            let duration_ms = state.tool_durations_ms.get(call_id).copied();
            let expand_this =
                state.expand_tools || (!call_id.is_empty() && state.expanded_tool_calls.contains(call_id));
            let compact_ro = render_tool_card(
                &mut out,
                tool_name,
                tool_args,
                &content,
                expand_this,
                duration_ms,
                width,
            );
            // Stack consecutive compact read-only exploration lines (`read`/`glob`/`grep`)
            // tightly without double-spacing bursts of file reads (unless the next tool errored).
            let next_is_compact_ro = compact_ro
                && state.chat.messages.get(idx + 1).is_some_and(|next_msg| {
                    if next_msg["role"].as_str() != Some("tool") {
                        return false;
                    }
                    let next_id = next_msg["tool_call_id"].as_str().unwrap_or("");
                    if !next_id.is_empty() && state.expanded_tool_calls.contains(next_id) {
                        return false;
                    }
                    let next_ro = call_meta
                        .get(next_id)
                        .is_some_and(|(n, _)| matches!(n.as_str(), "read" | "glob" | "grep"));
                    if !next_ro {
                        return false;
                    }
                    let next_text = tool_display_text(next_msg);
                    let t = next_text.trim();
                    !t.is_empty()
                        && !t.starts_with("Error:")
                        && !t.starts_with("Not run:")
                        && !t.starts_with("The user declined")
                        && !t.starts_with("Skipped:")
                });
            // If this is a trailing compact read while a turn is still running, don't permanently
            // cache its trailing blank line yet because sibling reads in the batch may still arrive.
            if compact_ro && state.busy && idx + 1 == state.chat.messages.len() {
                is_finalized = false;
            }
            if !next_is_compact_ro {
                out.push(Line::default());
            }
        }
        _ => {}
    }

    (out, is_finalized, has_dangling)
}

/// Linear-time O(M + K) merge-walker for inline transcript notices.
struct NoticeWalker<'a> {
    notices: &'a [NoticeEntry],
    sorted_indices: Option<Vec<usize>>,
    cursor: usize,
}

impl<'a> NoticeWalker<'a> {
    fn new(notices: &'a [NoticeEntry]) -> Self {
        let is_sorted = notices
            .windows(2)
            .all(|w| w[0].after_message <= w[1].after_message);
        let sorted_indices = if is_sorted {
            None
        } else {
            let mut idxs: Vec<usize> = (0..notices.len()).collect();
            idxs.sort_by_key(|&i| notices[i].after_message);
            Some(idxs)
        };
        Self {
            notices,
            sorted_indices,
            cursor: 0,
        }
    }

    fn entry_at(&self, pos: usize) -> &'a NoticeEntry {
        match &self.sorted_indices {
            Some(idxs) => &self.notices[idxs[pos]],
            None => &self.notices[pos],
        }
    }

    fn peek_after_message(&self) -> Option<usize> {
        (self.cursor < self.notices.len()).then(|| self.entry_at(self.cursor).after_message)
    }

    fn push_at(&mut self, out: &mut Vec<Line<'static>>, idx: usize, width: usize) {
        let len = self.notices.len();
        while self.cursor < len && self.entry_at(self.cursor).after_message < idx {
            self.cursor += 1;
        }
        while self.cursor < len && self.entry_at(self.cursor).after_message == idx {
            render_notice_entry(out, self.entry_at(self.cursor), width);
            self.cursor += 1;
        }
    }
}

fn render_notice_entry(out: &mut Vec<Line<'static>>, n: &NoticeEntry, width: usize) {
    let inner_max = width.saturating_sub(5).max(16);
    if n.is_error {
        let body: Vec<Vec<Span<'static>>> = wrap_plain(&n.text, inner_max)
            .into_iter()
            .map(|line| vec![Span::styled(line, Style::default().fg(c_err()))])
            .collect();
        render_left_bar_block(
            out,
            vec![Span::styled(
                "✖ Error",
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            )],
            body,
            width,
            "┃ ",
            c_err(),
            Some(c_err_bg()),
        );
    } else {
        let lines = wrap_plain(&n.text, inner_max);
        if lines.len() == 1 {
            out.push(Line::from(vec![
                Span::raw("  "),
                Span::styled("ℹ ", Style::default().fg(c_accent_alt())),
                Span::styled(lines[0].clone(), Style::default().fg(c_accent_alt())),
            ]));
        } else {
            let body: Vec<Vec<Span<'static>>> = lines
                .into_iter()
                .map(|line| vec![Span::styled(line, Style::default().fg(c_text_fg()))])
                .collect();
            render_left_bar_block(
                out,
                vec![Span::styled(
                    "ℹ Info",
                    Style::default().fg(c_accent_alt()).add_modifier(Modifier::BOLD),
                )],
                body,
                width,
                "│ ",
                c_border_subtle(),
                None,
            );
        }
    }
    out.push(Line::default());
}

/// Renders the collapsed 1-line reasoning summary using a quiet dotted violet rail (`┊`).
fn push_collapsed_thinking_line(
    out: &mut Vec<Line<'static>>,
    char_count: usize,
    live_preview: Option<&str>,
    width: usize,
    live_spinner: Option<&str>,
) {
    let border_col = c_think_border();
    let mut spans = vec![
        Span::raw("  "),
        Span::styled("┊ ", Style::default().fg(border_col)),
    ];
    if let Some(spin) = live_spinner {
        spans.push(Span::styled(
            format!("{spin} "),
            Style::default().fg(border_col).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            "Thinking",
            Style::default()
                .fg(border_col)
                .add_modifier(Modifier::BOLD | Modifier::ITALIC),
        ));
        if let Some(snip) = live_preview
            && !snip.is_empty()
        {
            let budget = width.saturating_sub(36).max(12);
            spans.push(Span::styled("  ", Style::default()));
            spans.push(Span::styled(
                truncate_display(snip, budget),
                Style::default()
                    .fg(c_think_fg())
                    .add_modifier(Modifier::ITALIC),
            ));
            spans.push(Span::styled(
                format!("  ({char_count}c · Ctrl+T)"),
                Style::default().fg(c_muted()),
            ));
        } else {
            spans.push(Span::styled(
                format!("…  ({char_count} chars · Ctrl+T to expand)"),
                Style::default().fg(c_muted()),
            ));
        }
    } else {
        spans.push(Span::styled("✦ ", Style::default().fg(border_col)));
        spans.push(Span::styled(
            "Thought",
            Style::default()
                .fg(border_col)
                .add_modifier(Modifier::BOLD | Modifier::ITALIC),
        ));
        spans.push(Span::styled(
            format!("  ({char_count} chars · Ctrl+T to expand)"),
            Style::default().fg(c_muted()),
        ));
    }
    out.push(Line::from(spans));
}

fn build_thinking_header_line(
    char_count: usize,
    live_spinner: Option<&str>,
    viewport_width: usize,
) -> Line<'static> {
    let border_col = c_think_border();
    let row_bg = (c_think_bg() != Color::Reset).then(c_think_bg);
    let apply_bg = |st: Style| match row_bg {
        Some(bg) => st.bg(bg),
        None => st,
    };
    let max_w = viewport_width.saturating_sub(5).max(12);
    let hdr_budget = max_w.saturating_sub(1);

    let (glyph, label, meta) = if let Some(spin) = live_spinner {
        (
            format!("{spin} "),
            "Thinking…",
            format!("  ({char_count}c · Ctrl+T)"),
        )
    } else {
        (
            "✦ ".to_string(),
            "Thought",
            format!("  ({char_count} chars · Ctrl+T)"),
        )
    };
    let mut spans = vec![
        Span::raw("  "),
        Span::styled("╭┄ ", apply_bg(Style::default().fg(border_col))),
        Span::styled(
            glyph.clone(),
            apply_bg(Style::default().fg(border_col).add_modifier(Modifier::BOLD)),
        ),
        Span::styled(
            label,
            apply_bg(
                Style::default()
                    .fg(border_col)
                    .add_modifier(Modifier::BOLD | Modifier::ITALIC),
            ),
        ),
    ];
    let mut used = glyph.width() + label.width();
    let meta_budget = hdr_budget.saturating_sub(used);
    if meta_budget >= 4 {
        let shown_meta = truncate_display(&meta, meta_budget);
        used += shown_meta.width();
        spans.push(Span::styled(shown_meta, apply_bg(Style::default().fg(c_muted()))));
    }
    if let Some(bg) = row_bg
        && used < hdr_budget
    {
        spans.push(Span::styled(
            " ".repeat(hdr_budget - used),
            Style::default().bg(bg),
        ));
    }
    Line::from(spans)
}

fn format_thinking_body_line(line: String, viewport_width: usize) -> Line<'static> {
    let max_w = viewport_width.saturating_sub(5).max(12);
    let border_col = c_think_border();
    let row_bg = (c_think_bg() != Color::Reset).then(c_think_bg);
    let bar_style = match row_bg {
        Some(bg) => Style::default().fg(border_col).bg(bg),
        None => Style::default().fg(border_col),
    };
    let text_style = {
        let base = Style::default()
            .fg(c_think_fg())
            .add_modifier(Modifier::ITALIC);
        match row_bg {
            Some(bg) => base.bg(bg),
            None => base,
        }
    };
    let clean = sanitize_terminal_text_cow(&line);
    let sw = clean.width();
    let (shown, used_w) = if sw <= max_w {
        (clean.into_owned(), sw)
    } else {
        let cut = truncate_display(&clean, max_w);
        let cw = cut.width();
        (cut, cw)
    };
    let mut spans = vec![
        Span::raw("  "),
        Span::styled("┊ ", bar_style),
        Span::styled(shown, text_style),
    ];
    if let Some(bg) = row_bg
        && used_w < max_w
    {
        spans.push(Span::styled(
            " ".repeat(max_w - used_w),
            Style::default().bg(bg),
        ));
    }
    Line::from(spans)
}

fn build_thinking_footer_line(viewport_width: usize) -> Line<'static> {
    let max_w = viewport_width.saturating_sub(5).max(12);
    let border_col = c_think_border();
    let row_bg = (c_think_bg() != Color::Reset).then(c_think_bg);
    let corner_style = match row_bg {
        Some(bg) => Style::default().fg(border_col).bg(bg),
        None => Style::default().fg(border_col),
    };
    let cap_len = max_w.min(28);
    let mut cap_str = String::with_capacity(3 + cap_len * 3);
    cap_str.push('╰');
    for _ in 0..cap_len {
        cap_str.push('┄');
    }
    let mut spans = vec![Span::raw("  "), Span::styled(cap_str, corner_style)];
    if let Some(bg) = row_bg {
        let full_w = max_w + 2;
        let used = 1 + cap_len;
        if used < full_w {
            spans.push(Span::styled(
                " ".repeat(full_w - used),
                Style::default().bg(bg),
            ));
        }
    }
    Line::from(spans)
}

#[inline]
fn streaming_tail_matches(text: &str, synced_bytes: usize, tail: &[u8; 32], tail_len: u8) -> bool {
    let tlen = tail_len as usize;
    if synced_bytes > text.len() || tlen > synced_bytes {
        return false;
    }
    let start = synced_bytes - tlen;
    text.as_bytes()[start..synced_bytes] == tail[..tlen]
}

#[inline]
fn store_streaming_tail(text: &str, tail: &mut [u8; 32], tail_len: &mut u8) {
    let bytes = text.as_bytes();
    let take = bytes.len().min(32);
    let start = bytes.len() - take;
    tail[..take].copy_from_slice(&bytes[start..]);
    *tail_len = take as u8;
}

/// Incrementally updates `StreamingThinkingCache` using `(gen, epoch, synced_bytes)` + a 32-byte
/// tail check so unchanged 80ms spinner ticks are O(1) integer checks, appends slice in O(delta),
/// and no duplicate full `reasoning` buffer is retained.
pub(super) fn update_streaming_thinking_cache_versioned(
    cache: &mut StreamingThinkingCache,
    reasoning: &str,
    reasoning_gen: u64,
    reasoning_epoch: u64,
    show_thinking: bool,
    viewport_width: usize,
    theme_gen: u64,
) {
    let layout_matches = cache.width == viewport_width
        && cache.show_thinking == show_thinking
        && cache.theme_gen == theme_gen;

    // Fast O(1) hit: unchanged gen/epoch/length (or tail check for direct-mutation callers).
    if layout_matches && cache.synced_bytes == reasoning.len() {
        if reasoning_gen != 0
            && cache.reasoning_gen == reasoning_gen
            && cache.reasoning_epoch == reasoning_epoch
        {
            return;
        }
        if reasoning_gen == 0
            && cache.reasoning_gen == 0
            && streaming_tail_matches(
                reasoning,
                cache.synced_bytes,
                &cache.synced_tail,
                cache.synced_tail_len,
            )
        {
            return;
        }
    }

    let appended = layout_matches
        && cache.synced_bytes > 0
        && reasoning.len() >= cache.synced_bytes
        && reasoning.is_char_boundary(cache.synced_bytes)
        && cache.prefix_bytes <= reasoning.len()
        && reasoning.is_char_boundary(cache.prefix_bytes)
        && (cache.prefix_bytes == 0 || reasoning.as_bytes()[cache.prefix_bytes - 1] == b'\n')
        && reasoning_epoch == cache.reasoning_epoch
        && streaming_tail_matches(
            reasoning,
            cache.synced_bytes,
            &cache.synced_tail,
            cache.synced_tail_len,
        );

    if appended {
        let delta = &reasoning[cache.synced_bytes..];
        cache.char_count += delta.chars().count();
        cache.synced_bytes = reasoning.len();
        cache.reasoning_gen = reasoning_gen;
        store_streaming_tail(reasoning, &mut cache.synced_tail, &mut cache.synced_tail_len);
    } else {
        cache.clear();
        cache.width = viewport_width;
        cache.show_thinking = show_thinking;
        cache.theme_gen = theme_gen;
        cache.reasoning_gen = reasoning_gen;
        cache.reasoning_epoch = reasoning_epoch;
        cache.synced_bytes = reasoning.len();
        store_streaming_tail(reasoning, &mut cache.synced_tail, &mut cache.synced_tail_len);
        cache.char_count = reasoning.chars().count();
    }

    if !show_thinking {
        // Only inspect the tail from the last non-empty line for collapsed live preview.
        cache.preview_snippet = reasoning
            .lines()
            .rev()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .map(sanitize_terminal_text);
        return;
    }

    let inner_max = viewport_width.saturating_sub(5).max(16);
    let tail_slice = &reasoning[cache.prefix_bytes..];
    if let Some(rel_nl) = tail_slice.rfind('\n') {
        let commit_end = cache.prefix_bytes + rel_nl + 1;
        let committed = &reasoning[cache.prefix_bytes..commit_end - 1];
        for line in wrap_plain(committed, inner_max) {
            cache
                .prefix_lines
                .push(format_thinking_body_line(line, viewport_width));
        }
        cache.prefix_bytes = commit_end;
    }
    cache.tail_lines.clear();
    let rem = &reasoning[cache.prefix_bytes..];
    if !rem.is_empty() {
        for line in wrap_plain(rem, inner_max) {
            cache
                .tail_lines
                .push(format_thinking_body_line(line, viewport_width));
        }
    }
}

fn render_thinking(
    out: &mut Vec<Line<'static>>,
    reasoning: &str,
    expanded: bool,
    width: usize,
    live: bool,
) {
    let chars = reasoning.chars().count();
    if !expanded {
        let preview = if live {
            reasoning
                .lines()
                .rev()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(sanitize_terminal_text)
        } else {
            None
        };
        push_collapsed_thinking_line(
            out,
            chars,
            preview.as_deref(),
            width,
            live.then_some("⠋"),
        );
        out.push(Line::default());
        return;
    }

    let inner_max = width.saturating_sub(5).max(16);
    out.push(build_thinking_header_line(
        chars,
        live.then_some("⠋"),
        width,
    ));
    for line in wrap_plain(reasoning, inner_max) {
        out.push(format_thinking_body_line(line, width));
    }
    out.push(build_thinking_footer_line(width));
    out.push(Line::default());
}

fn push_raw_message_lines(
    out: &mut Vec<Line<'static>>,
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    show_thinking: bool,
    width: usize,
) {
    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            out.push(Line::from(Span::styled(
                "You:",
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
            )));
            let images = extract_image_names(&msg["content"]);
            if !images.is_empty() {
                let badges = images
                    .iter()
                    .map(|n| format!("[img: {n}]"))
                    .collect::<Vec<_>>()
                    .join(" ");
                out.push(Line::from(Span::styled(
                    truncate_display(&badges, width),
                    Style::default().fg(c_accent()),
                )));
            }
            let text = extract_text(&msg["content"]);
            if !text.trim().is_empty() || images.is_empty() {
                for line in wrap_plain(&text, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(c_text_fg()))));
                }
            }
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = extract_assistant_reasoning(msg);
            if show_thinking && !reasoning.is_empty() {
                out.push(Line::from(Span::styled("[thinking]", Style::default().fg(c_muted()))));
                for line in wrap_plain(reasoning, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(c_muted()))));
                }
            }
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !content.is_empty() {
                out.push(Line::from(Span::styled(
                    "Entropy:",
                    Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                )));
                for line in wrap_plain(content, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(c_text_fg()))));
                }
                out.push(Line::default());
            }
            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let args = call["function"]["arguments"].as_str().unwrap_or("");
                    let summary = summarize_tool_args(name, args);
                    out.push(Line::from(Span::styled(
                        truncate_display(&format!("⚙ {name} {summary}"), width),
                        Style::default().fg(c_warn()),
                    )));
                }
                if !calls.is_empty() {
                    out.push(Line::default());
                }
            }
        }
        "tool" => {
            let call_id = msg["tool_call_id"].as_str().unwrap_or("");
            let (name, summary) = call_meta
                .get(call_id)
                .map(|(n, s)| (n.as_str(), s.as_str()))
                .unwrap_or(("tool", ""));
            out.push(Line::from(Span::styled(
                truncate_display(&format!("[{name} {summary}]"), width),
                Style::default().fg(c_warn()),
            )));
            let content = tool_display_text(msg);
            for line in content.trim().lines().take(12) {
                out.push(Line::from(Span::styled(
                    truncate_display(line, width),
                    Style::default().fg(c_muted()),
                )));
            }
            out.push(Line::default());
        }
        _ => {}
    }
}

/// Returns the display text for a `role: "tool"` message, preferring UI-only `entropy_display`.
fn tool_display_text(msg: &Value) -> std::borrow::Cow<'_, str> {
    if let Some(display) = msg["entropy_display"].as_str() {
        return std::borrow::Cow::Borrowed(display);
    }
    if let Some(text) = msg["content"].as_str() {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Owned(extract_text(&msg["content"]))
}

/// Renders one finalized chat message (plus any inline notices attached before it) as clean lines
/// suitable for `terminal.insert_before` in `--inline` mode.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn render_message_for_scrollback(
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    notices_before: &[&NoticeEntry],
    show_thinking: bool,
    expand_tools: bool,
    raw_mode: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let empty_completed = HashSet::new();
    let empty_durations = HashMap::new();
    render_message_for_scrollback_with_completed(
        msg,
        call_meta,
        &empty_completed,
        notices_before,
        show_thinking,
        expand_tools,
        crate::state::ToolVisibility::ShowAll,
        &empty_durations,
        raw_mode,
        width,
    )
}

/// Like `render_message_for_scrollback`, skipping `tool_calls` whose results are already in
/// `completed_calls` so `--inline` scrollback does not duplicate tool calls above their tool card.
#[allow(clippy::too_many_arguments)]
pub fn render_message_for_scrollback_with_completed(
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    notices_before: &[&NoticeEntry],
    show_thinking: bool,
    expand_tools: bool,
    tool_visibility: crate::state::ToolVisibility,
    tool_durations_ms: &HashMap<String, u64>,
    raw_mode: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let mut out = Vec::new();

    for notice in notices_before {
        if raw_mode {
            let style = Style::default().fg(if notice.is_error { c_err() } else { c_accent_alt() });
            let prefix = if notice.is_error { "Error: " } else { "Note: " };
            for (i, line) in wrap_plain(&notice.text, width.saturating_sub(prefix.len()).max(12))
                .into_iter()
                .enumerate()
            {
                let text = if i == 0 {
                    format!("{prefix}{line}")
                } else {
                    line
                };
                out.push(Line::from(Span::styled(text, style)));
            }
            out.push(Line::default());
        } else {
            render_notice_entry(&mut out, notice, width);
        }
    }

    let effective_show_thinking =
        show_thinking && tool_visibility != crate::state::ToolVisibility::Zen;

    if raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, effective_show_thinking, width);
        return out;
    }

    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            let text = extract_text(&msg["content"]);
            let images = extract_image_names(&msg["content"]);
            let inner_max = width.saturating_sub(4).max(12);
            let mut body: Vec<Vec<Span<'static>>> = Vec::new();
            if !images.is_empty() {
                let badges = images
                    .iter()
                    .map(|n| format!("[img: {n}]"))
                    .collect::<Vec<_>>()
                    .join(" ");
                body.push(vec![Span::styled(
                    truncate_display(&badges, inner_max),
                    Style::default().fg(c_accent()),
                )]);
            }
            if !text.trim().is_empty() || body.is_empty() {
                for line in wrap_plain(&text, inner_max) {
                    body.push(vec![Span::styled(line, Style::default().fg(c_user_fg()))]);
                }
            }
            render_user_block(&mut out, body, width);
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = extract_assistant_reasoning(msg);
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !reasoning.is_empty() {
                render_thinking(&mut out, reasoning, effective_show_thinking, width, false);
            }
            if !content.is_empty() {
                let body_w = width.saturating_sub(3).max(16);
                let body = render_markdown_rows(content, body_w);
                render_assistant_block(
                    &mut out,
                    vec![Span::styled(
                        "◆ Entropy",
                        Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                    )],
                    body,
                    width,
                );
                out.push(Line::default());
            }
            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let id = call["id"].as_str().unwrap_or("");
                    if !id.is_empty() && completed_calls.contains(id) {
                        continue;
                    }
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let clean_name = sanitize_terminal_text(name);
                    let args = call["function"]["arguments"].as_str().unwrap_or("");
                    let summary = summarize_tool_args(name, args);
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("⚙ ", Style::default().fg(c_warn())),
                        Span::styled(
                            clean_name.clone(),
                            Style::default().fg(c_warn()).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(
                                " {}",
                                truncate_display(
                                    &summary,
                                    width.saturating_sub(clean_name.width() + 8)
                                )
                            ),
                            Style::default().fg(c_muted()),
                        ),
                    ]));
                }
            }
        }
        "tool" => {
            let call_id = msg["tool_call_id"].as_str().unwrap_or("");
            let (name, args) = call_meta
                .get(call_id)
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .unwrap_or(("tool", ""));
            let content = tool_display_text(msg);
            match tool_visibility {
                crate::state::ToolVisibility::HideAll | crate::state::ToolVisibility::Zen => {
                    return out;
                }
                crate::state::ToolVisibility::HideSuccessful => {
                    let t = content.trim();
                    let is_err = t.starts_with("Error:")
                        || t.starts_with("Not run:")
                        || t.starts_with("The user declined")
                        || t.starts_with("Skipped:")
                        || (name == "bash" && is_bash_nonzero_exit(t));
                    if !is_err {
                        return out;
                    }
                }
                crate::state::ToolVisibility::ShowAll => {}
            }
            let duration_ms = tool_durations_ms.get(call_id).copied();
            render_tool_card(
                &mut out,
                name,
                args,
                &content,
                expand_tools,
                duration_ms,
                width,
            );
            out.push(Line::default());
        }
        _ => {}
    }
    out
}

/// Formats the full chat transcript as clean, borderless plain text for `Alt+R` native scrollback view.
pub fn format_plain_transcript(state: &AppState) -> String {
    let mut cache = state.transcript_cache.borrow_mut();
    cache.sync_metadata(&state.chat.messages);
    let call_meta = &cache.call_meta;

    let mut out = String::new();
    for msg in &state.chat.messages {
        match msg["role"].as_str().unwrap_or("") {
            "user" => {
                out.push_str("=== You ===\n");
                out.push_str(&extract_text(&msg["content"]));
                out.push_str("\n\n");
            }
            "assistant" => {
                let reasoning = extract_assistant_reasoning(msg);
                if state.show_thinking && !reasoning.is_empty() {
                    out.push_str("[thinking]\n");
                    out.push_str(reasoning);
                    out.push_str("\n\n");
                }
                let content = msg["entropy_display"]
                    .as_str()
                    .or_else(|| msg["content"].as_str())
                    .unwrap_or("")
                    .trim();
                if !content.is_empty() {
                    out.push_str("=== Entropy ===\n");
                    out.push_str(content);
                    out.push_str("\n\n");
                }
            }
            "tool" => {
                let call_id = msg["tool_call_id"].as_str().unwrap_or("");
                let (name, summary) = call_meta
                    .get(call_id)
                    .map(|(n, s)| (n.as_str(), s.as_str()))
                    .unwrap_or(("tool", ""));
                out.push_str(&format!("[tool: {name} {summary}]\n"));
                let content_cow = tool_display_text(msg);
                let content = content_cow.trim();
                if state.expand_tools {
                    out.push_str(content);
                } else {
                    for line in content.lines().take(20) {
                        out.push_str(line);
                        out.push('\n');
                    }
                    let total = content.lines().count();
                    if total > 20 {
                        out.push_str(&format!("… ({} more lines)\n", total - 20));
                    }
                }
                out.push('\n');
            }
            _ => {}
        }
    }
    if !state.streaming_content.trim().is_empty() {
        out.push_str("=== Entropy (streaming) ===\n");
        out.push_str(&state.streaming_content);
        out.push('\n');
    }
    sanitize_terminal_multiline(&out)
}

/// Builds only the animated header row (`  ┏━ ⠋ tool ... (running)`) for an active live tool card
/// so 80ms spinner ticks reuse the cached body lines without re-wrapping tool output.
fn build_live_tool_header_line(
    spinner: &str,
    tool_name: &str,
    summary: &str,
    elapsed_ms: Option<u64>,
    width: usize,
) -> Line<'static> {
    let inner_max = width.saturating_sub(5).max(16);
    let max_w = width.saturating_sub(5).max(12);
    let clean_name = sanitize_terminal_text(tool_name);
    let running_tag = match elapsed_ms {
        Some(ms) if ms >= 300 => format!(" (running · {})", crate::state::fmt_duration_ms(ms)),
        _ => " (running)".to_string(),
    };
    let tool_bg = (c_tool_bg() != Color::Reset).then(c_tool_bg);
    let pill_bg = if c_key_bg() != Color::Reset {
        c_key_bg()
    } else {
        tool_bg.unwrap_or(Color::Reset)
    };
    let label_spans = vec![
        Span::styled(
            format!("{spinner} "),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {clean_name} "),
            Style::default()
                .fg(c_accent())
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            if summary.is_empty() {
                String::new()
            } else {
                format!(
                    " {}",
                    truncate_display(
                        summary,
                        inner_max.saturating_sub(clean_name.width() + running_tag.width() + 7),
                    )
                )
            },
            Style::default().fg(c_surface_fg()),
        ),
        Span::styled(running_tag, Style::default().fg(c_accent())),
    ];

    let corner_style = match tool_bg {
        Some(bg) => Style::default().fg(c_accent()).bg(bg),
        None => Style::default().fg(c_accent()),
    };
    let mut hdr = vec![Span::raw("  "), Span::styled("┏━ ", corner_style)];
    let mut hdr_w = 0usize;
    let hdr_budget = max_w.saturating_sub(1);
    for span in label_spans {
        let clean = sanitize_terminal_text_cow(&span.content);
        let sw = clean.width();
        if hdr_w >= hdr_budget {
            break;
        }
        let style = match (span.style.bg, tool_bg) {
            (None, Some(bg)) => span.style.bg(bg),
            _ => span.style,
        };
        if hdr_w + sw <= hdr_budget {
            hdr.push(Span::styled(clean.into_owned(), style));
            hdr_w += sw;
        } else {
            let cut = truncate_display(&clean, hdr_budget.saturating_sub(hdr_w));
            hdr_w += cut.width();
            hdr.push(Span::styled(cut, style));
            break;
        }
    }
    if let Some(bg) = tool_bg
        && hdr_w < hdr_budget
    {
        hdr.push(Span::styled(
            " ".repeat(hdr_budget - hdr_w),
            Style::default().bg(bg),
        ));
    }
    Line::from(hdr)
}

/// Builds the wrapped body rows + bottom cap + trailing spacer for an active live tool card.
/// Cached by `(call_id, live_tool_output_gen, width, expand_tools, theme_gen)`.
pub(super) fn build_live_tool_body_lines(
    live_output: &str,
    expand_tools: bool,
    width: usize,
) -> Vec<Line<'static>> {
    let inner_max = width.saturating_sub(5).max(16);
    let max_w = width.saturating_sub(5).max(12);
    let tool_bg = (c_tool_bg() != Color::Reset).then(c_tool_bg);
    let bar_style = match tool_bg {
        Some(bg) => Style::default().fg(c_accent()).bg(bg),
        None => Style::default().fg(c_accent()),
    };
    // Resolve `\r` progress-bar overwrites and strip ANSI styling first: raw output from e.g.
    // `curl -#` or `docker pull` is one ever-growing line of frames, which would otherwise wrap
    // into hundreds of rows instead of showing the latest frame.
    let cleaned = entropy::clean_ansi_and_cr(live_output);
    let raw_trimmed = cleaned.trim_end();
    let max_lines = if expand_tools { 120 } else { 10 };
    let total_lines = count_lines_fast(raw_trimmed);
    let start = total_lines.saturating_sub(max_lines);
    let body_fg = if tool_bg.is_some() {
        c_surface_fg()
    } else {
        c_text_fg()
    };
    let mut body_rows: Vec<Vec<Span<'static>>> = Vec::new();
    if start > 0 {
        body_rows.push(vec![Span::styled(
            format!("… ({start} earlier lines · Ctrl+E to toggle full output)"),
            Style::default().fg(c_muted()),
        )]);
    }
    for line in raw_trimmed.lines().skip(start) {
        for wrapped in wrap_plain(line, inner_max) {
            body_rows.push(vec![Span::styled(wrapped, Style::default().fg(body_fg))]);
        }
    }
    if body_rows.is_empty() {
        body_rows.push(vec![Span::styled("running…", Style::default().fg(c_muted()))]);
    }

    let mut out = Vec::with_capacity(body_rows.len() + 2);
    for row in body_rows {
        let mut line_spans = vec![Span::raw("  "), Span::styled("┃ ", bar_style)];
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text_cow(&span.content);
            let sw = clean.width();
            if used_w >= max_w {
                break;
            }
            let style = match (span.style.bg, tool_bg) {
                (None, Some(bg)) => span.style.bg(bg),
                _ => span.style,
            };
            if used_w + sw <= max_w {
                line_spans.push(Span::styled(clean.into_owned(), style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, max_w.saturating_sub(used_w));
                used_w += cut.width();
                line_spans.push(Span::styled(cut, style));
                break;
            }
        }
        if let Some(bg) = tool_bg
            && used_w < max_w
        {
            line_spans.push(Span::styled(" ".repeat(max_w - used_w), Style::default().bg(bg)));
        }
        out.push(Line::from(line_spans));
    }

    let cap_len = max_w.min(28);
    let mut cap_str = String::with_capacity("┗".len() + cap_len * 3);
    cap_str.push('┗');
    for _ in 0..cap_len {
        cap_str.push('━');
    }
    let mut cap = vec![Span::raw("  "), Span::styled(cap_str, bar_style)];
    if let Some(bg) = tool_bg {
        let used_cap = 1 + cap_len;
        let full_w = max_w + "┃ ".width();
        if used_cap < full_w {
            cap.push(Span::styled(
                " ".repeat(full_w - used_cap),
                Style::default().bg(bg),
            ));
        }
    }
    out.push(Line::from(cap));
    out.push(Line::default());
    out
}

/// Extracts a concise 1-line metadata note for completed read-only tool calls (`read`/`glob`/`grep`)
/// so exploration bursts stay clean until expanded via `Ctrl+E`.
fn compact_readonly_tool_note(tool_name: &str, trimmed: &str) -> String {
    let first_line = trimmed.lines().next().unwrap_or("").trim();
    match tool_name {
        "read" => {
            if first_line.starts_with("[Image:") {
                return first_line.to_string();
            }
            if first_line.starts_with('[') && first_line.ends_with(']') {
                // e.g. `[src/lib.rs: lines 1–120 of 400 (next offset=121)]`
                if let Some((_, meta)) = first_line[1..first_line.len() - 1].split_once(": ") {
                    return meta.to_string();
                }
                return first_line[1..first_line.len() - 1].to_string();
            }
            let n = count_lines_fast(trimmed);
            format!("{n} line{}", if n == 1 { "" } else { "s" })
        }
        "glob" => {
            let n = trimmed.lines().filter(|l| !l.trim().is_empty()).count();
            if trimmed.eq_ignore_ascii_case("no matches") || trimmed.starts_with("No ") {
                "0 files".to_string()
            } else {
                format!("{n} file{}", if n == 1 { "" } else { "s" })
            }
        }
        "grep" => {
            if trimmed.eq_ignore_ascii_case("no matches") || trimmed.starts_with("No ") {
                "0 matches".to_string()
            } else {
                let n = trimmed.lines().filter(|l| !l.trim().is_empty()).count();
                format!("{n} line{}", if n == 1 { "" } else { "s" })
            }
        }
        _ => {
            let n = count_lines_fast(trimmed);
            format!("{n} line{}", if n == 1 { "" } else { "s" })
        }
    }
}

/// Renders a tool result card. Returns `true` when rendered as a compact 1-line read-only summary.
fn render_tool_card(
    out: &mut Vec<Line<'static>>,
    tool_name: &str,
    summary: &str,
    content: &str,
    expand_tools: bool,
    duration_ms: Option<u64>,
    width: usize,
) -> bool {
    let trimmed = content.trim();
    let is_error = trimmed.starts_with("Error:")
        || trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined")
        || trimmed.starts_with("Skipped:")
        || (tool_name == "bash" && is_bash_nonzero_exit(trimmed));

    let inner_max = width.saturating_sub(5).max(16);
    let clean_name = sanitize_terminal_text(tool_name);
    let has_diff = matches!(tool_name, "edit" | "write" | "lsp")
        && (trimmed.contains("\n@@") || trimmed.starts_with("@@"));
    let dur_label = duration_ms.and_then(|ms| {
        if ms >= 1_000 {
            Some(format!("{:.1}s", ms as f64 / 1_000.0))
        } else if ms >= 200 {
            Some(format!("{ms}ms"))
        } else {
            None
        }
    });

    // Compute `+N -M` diff stats when rendering a unified diff card.
    let diff_stats = if has_diff {
        let mut adds = 0usize;
        let mut dels = 0usize;
        for line in trimmed.lines() {
            if line.starts_with('+') && !line.starts_with("+++") {
                adds += 1;
            } else if line.starts_with('-') && !line.starts_with("---") {
                dels += 1;
            }
        }
        (adds > 0 || dels > 0).then_some((adds, dels))
    } else {
        None
    };

    let tool_bg = (c_tool_bg() != Color::Reset).then(c_tool_bg);
    let card_bg = if is_error {
        (c_err_bg() != Color::Reset).then(c_err_bg)
    } else {
        tool_bg
    };

    // Compact 1-line execution rail by default for completed read-only exploration calls
    // (`read`/`glob`/`grep`) when not expanded and not an error, stacking cleanly into a cohesive
    // tool track clearly separated from violet dotted reasoning blocks and open prose.
    if !expand_tools
        && !is_error
        && !trimmed.is_empty()
        && matches!(tool_name, "read" | "glob" | "grep")
    {
        let note = sanitize_terminal_text(&compact_readonly_tool_note(tool_name, trimmed));
        let dur_suffix = dur_label
            .as_deref()
            .map(|d| format!(" · {d}"))
            .unwrap_or_default();
        let apply_bg = |st: Style| match tool_bg {
            Some(bg) => st.bg(bg),
            None => st,
        };
        let summary_fg = if tool_bg.is_some() {
            c_surface_fg()
        } else {
            c_text_fg()
        };
        let note_str = format!(
            " · {}{dur_suffix}",
            truncate_display(&note, inner_max.saturating_sub(14))
        );
        let budget = inner_max.saturating_sub(clean_name.width() + note_str.width() + 7);
        let mut used = 2 + clean_name.width();
        let mut line = vec![
            Span::raw("  "),
            Span::styled("┃ ", apply_bg(Style::default().fg(c_tool_border()))),
            Span::styled(
                "✓ ",
                apply_bg(Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            ),
            Span::styled(
                clean_name,
                apply_bg(
                    Style::default()
                        .fg(c_tool_accent())
                        .add_modifier(Modifier::BOLD),
                ),
            ),
        ];
        if !summary.is_empty() && budget >= 4 {
            let shown_sum = format!(" {}", truncate_display(summary, budget));
            used += shown_sum.width();
            line.push(Span::styled(shown_sum, apply_bg(Style::default().fg(summary_fg))));
        }
        used += note_str.width();
        line.push(Span::styled(note_str, apply_bg(Style::default().fg(c_muted()))));
        if let Some(bg) = tool_bg
            && used < inner_max
        {
            line.push(Span::styled(
                " ".repeat(inner_max - used),
                Style::default().bg(bg),
            ));
        }
        out.push(Line::from(line));
        return true;
    }

    let status_icon = if is_error { "✗ " } else { "✓ " };
    let status_color = if is_error { c_err() } else { c_ok() };
    let pill_bg = if is_error {
        if c_err_bg() != Color::Reset {
            c_err_bg()
        } else {
            Color::Reset
        }
    } else if c_key_bg() != Color::Reset {
        c_key_bg()
    } else {
        card_bg.unwrap_or(Color::Reset)
    };
    let name_fg = if is_error { c_err() } else { c_tool_accent() };
    let mut label_spans = vec![
        Span::styled(
            status_icon,
            Style::default().fg(status_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {clean_name} "),
            Style::default()
                .fg(name_fg)
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if !summary.is_empty() {
        let stats_w = diff_stats.map_or(0, |(a, d)| format!(" +{a} -{d}").len());
        let dur_w = dur_label.as_deref().map_or(0, |d| d.len() + 3);
        let summary_fg = if card_bg.is_some() {
            c_surface_fg()
        } else {
            c_text_fg()
        };
        label_spans.push(Span::styled(
            format!(
                " {}",
                truncate_display(
                    summary,
                    inner_max.saturating_sub(clean_name.width() + stats_w + dur_w + 9),
                )
            ),
            Style::default().fg(summary_fg),
        ));
    }
    if let Some((adds, dels)) = diff_stats {
        label_spans.push(Span::raw(" "));
        if adds > 0 {
            label_spans.push(Span::styled(
                format!("+{adds}"),
                Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
            ));
        }
        if dels > 0 {
            if adds > 0 {
                label_spans.push(Span::raw(" "));
            }
            label_spans.push(Span::styled(
                format!("-{dels}"),
                Style::default().fg(c_err()).add_modifier(Modifier::BOLD),
            ));
        }
    }
    if let Some(d) = dur_label {
        label_spans.push(Span::styled(
            format!(" · {d}"),
            Style::default().fg(c_muted()),
        ));
    }

    let rail_col = if is_error { c_err() } else { c_tool_border() };
    if trimmed.is_empty() {
        render_framed_rail_block(
            out,
            "╭─ ",
            "│ ",
            "╰",
            '─',
            label_spans,
            vec![vec![Span::styled("(no output)", Style::default().fg(c_muted()))]],
            width,
            rail_col,
            card_bg,
        );
        return false;
    }

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();

    // Render unified diffs from `edit`, `write`, or `lsp` with soft-wrapping and full-width tinted rows.
    if has_diff {
        let max_lines = if expand_tools { 250 } else { 22 };
        let total_lines = count_lines_fast(trimmed);
        for line in trimmed.lines().take(max_lines) {
            let style = if line.starts_with('+') && !line.starts_with("+++") {
                Style::default().fg(c_ok()).bg(c_diff_add_bg())
            } else if line.starts_with('-') && !line.starts_with("---") {
                Style::default().fg(c_err()).bg(c_diff_del_bg())
            } else if line.starts_with("@@") {
                Style::default().fg(c_accent())
            } else {
                Style::default().fg(c_muted())
            };
            let clean = sanitize_terminal_text_cow(line);
            for text in wrap_with_continuation_prefix(&clean, inner_max, "↳ ") {
                let pad = inner_w_pad(&text, inner_max, style.bg.is_some());
                let mut row = vec![Span::styled(text, style)];
                if !pad.is_empty() {
                    row.push(Span::styled(pad, style));
                }
                body.push(row);
            }
        }
        if total_lines > max_lines {
            body.push(vec![Span::styled(
                format!("… ({} more diff lines · Ctrl+E to expand)", total_lines - max_lines),
                Style::default().fg(c_muted()),
            )]);
        }
        render_framed_rail_block(
            out,
            "╭─ ",
            "│ ",
            "╰",
            '─',
            label_spans,
            body,
            width,
            rail_col,
            card_bg,
        );
        return false;
    }

    let max_lines: usize = if expand_tools {
        250
    } else if tool_name == "bash" || is_error {
        12
    } else {
        6
    };
    let total_lines = count_lines_fast(trimmed);
    let style = if is_error {
        Style::default().fg(c_err())
    } else {
        Style::default().fg(c_muted())
    };
    let max_visual_rows = if expand_tools {
        usize::MAX
    } else {
        max_lines.saturating_mul(4).max(24)
    };
    let mut clipped_visual = false;
    for line in trimmed.lines().take(max_lines) {
        if body.len() >= max_visual_rows {
            clipped_visual = true;
            break;
        }
        let clean = sanitize_terminal_text_cow(line);
        for part in wrap_plain(&clean, inner_max) {
            if body.len() >= max_visual_rows {
                clipped_visual = true;
                break;
            }
            body.push(vec![Span::styled(part, style)]);
        }
    }
    if total_lines > max_lines {
        body.push(vec![Span::styled(
            format!("… ({} more lines · Ctrl+E to expand)", total_lines - max_lines),
            Style::default().fg(c_muted()),
        )]);
    } else if clipped_visual {
        body.push(vec![Span::styled(
            "… (long line clipped · Ctrl+E to expand)".to_string(),
            Style::default().fg(c_muted()),
        )]);
    }

    render_framed_rail_block(
        out,
        "╭─ ",
        "│ ",
        "╰",
        '─',
        label_spans,
        body,
        width,
        rail_col,
        card_bg,
    );
    false
}

fn inner_w_pad(text: &str, target_w: usize, should_pad: bool) -> String {
    if !should_pad {
        return String::new();
    }
    let w = text.width();
    if w < target_w {
        " ".repeat(target_w - w)
    } else {
        String::new()
    }
}

/// Incrementally updates `StreamingRenderCache` with newly streamed assistant content.
/// Unchanged 80ms ticks return in O(1) via `(content_gen, content_epoch, synced_bytes)` + a
/// 32-byte tail check, and token appends slice `&content[cache.prefix_bytes..]` without keeping
/// a duplicate full `content` buffer or running O(N) `starts_with` scans.
pub(super) fn update_streaming_content_cache_versioned(
    cache: &mut StreamingRenderCache,
    content: &str,
    content_gen: u64,
    content_epoch: u64,
    viewport_width: usize,
    theme_gen: u64,
) {
    let layout_matches = cache.width == viewport_width && cache.theme_gen == theme_gen;
    if layout_matches && cache.synced_bytes == content.len() {
        if content_gen != 0
            && cache.content_gen == content_gen
            && cache.content_epoch == content_epoch
        {
            return;
        }
        if content_gen == 0
            && cache.content_gen == 0
            && streaming_tail_matches(
                content,
                cache.synced_bytes,
                &cache.synced_tail,
                cache.synced_tail_len,
            )
        {
            return;
        }
    }

    let is_append = layout_matches
        && cache.synced_bytes > 0
        && content.len() >= cache.synced_bytes
        && content.is_char_boundary(cache.synced_bytes)
        && cache.prefix_bytes <= content.len()
        && content.is_char_boundary(cache.prefix_bytes)
        && (cache.prefix_bytes == 0 || content.as_bytes()[cache.prefix_bytes - 1] == b'\n')
        && content_epoch == cache.content_epoch
        && streaming_tail_matches(
            content,
            cache.synced_bytes,
            &cache.synced_tail,
            cache.synced_tail_len,
        );

    if is_append {
        cache.synced_bytes = content.len();
        cache.content_gen = content_gen;
        store_streaming_tail(content, &mut cache.synced_tail, &mut cache.synced_tail_len);
    } else {
        cache.clear();
        cache.width = viewport_width;
        cache.theme_gen = theme_gen;
        cache.content_gen = content_gen;
        cache.content_epoch = content_epoch;
        cache.synced_bytes = content.len();
        store_streaming_tail(content, &mut cache.synced_tail, &mut cache.synced_tail_len);
    }

    let body_w = viewport_width.saturating_sub(3).max(16);
    let max_body_w = viewport_width.saturating_sub(3).max(12);
    let tail_start = cache.prefix_bytes;
    let tail_str = &content[tail_start..];
    let entries = split_lines_with_offsets(tail_str);
    let raw_lines: Vec<&str> = entries.iter().map(|(l, _, _)| *l).collect();

    let mut active_fence = cache.prefix_fence;
    let mut code_lang = cache.prefix_lang;
    let mut in_block_comment = cache.prefix_in_block_comment;
    let mut i = 0usize;
    let mut can_commit = true;
    let mut step_rows: Vec<Vec<Span<'static>>> = Vec::new();
    cache.tail_lines.clear();

    while i < raw_lines.len() {
        let start_i = i;
        let fence_before = active_fence;
        step_rows.clear();
        let is_table = parse_markdown_block_step(
            &raw_lines,
            &mut i,
            body_w,
            &mut active_fence,
            &mut code_lang,
            &mut in_block_comment,
            &mut step_rows,
        );
        let last_consumed = i - 1;
        let all_terminated = entries[last_consumed].2;
        let next_unterminated = i < raw_lines.len() && !entries[i].2;
        let maybe_table_header = fence_before.is_none()
            && !is_table
            && looks_like_table_row(raw_lines[start_i])
            && (i == raw_lines.len() || next_unterminated);
        let table_still_open = is_table && (i == raw_lines.len() || next_unterminated);

        if can_commit && all_terminated && !maybe_table_header && !table_still_open {
            for row in step_rows.drain(..) {
                cache
                    .prefix_lines
                    .push(format_assistant_body_row(row, max_body_w));
            }
            cache.prefix_bytes = tail_start + entries[last_consumed].1;
            cache.prefix_fence = active_fence;
            cache.prefix_lang = code_lang;
            cache.prefix_in_block_comment = in_block_comment;
        } else {
            can_commit = false;
            for row in step_rows.drain(..) {
                cache
                    .tail_lines
                    .push(format_assistant_body_row(row, max_body_w));
            }
        }
    }
}

#[cfg(test)]
pub(super) fn update_streaming_content_cache(
    cache: &mut StreamingRenderCache,
    content: &str,
    viewport_width: usize,
    theme_gen: u64,
) {
    update_streaming_content_cache_versioned(cache, content, 0, 0, viewport_width, theme_gen);
}

