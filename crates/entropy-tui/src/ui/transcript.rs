//! Chat transcript layout: full-width left-accent messages, compact tool cards, rich Markdown
//! (parse-before-wrap inline spans, GFM tables, nested lists, blockquotes, soft-wrapped code
//! blocks), thinking blocks, viewport-sliced rendering, and scrollback formatting.

use std::collections::{HashMap, HashSet};

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::state::{AppState, NoticeEntry, TranscriptLayoutKey};
use super::{
    ALT_M_LABEL, ALT_P_LABEL, SPINNER, c_accent, c_accent_alt, c_badge_fg, c_border_subtle,
    c_branch, c_code_bg, c_code_fg, c_diff_add_bg, c_diff_del_bg, c_err, c_err_bg, c_key_bg,
    c_muted, c_ok, c_sel_bg, c_surface_bg, c_surface_fg, c_text_fg, c_tool_border, c_user_bg,
    c_user_border, c_user_fg, c_warn,
};
use super::format::{
    extract_image_names, extract_text, sanitize_terminal_multiline, sanitize_terminal_text,
    summarize_tool_args, truncate_display, wrap_plain,
};

pub(super) fn draw_transcript(frame: &mut Frame, area: Rect, state: &AppState) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(c_border_subtle()));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width.saturating_sub(1).max(16) as usize;
    let visible = inner.height as usize;

    // Sync metadata & populate cache for finalized messages without cloning the entire chat per frame.
    let theme_gen = super::theme_generation();
    let layout_key = TranscriptLayoutKey {
        width,
        show_thinking: state.show_thinking,
        expand_tools: state.expand_tools,
        raw_mode: state.raw_mode,
        compaction_before: state.chat.compaction.as_ref().map(|c| c.before_index),
        theme_gen,
    };
    let mut cache = state.transcript_cache.borrow_mut();
    cache.sync_metadata(&state.chat.messages);
    cache.prepare_layout(layout_key, state.chat.messages.len());

    let start_idx = if state.inline_mode {
        state.emitted_message_count.min(state.chat.messages.len())
    } else {
        0
    };

    // Build lightweight segments: either a reference into `cache.rendered_messages[idx]` or a small
    // transient Vec (welcome card, notices, live unfinalized tool cards, streaming reply).
    enum Segment {
        Cached(usize),
        Owned(Vec<Line<'static>>),
    }

    let mut segments: Vec<Segment> = Vec::new();
    let mut total_lines: usize = 0;

    fn push_owned(
        segments: &mut Vec<Segment>,
        total_lines: &mut usize,
        lines: Vec<Line<'static>>,
    ) {
        if !lines.is_empty() {
            *total_lines += lines.len();
            segments.push(Segment::Owned(lines));
        }
    }

    push_owned(&mut segments, &mut total_lines, vec![Line::default()]);

    if state.chat.messages.is_empty()
        && state.streaming_content.is_empty()
        && state.streaming_reasoning.is_empty()
    {
        let mut welcome = Vec::new();
        render_welcome_card(&mut welcome, state, width);
        push_owned(&mut segments, &mut total_lines, welcome);
    }

    let mut notices = NoticeWalker::new(&state.notices);
    {
        let mut lead_notices = Vec::new();
        notices.push_at(&mut lead_notices, start_idx, width);
        push_owned(&mut segments, &mut total_lines, lead_notices);
    }

    for (idx, msg) in state.chat.messages.iter().enumerate().skip(start_idx) {
        if let Some(cached) = cache.rendered_messages[idx].as_ref() {
            total_lines += cached.len();
            segments.push(Segment::Cached(idx));
        } else {
            let (msg_lines, is_finalized) = render_message_lines(
                idx,
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
            );
            if is_finalized {
                total_lines += msg_lines.len();
                cache.rendered_messages[idx] = Some(msg_lines);
                segments.push(Segment::Cached(idx));
            } else {
                push_owned(&mut segments, &mut total_lines, msg_lines);
            }
        }
        let mut after_notices = Vec::new();
        notices.push_at(&mut after_notices, idx + 1, width);
        push_owned(&mut segments, &mut total_lines, after_notices);
    }
    {
        let mut rem_notices = Vec::new();
        notices.push_remaining(&mut rem_notices, width);
        push_owned(&mut segments, &mut total_lines, rem_notices);
    }

    // Live streaming reasoning & assistant output.
    if state.busy {
        let mut live_lines = Vec::new();
        if !state.streaming_reasoning.is_empty() {
            render_thinking(
                &mut live_lines,
                &state.streaming_reasoning,
                state.show_thinking,
                width,
                true,
            );
        }
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        if !state.streaming_content.is_empty() {
            let body_w = width.saturating_sub(3).max(16);
            if cache.streaming.width != body_w
                || cache.streaming.theme_gen != theme_gen
                || cache.streaming.content != state.streaming_content
            {
                cache.streaming.rows = render_markdown_rows(&state.streaming_content, body_w);
                cache.streaming.content.clear();
                cache.streaming.content.push_str(&state.streaming_content);
                cache.streaming.width = body_w;
                cache.streaming.theme_gen = theme_gen;
            }
            let mut body = cache.streaming.rows.clone();
            let cursor_glyph = if (state.tick / 4).is_multiple_of(2) {
                "▍"
            } else {
                "▎"
            };
            let cursor_span = Span::styled(cursor_glyph, Style::default().fg(c_accent()));
            if let Some(last_row) = body.last_mut() {
                last_row.push(cursor_span);
            } else {
                body.push(vec![cursor_span]);
            }
            render_assistant_block(
                &mut live_lines,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(c_ok()).add_modifier(Modifier::BOLD),
                )],
                body,
                width,
            );
            live_lines.push(Line::default());
        } else if state.streaming_reasoning.is_empty() && state.pending_approval.is_none() {
            let phase_text = state
                .busy_label
                .as_deref()
                .unwrap_or_else(|| busy_phase_label(state));
            render_assistant_block(
                &mut live_lines,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
                )],
                vec![vec![Span::styled(
                    phase_text.to_string(),
                    Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
                )]],
                width,
            );
            live_lines.push(Line::default());
        }
        push_owned(&mut segments, &mut total_lines, live_lines);
    }

    let max_scroll = total_lines.saturating_sub(visible);
    state.max_scroll.set(max_scroll);

    // If in-transcript search (`Ctrl+F`) is active, scan rendered lines BEFORE finalizing
    // `scroll_top` so typing a query immediately jumps to match #1 on the same frame.
    let search_needle = state
        .transcript_search
        .as_ref()
        .map(|s| s.query.trim().to_ascii_lowercase())
        .filter(|q| !q.is_empty());
    let active_match_line: Option<usize> = if let Some(ref needle) = search_needle {
        let mut match_lines = Vec::new();
        let mut line_idx = 0usize;
        for seg in &segments {
            let slice: &[Line<'static>] = match seg {
                Segment::Cached(idx) => cache.rendered_messages[*idx].as_deref().unwrap_or(&[]),
                Segment::Owned(v) => v.as_slice(),
            };
            for line in slice {
                let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
                if text.to_ascii_lowercase().contains(needle.as_str()) {
                    match_lines.push(line_idx);
                }
                line_idx += 1;
            }
        }
        let chosen = if match_lines.is_empty() {
            None
        } else {
            let cur = state
                .transcript_search
                .as_ref()
                .map_or(0, |s| s.current % match_lines.len());
            Some(match_lines[cur])
        };
        *state.transcript_search_matches.borrow_mut() = match_lines;
        if let Some(search) = state.transcript_search.as_ref()
            && search.pending_jump.replace(false)
            && let Some(target_line) = chosen
        {
            let target_top = target_line.saturating_sub(3).min(max_scroll);
            state.scroll_top_anchor.set(Some(target_top));
        }
        chosen
    } else {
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

    // Clone ONLY the lines inside the visible viewport (`scroll_top..end`).
    let mut visible_lines: Vec<Line<'static>> = Vec::with_capacity(end.saturating_sub(scroll_top));
    let mut cursor = 0usize;
    for seg in &segments {
        let slice: &[Line<'static>] = match seg {
            Segment::Cached(idx) => cache.rendered_messages[*idx].as_deref().unwrap_or(&[]),
            Segment::Owned(v) => v.as_slice(),
        };
        let seg_end = cursor + slice.len();
        if seg_end > scroll_top && cursor < end {
            let local_start = scroll_top.saturating_sub(cursor);
            let local_end = end.min(seg_end).saturating_sub(cursor);
            for (off, raw_line) in slice[local_start..local_end].iter().enumerate() {
                let abs_line = cursor + local_start + off;
                let mut line = raw_line.clone();
                if let Some(ref needle) = search_needle {
                    let is_current = active_match_line == Some(abs_line);
                    line = highlight_search_matches_in_line(line, needle, is_current);
                }
                visible_lines.push(line);
            }
        }
        cursor = seg_end;
        if cursor >= end {
            break;
        }
    }
    drop(cache);

    let paragraph = Paragraph::new(visible_lines);
    frame.render_widget(paragraph, inner);

    if max_scroll > 0 && inner.width > 2 && inner.height > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some(" "))
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(c_border_subtle()));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }

    // Floating scroll-to-bottom pill when scrolled up so users immediately see unread output.
    if !state.auto_follow && lines_below > 0 && inner.width >= 26 && inner.height >= 4 {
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

fn shorten_home_path(path: &std::path::Path) -> String {
    let raw = path.display().to_string();
    if let Some(dirs) = directories::BaseDirs::new() {
        let home = dirs.home_dir().display().to_string();
        if !home.is_empty() && raw.starts_with(&home) {
            let rest = &raw[home.len()..];
            if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') {
                return format!("~{rest}");
            }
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

fn render_welcome_card(out: &mut Vec<Line<'static>>, state: &AppState, width: usize) {
    let card_max = width.saturating_sub(6).clamp(24, 78);
    let card_inner = card_max.saturating_sub(4).max(16);
    let spin = SPINNER[(state.tick as usize) % SPINNER.len()];

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();
    // Show a compact geometric Entropy prism crest + tagline + live theme swatch on comfortable
    // terminals; collapse gracefully on narrow splits or tiny `--inline` viewports.
    if card_inner >= 50 {
        let ver = concat!("v", env!("CARGO_PKG_VERSION"));
        let tagline = welcome_tagline(&state.chat.id);
        let theme_name = super::active_theme_name();
        // While connecting (when the animation ticker is already active), shimmer the prism core
        // subtly; once idle, render completely still with zero background ticks.
        let (crest_mid, crest_mid_col) = if state.connection.connecting {
            const CREST_FRAMES: &[&str] = &["  ◢◈◆◈◣ ", "  ◢◇❖◇◣ ", "  ◢◆◈◆◣ ", "  ◢◈◇◈◣ "];
            let phase = (state.tick as usize / 3) % CREST_FRAMES.len();
            let col = if phase.is_multiple_of(2) {
                c_accent_alt()
            } else {
                c_accent()
            };
            (CREST_FRAMES[phase], col)
        } else {
            ("  ◢◈◆◈◣ ", c_accent_alt())
        };
        let mut crest_top = vec![
            Span::styled("   ◢▲◣  ", Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)),
            Span::styled("ENTROPY", Style::default().fg(c_surface_fg()).add_modifier(Modifier::BOLD)),
            Span::styled(format!(" {ver}"), Style::default().fg(c_muted())),
            Span::styled("  ·  ", Style::default().fg(c_border_subtle())),
            Span::styled(theme_name.to_string(), Style::default().fg(c_branch())),
        ];
        if card_inner >= 56 && c_accent() != Color::Reset {
            crest_top.extend([
                Span::raw(" "),
                Span::styled("●", Style::default().fg(c_accent())),
                Span::styled("●", Style::default().fg(c_accent_alt())),
                Span::styled("●", Style::default().fg(c_branch())),
                Span::styled("●", Style::default().fg(c_ok())),
            ]);
        }
        body.push(crest_top);
        body.push(vec![
            Span::styled(crest_mid, Style::default().fg(crest_mid_col).add_modifier(Modifier::BOLD)),
            Span::styled(tagline.to_string(), Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC)),
        ]);
        body.push(vec![
            Span::styled("   ◥▼◤  ", Style::default().fg(c_branch())),
            Span::styled(
                "─".repeat(card_inner.saturating_sub(9).min(46)),
                Style::default().fg(c_border_subtle()),
            ),
        ]);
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

    render_centered_card(
        out,
        vec![Span::styled(
            "◆ Entropy",
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        )],
        body,
        card_max,
        width,
        c_border_subtle(),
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
            let clean = sanitize_terminal_text(&span.content);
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
                line_spans.push(Span::styled(clean, style));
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
            let clean = sanitize_terminal_text(&span.content);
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
                line_spans.push(Span::styled(clean, style));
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
        let mut line_spans = vec![Span::raw("  ")];
        let mut used_w = 0usize;
        for span in row {
            let clean = sanitize_terminal_text(&span.content);
            let sw = clean.width();
            if used_w >= max_body_w {
                break;
            }
            if used_w + sw <= max_body_w {
                line_spans.push(Span::styled(clean, span.style));
                used_w += sw;
            } else {
                let cut = truncate_display(&clean, max_body_w.saturating_sub(used_w));
                line_spans.push(Span::styled(cut, span.style));
                break;
            }
        }
        out.push(Line::from(line_spans));
    }
}

/// Renders a compact full-width left-bar block (used for tool cards, notices, and thinking).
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
        let clean = sanitize_terminal_text(&span.content);
        let sw = clean.width();
        if hdr_w >= max_w {
            break;
        }
        let style = match (span.style.bg, row_bg) {
            (None, Some(bg)) => span.style.bg(bg),
            _ => span.style,
        };
        if hdr_w + sw <= max_w {
            hdr.push(Span::styled(clean, style));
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
            let clean = sanitize_terminal_text(&span.content);
            let sw = clean.width();
            if used_w >= max_w {
                break;
            }
            let style = match (span.style.bg, row_bg) {
                (None, Some(bg)) => span.style.bg(bg),
                _ => span.style,
            };
            if used_w + sw <= max_w {
                line_spans.push(Span::styled(clean, style));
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

/// Renders one transcript message and returns `(lines, is_finalized)`.
fn render_message_lines(
    idx: usize,
    msg: &Value,
    state: &AppState,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    width: usize,
) -> (Vec<Line<'static>>, bool) {
    let mut out = Vec::new();
    if state.raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, state.show_thinking, width);
        return (out, true);
    }
    if let Some(comp) = &state.chat.compaction
        && comp.before_index == idx
    {
        push_centered_divider(&mut out, "compacted earlier turns into summary", width, c_branch());
        out.push(Line::default());
    }

    let mut is_finalized = true;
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
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            let content = msg["content"].as_str().unwrap_or("").trim();
            let calls = msg["tool_calls"].as_array();

            if !reasoning.is_empty() {
                render_thinking(&mut out, reasoning, state.show_thinking, width, false);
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

            if let Some(calls) = calls {
                for call in calls {
                    let id = call["id"].as_str().unwrap_or("");
                    if !id.is_empty() && completed_calls.contains(id) {
                        continue;
                    }
                    is_finalized = false;
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let args = call["function"]["arguments"].as_str().unwrap_or("");
                    if let Some(live) = state.live_tool_outputs.get(id) {
                        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
                        let elapsed_ms = state
                            .tool_started_at
                            .get(id)
                            .map(|s| s.elapsed().as_millis() as u64);
                        render_live_tool_card(
                            &mut out,
                            spin,
                            name,
                            args,
                            live,
                            elapsed_ms,
                            state.expand_tools,
                            width,
                        );
                        out.push(Line::default());
                        continue;
                    }
                    let clean_name = sanitize_terminal_text(name);
                    let summary = summarize_tool_args(name, args);
                    let icon = if state.busy {
                        format!("{} ", SPINNER[(state.tick as usize) % SPINNER.len()])
                    } else {
                        "⚙ ".to_string()
                    };
                    let icon_color = if state.busy { c_accent() } else { c_warn() };
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled(icon, Style::default().fg(icon_color)),
                        Span::styled(
                            clean_name.clone(),
                            Style::default().fg(icon_color).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(
                                " {}",
                                truncate_display(&summary, width.saturating_sub(clean_name.width() + 8))
                            ),
                            Style::default().fg(c_muted()),
                        ),
                    ]));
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
            let duration_ms = state.tool_durations_ms.get(call_id).copied();
            let compact_ro = render_tool_card(
                &mut out,
                tool_name,
                tool_args,
                &content,
                state.expand_tools,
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

    (out, is_finalized)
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

    fn push_remaining(&mut self, out: &mut Vec<Line<'static>>, width: usize) {
        let len = self.notices.len();
        while self.cursor < len {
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

fn render_thinking(
    out: &mut Vec<Line<'static>>,
    reasoning: &str,
    expanded: bool,
    width: usize,
    live: bool,
) {
    if !expanded {
        let chars = reasoning.chars().count();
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
        let label = match preview {
            Some(snip) => {
                let budget = width.saturating_sub(34).max(16);
                format!(
                    "  ▸ thinking… {} ({chars}c · Ctrl+T)",
                    truncate_display(&snip, budget)
                )
            }
            None if live => format!("  ▸ thinking… ({chars} chars · Ctrl+T to expand)"),
            None => format!("  ▸ thought ({chars} chars · Ctrl+T to expand)"),
        };
        out.push(Line::from(Span::styled(label, Style::default().fg(c_muted()))));
        return;
    }

    let inner_max = width.saturating_sub(5).max(16);
    let body: Vec<Vec<Span<'static>>> = wrap_plain(reasoning, inner_max)
        .into_iter()
        .map(|line| {
            vec![Span::styled(
                line,
                Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
            )]
        })
        .collect();
    render_left_bar_block(
        out,
        vec![Span::styled(
            if live { "thinking…" } else { "thought" },
            Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC),
        )],
        body,
        width,
        "▎ ",
        c_border_subtle(),
        None,
    );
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
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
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
            let (name, args) = call_meta
                .get(call_id)
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .unwrap_or(("tool", ""));
            let summary = summarize_tool_args(name, args);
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
    render_message_for_scrollback_with_completed(
        msg,
        call_meta,
        &empty_completed,
        notices_before,
        show_thinking,
        expand_tools,
        raw_mode,
        width,
    )
}

/// Like [`render_message_for_scrollback`], skipping `tool_calls` whose results are already in
/// `completed_calls` so `--inline` scrollback does not duplicate tool calls above their tool card.
#[allow(clippy::too_many_arguments)]
pub fn render_message_for_scrollback_with_completed(
    msg: &Value,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    notices_before: &[&NoticeEntry],
    show_thinking: bool,
    expand_tools: bool,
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

    if raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, show_thinking, width);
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
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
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
            render_tool_card(&mut out, name, args, &content, expand_tools, None, width);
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
                let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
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
                let (name, args) = call_meta
                    .get(call_id)
                    .map(|(n, a)| (n.as_str(), a.as_str()))
                    .unwrap_or(("tool", ""));
                let summary = summarize_tool_args(name, args);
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

#[allow(clippy::too_many_arguments)]
fn render_live_tool_card(
    out: &mut Vec<Line<'static>>,
    spinner: &str,
    tool_name: &str,
    tool_args: &str,
    live_output: &str,
    elapsed_ms: Option<u64>,
    expand_tools: bool,
    width: usize,
) {
    let inner_max = width.saturating_sub(5).max(16);
    let clean_name = sanitize_terminal_text(tool_name);
    let summary = summarize_tool_args(tool_name, tool_args);
    let running_tag = match elapsed_ms {
        Some(ms) if ms >= 300 => format!(" (running · {})", crate::state::fmt_duration_ms(ms)),
        _ => " (running)".to_string(),
    };
    let label_spans = vec![
        Span::styled(
            format!("{spinner} {clean_name} "),
            Style::default().fg(c_accent()).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_display(
                &summary,
                inner_max.saturating_sub(clean_name.width() + running_tag.width() + 4),
            ),
            Style::default().fg(c_muted()),
        ),
        Span::styled(running_tag, Style::default().fg(c_accent())),
    ];

    let raw_trimmed = live_output.trim_end();
    let max_lines = if expand_tools { 120 } else { 10 };
    let total_lines = raw_trimmed.lines().count();
    let start = total_lines.saturating_sub(max_lines);
    let mut body: Vec<Vec<Span<'static>>> = Vec::new();
    if start > 0 {
        body.push(vec![Span::styled(
            format!("… ({start} earlier lines · Ctrl+E to toggle full output)"),
            Style::default().fg(c_muted()),
        )]);
    }
    for line in raw_trimmed.lines().skip(start) {
        for wrapped in wrap_plain(line, inner_max) {
            body.push(vec![Span::styled(wrapped, Style::default().fg(c_text_fg()))]);
        }
    }
    if body.is_empty() {
        body.push(vec![Span::styled("running…", Style::default().fg(c_muted()))]);
    }
    render_left_bar_block(out, label_spans, body, width, "┃ ", c_accent(), None);
}

fn is_bash_nonzero_exit(trimmed: &str) -> bool {
    if let Some(pos) = trimmed.rfind("(exit code ") {
        let rest = &trimmed[pos + "(exit code ".len()..];
        if let Some(end) = rest.find(')') {
            let code = rest[..end].trim();
            if !code.is_empty() && code != "0" {
                return true;
            }
        }
    }
    trimmed.ends_with("timed out)") || trimmed.contains("killed by a signal")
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
            let n = trimmed.lines().count();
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
            let n = trimmed.lines().count();
            format!("{n} line{}", if n == 1 { "" } else { "s" })
        }
    }
}

/// Renders a tool result card. Returns `true` when rendered as a compact 1-line read-only summary.
fn render_tool_card(
    out: &mut Vec<Line<'static>>,
    tool_name: &str,
    tool_args: &str,
    content: &str,
    expand_tools: bool,
    duration_ms: Option<u64>,
    width: usize,
) -> bool {
    let trimmed = content.trim();
    let is_error = trimmed.starts_with("Error:")
        || trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined")
        || (tool_name == "bash" && is_bash_nonzero_exit(trimmed));

    let inner_max = width.saturating_sub(5).max(16);
    let clean_name = sanitize_terminal_text(tool_name);
    let summary = summarize_tool_args(tool_name, tool_args);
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

    // Compact 1-line summary by default for completed read-only exploration calls (`read`/`glob`/`grep`)
    // when not expanded and not an error, preventing raw reads from burying assistant prose.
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
        let budget = inner_max.saturating_sub(clean_name.width() + note.width() + dur_suffix.width() + 9);
        let mut line = vec![
            Span::raw("  "),
            Span::styled("✓ ", Style::default().fg(c_ok()).add_modifier(Modifier::BOLD)),
            Span::styled(
                clean_name,
                Style::default().fg(c_text_fg()).add_modifier(Modifier::BOLD),
            ),
        ];
        if !summary.is_empty() && budget >= 4 {
            line.push(Span::styled(
                format!(" {}", truncate_display(&summary, budget)),
                Style::default().fg(c_muted()),
            ));
        }
        line.push(Span::styled(
            format!(" · {}{dur_suffix}", truncate_display(&note, inner_max.saturating_sub(10))),
            Style::default().fg(c_muted()),
        ));
        out.push(Line::from(line));
        return true;
    }

    let status_icon = if is_error { "✗ " } else { "✓ " };
    let status_color = if is_error { c_err() } else { c_ok() };
    let mut label_spans = vec![
        Span::styled(
            status_icon,
            Style::default().fg(status_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            clean_name.clone(),
            Style::default()
                .fg(if is_error { c_err() } else { c_warn() })
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if !summary.is_empty() {
        let stats_w = diff_stats.map_or(0, |(a, d)| format!(" +{a} -{d}").len());
        let dur_w = dur_label.as_deref().map_or(0, |d| d.len() + 3);
        label_spans.push(Span::styled(
            format!(
                " {}",
                truncate_display(
                    &summary,
                    inner_max.saturating_sub(clean_name.width() + stats_w + dur_w + 6),
                )
            ),
            Style::default().fg(c_muted()),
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

    if trimmed.is_empty() {
        render_left_bar_block(
            out,
            label_spans,
            vec![vec![Span::styled("(no output)", Style::default().fg(c_muted()))]],
            width,
            "┃ ",
            c_tool_border(),
            None,
        );
        return false;
    }

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();

    // Render unified diffs from `edit`, `write`, or `lsp` with soft-wrapping and full-width tinted rows.
    if has_diff {
        let max_lines = if expand_tools { 250 } else { 22 };
        let total_lines = trimmed.lines().count();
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
            let clean = sanitize_terminal_text(line);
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
        render_left_bar_block(out, label_spans, body, width, "┃ ", c_tool_border(), None);
        return false;
    }

    let max_lines = if expand_tools {
        250
    } else if tool_name == "bash" || is_error {
        12
    } else {
        6
    };
    let total_lines = trimmed.lines().count();
    let style = if is_error {
        Style::default().fg(c_err())
    } else {
        Style::default().fg(c_muted())
    };
    for line in trimmed.lines().take(max_lines) {
        let clean = sanitize_terminal_text(line);
        for part in wrap_plain(&clean, inner_max) {
            body.push(vec![Span::styled(part, style)]);
        }
    }
    if total_lines > max_lines {
        body.push(vec![Span::styled(
            format!("… ({} more lines · Ctrl+E to expand)", total_lines - max_lines),
            Style::default().fg(c_muted()),
        )]);
    }

    render_left_bar_block(
        out,
        label_spans,
        body,
        width,
        "┃ ",
        if is_error { c_err() } else { c_tool_border() },
        is_error.then(c_err_bg),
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

/// Renders rich Markdown (code blocks with soft-wrap & uniform backgrounds, GFM tables, nested
/// bullet/numbered lists with hanging indents, blockquotes, horizontal rules, H1–H6 headings, and
/// parse-before-wrap inline bold/italic/strikethrough/code/links) into display-width-bounded rows.
pub(super) fn render_markdown_rows(text: &str, width: usize) -> Vec<Vec<Span<'static>>> {
    let width = width.max(12);
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;
    let mut code_lang = crate::highlight::Lang::Generic;
    let mut in_block_comment = false;
    let mut i = 0usize;

    while i < raw_lines.len() {
        let raw_line = raw_lines[i];
        let trimmed = raw_line.trim_start();

        // Fenced code blocks (supports 3+ backticks ```` ``` ```` / ```` ```` ```` and `~~~`).
        let fence_marker = if trimmed.starts_with("```") {
            let count = trimmed.bytes().take_while(|&b| b == b'`').count();
            Some(('`', count, &trimmed[count..]))
        } else if trimmed.starts_with("~~~") {
            let count = trimmed.bytes().take_while(|&b| b == b'~').count();
            Some(('~', count, &trimmed[count..]))
        } else {
            None
        };
        if let Some((fch, fcount, fence_rest)) = fence_marker {
            if let Some((open_ch, open_count)) = active_fence {
                if fch == open_ch && fcount >= open_count && fence_rest.trim().is_empty() {
                    active_fence = None;
                    code_lang = crate::highlight::Lang::Generic;
                    in_block_comment = false;
                    rows.push(vec![Span::styled("└─", Style::default().fg(c_muted()))]);
                    i += 1;
                    continue;
                }
            } else {
                active_fence = Some((fch, fcount));
                let label = sanitize_terminal_text(fence_rest.trim());
                code_lang = crate::highlight::detect_lang(&label);
                in_block_comment = false;
                let hdr = if label.is_empty() {
                    "┌─ code".to_string()
                } else {
                    format!("┌─ {label}")
                };
                rows.push(vec![Span::styled(hdr, Style::default().fg(c_muted()))]);
                i += 1;
                continue;
            }
        }

        if active_fence.is_some() {
            let code_w = width.saturating_sub(2).max(10);
            let clean = sanitize_terminal_text(raw_line);
            let highlighted =
                crate::highlight::highlight_line_stateful(code_lang, &clean, &mut in_block_comment);
            let wrapped_rows = wrap_highlighted_code_spans(&highlighted, code_w);
            let bg_style = Style::default().bg(c_code_bg());
            for (chunk_idx, row_spans) in wrapped_rows.into_iter().enumerate() {
                let gutter = if chunk_idx == 0 { "│ " } else { "↳ " };
                let mut spans = vec![Span::styled(
                    gutter,
                    Style::default().fg(c_muted()).bg(c_code_bg()),
                )];
                let used: usize = row_spans.iter().map(|s| s.content.width()).sum();
                spans.extend(row_spans);
                if used < code_w {
                    spans.push(Span::styled(" ".repeat(code_w - used), bg_style));
                }
                rows.push(spans);
            }
            i += 1;
            continue;
        }

        if raw_line.trim().is_empty() {
            rows.push(vec![]);
            i += 1;
            continue;
        }

        // Horizontal rules (`---`, `***`, `___`).
        if is_horizontal_rule(trimmed) {
            rows.push(vec![Span::styled(
                "─".repeat(width.min(64)),
                Style::default().fg(c_border_subtle()),
            )]);
            i += 1;
            continue;
        }

        // GFM tables: header row with `|` followed by a `|---|` separator row.
        if i + 1 < raw_lines.len()
            && looks_like_table_row(raw_line)
            && is_table_separator(raw_lines[i + 1])
        {
            let mut table_rows: Vec<Vec<String>> = vec![split_table_cells(raw_line)];
            i += 2;
            while i < raw_lines.len() && looks_like_table_row(raw_lines[i]) {
                table_rows.push(split_table_cells(raw_lines[i]));
                i += 1;
            }
            render_gfm_table(&mut rows, &table_rows, width);
            continue;
        }

        // Headings (`#` through `######`).
        if let Some((level, heading)) = parse_heading(trimmed) {
            let style = match level {
                1 => Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                2 => Style::default()
                    .fg(c_accent())
                    .add_modifier(Modifier::BOLD),
                _ => Style::default()
                    .fg(c_accent_alt())
                    .add_modifier(Modifier::BOLD),
            };
            let styled = parse_inline_spans_with_base(heading, style);
            rows.extend(wrap_styled_spans(&styled, width));
            i += 1;
            continue;
        }

        // Blockquotes (`> text`).
        if let Some(quoted) = trimmed
            .strip_prefix("> ")
            .or_else(|| (trimmed == ">").then_some(""))
        {
            let quote_style = Style::default().fg(c_muted()).add_modifier(Modifier::ITALIC);
            let styled = parse_inline_spans_with_base(quoted, quote_style);
            let wrapped = wrap_styled_spans(&styled, width.saturating_sub(2).max(10));
            for wrow in wrapped {
                let mut row = vec![Span::styled("▎ ", Style::default().fg(c_border_subtle()))];
                row.extend(wrow);
                rows.push(row);
            }
            i += 1;
            continue;
        }

        // Unordered & ordered lists (including GFM task-list checkboxes `[ ]` / `[x]`).
        if let Some((indent, marker, content)) = parse_list_item(raw_line) {
            let (display_marker, marker_color, body_text, body_style) =
                if let Some(rest) = content.strip_prefix("[ ] ") {
                    ("☐ ".to_string(), c_muted(), rest, Style::default().fg(c_text_fg()))
                } else if let Some(rest) = content
                    .strip_prefix("[x] ")
                    .or_else(|| content.strip_prefix("[X] "))
                {
                    (
                        "☑ ".to_string(),
                        c_ok(),
                        rest,
                        Style::default().fg(c_muted()).add_modifier(Modifier::CROSSED_OUT),
                    )
                } else {
                    (marker, c_accent(), content, Style::default().fg(c_text_fg()))
                };
            let prefix_w = indent.width() + display_marker.width();
            let avail = width.saturating_sub(prefix_w).max(10);
            let styled = parse_inline_spans_with_base(body_text, body_style);
            let wrapped = wrap_styled_spans(&styled, avail);
            let cont_pad = " ".repeat(prefix_w);
            for (idx, wrow) in wrapped.into_iter().enumerate() {
                let mut row = if idx == 0 {
                    vec![
                        Span::raw(indent.to_string()),
                        Span::styled(display_marker.clone(), Style::default().fg(marker_color)),
                    ]
                } else {
                    vec![Span::raw(cont_pad.clone())]
                };
                row.extend(wrow);
                rows.push(row);
            }
            i += 1;
            continue;
        }

        // Normal paragraph line: parse inline formatting BEFORE wrapping so bold/italic/code
        // spans preserve styling cleanly across wrapped lines.
        let styled = parse_inline_spans_with_base(raw_line, Style::default().fg(c_text_fg()));
        rows.extend(wrap_styled_spans(&styled, width));
        i += 1;
    }
    rows
}

/// Wraps `line` to fit within `max_width` columns while reserving `prefix.width()` columns on
/// continuation lines so prepending `prefix` never overflows or drops trailing characters.
pub(super) fn wrap_with_continuation_prefix(
    line: &str,
    max_width: usize,
    prefix: &str,
) -> Vec<String> {
    let max_w = max_width.max(8);
    if line.is_empty() || line.width() <= max_w {
        return vec![line.to_string()];
    }
    let prefix_w = prefix.width();
    let cont_w = max_w.saturating_sub(prefix_w).max(4);
    let mut out = Vec::new();
    let mut rest = line;
    let mut first = true;
    while !rest.is_empty() {
        let budget = if first { max_w } else { cont_w };
        let mut take_bytes = 0usize;
        let mut used_w = 0usize;
        let mut last_ws_bytes: Option<usize> = None;
        for (bi, ch) in rest.char_indices() {
            let cw = ch.width().unwrap_or(0);
            if used_w + cw > budget && take_bytes > 0 {
                break;
            }
            take_bytes = bi + ch.len_utf8();
            used_w += cw;
            if ch.is_whitespace() {
                last_ws_bytes = Some(take_bytes);
            }
        }
        if take_bytes == 0 {
            if let Some(ch) = rest.chars().next() {
                take_bytes = ch.len_utf8();
            } else {
                break;
            }
        }
        let split_at = if take_bytes < rest.len() {
            last_ws_bytes
                .filter(|&ws| ws > 0 && ws < take_bytes)
                .unwrap_or(take_bytes)
        } else {
            take_bytes
        };
        let chunk = rest[..split_at].trim_end();
        if first {
            out.push(chunk.to_string());
            first = false;
        } else {
            out.push(format!("{prefix}{chunk}"));
        }
        rest = rest[split_at..].trim_start();
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Splits syntax-highlighted code spans into `max_width`-column visual rows while preserving
/// span styles seamlessly across soft-wrapped continuation lines.
fn wrap_highlighted_code_spans(
    spans: &[Span<'static>],
    max_width: usize,
) -> Vec<Vec<Span<'static>>> {
    let max_width = max_width.max(8);
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_row: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    for span in spans {
        let style = span.style;
        let mut seg = String::new();
        for ch in span.content.chars() {
            let cw = ch.width().unwrap_or(0);
            if cur_w + cw > max_width && (cur_w > 0 || !seg.is_empty()) {
                if !seg.is_empty() {
                    cur_row.push(Span::styled(std::mem::take(&mut seg), style));
                }
                rows.push(std::mem::take(&mut cur_row));
                cur_w = 0;
            }
            seg.push(ch);
            cur_w += cw;
        }
        if !seg.is_empty() {
            cur_row.push(Span::styled(seg, style));
        }
    }
    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let chars: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    chars.len() >= 3
        && matches!(chars[0], '-' | '*' | '_')
        && chars.iter().all(|&c| c == chars[0])
}

fn parse_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if let Some(after) = rest.strip_prefix(' ') {
            return Some((hashes, after.trim()));
        }
    }
    None
}

fn parse_list_item(raw_line: &str) -> Option<(&str, String, &str)> {
    let lead_bytes = raw_line.len() - raw_line.trim_start_matches(' ').len();
    let indent = &raw_line[..lead_bytes.min(12)];
    let rest = &raw_line[lead_bytes..];
    if let Some(after) = rest
        .strip_prefix("- ")
        .or_else(|| rest.strip_prefix("* "))
        .or_else(|| rest.strip_prefix("+ "))
    {
        let bullet = if lead_bytes >= 2 { "◦ " } else { "• " };
        return Some((indent, bullet.to_string(), after));
    }
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0 && digits <= 4 {
        let after_num = &rest[digits..];
        if let Some(after) = after_num
            .strip_prefix(". ")
            .or_else(|| after_num.strip_prefix(") "))
        {
            return Some((indent, format!("{}. ", &rest[..digits]), after));
        }
    }
    None
}

fn looks_like_table_row(line: &str) -> bool {
    let t = line.trim();
    t.contains('|') && t.len() >= 3
}

fn is_table_separator(line: &str) -> bool {
    let cells = split_table_cells(line);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let t = c.trim();
            !t.is_empty()
                && t.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
                && t.contains('-')
        })
}

fn split_table_cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let stripped = t.strip_prefix('|').unwrap_or(t);
    let stripped = stripped.strip_suffix('|').unwrap_or(stripped);
    // Split on unescaped `|` outside inline backtick code spans so `` `a | b` `` and `\|` stay intact.
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_code = false;
    let mut escaped = false;
    for ch in stripped.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
        } else if ch == '\\' && !in_code {
            escaped = true;
        } else if ch == '`' {
            in_code = !in_code;
            cur.push(ch);
        } else if ch == '|' && !in_code {
            cells.push(sanitize_terminal_text(cur.trim()));
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if escaped {
        cur.push('\\');
    }
    cells.push(sanitize_terminal_text(cur.trim()));
    cells
}

fn truncate_styled_spans_to_width(spans: Vec<Span<'static>>, max_w: usize) -> (Vec<Span<'static>>, usize) {
    let total_w: usize = spans.iter().map(|s| s.content.width()).sum();
    if total_w <= max_w {
        return (spans, total_w);
    }
    if max_w == 0 {
        return (Vec::new(), 0);
    }
    let mut out = Vec::new();
    let mut used = 0usize;
    let target = max_w.saturating_sub(1);
    for span in spans {
        let sw = span.content.width();
        if used + sw <= target {
            used += sw;
            out.push(span);
        } else {
            let rem = target.saturating_sub(used);
            if rem > 0 {
                let mut part = String::new();
                let mut pw = 0usize;
                for ch in span.content.chars() {
                    let cw = ch.width().unwrap_or(0);
                    if pw + cw > rem {
                        break;
                    }
                    part.push(ch);
                    pw += cw;
                }
                if !part.is_empty() {
                    used += pw;
                    out.push(Span::styled(part, span.style));
                }
            }
            out.push(Span::styled("…".to_string(), span.style));
            used += 1;
            break;
        }
    }
    (out, used)
}

fn render_gfm_table(rows: &mut Vec<Vec<Span<'static>>>, table: &[Vec<String>], width: usize) {
    let ncols = table.iter().map(Vec::len).max().unwrap_or(0);
    if ncols == 0 {
        return;
    }
    // Parse inline markdown per cell first so column widths reflect visible text (not raw `**`/`).
    let parsed_rows: Vec<Vec<Vec<Span<'static>>>> = table
        .iter()
        .enumerate()
        .map(|(r_idx, row)| {
            let base = if r_idx == 0 {
                Style::default().fg(c_accent()).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(c_text_fg())
            };
            (0..ncols)
                .map(|c| {
                    let raw_cell = row.get(c).map(String::as_str).unwrap_or("");
                    parse_inline_spans_with_base(raw_cell, base)
                })
                .collect()
        })
        .collect();

    let mut col_w = vec![3usize; ncols];
    for row in &parsed_rows {
        for (c, cell_spans) in row.iter().enumerate() {
            let w: usize = cell_spans.iter().map(|s| s.content.width()).sum();
            col_w[c] = col_w[c].max(w);
        }
    }
    // Fit columns inside available width (` │ ` takes 3 cols between each pair of columns).
    let sep_overhead = ncols.saturating_sub(1) * 3;
    let avail = width.saturating_sub(sep_overhead).max(ncols * 3);
    let mut sum: usize = col_w.iter().sum();
    while sum > avail {
        if let Some((idx, _)) = col_w.iter().enumerate().max_by_key(|(_, w)| *w) {
            if col_w[idx] <= 4 {
                break;
            }
            col_w[idx] -= 1;
            sum -= 1;
        } else {
            break;
        }
    }

    let border_style = Style::default().fg(c_border_subtle());
    for (r_idx, row) in parsed_rows.into_iter().enumerate() {
        let mut line_spans: Vec<Span<'static>> = Vec::new();
        for (c, cell_spans) in row.into_iter().enumerate() {
            let w = col_w[c];
            if c > 0 {
                line_spans.push(Span::styled(" │ ", border_style));
            }
            let (clipped, used_w) = truncate_styled_spans_to_width(cell_spans, w);
            line_spans.extend(clipped);
            if used_w < w {
                line_spans.push(Span::raw(" ".repeat(w - used_w)));
            }
        }
        rows.push(line_spans);
        if r_idx == 0 {
            let mut div = Vec::new();
            for (c, &w) in col_w.iter().enumerate() {
                if c > 0 {
                    div.push(Span::styled("─┼─", border_style));
                }
                div.push(Span::styled("─".repeat(w), border_style));
            }
            rows.push(div);
        }
    }
}

/// Parses inline Markdown spans (`**bold**`, `*italic*`, `_italic_`, `~~strike~~`, `` `code` ``,
/// and `[label](url)`) using `base_style` BEFORE wrapping.
fn parse_inline_spans_with_base(line: &str, base_style: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut in_code = false;
    let mut in_bold = false;
    let mut in_italic = false;
    let mut in_strike = false;

    let current_style = |in_code: bool, in_bold: bool, in_italic: bool, in_strike: bool| {
        if in_code {
            return Style::default().fg(c_code_fg()).bg(c_code_bg());
        }
        let mut s = base_style;
        if in_bold {
            s = s.add_modifier(Modifier::BOLD);
        }
        if in_italic {
            s = s.add_modifier(Modifier::ITALIC);
        }
        if in_strike {
            s = s.add_modifier(Modifier::CROSSED_OUT);
        }
        s
    };

    let flush = |spans: &mut Vec<Span<'static>>, buf: &mut String, style: Style| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), style));
        }
    };

    let mut code_delim_len = 0usize;

    while i < len {
        let ch = chars[i];
        // Backslash escape outside inline code (`\*`, `\_`, `` \` ``, `\\`, `\[`, `\~`).
        if !in_code
            && ch == '\\'
            && i + 1 < len
            && matches!(chars[i + 1], '*' | '_' | '`' | '~' | '\\' | '[' | ']' | '|')
        {
            buf.push(chars[i + 1]);
            i += 2;
            continue;
        }
        // Inline code spans (supports single `` `...` `` and double `` ``...`` `` backticks, with lookahead).
        if ch == '`' {
            let mut ticks = 1usize;
            while i + ticks < len && chars[i + ticks] == '`' {
                ticks += 1;
            }
            if in_code {
                if ticks == code_delim_len {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_code = false;
                    code_delim_len = 0;
                    i += ticks;
                    continue;
                }
            } else if has_closing_backticks(&chars, i + ticks, ticks) {
                flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                in_code = true;
                code_delim_len = ticks;
                i += ticks;
                continue;
            }
            for _ in 0..ticks {
                buf.push('`');
            }
            i += ticks;
            continue;
        }
        if !in_code {
            // Markdown link: `[label](url)`
            if ch == '['
                && let Some((label, url, next_i)) = try_parse_md_link(&chars, i)
            {
                flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                spans.push(Span::styled(
                    label,
                    Style::default()
                        .fg(c_accent_alt())
                        .add_modifier(Modifier::UNDERLINED),
                ));
                if !url.is_empty() {
                    spans.push(Span::styled(format!(" ({url})"), Style::default().fg(c_muted())));
                }
                i = next_i;
                continue;
            }
            // Bold `**...**` (require closing `**` when opening so `glob **/*.rs` stays literal).
            if ch == '*' && i + 1 < len && chars[i + 1] == '*' {
                if in_bold || has_closing_pair(&chars, i + 2, '*') {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_bold = !in_bold;
                } else {
                    buf.push_str("**");
                }
                i += 2;
                continue;
            }
            // Strikethrough `~~...~~`
            if ch == '~' && i + 1 < len && chars[i + 1] == '~' {
                if in_strike || has_closing_pair(&chars, i + 2, '~') {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_strike = !in_strike;
                } else {
                    buf.push_str("~~");
                }
                i += 2;
                continue;
            }
            // Italic `*...*` (branch on `in_italic` so the closing `*` properly closes!)
            if ch == '*' {
                if in_italic {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_italic = false;
                    i += 1;
                    continue;
                } else if has_closing_delim(&chars, i + 1, '*') {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_italic = true;
                    i += 1;
                    continue;
                }
            }
            if ch == '_' {
                let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                let next_alnum = i + 1 < len && chars[i + 1].is_alphanumeric();
                if in_italic && !next_alnum {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_italic = false;
                    i += 1;
                    continue;
                } else if !in_italic && !prev_alnum && has_closing_delim(&chars, i + 1, '_') {
                    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
                    in_italic = true;
                    i += 1;
                    continue;
                }
            }
        }
        buf.push(ch);
        i += 1;
    }
    flush(&mut spans, &mut buf, current_style(in_code, in_bold, in_italic, in_strike));
    spans
}

fn has_closing_backticks(chars: &[char], start: usize, ticks: usize) -> bool {
    let mut j = start;
    while j < chars.len() {
        if chars[j] == '`' {
            let mut count = 1usize;
            while j + count < chars.len() && chars[j + count] == '`' {
                count += 1;
            }
            if count == ticks {
                return true;
            }
            j += count;
        } else {
            j += 1;
        }
    }
    false
}

/// Skips over an inline backtick code span starting at `chars[pos] == '`'`, returning the index
/// immediately after the matching closing backtick run (or `None` if unclosed).
fn skip_backtick_span(chars: &[char], pos: usize) -> Option<usize> {
    let mut ticks = 0usize;
    while pos + ticks < chars.len() && chars[pos + ticks] == '`' {
        ticks += 1;
    }
    if ticks == 0 {
        return None;
    }
    let mut j = pos + ticks;
    while j < chars.len() {
        if chars[j] == '`' {
            let mut count = 0usize;
            while j + count < chars.len() && chars[j + count] == '`' {
                count += 1;
            }
            if count == ticks {
                return Some(j + count);
            }
            j += count;
        } else {
            j += 1;
        }
    }
    None
}

fn has_closing_pair(chars: &[char], start: usize, delim: char) -> bool {
    if start >= chars.len() || chars[start].is_whitespace() {
        return false;
    }
    let mut j = start;
    while j + 1 < chars.len() {
        if chars[j] == '`' {
            if let Some(after) = skip_backtick_span(chars, j) {
                j = after;
                continue;
            }
            return false;
        }
        if chars[j] == delim && chars[j + 1] == delim && j > start && !chars[j - 1].is_whitespace() {
            return true;
        }
        j += 1;
    }
    false
}

fn has_closing_delim(chars: &[char], start: usize, delim: char) -> bool {
    if start >= chars.len() || chars[start].is_whitespace() {
        return false;
    }
    let mut j = start;
    while j < chars.len() {
        if chars[j] == '`' {
            if let Some(after) = skip_backtick_span(chars, j) {
                j = after;
                continue;
            }
            return false;
        }
        if chars[j] == delim && j > start && !chars[j - 1].is_whitespace() {
            // For `_italic_`, require non-alphanumeric after the closing `_` (matching the
            // parser's closing condition) so `_snake_case` identifiers never leak italics.
            if delim == '_' && j + 1 < chars.len() && chars[j + 1].is_alphanumeric() {
                j += 1;
                continue;
            }
            return true;
        }
        j += 1;
    }
    false
}

fn try_parse_md_link(chars: &[char], start: usize) -> Option<(String, String, usize)> {
    let mut j = start + 1;
    while j < chars.len() && chars[j] != ']' {
        if chars[j] == '[' || chars[j] == '\n' {
            return None;
        }
        j += 1;
    }
    if j >= chars.len() || j == start + 1 || j + 1 >= chars.len() || chars[j + 1] != '(' {
        return None;
    }
    let label: String = chars[start + 1..j].iter().collect();
    let mut k = j + 2;
    while k < chars.len() && chars[k] != ')' {
        if chars[k].is_whitespace() {
            return None;
        }
        k += 1;
    }
    if k >= chars.len() {
        return None;
    }
    let url: String = chars[j + 2..k].iter().collect();
    Some((label, url, k + 1))
}

/// Wraps an already-styled span sequence cleanly at word boundaries (falling back to character
/// splits for long unbroken tokens) without losing inline styles across wrapped lines.
fn wrap_styled_spans(spans: &[Span<'static>], max_width: usize) -> Vec<Vec<Span<'static>>> {
    let max_width = max_width.max(8);
    if spans.is_empty() {
        return vec![vec![]];
    }

    // Tokenize into styled chunks split on whitespace runs so word wrapping preserves styles.
    let mut pieces: Vec<(String, Style, bool)> = Vec::new();
    for span in spans {
        let clean = sanitize_terminal_text(&span.content);
        let mut cur = String::new();
        let mut cur_ws: Option<bool> = None;
        for ch in clean.chars() {
            let is_ws = ch.is_whitespace();
            if cur_ws.is_some_and(|prev| prev != is_ws) && !cur.is_empty() {
                pieces.push((std::mem::take(&mut cur), span.style, cur_ws.unwrap()));
            }
            cur.push(ch);
            cur_ws = Some(is_ws);
        }
        if !cur.is_empty() {
            pieces.push((cur, span.style, cur_ws.unwrap_or(false)));
        }
    }

    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut cur_row: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0usize;

    let push_styled = |row: &mut Vec<Span<'static>>, text: String, style: Style| {
        if text.is_empty() {
            return;
        }
        if let Some(last) = row.last_mut()
            && last.style == style
        {
            last.content.to_mut().push_str(&text);
        } else {
            row.push(Span::styled(text, style));
        }
    };

    for (piece, style, is_ws) in pieces {
        let pw = piece.width();
        if is_ws && cur_row.is_empty() {
            continue;
        }
        if cur_w + pw <= max_width {
            push_styled(&mut cur_row, piece, style);
            cur_w += pw;
            continue;
        }
        if is_ws {
            rows.push(std::mem::take(&mut cur_row));
            cur_w = 0;
            continue;
        }
        if !cur_row.is_empty() && pw <= max_width {
            rows.push(std::mem::take(&mut cur_row));
            push_styled(&mut cur_row, piece, style);
            cur_w = pw;
            continue;
        }
        // Long word exceeding `max_width`: split by character width.
        if !cur_row.is_empty() {
            rows.push(std::mem::take(&mut cur_row));
            cur_w = 0;
        }
        let mut chunk = String::new();
        let mut chunk_w = 0usize;
        for ch in piece.chars() {
            let cw = ch.width().unwrap_or(0);
            if chunk_w + cw > max_width && !chunk.is_empty() {
                push_styled(&mut cur_row, std::mem::take(&mut chunk), style);
                rows.push(std::mem::take(&mut cur_row));
                chunk_w = 0;
            }
            chunk.push(ch);
            chunk_w += cw;
        }
        if !chunk.is_empty() {
            push_styled(&mut cur_row, chunk, style);
            cur_w = chunk_w;
        }
    }

    if !cur_row.is_empty() || rows.is_empty() {
        rows.push(cur_row);
    }
    rows
}
