//! Chat transcript layout: bubbles, tool cards, markdown rows, thinking blocks, and scrollback formatting.

use std::collections::{HashMap, HashSet};

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use serde_json::Value;
use unicode_width::UnicodeWidthStr;

use crate::state::{AppState, NoticeEntry, TranscriptLayoutKey};
use super::{
    ACCENT, ACCENT_ALT, ALT_P_LABEL, BORDER_SUBTLE, BOT_BG, BOT_BORDER, BOT_FG, BRANCH, CODE_BG,
    CODE_FG, DIFF_ADD_BG, DIFF_DEL_BG, ERR, ERR_BG, MUTED, NOTICE_BG, OK, SPINNER, TOOL_BG,
    TOOL_BORDER, USER_BG, USER_BORDER, USER_FG, WARN,
};
use super::format::{
    extract_image_names, extract_text, sanitize_terminal_multiline, sanitize_terminal_text,
    summarize_tool_args, truncate_display, wrap_plain,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BubbleAlign {
    Left,
    Right,
    Center,
}


pub(super) fn draw_transcript(frame: &mut Frame, area: Rect, state: &AppState) {
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(BORDER_SUBTLE));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width.saturating_sub(1).max(16) as usize;
    let lines = build_transcript_lines(state, width);

    let total_lines = lines.len();
    let visible = inner.height as usize;
    let max_scroll = total_lines.saturating_sub(visible);
    state.max_scroll.set(max_scroll);

    let clamped_from_bottom = if state.auto_follow || max_scroll == 0 {
        0
    } else {
        state.scroll_from_bottom.min(max_scroll)
    };
    let scroll_top = max_scroll.saturating_sub(clamped_from_bottom);
    let end = (scroll_top + visible).min(total_lines);
    let visible_lines: Vec<Line<'static>> = lines
        .into_iter()
        .skip(scroll_top)
        .take(end.saturating_sub(scroll_top))
        .collect();

    let paragraph = Paragraph::new(visible_lines);
    frame.render_widget(paragraph, inner);

    if max_scroll > 0 && inner.width > 2 && inner.height > 2 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(scroll_top);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some(" "))
            .thumb_symbol("┃")
            .thumb_style(Style::default().fg(BORDER_SUBTLE));
        frame.render_stateful_widget(scrollbar, inner, &mut sb_state);
    }
}

fn build_transcript_lines(state: &AppState, width: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::default());

    // Centered welcome card when starting an empty chat.
    if state.chat.messages.is_empty()
        && state.streaming_content.is_empty()
        && state.streaming_reasoning.is_empty()
    {
        let card_max = width.saturating_sub(6).min(76);
        let card_inner = card_max.saturating_sub(4).max(16);
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        let backend_line = if state.connection.connecting {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
                Span::styled(
                    format!(
                        "{spin} Connecting to {}… (type right away!)",
                        state.connection.source_label
                    ),
                    Style::default().fg(ACCENT),
                ),
            ]
        } else if state.connection.reachable {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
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
                    Style::default().fg(OK),
                ),
            ]
        } else {
            vec![
                Span::styled("Backend    ", Style::default().fg(MUTED)),
                Span::styled(
                    format!("offline — press {ALT_P_LABEL} (`/provider`) or `/connect`"),
                    Style::default().fg(WARN),
                ),
            ]
        };

        let mut body: Vec<Vec<Span<'static>>> = vec![
            backend_line,
            vec![
                Span::styled("Workspace  ", Style::default().fg(MUTED)),
                Span::styled(
                    truncate_display(&state.workspace_root.display().to_string(), card_inner.saturating_sub(11)),
                    Style::default().fg(ACCENT_ALT),
                ),
            ],
        ];
        if !state.skills.is_empty() {
            let names: Vec<String> = state.skills.iter().take(6).map(|s| format!("/{}", s.name)).collect();
            body.push(vec![
                Span::styled("Skills     ", Style::default().fg(MUTED)),
                Span::styled(names.join("  "), Style::default().fg(ACCENT)),
            ]);
        }
        body.push(vec![]);
        body.push(vec![
            Span::styled(
                "Type a prompt below, ",
                Style::default().fg(MUTED),
            ),
            Span::styled("/", Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)),
            Span::styled(" for commands, or ", Style::default().fg(MUTED)),
            Span::styled("?", Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)),
            Span::styled(" for shortcuts.", Style::default().fg(MUTED)),
        ]);
        render_bubble(
            &mut out,
            BubbleAlign::Center,
            vec![Span::styled(
                "◆ Entropy",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
            )],
            body,
            card_max,
            width,
            BOT_BORDER,
            BOT_BG,
        );
        out.push(Line::default());
    }

    // Maintain tool_call_id -> (name, args) and completed_calls incrementally across frames.
    let layout_key = TranscriptLayoutKey {
        width,
        show_thinking: state.show_thinking,
        expand_tools: state.expand_tools,
        raw_mode: state.raw_mode,
        compaction_before: state.chat.compaction.as_ref().map(|c| c.before_index),
    };
    let mut cache = state.transcript_cache.borrow_mut();
    cache.sync_metadata(&state.chat.messages);
    cache.prepare_layout(layout_key, state.chat.messages.len());

    // Width budgets: user bubbles snug on right (up to 72%), assistant cards on left (up to 84%).
    let user_max_box = ((width * 72) / 100).max(20).min(width.saturating_sub(2));
    let bot_max_box = ((width * 84) / 100).max(24).min(width.saturating_sub(2));

    let start_idx = if state.inline_mode {
        state.emitted_message_count.min(state.chat.messages.len())
    } else {
        0
    };
    let mut notices = NoticeWalker::new(&state.notices);
    notices.push_at(&mut out, start_idx, width, bot_max_box);

    for (idx, msg) in state.chat.messages.iter().enumerate().skip(start_idx) {
        if let Some(cached) = cache.rendered_messages[idx].as_ref() {
            out.extend(cached.iter().cloned());
        } else {
            let (msg_lines, is_finalized) = render_message_lines(
                idx,
                msg,
                state,
                &cache.call_meta,
                &cache.completed_calls,
                width,
                user_max_box,
                bot_max_box,
            );
            out.extend(msg_lines.iter().cloned());
            if is_finalized {
                cache.rendered_messages[idx] = Some(msg_lines);
            }
        }
        notices.push_at(&mut out, idx + 1, width, bot_max_box);
    }
    notices.push_remaining(&mut out, width, bot_max_box);
    drop(cache);

    // Live streaming reasoning & assistant bubble.
    if state.busy {
        if !state.streaming_reasoning.is_empty() {
            render_thinking(
                &mut out,
                &state.streaming_reasoning,
                state.show_thinking,
                bot_max_box,
                width,
                true,
            );
        }
        let spin = SPINNER[(state.tick as usize) % SPINNER.len()];
        if !state.streaming_content.is_empty() {
            let inner_max = bot_max_box.saturating_sub(4).max(16);
            let body = render_markdown_rows(&state.streaming_content, inner_max);
            render_bubble(
                &mut out,
                BubbleAlign::Left,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(OK).add_modifier(Modifier::BOLD),
                )],
                body,
                bot_max_box,
                width,
                OK,
                BOT_BG,
            );
            out.push(Line::default());
        } else if state.streaming_reasoning.is_empty() && state.pending_approval.is_none() {
            render_bubble(
                &mut out,
                BubbleAlign::Left,
                vec![Span::styled(
                    format!("{spin} Entropy"),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )],
                vec![vec![Span::styled(
                    "thinking…",
                    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
                )]],
                28.min(bot_max_box),
                width,
                BOT_BORDER,
                BOT_BG,
            );
            out.push(Line::default());
        }
    }

    out
}

/// Renders a rounded, tinted chat bubble aligned left, right, or centered.
#[allow(clippy::too_many_arguments)]
fn render_bubble(
    out: &mut Vec<Line<'static>>,
    align: BubbleAlign,
    label_spans: Vec<Span<'static>>,
    body_rows: Vec<Vec<Span<'static>>>,
    max_box_width: usize,
    viewport_width: usize,
    border_color: Color,
    fill_bg: Color,
) {
    let max_box = max_box_width.max(12).min(viewport_width);
    let max_inner = max_box.saturating_sub(4).max(8);

    let label_spans: Vec<Span<'static>> = label_spans
        .into_iter()
        .map(|s| Span::styled(sanitize_terminal_text(s.content.as_ref()), s.style))
        .collect();
    let label_w: usize = label_spans.iter().map(|s| s.content.width()).sum();
    let max_body_w: usize = body_rows
        .iter()
        .map(|row| row.iter().map(|s| s.content.width()).sum::<usize>())
        .max()
        .unwrap_or(0);

    // Snug fit to content, bounded by `max_inner`.
    let inner_w = max_body_w.max(label_w + 2).min(max_inner).max(8);
    let box_w = inner_w + 4; // "│ " + inner_w + " │"

    let left_pad = match align {
        BubbleAlign::Left => 1,
        BubbleAlign::Right => viewport_width.saturating_sub(box_w + 1),
        BubbleAlign::Center => viewport_width.saturating_sub(box_w) / 2,
    };
    let pad_str = " ".repeat(left_pad);

    let border_style = Style::default().fg(border_color);
    let side_style = Style::default().fg(border_color).bg(fill_bg);
    let fill_style = Style::default().bg(fill_bg);

    // Top border: ╭─ <label> ───╮ (or right-labeled for user bubbles: ╭─── <label> ─╮)
    let mut top_spans: Vec<Span<'static>> = Vec::new();
    if left_pad > 0 {
        top_spans.push(Span::raw(pad_str.clone()));
    }
    if label_w == 0 {
        top_spans.push(Span::styled(
            format!("╭{}╮", "─".repeat(box_w.saturating_sub(2))),
            border_style,
        ));
    } else {
        // Reserve 1 char for '╭', 1 for '─', 1 for ' ', label_w, 1 for ' ', 1 for '╮' => 5 + label_w
        let dashes = box_w.saturating_sub(5 + label_w);
        if align == BubbleAlign::Right {
            top_spans.push(Span::styled(
                format!("╭{} ", "─".repeat(dashes.max(1))),
                border_style,
            ));
            top_spans.extend(label_spans);
            top_spans.push(Span::styled(" ─╮", border_style));
        } else {
            top_spans.push(Span::styled("╭─ ", border_style));
            top_spans.extend(label_spans);
            top_spans.push(Span::styled(
                format!(" {}╮", "─".repeat(dashes.max(1))),
                border_style,
            ));
        }
    }
    out.push(Line::from(top_spans));

    // Body rows with exact display-width padding so the right border aligns cleanly.
    let rows = if body_rows.is_empty() {
        vec![vec![]]
    } else {
        body_rows
    };
    for row in rows {
        let mut line_spans: Vec<Span<'static>> = Vec::new();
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
                let remaining = inner_w.saturating_sub(used_w);
                let cut = truncate_display(&clean, remaining);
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

    // Bottom border: ╰────────╯
    let mut bot_spans: Vec<Span<'static>> = Vec::new();
    if left_pad > 0 {
        bot_spans.push(Span::raw(pad_str));
    }
    bot_spans.push(Span::styled(
        format!("╰{}╯", "─".repeat(box_w.saturating_sub(2))),
        border_style,
    ));
    out.push(Line::from(bot_spans));
}

fn push_centered_divider(out: &mut Vec<Line<'static>>, text: &str, width: usize, color: Color) {
    let label = format!(" {text} ");
    let label_w = label.width();
    let total_dashes = width.saturating_sub(label_w + 4);
    let left = total_dashes / 2;
    let right = total_dashes.saturating_sub(left);
    out.push(Line::from(vec![
        Span::raw("  "),
        Span::styled("─".repeat(left), Style::default().fg(BORDER_SUBTLE)),
        Span::styled(label, Style::default().fg(color)),
        Span::styled("─".repeat(right), Style::default().fg(BORDER_SUBTLE)),
    ]));
}

/// Renders one transcript message and returns `(lines, is_finalized)`.
/// A message is finalized (and safe to cache) unless it is an assistant message with uncompleted
/// tool calls that may still be streaming live output or awaiting tool receipts.
#[allow(clippy::too_many_arguments)]
fn render_message_lines(
    idx: usize,
    msg: &Value,
    state: &AppState,
    call_meta: &HashMap<String, (String, String)>,
    completed_calls: &HashSet<String>,
    width: usize,
    user_max_box: usize,
    bot_max_box: usize,
) -> (Vec<Line<'static>>, bool) {
    let mut out = Vec::new();
    if state.raw_mode {
        push_raw_message_lines(&mut out, msg, call_meta, state.show_thinking, width);
        return (out, true);
    }
    if let Some(comp) = &state.chat.compaction
        && comp.before_index == idx
    {
        push_centered_divider(&mut out, "compacted earlier turns into summary", width, BRANCH);
        out.push(Line::default());
    }

    let mut is_finalized = true;
    match msg["role"].as_str().unwrap_or("") {
        "user" => {
            let text = extract_text(&msg["content"]);
            let images = extract_image_names(&msg["content"]);
            let inner_max = user_max_box.saturating_sub(4).max(12);
            let mut body: Vec<Vec<Span<'static>>> = Vec::new();
            if !images.is_empty() {
                let badges = images
                    .iter()
                    .map(|n| format!("[img: {n}]"))
                    .collect::<Vec<_>>()
                    .join(" ");
                body.push(vec![Span::styled(
                    truncate_display(&badges, inner_max),
                    Style::default().fg(ACCENT),
                )]);
            }
            if !text.trim().is_empty() || body.is_empty() {
                for line in wrap_plain(&text, inner_max) {
                    body.push(vec![Span::styled(line, Style::default().fg(USER_FG))]);
                }
            }
            render_bubble(
                &mut out,
                BubbleAlign::Right,
                vec![Span::styled(
                    "You",
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )],
                body,
                user_max_box,
                width,
                USER_BORDER,
                USER_BG,
            );
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            let content = msg["content"].as_str().unwrap_or("").trim();
            let calls = msg["tool_calls"].as_array();

            if !reasoning.is_empty() {
                render_thinking(&mut out, reasoning, state.show_thinking, bot_max_box, width, false);
            }

            if !content.is_empty() {
                let inner_max = bot_max_box.saturating_sub(4).max(16);
                let body = render_markdown_rows(content, inner_max);
                render_bubble(
                    &mut out,
                    BubbleAlign::Left,
                    vec![Span::styled(
                        "◆ Entropy",
                        Style::default().fg(OK).add_modifier(Modifier::BOLD),
                    )],
                    body,
                    bot_max_box,
                    width,
                    BOT_BORDER,
                    BOT_BG,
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
                        render_live_tool_card(
                            &mut out,
                            spin,
                            name,
                            args,
                            live,
                            state.expand_tools,
                            bot_max_box,
                            width,
                        );
                        out.push(Line::default());
                        continue;
                    }
                    let clean_name = sanitize_terminal_text(name);
                    let summary = summarize_tool_args(name, args);
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("⚙ ", Style::default().fg(WARN)),
                        Span::styled(
                            clean_name.clone(),
                            Style::default().fg(WARN).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(
                                " {}",
                                truncate_display(&summary, bot_max_box.saturating_sub(clean_name.width() + 8))
                            ),
                            Style::default().fg(MUTED),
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
            render_tool_card(
                &mut out,
                tool_name,
                tool_args,
                &content,
                state.expand_tools,
                bot_max_box,
                width,
            );
            out.push(Line::default());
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

    fn push_at(
        &mut self,
        out: &mut Vec<Line<'static>>,
        idx: usize,
        width: usize,
        bot_max_box: usize,
    ) {
        let len = self.notices.len();
        while self.cursor < len && self.entry_at(self.cursor).after_message < idx {
            self.cursor += 1;
        }
        while self.cursor < len && self.entry_at(self.cursor).after_message == idx {
            render_notice_entry(out, self.entry_at(self.cursor), width, bot_max_box);
            self.cursor += 1;
        }
    }

    fn push_remaining(
        &mut self,
        out: &mut Vec<Line<'static>>,
        width: usize,
        bot_max_box: usize,
    ) {
        let len = self.notices.len();
        while self.cursor < len {
            render_notice_entry(out, self.entry_at(self.cursor), width, bot_max_box);
            self.cursor += 1;
        }
    }
}

fn render_notice_entry(
    out: &mut Vec<Line<'static>>,
    n: &NoticeEntry,
    width: usize,
    bot_max_box: usize,
) {
    let max_box = bot_max_box.min(width.saturating_sub(4));
    let inner_max = max_box.saturating_sub(4).max(16);
    if n.is_error {
        let body: Vec<Vec<Span<'static>>> = wrap_plain(&n.text, inner_max)
            .into_iter()
            .map(|line| vec![Span::styled(line, Style::default().fg(ERR))])
            .collect();
        render_bubble(
            out,
            BubbleAlign::Left,
            vec![Span::styled(
                "✖ Error",
                Style::default().fg(ERR).add_modifier(Modifier::BOLD),
            )],
            body,
            max_box,
            width,
            ERR,
            ERR_BG,
        );
    } else {
        let body: Vec<Vec<Span<'static>>> = wrap_plain(&n.text, inner_max)
            .into_iter()
            .map(|line| vec![Span::styled(line, Style::default().fg(ACCENT_ALT))])
            .collect();
        render_bubble(
            out,
            BubbleAlign::Center,
            vec![Span::styled("ℹ", Style::default().fg(ACCENT_ALT))],
            body,
            max_box,
            width,
            BORDER_SUBTLE,
            NOTICE_BG,
        );
    }
    out.push(Line::default());
}

fn render_thinking(
    out: &mut Vec<Line<'static>>,
    reasoning: &str,
    expanded: bool,
    bot_max_box: usize,
    width: usize,
    live: bool,
) {
    if !expanded {
        let chars = reasoning.chars().count();
        let label = if live {
            format!("  ▸ thinking… ({chars} chars · Ctrl+T to expand)")
        } else {
            format!("  ▸ thought ({chars} chars · Ctrl+T to expand)")
        };
        out.push(Line::from(Span::styled(label, Style::default().fg(MUTED))));
        return;
    }

    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let body: Vec<Vec<Span<'static>>> = wrap_plain(reasoning, inner_max)
        .into_iter()
        .map(|line| {
            vec![Span::styled(
                line,
                Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
            )]
        })
        .collect();
    render_bubble(
        out,
        BubbleAlign::Left,
        vec![Span::styled(
            if live { "thinking…" } else { "thought" },
            Style::default().fg(MUTED).add_modifier(Modifier::ITALIC),
        )],
        body,
        bot_max_box,
        width,
        BORDER_SUBTLE,
        TOOL_BG,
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
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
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
                    Style::default().fg(ACCENT),
                )));
            }
            let text = extract_text(&msg["content"]);
            if !text.trim().is_empty() || images.is_empty() {
                for line in wrap_plain(&text, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(USER_FG))));
                }
            }
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            if show_thinking && !reasoning.is_empty() {
                out.push(Line::from(Span::styled("[thinking]", Style::default().fg(MUTED))));
                for line in wrap_plain(reasoning, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(MUTED))));
                }
            }
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !content.is_empty() {
                out.push(Line::from(Span::styled(
                    "Entropy:",
                    Style::default().fg(OK).add_modifier(Modifier::BOLD),
                )));
                for line in wrap_plain(content, width) {
                    out.push(Line::from(Span::styled(line, Style::default().fg(BOT_FG))));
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
                        Style::default().fg(WARN),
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
                Style::default().fg(WARN),
            )));
            let content = tool_display_text(msg);
            for line in content.trim().lines().take(12) {
                out.push(Line::from(Span::styled(
                    truncate_display(line, width),
                    Style::default().fg(MUTED),
                )));
            }
            out.push(Line::default());
        }
        _ => {}
    }
}

/// Returns the display text for a `role: "tool"` message, preferring UI-only `entropy_display`
/// (e.g. colored diffs stripped on the wire) and extracting text parts from multimodal arrays
/// (e.g. `[Image: ...]` results) instead of rendering `(no output)`.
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
    let mut out = Vec::new();
    let user_max_box = ((width * 72) / 100).max(20).min(width.saturating_sub(2));
    let bot_max_box = ((width * 84) / 100).max(24).min(width.saturating_sub(2));

    for notice in notices_before {
        if raw_mode {
            let style = Style::default().fg(if notice.is_error { ERR } else { ACCENT_ALT });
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
            render_notice_entry(&mut out, notice, width, bot_max_box);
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
            let inner_max = user_max_box.saturating_sub(4).max(12);
            let mut body: Vec<Vec<Span<'static>>> = Vec::new();
            if !images.is_empty() {
                let badges = images
                    .iter()
                    .map(|n| format!("[img: {n}]"))
                    .collect::<Vec<_>>()
                    .join(" ");
                body.push(vec![Span::styled(
                    truncate_display(&badges, inner_max),
                    Style::default().fg(ACCENT),
                )]);
            }
            if !text.trim().is_empty() || body.is_empty() {
                for line in wrap_plain(&text, inner_max) {
                    body.push(vec![Span::styled(line, Style::default().fg(USER_FG))]);
                }
            }
            render_bubble(
                &mut out,
                BubbleAlign::Right,
                vec![Span::styled(
                    "You",
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )],
                body,
                user_max_box,
                width,
                USER_BORDER,
                USER_BG,
            );
            out.push(Line::default());
        }
        "assistant" => {
            let reasoning = msg["reasoning"].as_str().unwrap_or("").trim();
            let content = msg["content"].as_str().unwrap_or("").trim();
            if !reasoning.is_empty() {
                render_thinking(&mut out, reasoning, show_thinking, bot_max_box, width, false);
            }
            if !content.is_empty() {
                let inner_max = bot_max_box.saturating_sub(4).max(16);
                let body = render_markdown_rows(content, inner_max);
                render_bubble(
                    &mut out,
                    BubbleAlign::Left,
                    vec![Span::styled(
                        "◆ Entropy",
                        Style::default().fg(OK).add_modifier(Modifier::BOLD),
                    )],
                    body,
                    bot_max_box,
                    width,
                    BOT_BORDER,
                    BOT_BG,
                );
                out.push(Line::default());
            }
            if let Some(calls) = msg["tool_calls"].as_array() {
                for call in calls {
                    let name = call["function"]["name"].as_str().unwrap_or("tool");
                    let clean_name = sanitize_terminal_text(name);
                    let args = call["function"]["arguments"].as_str().unwrap_or("");
                    let summary = summarize_tool_args(name, args);
                    out.push(Line::from(vec![
                        Span::raw("  "),
                        Span::styled("⚙ ", Style::default().fg(WARN)),
                        Span::styled(
                            clean_name.clone(),
                            Style::default().fg(WARN).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            format!(
                                " {}",
                                truncate_display(
                                    &summary,
                                    bot_max_box.saturating_sub(clean_name.width() + 8)
                                )
                            ),
                            Style::default().fg(MUTED),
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
            render_tool_card(&mut out, name, args, &content, expand_tools, bot_max_box, width);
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
    expand_tools: bool,
    bot_max_box: usize,
    width: usize,
) {
    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let summary = summarize_tool_args(tool_name, tool_args);
    let label_spans = vec![
        Span::styled(
            format!("{spinner} {tool_name} "),
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            truncate_display(&summary, inner_max.saturating_sub(tool_name.len() + 14)),
            Style::default().fg(MUTED),
        ),
        Span::styled(" (running)", Style::default().fg(ACCENT)),
    ];

    let raw_trimmed = live_output.trim_end();
    let max_lines = if expand_tools { 120 } else { 10 };
    let total_lines = raw_trimmed.lines().count();
    let start = total_lines.saturating_sub(max_lines);
    let mut body: Vec<Vec<Span<'static>>> = Vec::new();
    if start > 0 {
        body.push(vec![Span::styled(
            format!("… ({start} earlier lines · Ctrl+E to toggle full output)"),
            Style::default().fg(MUTED),
        )]);
    }
    for line in raw_trimmed.lines().skip(start) {
        body.push(vec![Span::styled(
            truncate_display(line, inner_max),
            Style::default().fg(BOT_FG),
        )]);
    }
    if body.is_empty() {
        body.push(vec![Span::styled("running…", Style::default().fg(MUTED))]);
    }
    render_bubble(
        out,
        BubbleAlign::Left,
        label_spans,
        body,
        bot_max_box,
        width,
        ACCENT,
        TOOL_BG,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_tool_card(
    out: &mut Vec<Line<'static>>,
    tool_name: &str,
    tool_args: &str,
    content: &str,
    expand_tools: bool,
    bot_max_box: usize,
    width: usize,
) {
    let trimmed = content.trim();
    let is_error = trimmed.starts_with("Error:")
        || trimmed.starts_with("Not run:")
        || trimmed.starts_with("The user declined");

    let inner_max = bot_max_box.saturating_sub(4).max(16);
    let summary = summarize_tool_args(tool_name, tool_args);
    let label_spans = if summary.is_empty() {
        vec![Span::styled(
            format!("⚙ {tool_name}"),
            Style::default()
                .fg(if is_error { ERR } else { WARN })
                .add_modifier(Modifier::BOLD),
        )]
    } else {
        vec![
            Span::styled(
                format!("⚙ {tool_name} "),
                Style::default()
                    .fg(if is_error { ERR } else { WARN })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_display(&summary, inner_max.saturating_sub(tool_name.len() + 6)),
                Style::default().fg(MUTED),
            ),
        ]
    };

    if trimmed.is_empty() {
        render_bubble(
            out,
            BubbleAlign::Left,
            label_spans,
            vec![vec![Span::styled("(no output)", Style::default().fg(MUTED))]],
            bot_max_box,
            width,
            TOOL_BORDER,
            TOOL_BG,
        );
        return;
    }

    let mut body: Vec<Vec<Span<'static>>> = Vec::new();

    // Render unified diffs from `edit` with tinted green/red rows. Only sanitize displayed rows
    // (via `truncate_display`) instead of sanitizing & collecting the entire tool output.
    if tool_name == "edit" && trimmed.contains("\n@@") {
        let max_lines = if expand_tools { 250 } else { 22 };
        let total_lines = trimmed.lines().count();
        for line in trimmed.lines().take(max_lines) {
            let display = truncate_display(line, inner_max);
            let style = if display.starts_with('+') && !display.starts_with("+++") {
                Style::default().fg(OK).bg(DIFF_ADD_BG)
            } else if display.starts_with('-') && !display.starts_with("---") {
                Style::default().fg(ERR).bg(DIFF_DEL_BG)
            } else if display.starts_with("@@") {
                Style::default().fg(ACCENT)
            } else {
                Style::default().fg(MUTED)
            };
            body.push(vec![Span::styled(display, style)]);
        }
        if total_lines > max_lines {
            body.push(vec![Span::styled(
                format!("… ({} more diff lines · Ctrl+E to expand)", total_lines - max_lines),
                Style::default().fg(MUTED),
            )]);
        }
        render_bubble(
            out,
            BubbleAlign::Left,
            label_spans,
            body,
            bot_max_box,
            width,
            TOOL_BORDER,
            TOOL_BG,
        );
        return;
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
        Style::default().fg(ERR)
    } else {
        Style::default().fg(MUTED)
    };
    for line in trimmed.lines().take(max_lines) {
        body.push(vec![Span::styled(truncate_display(line, inner_max), style)]);
    }
    if total_lines > max_lines {
        body.push(vec![Span::styled(
            format!("… ({} more lines · Ctrl+E to expand)", total_lines - max_lines),
            Style::default().fg(MUTED),
        )]);
    }

    render_bubble(
        out,
        BubbleAlign::Left,
        label_spans,
        body,
        bot_max_box,
        width,
        if is_error { ERR } else { TOOL_BORDER },
        if is_error { ERR_BG } else { TOOL_BG },
    );
}

pub(super) fn render_markdown_rows(text: &str, width: usize) -> Vec<Vec<Span<'static>>> {
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut in_code_block = false;
    let mut code_lang = crate::highlight::Lang::Generic;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            in_code_block = !in_code_block;
            let label = sanitize_terminal_text(fence_rest.trim());
            if in_code_block {
                code_lang = crate::highlight::detect_lang(&label);
                let hdr = if label.is_empty() {
                    "┌─ code".to_string()
                } else {
                    format!("┌─ {label}")
                };
                rows.push(vec![Span::styled(hdr, Style::default().fg(MUTED))]);
            } else {
                code_lang = crate::highlight::Lang::Generic;
                rows.push(vec![Span::styled("└─", Style::default().fg(MUTED))]);
            }
            continue;
        }

        if in_code_block {
            let clipped = truncate_display(raw_line, width.saturating_sub(2));
            let mut spans = vec![Span::styled("│ ", Style::default().fg(MUTED).bg(CODE_BG))];
            spans.extend(crate::highlight::highlight_line_with_lang(code_lang, &clipped));
            rows.push(spans);
            continue;
        }

        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            for wrapped in wrap_plain(h, width) {
                rows.push(vec![Span::styled(
                    wrapped,
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                )]);
            }
            continue;
        }

        if raw_line.trim().is_empty() {
            rows.push(vec![]);
            continue;
        }

        for wrapped in wrap_plain(raw_line, width) {
            rows.push(parse_inline_spans(&wrapped));
        }
    }
    rows
}

fn parse_inline_spans(line: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let mut chars = line.chars().peekable();
    let mut in_code = false;
    let mut in_bold = false;

    let flush = |spans: &mut Vec<Span<'static>>, buf: &mut String, in_code: bool, in_bold: bool| {
        if buf.is_empty() {
            return;
        }
        let s = std::mem::take(buf);
        let style = if in_code {
            Style::default().fg(CODE_FG).bg(CODE_BG)
        } else if in_bold {
            Style::default().fg(BOT_FG).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(BOT_FG)
        };
        spans.push(Span::styled(s, style));
    };

    while let Some(ch) = chars.next() {
        if ch == '`' {
            flush(&mut spans, &mut buf, in_code, in_bold);
            in_code = !in_code;
        } else if !in_code && ch == '*' && chars.peek() == Some(&'*') {
            chars.next();
            flush(&mut spans, &mut buf, in_code, in_bold);
            in_bold = !in_bold;
        } else {
            buf.push(ch);
        }
    }
    flush(&mut spans, &mut buf, in_code, in_bold);
    spans
}

